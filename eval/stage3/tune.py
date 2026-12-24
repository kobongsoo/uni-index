#----------------------------------------------------------------------
# 받아쓰기 방식 · 조각 길이 고르기 (조정용 녹음 1 ~ 8. 확인은 새 녹음으로)
# - 실행 : ../.venv/bin/python tune.py      (받아쓰기 서버 8092, 사내 임베딩 · 리랭커 필요)
# - 1부 : 소리를 자르는 길이(600초 · 28초)와 잡음 줄이기(없음 · afftdn) → 발화가 받아써진 비율
# - 2부 : 조각의 시간 상한과 앞뒤 겹침 → 앞 3개 안에 맞는 구간이 있는 비율
#----------------------------------------------------------------------
import io
import json
import os
import subprocess
import sys
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../../worker']
import difflib                                  # noqa: E402

RATE = 16000
EMBED = os.environ.get("UNI_EMBED_URL", "http://127.0.0.1:18002/v1/embeddings")
RERANK = os.environ.get("UNI_RERANK_URL", "http://127.0.0.1:18003/v1/rerank")


def post(url:str, body:dict)->dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=120))


def load(path:str, sound_filter:str):
    command = ["/opt/homebrew/bin/ffmpeg", "-loglevel", "error", "-i", path] + (["-af", sound_filter] if sound_filter else []) + ["-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    return np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, dtype="<i2")


# 가장 조용한 곳에서 자르기 (처리기와 같은 방법)
def cut(samples, piece_sec:float, search_sec:float)->list:
    from uni_av_worker import find_quiet
    pieces, start = [], 0
    while start < len(samples):
        end = min(start + int(piece_sec * RATE), len(samples))
        if end < len(samples):
            end = find_quiet(samples, end - int(search_sec * RATE), end)
        pieces.append((start, samples[start:end]))
        start = end
    return pieces


def transcribe(samples)->list:
    sound = io.BytesIO()
    with wave.open(sound, "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE)
        f.writeframes(samples.tobytes())
    mark = uuid.uuid4().hex
    body = b"".join(f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in [("model", "whisper-large-v3-turbo"), ("language", "ko")])
    body += f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'.encode() + sound.getvalue() + f'\r\n--{mark}--\r\n'.encode()
    request = urllib.request.Request("http://127.0.0.1:8092/v1/audio/transcriptions", body, {"Content-Type": f'multipart/form-data; boundary={mark}'})
    return json.load(urllib.request.urlopen(request, timeout=300))["segments"]


def heard_rate(text:str, other:str)->float:
    left, right = text.replace(" ", ""), other.replace(" ", "")
    blocks = difflib.SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks if block.size >= 2) / len(left)


def run_speech(docs:list, piece_sec:float, search_sec:float, sound_filter:str)->dict:
    speech:dict = {}
    for doc in docs:
        rows:list = []
        for start, part in cut(load(f'{HERE}/data/docs/{doc}.mp3', sound_filter), piece_sec, search_sec):
            for segment in transcribe(part):
                if segment["text"].strip() != "" and not (segment["no_speech_prob"] > 0.6 and segment["avg_logprob"] < -1.0):
                    rows.append((start * 1000 // RATE + int(segment["start"] * 1000), start * 1000 // RATE + int(segment["end"] * 1000), segment["text"].strip()))
        speech[doc] = rows
    return speech


def heard(speech:dict, utterances:list)->np.ndarray:
    rates:list = []
    for item in utterances:
        near = [text for start, end, text in speech[item["doc"]] if start < item["end_ms"] + 1000 and end > item["start_ms"] - 1000]
        rates.append(heard_rate(item["text"], " ".join(near)))
    return np.array(rates)


# 묶기 => limit 초 · 400자 안에서. overlap 이면 앞 조각의 마지막 구간을 다시 넣음
def group(rows:list, limit_sec:float, overlap:bool)->list:
    groups:list = []
    current:list = []
    for row in rows:
        if current and (row[1] - current[0][0] > limit_sec * 1000 or row[0] - current[-1][1] > 10000 or sum(len(r[2]) for r in current) + len(row[2]) >= 400):
            groups.append(current)
            current = [current[-1]] if overlap and row[1] - current[-1][0] <= limit_sec * 1000 else []
        current.append(row)
    return groups + [current] if current else groups


def search_rate(speech:dict, utterances:list, limit_sec:float, overlap:bool)->tuple:
    chunks:list = []
    for doc, rows in speech.items():
        for part in group(rows, limit_sec, overlap):
            chunks.append((doc, part[0][0], part[-1][1], f'[{doc}]\n' + " ".join(row[2] for row in part)))
    texts = [chunk[3] for chunk in chunks]
    questions = [item for item in utterances if item["question"] != ""]

    def embed(values):
        rows = [row["embedding"] for first in range(0, len(values), 32) for row in post(EMBED, {"model": "bge-m3-ko", "input": values[first:first + 32]})["data"]]
        matrix = np.array(rows)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    scores = embed([item["question"] for item in questions]) @ embed(texts).T

    def rank(number):
        item = questions[number]
        top = np.argsort(-scores[number])[:30]
        result = post(RERANK, {"model": "bge-reranker-v2-m3-ko", "query": item["question"], "documents": [texts[index] for index in top]})["results"]
        order = [top[row["index"]] for row in sorted(result, key=lambda row: -row["relevance_score"])]
        for position, index in enumerate(order, start=1):
            doc, start, end, _ = chunks[index]
            if doc == item["doc"] and (min(end, item["end_ms"]) - max(start, item["start_ms"])) * 2 >= item["end_ms"] - item["start_ms"]:
                return position
        return 999
    with ThreadPoolExecutor(6) as pool:
        ranks = np.array(list(pool.map(rank, range(len(questions)))))
    spans = np.array([end - start for _, start, end, _ in chunks]) / 1000
    return (ranks <= 3).mean(), (ranks <= 1).mean(), len(chunks), np.median(spans), np.percentile(spans, 90)


def main():
    with open(f'{HERE}/data/truth.json', encoding="utf-8") as f:
        utterances = [item for item in json.load(f)["utterances"] if item["doc"] in [f'녹음_{number}' for number in range(1, 9)]]
    docs = sorted(set(item["doc"] for item in utterances))
    noisy = np.array([int(item["doc"][-1]) % 2 == 0 for item in utterances])
    output:dict = {}
    print("| 자르기 | 잡음 줄이기 | 깨끗: 받아쓴 비율 평균 · 놓친 발화(<0.5) | 잡음: 같은 값 |")
    for piece_sec, search_sec in [(600, 30), (28, 10)]:
        for sound_filter in ["", "highpass=f=80,afftdn=nr=20:nt=w:tn=1"]:
            speech = run_speech(docs, piece_sec, search_sec, sound_filter)
            rates = heard(speech, utterances)
            output[f'{piece_sec}/{"잡음줄임" if sound_filter else "그대로"}'] = speech
            print(f'| {piece_sec}초 | {"함" if sound_filter else "안 함"} | {rates[~noisy].mean():.3f} · {(rates[~noisy] < 0.5).sum()}/{(~noisy).sum()} | {rates[noisy].mean():.3f} · {(rates[noisy] < 0.5).sum()}/{noisy.sum()} |', flush=True)
    print("\n| 받아쓰기 | 조각 상한 | 겹침 | 앞 3개 | 1등 | 조각 수 | 길이 중앙 · p90 |")
    for name, speech in output.items():
        for limit_sec, overlap in [(40, False), (20, False), (20, True), (12, False)]:
            top3, top1, count, middle, p90 = search_rate(speech, utterances, limit_sec, overlap)
            print(f'| {name} | {limit_sec} | {overlap} | {top3:.3f} | {top1:.3f} | {count} | {middle:.0f} · {p90:.0f} |', flush=True)


if __name__ == "__main__":
    main()
