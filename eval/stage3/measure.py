#----------------------------------------------------------------------
# 3단계 측정 — 진짜 라이브러리 · 처리기 · 받아쓰기 · 임베딩 서버로 음성 · 동영상 찾기
# - 준비 : prep.py 로 자료를 만들고, server/ 의 두 서버를 8091 · 8092 에 띄움
# - 실행 : ../.venv/bin/python measure.py [--keep]    (--keep = 앞서 만든 색인을 그대로 쓰고 찾기만)
# - 출력 : runs/measure.json · 화면의 표
# - 색인 : long.db  = 회의 녹음 8 · 긴 동영상 3 · 짧은 음성 12 (시간 맞히기)
#          short.db = 짧은 원본 45 + 도면 등 나머지 매체의 글 71 (0단계와 같은 대상, SC-003)
# - 기준 : specs/UI-001-uni-index/design_3단계.md 5절 (재기 전에 정함)
#----------------------------------------------------------------------
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f'{HERE}/../stage2', f'{HERE}/..']
from engine_measure import OPTIONS, ROOT, STAGE0, rank_of      # noqa: E402
from score import read_jsonl                                   # noqa: E402
from uni_index import UniIndex                                 # noqa: E402

DOCS = f'{HERE}/data/docs'
BOOTSTRAP = 10000
AV = {"worker": {"command": [f'{ROOT}/.venv_worker/bin/python', f'{ROOT}/worker/uni_av_worker.py', "--ffmpeg", "/opt/homebrew/bin/ffmpeg"], "timeout_sec": 600},
      "transcribe": {"url": "http://127.0.0.1:8092/v1/audio/transcriptions", "model": "whisper-large-v3-turbo", "language": "ko"}}


# 이름을 골라 색인 폴더 만들기 (바로가기 파일)
def make_folder(name:str, is_wanted)->str:
    folder = f'{HERE}/data/{name}'
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    for file_name in sorted(os.listdir(DOCS)):
        if is_wanted(file_name):
            os.link(f'{DOCS}/{file_name}', f'{folder}/{file_name}')
    return folder


def open_index(name:str, is_keep:bool):
    db = f'{HERE}/data/{name}.db'
    for suffix in ["", "-wal", "-shm"]:
        if os.path.exists(db + suffix) and not is_keep:
            os.remove(db + suffix)
    options = {**OPTIONS, "db": db, "media": {**OPTIONS["media"], "av": AV}}
    return UniIndex(f'{ROOT}/rust/target/release/libuni_index.dylib', options=options)


# 색인 -out: summary:dict (파일별 초 포함)
def run_index(index, folder:str)->dict:
    lines:list = []
    report = index.call("index", {"path": folder, "groups": ["all"]}, on_progress=lines.append)
    print(os.path.basename(folder), {key: report[key] for key in ["total", "added", "skipped", "chunks", "images", "stopped", "elapsed_sec"]}, report["failed"], flush=True)
    seconds = {line.split("  ")[1]: float(line.rsplit(" · ", 1)[1][:-1]) for line in lines}
    return {**{key: report[key] for key in ["total", "added", "chunks", "images", "failed", "elapsed_sec"]}, "seconds": seconds}


# 구간이 정답 발화를 절반 넘게 담는지
def covers(hit:dict, start_ms:int, end_ms:int)->bool:
    if hit["start_ms"] is None:
        return False
    shared = min(hit["end_ms"], end_ms) - max(hit["start_ms"], start_ms)
    return shared * 2 >= end_ms - start_ms


# 비율의 95% 구간 (부트스트랩)
def interval(values)->str:
    values = np.asarray(values, dtype=float)
    random = np.random.default_rng(0)
    means = values[random.integers(0, len(values), (BOOTSTRAP, len(values)))].mean(axis=1)
    return f'{values.mean():+.3f} [{np.percentile(means, 2.5):+.3f}, {np.percentile(means, 97.5):+.3f}]'


# 1) 말한 내용 → 시간 (SC-004)
def measure_time(index, truth:dict)->list:
    rows:list = []
    for item in [item for item in truth["utterances"] if item["question"] != ""]:
        start_time = time.time()
        result = index.call("search", {"query": item["question"], "groups": ["all"], "top_k": 5})
        ranks = [position for position, hit in enumerate(result["hits"], start=1)
                 if hit["title"] == item["doc"] and covers(hit, item["start_ms"], item["end_ms"])]
        rows.append({"question": item["question"], "doc": item["doc"], "rank": ranks[0] if len(ranks) > 0 else 999,
                     "doc_rank": rank_of([hit["title"] for hit in result["hits"]], [item["doc"]]), "status": result["status"],
                     "spans": [hit["end_ms"] - hit["start_ms"] for hit in result["hits"][:3] if hit["start_ms"] is not None],
                     "seconds": time.time() - start_time})
    ranks = np.array([row["rank"] for row in rows])
    spans = np.array([span for row in rows for span in row["spans"]]) / 1000
    print(f'\n[시간] 질문 {len(rows)} · 앞 3개 안 {interval(ranks <= 3)} · 1등 {interval(ranks <= 1)} · 상태 {set(row["status"] for row in rows)}')
    print(f'  구간 길이 중앙 {np.median(spans):.1f}초 · p90 {np.percentile(spans, 90):.1f}초 · 최대 {spans.max():.1f}초, 찾기 중앙 {np.median([row["seconds"] for row in rows]):.2f}초')
    noisy = np.array([int(row["doc"][-1]) % 2 == 0 for row in rows])
    print(f'  깨끗한 녹음 {(ranks[~noisy] <= 3).mean():.3f} ({(~noisy).sum()}) · 잡음 섞은 녹음 {(ranks[noisy] <= 3).mean():.3f} ({noisy.sum()})')
    # 녹음 1 ~ 8 은 고치는 데 썼으므로 (tune.py) 판정은 그 뒤에 새로 만든 것으로 (2차 9 ~ 12, 3차 13 ~ 16)
    numbers = np.array([int(row["doc"].split("_")[1]) for row in rows])
    for name, mask in [("조정에 쓴 1 ~ 8", numbers <= 8), ("2차 때 새 녹음 9 ~ 12", (numbers >= 9) & (numbers <= 12)), ("3차 때 새 녹음 13 ~ 16", numbers >= 13)]:
        if mask.any():
            part = np.array([span for row, is_in in zip(rows, mask) if is_in for span in row["spans"]]) / 1000
            print(f'  {name}: {mask.sum()}개 · 앞 3개 안 {interval(ranks[mask] <= 3)} · 1등 {interval(ranks[mask] <= 1)} · 구간 p90 {np.percentile(part, 90):.1f}초')
    for row in rows:
        if row["rank"] > 3:
            print("  놓침:", row["doc"], row["question"], "| 녹음 순위", row["doc_rank"], "| 구간 순위", row["rank"])
    return rows


# 2) 긴 동영상에서 장면 · 말의 자리 (0단계 질문)
def measure_places(index, truth:dict, questions:list)->list:
    rows:list = []
    for question in questions:
        places = [place for place in truth["places"] if place["source"] in question["gold"]]
        if len(places) == 0:
            continue
        result = index.call("search", {"query": question["question"], "groups": ["all"], "top_k": 20, "media_top_k": 3, "kinds": ["video"]})
        row = {"qid": question["qid"], "type": question["type"]}
        for name, hits in [("text", result["hits"]), ("media", result["media_hits"])]:
            row[name] = 999
            for position, hit in enumerate(hits, start=1):
                if hit["start_ms"] is None:
                    continue
                middle = (hit["start_ms"] + hit["end_ms"]) / 2
                if any(place["doc"] == hit["title"] and place["start_ms"] <= middle < place["end_ms"] for place in places):
                    row[name] = position
                    break
        rows.append(row)
    for kind in ["content", "look"]:
        part = [row for row in rows if row["type"] == kind]
        text = np.array([row["text"] <= 3 for row in part])
        media = np.array([row["media"] <= 3 for row in part])
        print(f'[긴 동영상 {kind}] 질문 {len(part)} · 글 자리 {text.mean():.3f} · 장면 자리 {media.mean():.3f} · 둘 중 하나 {(text | media).mean():.3f}')
    return rows


# 3) 0단계 같은 질문 (SC-003)
def measure_short(index, questions:list)->list:
    with open(f'{HERE}/../runs/stage0.json', encoding="utf-8") as f:
        stage0 = json.load(f)["media"]
    before = dict(zip(stage0["qids"], stage0["ranks"]["TR"]))
    rows:list = []
    for question in questions:
        result = index.call("search", {"query": question["question"], "groups": ["all"], "top_k": 20, "media_top_k": 3})
        rows.append({"qid": question["qid"], "type": question["type"], "text": rank_of([hit["title"] for hit in result["hits"]], question["gold"]),
                     "media": rank_of([hit["title"] for hit in result["media_hits"]], question["gold"]), "before": before[question["qid"]] or 999})
    for kind in ["전체", "content", "look"]:
        part = [row for row in rows if kind in ["전체", row["type"]]]
        text = np.array([row["text"] <= 3 for row in part]).astype(float)
        media = np.array([row["media"] <= 3 for row in part]).astype(float)
        old = np.array([row["before"] <= 3 for row in part]).astype(float)
        print(f'[짧은 원본 {kind}] {len(part)} · 0단계 TR {old.mean():.3f} · 글 {text.mean():.3f} (차이 {interval(text - old)}, 이김 {int((text > old).sum())} 짐 {int((text < old).sum())})'
              f' · 매체 {media.mean():.3f} · 둘 중 하나 {np.maximum(text, media).mean():.3f}')
    return rows


def main():
    is_keep = "--keep" in sys.argv
    with open(f'{HERE}/data/truth.json', encoding="utf-8") as f:
        truth = json.load(f)
    questions = [row for row in read_jsonl(f'{STAGE0}/queries.jsonl') if row["set"] == "media" and any(doc_id[:3] in ["vid", "aud"] for doc_id in row["gold"])]
    output:dict = {}
    # 색인
    long_index = open_index("long", is_keep)
    output["long_index"] = run_index(long_index, make_folder("long", lambda name: not name.startswith("vid_")))
    short_index = open_index("short", is_keep)
    folder = make_folder("short", lambda name: name.startswith(("vid_", "aud_")))
    for row in read_jsonl(f'{STAGE0}/media.jsonl'):
        if row["id"].startswith("cad"):
            with open(f'{folder}/{row["id"]}.md', "w", encoding="utf-8") as f:
                f.write(row["text"] or row["id"])
    output["short_index"] = run_index(short_index, folder)
    # 찾기
    output["time"] = measure_time(long_index, truth)
    output["places"] = measure_places(long_index, truth, questions)
    output["short"] = measure_short(short_index, questions)
    os.makedirs(f'{HERE}/runs', exist_ok=True)
    with open(f'{HERE}/runs/measure.json', "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    long_index.close()
    short_index.close()


if __name__ == "__main__":
    main()
