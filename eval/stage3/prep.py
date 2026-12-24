#----------------------------------------------------------------------
# 3단계 시험 자료 만들기 — 발화마다 시간을 아는 회의 녹음 8개, 짧은 동영상을 이어 붙인 긴 동영상 3개
# - 설치 : numpy, ffmpeg, 맥의 say (한국어 목소리)
# - 실행 : ../../.venv_worker/bin/python prep.py
# - 출력 : data/docs/녹음_1.mp3 … · 긴영상_1.mp4 … · 짧은 원본 45개,  data/truth.json (발화 · 자리의 시간)
# - 주의 : 짝수 번 녹음에는 잡음을 섞음. 파일 이름에는 답이 될 말을 넣지 않음
#----------------------------------------------------------------------
import glob
import json
import os
import shutil
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = "/Volumes/데이터/project/dataset"
DOCS = f'{HERE}/data/docs'
WORK = f'{HERE}/data/work'
FFMPEG = "/opt/homebrew/bin/ffmpeg"
RATE = 16000
VOICES = ["Yuna", "Reed (한국어(한국))", "Shelley (한국어(한국))", "Eddy (한국어(한국))", "Sandy (한국어(한국))", "Rocko (한국어(한국))"]
NOISE_LEVEL = 0.02                      # 잡음 크기 (말소리는 0.1 안팎)
VIDEOS_PER_LONG = 11


# 대본 읽기 -out: meetings:list = [{'id': 'm1', 'lines': [{'text', 'question'}]}]
def read_scripts()->list:
    meetings:list = []
    with open(f'{HERE}/data/scripts.txt', encoding="utf-8") as f:
        for line in f.read().split("\n"):
            if line.startswith("== "):
                meetings.append({"id": line[3:].split()[0], "lines": []})
            elif line.startswith("? "):
                meetings[-1]["lines"][-1]["question"] = line[2:]
            elif line != "" and not line.startswith("#"):
                meetings[-1]["lines"].append({"text": line, "question": ""})
    return meetings


# 발화 하나를 소리로
def speak(text:str, voice:str, path:str):
    if os.path.exists(path):
        return
    subprocess.run(["say", "-v", voice, "-o", path, "--file-format=WAVE", f'--data-format=LEI16@{RATE}', text], check=True)


def read_samples(path:str):
    with wave.open(path) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768


def main():
    shutil.rmtree(DOCS, ignore_errors=True)
    os.makedirs(DOCS)
    os.makedirs(WORK, exist_ok=True)
    random = np.random.default_rng(20261224)
    truth:dict = {"utterances": [], "places": []}

    # 1) 회의 녹음 => 여섯 목소리가 번갈아 말하고, 말 사이는 0.4 ~ 2초
    meetings = read_scripts()
    with ThreadPoolExecutor(4) as pool:
        for meeting in meetings:
            for number, line in enumerate(meeting["lines"]):
                pool.submit(speak, line["text"], VOICES[(number * 5 + len(meeting["lines"])) % len(VOICES)], f'{WORK}/{meeting["id"]}_{number}.wav')
    for order, meeting in enumerate(meetings, start=1):
        name = f'녹음_{order}'
        parts:list = []
        position:int = 0
        for number, line in enumerate(meeting["lines"]):
            pause = np.zeros(int(RATE * random.uniform(0.4, 2.0)), dtype=np.float32)
            voice = read_samples(f'{WORK}/{meeting["id"]}_{number}.wav')
            start = position + len(pause)
            position = start + len(voice)
            parts += [pause, voice]
            truth["utterances"].append({"doc": name, "start_ms": start * 1000 // RATE, "end_ms": position * 1000 // RATE, **line})
        audio = np.concatenate(parts)
        if order % 2 == 0:
            audio = audio + random.normal(0, NOISE_LEVEL, len(audio)).astype(np.float32)
        raw = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-", "-b:a", "64k", f'{DOCS}/{name}.mp3'],
                       input=raw, check=True)
        print(f'*{name}:{len(audio) / RATE:.0f}초 · 발화 {len(meeting["lines"])}개')

    # 2) 짧은 원본 (0단계와 같은 번호로)
    videos = sorted(glob.glob(f'{DATASET}/동영상평가/videos/*.mp4'))
    sounds = sorted(glob.glob(f'{DATASET}/음성/e2e/speech/*.mp3'))
    for prefix, paths in [("vid", videos), ("aud", sounds)]:
        for number, path in enumerate(paths):
            shutil.copyfile(path, f'{DOCS}/{prefix}_{number:03d}{os.path.splitext(path)[1]}')

    # 3) 이어 붙인 긴 동영상 => 크기와 소리를 맞춘 뒤 이음. 소리가 없는 것은 조용한 소리를 넣음
    def make_part(number:int):
        source = f'{DOCS}/vid_{number:03d}.mp4'
        info = subprocess.run([FFMPEG, "-hide_banner", "-i", source], capture_output=True, text=True).stderr
        has_audio = " Audio: " in info
        command = [FFMPEG, "-y", "-loglevel", "error", "-i", source, "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                   "-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0",
                   "-vf", "scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25",
                   "-af", "apad", "-ac", "1", "-ar", "44100", "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-shortest", f'{WORK}/part_{number}.mp4']
        subprocess.run(command, check=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(make_part, range(len(videos))))
    for order in range(len(videos) // VIDEOS_PER_LONG):
        name = f'긴영상_{order + 1}'
        numbers = list(range(order, len(videos), 3))[:VIDEOS_PER_LONG]       # 비슷한 것이 몰리지 않게 건너뛰며
        with open(f'{WORK}/list.txt', "w", encoding="utf-8") as f:
            f.write("".join(f"file 'part_{number}.mp4'\n" for number in numbers))
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-i", f'{WORK}/list.txt', "-c", "copy", f'{DOCS}/{name}.mp4'], check=True)
        position = 0.0
        for number in numbers:
            info = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                   f'{WORK}/part_{number}.mp4'], capture_output=True, text=True).stdout
            truth["places"].append({"doc": name, "source": f'vid_{number:03d}', "start_ms": int(position * 1000), "end_ms": int((position + float(info)) * 1000)})
            position += float(info)
        print(f'*{name}:{position:.0f}초')
    with open(f'{HERE}/data/truth.json', "w", encoding="utf-8") as f:
        json.dump(truth, f, ensure_ascii=False, indent=1)
    print(f'*질문:{sum(1 for row in truth["utterances"] if row["question"] != "")}개')


if __name__ == "__main__":
    main()
