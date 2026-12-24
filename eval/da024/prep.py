#----------------------------------------------------------------------
# DA-024 3단계 시험 자료 — 비슷한 동영상 · 녹음 찾기의 질문 파일 만들기
# - 설치 : numpy, ffmpeg, 맥의 say (한국어 목소리).  먼저 eval/stage3/prep.py 로 원본을 만들어 둠
# - 실행 : ../../.venv_worker/bin/python prep.py
# - 색인할 것 : stage3 의 짧은 동영상 33 · 긴 동영상 3 · 짧은 음성 12 · 회의 녹음 16  (data/docs)
# - 질문 : 짧은 동영상의 일부 33 · 긴 동영상의 구간 24 · 회의 녹음의 일부 48 · 같은 주제로 새로 말한 녹음 16  (data/questions)
#          모두 다시 압축하고, 크기 · 가장자리 · 밝기 · 잡음을 바꿈
# - 출력 : data/truth.json. 'split' = tune(셈법을 고를 때) | judge(판정할 때). 원본의 번호가 홀수면 tune
#----------------------------------------------------------------------
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = f'{HERE}/../stage3/data'
FFMPEG = "/opt/homebrew/bin/ffmpeg"
VOICES = ["Reed (한국어(한국))", "Sandy (한국어(한국))", "Eddy (한국어(한국))", "Shelley (한국어(한국))"]

# 영상 바꾸기 (이름 → 필터 · 압축)
VIDEO_CHANGES = {
    "작게": ["-vf", "scale=426:-2", "-crf", "33"],
    "가장자리자름": ["-vf", "crop=iw*0.85:ih*0.85,scale=640:-2", "-crf", "28"],
    "밝기 · 느린 화면수": ["-vf", "eq=brightness=0.08:contrast=0.85,fps=12,scale=640:-2", "-crf", "30"],
    "많이압축": ["-vf", "scale=854:-2", "-crf", "38"],
}
SOUND_CHANGES = {
    "작게압축": ["-ac", "1", "-b:a", "24k"],
    "잡음": ["-af", "highpass=f=200,lowpass=f=3400,volume=0.6", "-ac", "1", "-b:a", "48k"],      # 전화기로 녹음한 것처럼
    "크게": ["-af", "volume=1.6", "-ac", "2", "-b:a", "96k"],
}

# 회의 16개와 같은 주제로 다른 날 다른 사람이 한 말 (Claude 작성, 지어낸 내용)
SAME_TOPIC = [
    "지난번 물이 샌 천장은 관을 새것으로 갈고 나서 괜찮아졌습니다. 지하에 차 대는 곳의 등도 모두 새로 달았고, 전기값이 줄었는지는 다음 달 고지서를 봐야 알 수 있습니다.",
    "들고 다니는 공기 청정기의 두 번째 시제품이 나왔습니다. 바람을 가장 약하게 하면 거의 소리가 안 들립니다. 다만 전지가 광고보다 빨리 닳아서 용량을 늘려야 합니다.",
    "올해 두 번째로 가짜 전자우편을 보내는 훈련을 했습니다. 눌러 본 사람이 스무 명으로 줄었습니다. 암호를 길게 만드는 규칙도 잘 지켜지고 있고, 밖에서 들어올 때 전화기로 확인하는 것도 익숙해졌습니다.",
    "지하 열람실을 열고 나서 주말에도 자리가 남습니다. 아이들에게 책을 읽어 주는 모임은 두 번으로 늘렸고, 대학생 봉사자 여섯 명이 돕고 있습니다.",
    "창고에서 지게차가 부딪히는 일을 막으려고 거울을 달고 바닥 선을 새로 칠했습니다. 뒤로 갈 때 소리가 나게 바꾼 뒤로는 아찔한 순간이 없었습니다.",
    "점심에 아이들이 버리는 음식이 많이 줄었습니다. 나물은 비벼 먹게 내는 날에 가장 잘 먹습니다. 땅콩을 못 먹는 학생에게는 다른 반찬을 따로 주고 있습니다.",
    "기차와 배를 타고 섬에 가는 여행이 첫 주에 모두 팔렸습니다. 바람이 세서 배가 못 뜬 날이 하루 있었는데 돈을 모두 돌려드렸습니다. 한옥 숙소가 좋았다는 후기가 많습니다.",
    "입원한 분이 밤에 넘어지는 일이 절반으로 줄었습니다. 침대 옆 등과 미끄럼 막는 양말 덕분입니다. 약을 드리기 전에 팔찌를 찍는 것도 모두 지키고 있습니다.",
    "놀이터 바닥에 고무를 새로 깔아서 아이들이 다시 놀고 있습니다. 밤에 세탁기 돌리는 소리 때문에 다투는 집이 아직 있어 소장님이 찾아갔습니다. 택배함도 더 들여놓기로 했습니다.",
    "온실 토마토 잎이 다시 파래졌습니다. 마그네슘을 뿌린 것이 들었습니다. 비닐을 겹으로 씌우니 기름이 덜 듭니다. 딸기 따기 체험은 주말마다 손님이 찹니다.",
    "실험실 냉동고에 온도 알림을 달았더니 새벽에 한 번 울렸습니다. 바로 가서 시료를 살렸습니다. 가스통은 모두 벽에 묶었고 논문은 다음 주에 보냅니다.",
    "돌아가는 무대의 바퀴를 바꾸고 나니 소리가 사라졌습니다. 주연 배우도 목이 나아서 연습에 돌아왔습니다. 왕비 의상도 어제 끝났습니다.",
    "옛날 지도를 보여 주는 전시가 문을 열었습니다. 일본에서 온 작품도 무사히 도착했습니다. 방이 어둡지만 바닥 불빛이 있어 넘어진 분은 없었습니다. 보험료는 은행이 돕기로 했습니다.",
    "시장 앞 공사로 늦던 칠 번 버스가 강변으로 돌아가면서 제시간에 옵니다. 새로 들어선 아파트로 가는 노선도 다음 달부터 다닙니다.",
    "가게 문을 연 지 일주일이 됐습니다. 들깨 칼국수가 가장 많이 나갑니다. 면 뽑는 기계가 한 번 멈춰서 손으로 썰었습니다. 맵기를 고르게 한 것도 손님들이 좋아합니다.",
    "산불을 살피는 카메라가 연기를 먼저 찾아내서 일찍 껐습니다. 소나무 병은 북쪽에서 더 번지지 않았습니다. 병든 나무는 모두 부수어 덮었습니다. 산에 들어가는 길은 아직 막아 두었습니다.",
]


def run(command:list):
    subprocess.run(command, check=True)


def seconds_of(path:str)->float:
    text = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    hours, minutes, seconds = re.search(r'Duration: (\d+):(\d\d):([\d.]+)', text).groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def main():
    docs, questions = f'{HERE}/data/docs', f'{HERE}/data/questions'
    for folder in [docs, questions]:
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
    names = sorted(os.listdir(f'{SOURCE}/docs'))
    for name in names:
        os.link(f'{SOURCE}/docs/{name}', f'{docs}/{name}')
    with open(f'{SOURCE}/truth.json', encoding="utf-8") as f:
        places = json.load(f)["places"]                             # 긴 동영상 안에서 짧은 동영상이 있는 자리
    random = np.random.default_rng(20261225)
    jobs:list = []; rows:list = []

    # 1) 짧은 동영상의 일부 => 정답은 그 동영상과, 그것이 들어 있는 긴 동영상
    changes = list(VIDEO_CHANGES)
    for number, name in enumerate(name for name in names if name.startswith("vid_")):
        stem = name[:-4]
        whole = seconds_of(f'{docs}/{name}')
        length = max(3.0, whole * random.uniform(0.5, 0.7))
        start = random.uniform(0, whole - length)
        change = changes[number % len(changes)]
        truth = {stem: int(start * 1000)}
        for place in places:
            if place["source"] == stem:
                truth[place["doc"]] = place["start_ms"] + int(start * 1000)
        file = f'v{number:02d}.mp4'
        jobs.append([FFMPEG, "-y", "-loglevel", "error", "-ss", f'{start:.3f}', "-i", f'{docs}/{name}', "-t", f'{length:.3f}', *VIDEO_CHANGES[change],
                     "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-b:a", "64k", f'{questions}/{file}'])
        rows.append({"file": file, "group": "동영상 일부", "change": change, "seconds": round(length, 1), "truth": truth, "split": "tune" if number % 2 else "judge"})

    # 2) 긴 동영상의 구간
    for order in range(24):
        doc = f'긴영상_{order % 3 + 1}'
        whole = seconds_of(f'{docs}/{doc}.mp4')
        length = random.uniform(20, 45)
        start = random.uniform(0, whole - length)
        change = changes[order % len(changes)]
        file = f'l{order:02d}.mp4'
        jobs.append([FFMPEG, "-y", "-loglevel", "error", "-ss", f'{start:.3f}', "-i", f'{docs}/{doc}.mp4', "-t", f'{length:.3f}', *VIDEO_CHANGES[change],
                     "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-b:a", "64k", f'{questions}/{file}'])
        rows.append({"file": file, "group": "긴 동영상 구간", "change": change, "seconds": round(length, 1), "truth": {doc: int(start * 1000)},
                     "split": "tune" if order // 3 % 2 else "judge"})

    # 3) 회의 녹음의 일부
    changes = list(SOUND_CHANGES)
    for order in range(48):
        meeting = order % 16 + 1
        doc = f'녹음_{meeting}'
        whole = seconds_of(f'{docs}/{doc}.mp3')
        length = random.uniform(15, 60)
        start = random.uniform(0, whole - length)
        change = changes[order // 16]
        file = f'a{order:02d}.mp3'
        jobs.append([FFMPEG, "-y", "-loglevel", "error", "-ss", f'{start:.3f}', "-i", f'{docs}/{doc}.mp3', "-t", f'{length:.3f}', *SOUND_CHANGES[change], f'{questions}/{file}'])
        rows.append({"file": file, "group": "녹음 일부", "change": change, "seconds": round(length, 1), "truth": {doc: int(start * 1000)}, "split": "tune" if meeting % 2 else "judge"})

    # 4) 같은 주제의 다른 녹음 (시간 정답은 없음)
    for number, text in enumerate(SAME_TOPIC, start=1):
        file = f't{number:02d}.wav'
        jobs.append(["say", "-v", VOICES[number % len(VOICES)], "-o", f'{questions}/{file}', "--file-format=WAVE", "--data-format=LEI16@16000", text])
        rows.append({"file": file, "group": "같은 주제", "change": "", "seconds": 0, "truth": {f'녹음_{number}': None}, "split": "tune" if number % 2 else "judge"})

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, jobs))
    with open(f'{HERE}/data/truth.json', "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f'*색인할 것:{len(names)}개  *질문:{len(rows)}개')


if __name__ == "__main__":
    main()
