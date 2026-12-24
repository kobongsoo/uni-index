#----------------------------------------------------------------------
# 0단계 검증 자료 준비 — 캐드 · 동영상 · 음성에서 글과 그림 · 소리 뽑기
# - 설치 : 캐드는 cli_decide/moai_decide/.venv_cad, 받아쓰기는 Decide/samples/.venv 를 그대로 씀 (새로 설치 안 함)
# - 실행 : Decide/samples/.venv/bin/python UNI-INDEX/eval/prep_media.py
# - 출력 : UNI-INDEX/eval/data/media.jsonl  {id, kind, src, text, images, audio}
#          UNI-INDEX/eval/data/media/<id>/   그림 · 16kHz 소리
# - 주의 : 검증용 스크립트이며 제품에 들어가지 않는다. 원본 자료는 읽기만 한다
#          파일 이름은 색인 글에 넣지 않는다 => 이름에 답이 들어 있어 시험이 쉬워지기 때문
#----------------------------------------------------------------------
import glob
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2                      # pip install opencv-python

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
PROJECT = "/Volumes/데이터/project"
DATASET = f'{PROJECT}/dataset'
OUT_DIR = f'{PROJECT}/UNI-INDEX/eval/data'
CAD_ROOT = f'{PROJECT}/cli_decide/moai_decide'
CAD_PYTHON = f'{CAD_ROOT}/.venv_cad/bin/python'
WHISPER_MODEL = f'{PROJECT}/Decide/models/whisper-large-v3-turbo'
FFMPEG = "/opt/homebrew/bin/ffmpeg"
CAD_FOLDERS = ["c_군사", "s_회사기밀", "h_어려운", "2d_dwg", "2d_dxf", "3d_step", "freecad_예제"]
CAD_EXTENSIONS = [".dxf", ".dwg", ".step", ".stp", ".iges"]
VIDEO_FRAMES = 8                # 동영상 하나에서 고르게 뽑을 장면 수
CAD_WORKERS = 5                 # 캐드 워커를 동시에 돌릴 수


#------------------------------------------------------------------
# 캐드 파일 하나 => cli_decide 의 워커로 글과 그림을 뽑는다
# -in : item = {'id': 'cad_001', 'src': '/…/C01.dxf'}
# -out: row:dict (실패하면 text='' · images=[] · error 에 이유)
#------------------------------------------------------------------
def prepare_cad(item:dict)->dict:
    work_dir = f'{OUT_DIR}/media/{item["id"]}'
    os.makedirs(work_dir, exist_ok=True)
    row = {"id": item["id"], "kind": "cad", "src": item["src"], "text": "", "images": [], "audio": "", "error": ""}
    command = [CAD_PYTHON, f'{CAD_ROOT}/src/cad/cad_worker.py', "--input", item["src"], "--out-dir", work_dir]
    try:
        subprocess.run(command, capture_output=True, timeout=180, cwd=CAD_ROOT)
        with open(f'{work_dir}/cad_result.json', encoding="utf-8") as f:
            result = json.load(f)
        row["error"] = result.get("error") or ""
        row["raw"] = result
    except Exception as e:
        row["error"] = f'{type(e).__name__}: {e}'
    return row


#------------------------------------------------------------------
# 동영상에서 고르게 장면 뽑기
# -out: paths:list = 저장한 그림 경로들
#------------------------------------------------------------------
def save_frames(video_path:str, work_dir:str)->list:
    paths:list = []
    capture = cv2.VideoCapture(video_path)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    for number in range(VIDEO_FRAMES):
        # 구간마다 가운데 장면 => 첫 · 끝의 검은 화면을 피함
        position = int((number + 0.5) * frame_count / VIDEO_FRAMES)
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = capture.read()
        if not ok:
            continue
        path = f'{work_dir}/frame_{number}.jpg'
        cv2.imwrite(path, frame)
        paths.append(path)
    capture.release()
    return paths


#------------------------------------------------------------------
# 소리를 16kHz 모노 wav 로 (소리가 없으면 '')
#------------------------------------------------------------------
def save_audio(source_path:str, work_dir:str)->str:
    path = f'{work_dir}/audio.wav'
    command = [FFMPEG, "-y", "-loglevel", "error", "-i", source_path, "-vn", "-ac", "1", "-ar", "16000", path]
    subprocess.run(command, capture_output=True, timeout=120)
    has_sound = os.path.exists(path) and os.path.getsize(path) > 1000
    return path if has_sound else ""


def prepare_av(item:dict)->dict:
    work_dir = f'{OUT_DIR}/media/{item["id"]}'
    os.makedirs(work_dir, exist_ok=True)
    row = {"id": item["id"], "kind": item["kind"], "src": item["src"], "text": "", "images": [], "audio": "", "error": ""}
    if item["kind"] == "video":
        row["images"] = save_frames(video_path=item["src"], work_dir=work_dir)
    row["audio"] = save_audio(source_path=item["src"], work_dir=work_dir)
    return row


#------------------------------------------------------------------
# 받아쓰기 => 말이 아닌 구간은 버림 (cli_decide 와 같은 기준)
#------------------------------------------------------------------
def transcribe(audio_path:str)->str:
    import mlx_whisper          # pip install mlx-whisper
    os.environ["PATH"] = os.path.dirname(FFMPEG) + ":" + os.environ["PATH"]
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=WHISPER_MODEL, language="ko", temperature=0.0,
                                    condition_on_previous_text=False, verbose=None)
    texts:list = []
    for segment in result["segments"]:
        is_not_speech = segment.get("no_speech_prob", 0) > 0.6 and segment.get("avg_logprob", 0) < -1.0
        if segment["text"].strip() != "" and not is_not_speech:
            texts.append(segment["text"].strip())
    return " ".join(texts)


def main():
    # 1) 대상 모으기
    cad_items:list = []
    for folder in CAD_FOLDERS:
        for path in sorted(glob.glob(f'{DATASET}/캐드/{folder}/*')):
            if os.path.splitext(path)[1].lower() in CAD_EXTENSIONS:
                cad_items.append({"id": f'cad_{len(cad_items):03d}', "src": path})
    av_items:list = []
    for path in sorted(glob.glob(f'{DATASET}/동영상평가/videos/*.mp4')):
        av_items.append({"id": f'vid_{len(av_items):03d}', "kind": "video", "src": path})
    for number, path in enumerate(sorted(glob.glob(f'{DATASET}/음성/e2e/speech/*.mp3'))):
        av_items.append({"id": f'aud_{number:03d}', "kind": "audio", "src": path})

    # 2) 캐드와 동영상 · 음성을 동시에 처리
    with ThreadPoolExecutor(CAD_WORKERS + 3) as pool:
        cad_jobs = [pool.submit(prepare_cad, item) for item in cad_items]
        av_jobs = [pool.submit(prepare_av, item) for item in av_items]
        rows = [job.result() for job in cad_jobs + av_jobs]

    # 3) 받아쓰기 (GPU 를 쓰므로 하나씩)
    for row in rows:
        if row["audio"] != "":
            row["text"] = transcribe(row["audio"])

    # 4) 저장
    with open(f'{OUT_DIR}/media_raw.jsonl', "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    failed = [row["id"] for row in rows if row["error"] != ""]
    print(f'*자료:{len(rows)}개 (캐드 {len(cad_items)} · 동영상 음성 {len(av_items)}), 실패:{failed}')


if __name__ == "__main__":
    main()
