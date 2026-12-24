#----------------------------------------------------------------------
# UNI-INDEX 음성 · 동영상 처리기 — 파일 하나를 소리(WAV)와 바뀐 장면들로 풀기
# - 설치 : pip install pillow numpy,  ffmpeg 는 따로 설치해 경로를 줌
# - 실행 : python uni_av_worker.py --input 회의.mp4 --out-dir /임시/폴더 --ffmpeg /경로/ffmpeg
#          => /임시/폴더/result.json 과 소리 · 그림 파일. 받아쓰기는 라이브러리가 서버에 시킨다
# - 출처 : https://ffmpeg.org/ffmpeg-formats.html  (순서는 cli_decide/src/worker 를 참고)
# - 주의 : ffmpeg 는 빌드에 따라 GPL 이라 함께 넣지 않는다
#----------------------------------------------------------------------
# result.json : {"kind": "audio" | "video", "format": "mp4", "duration_ms": 200000, "error": "", "warnings": [],
#                "audio": [{"file": "a1.wav", "start_ms": 0}],
#                "images": [{"file": "1.png", "preview": "1.jpg", "label": "", "start_ms": 0, "end_ms": 12000}]}
#----------------------------------------------------------------------
import argparse
import json
import os
import re
import subprocess
import sys
import wave

from uni_media_worker import MediaError, save_picture, write_result

VERSION = "1"                       # 결과가 달라지게 고치면 올린다 => 색인한 음성 · 동영상을 다시 처리함
SAMPLE_RATE = 16000                 # 받아쓰기 모델이 받는 소리
MAX_DURATION_SEC = 6 * 3600         # 앞에서 이만큼만 봄
PIECE_SEC = 28                      # 받아쓰기에 한 번에 보낼 길이. Whisper 가 한 번에 듣는 30초보다 짧게 => 길게 보내면 문장을 건너뛸 때가 있음
CUT_SEARCH_SEC = 10                 # 자를 조용한 곳을 찾는 범위
SILENCE_LEVEL = 0.001               # 소리 크기(0~1)가 내내 이보다 작으면 소리가 없는 것 (-60dB)
MAX_SIDE = 1280
MAX_SCENES = 120                    # 파일 하나의 장면 수
MIN_GAP_SEC = 2                     # 장면 사이 최소 간격 (장면이 많으면 두 배씩 늘림)
CHANGED_RATE = 0.05                 # 화면의 이만큼 넘게 바뀌면 새 장면
CHANGED_LEVEL = 25                  # 밝기(0~255)가 이만큼 다르면 바뀐 점
THUMBNAIL = (64, 36)
# 재생 목록(다른 파일 · 주소를 가리키는 것)을 열지 않게 형식을 정해 둠
FORMATS = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,asf,mp3,wav,flac,ogg,aac,amr,mpeg,mpegts,mpegvideo,flv,aiff,caf")


# ffmpeg 명령의 앞부분 (로컬 파일만)
def base_command(ffmpeg:str, path:str)->list:
    return [ffmpeg, "-nostdin", "-hide_banner", "-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", f'file:{path}']


#------------------------------------------------------------------
# 파일 정보 => ffmpeg 가 화면에 적는 글에서 읽음 (ffprobe 가 없어도 되게)
# -out: info:dict = {'duration': 12.3(모르면 0), 'has_audio': True, 'has_video': False}
#------------------------------------------------------------------
def probe(ffmpeg:str, path:str)->dict:
    if ffmpeg == "":
        raise MediaError("ffmpeg 가 설정되지 않음 (처리기 명령에 --ffmpeg 를 주세요)")
    try:
        result = subprocess.run(base_command(ffmpeg, path), capture_output=True)
    except OSError as e:
        raise MediaError(f'ffmpeg 를 실행할 수 없음: {e}') from e
    text = result.stderr.decode("utf-8", "replace")
    if "Input #0" not in text:
        last_line = text.strip().split("\n")[-1].replace(path, os.path.basename(path))
        raise MediaError(f'음성 · 동영상을 열 수 없음: {last_line}')
    found = re.search(r'Duration: (\d+):(\d\d):(\d\d(?:\.\d+)?)', text)
    duration:float = 0.0
    if found is not None:
        duration = int(found.group(1)) * 3600 + int(found.group(2)) * 60 + float(found.group(3))
    streams = [line for line in text.split("\n") if re.match(r'\s*Stream #', line)]
    has_audio = any(" Audio: " in line for line in streams)
    has_video = any(" Video: " in line and "attached pic" not in line for line in streams)     # 앨범 표지는 영상이 아님
    if not has_audio and not has_video:
        raise MediaError("소리도 화면도 없는 파일")
    return {"duration": duration, "has_audio": has_audio, "has_video": has_video}


#------------------------------------------------------------------
# 소리 → 16kHz 모노 WAV 조각들
# -out: pieces:list = [{'file': 'a1.wav', 'start_ms': 0}], duration:float = 소리 길이(초)
#------------------------------------------------------------------
def save_audio(ffmpeg:str, path:str, out_dir:str, warnings:list)->tuple:
    import numpy as np
    raw_path = os.path.join(out_dir, "audio.raw")
    command = base_command(ffmpeg, path) + ["-map", "0:a:0", "-t", str(MAX_DURATION_SEC), "-ac", "1", "-ar", str(SAMPLE_RATE),
                                            "-f", "s16le", "-y", raw_path]
    result = subprocess.run(command, capture_output=True)
    if not os.path.exists(raw_path) or os.path.getsize(raw_path) < 2:
        warnings.append("소리를 풀지 못함")
        return [], 0.0
    if result.returncode != 0:
        warnings.append("소리 일부가 깨져 앞부분만 들음")
    samples = np.memmap(raw_path, dtype="<i2", mode="r", shape=(os.path.getsize(raw_path) // 2,))

    # 조용한 곳에서 자름
    pieces:list = []
    start:int = 0
    while start < len(samples):
        end = min(start + PIECE_SEC * SAMPLE_RATE, len(samples))
        if end < len(samples):
            end = find_quiet(samples, end - CUT_SEARCH_SEC * SAMPLE_RATE, end)
        part = np.array(samples[start:end])         # 복사 => 파일을 붙잡고 있으면 윈도우에서 지울 수 없음
        if np.abs(part.astype(np.int32)).max() / 32768 > SILENCE_LEVEL:         # 아무 소리도 없으면 보내지 않음
            name = f'a{len(pieces) + 1}.wav'
            with wave.open(os.path.join(out_dir, name), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(SAMPLE_RATE)
                f.writeframes(part.tobytes())
            pieces.append({"file": name, "start_ms": start * 1000 // SAMPLE_RATE})
        start = end
    duration = len(samples) / SAMPLE_RATE
    del samples
    os.remove(raw_path)
    return pieces, duration


# 가장 조용한 0.3초의 가운데 (자를 자리)
def find_quiet(samples, first:int, last:int)->int:
    import numpy as np
    window = SAMPLE_RATE * 3 // 10
    part = np.asarray(samples[first:last], dtype=np.float64)
    count = len(part) // window
    levels = (part[:count * window].reshape(count, window) ** 2).mean(axis=1)
    return first + int(levels.argmin()) * window + window // 2


#------------------------------------------------------------------
# ffmpeg 가 이어서 보내는 그림(PPM)을 하나씩 읽기
#------------------------------------------------------------------
def read_pictures(stream):
    from PIL import Image
    while True:
        header = stream.readline()                              # 'P6'
        if header.strip() != b"P6":
            return
        size = stream.readline().split()                        # '1280 720'
        stream.readline()                                       # '255'
        width, height = int(size[0]), int(size[1])
        data = stream.read(width * height * 3)
        if len(data) < width * height * 3:
            return
        yield Image.frombytes("RGB", (width, height), data)


#------------------------------------------------------------------
# 바뀐 장면만 그림으로 저장
# -in : duration = 파일 길이(초, 모르면 0)
# -out: scenes:list = [{'file', 'preview', 'label', 'start_ms', 'end_ms'}], seen_sec:float = 본 길이
#------------------------------------------------------------------
def save_scenes(ffmpeg:str, path:str, out_dir:str)->tuple:
    import numpy as np
    from PIL import Image
    scale = (f"scale=w='if(gte(iw,ih),min({MAX_SIDE},iw),-2)':h='if(gte(iw,ih),-2,min({MAX_SIDE},ih))'")
    command = base_command(ffmpeg, path) + ["-map", "0:V:0", "-t", str(MAX_DURATION_SEC), "-vf", f'fps=1,{scale}',
                                            "-f", "image2pipe", "-c:v", "ppm", "-loglevel", "error", "-"]
    scenes:list = []
    last_thumbnail = None
    last_second:int = 0
    gap:int = MIN_GAP_SEC
    seen:int = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        for second, picture in enumerate(read_pictures(process.stdout)):
            seen = second + 1
            if last_thumbnail is not None and second - last_second < gap:
                continue
            # 1) 앞에 남긴 장면과 얼마나 다른지
            thumbnail = np.asarray(picture.convert("L").resize(THUMBNAIL, Image.Resampling.BOX), dtype=np.int16)
            if last_thumbnail is not None and (np.abs(thumbnail - last_thumbnail) > CHANGED_LEVEL).mean() <= CHANGED_RATE:
                continue
            # 2) 저장 (한 가지 색뿐인 화면은 빠짐 => 앞 장면의 끝 시간만 정해 줌)
            row = save_picture(picture, out_dir, second + 1, label="")
            last_thumbnail = thumbnail
            last_second = second
            scenes.append({"second": second, "row": row})
            # 3) 너무 많으면 하나 걸러 버리고 간격을 넓힘
            if len(scenes) > MAX_SCENES:
                for scene in scenes[1::2]:
                    remove_scene(scene, out_dir)
                scenes = scenes[0::2]
                gap *= 2

    images:list = []
    for position, scene in enumerate(scenes):
        if scene["row"] is None:
            continue
        end = scenes[position + 1]["second"] if position + 1 < len(scenes) else seen
        images.append({"file": scene["row"]["file"], "preview": scene["row"]["preview"], "label": "",
                       "start_ms": scene["second"] * 1000, "end_ms": end * 1000})
    return images, float(seen)


def remove_scene(scene:dict, out_dir:str):
    if scene["row"] is not None:
        for key in ["file", "preview"]:
            os.remove(os.path.join(out_dir, scene["row"][key]))


def process(path:str, out_dir:str, ffmpeg:str)->dict:
    info = probe(ffmpeg, path)
    warnings:list = []
    pieces:list = []
    images:list = []
    audio_sec:float = 0.0
    video_sec:float = 0.0
    if info["duration"] > MAX_DURATION_SEC:
        warnings.append(f'{info["duration"] / 3600:.1f}시간 가운데 앞 {MAX_DURATION_SEC // 3600}시간만 봄')
    if info["has_audio"]:
        pieces, audio_sec = save_audio(ffmpeg, path, out_dir, warnings)
    if info["has_video"]:
        images, video_sec = save_scenes(ffmpeg, path, out_dir)
        if video_sec == 0:
            warnings.append("화면을 풀지 못함")
    if audio_sec == 0 and video_sec == 0:
        raise MediaError("소리도 화면도 풀지 못함 (깨진 파일)")
    return {"kind": "video" if info["has_video"] else "audio", "format": os.path.splitext(path)[1].lower()[1:],
            "duration_ms": int(max(audio_sec, video_sec) * 1000), "audio": pieces, "images": images, "warnings": warnings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--ffmpeg", default="", help="ffmpeg 경로")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args()
    if args.version:
        print(VERSION)
        return
    assert args.input, f'input is empty'
    assert args.out_dir, f'out_dir is empty'
    write_result(args.out_dir, lambda: process(args.input, args.out_dir, args.ffmpeg))


if __name__ == "__main__":
    sys.exit(main())
