#----------------------------------------------------------------------
# UNI-INDEX 받아쓰기 서버 — 소리를 시간이 붙은 글로 (Whisper, 애플 실리콘)
# - 설치 : pip install mlx-whisper   (윈도우 · 리눅스에서는 같은 모양의 주소를 주는 다른 서버를 써도 됨)
# - 실행 : python stt_server.py --model-path /모델/whisper-large-v3-turbo --name whisper-large-v3-turbo --port 8092
# - 확인 : curl http://127.0.0.1:8092/health
# - 출처 : https://platform.openai.com/docs/api-reference/audio/createTranscription (요청 · 응답 모양)
# - 요청 : POST /v1/audio/transcriptions  multipart/form-data  file(16kHz 모노 16비트 WAV) · model · language
# - 주의 : 로그인이 없으므로 사내망에서만. 로그에 글을 남기지 않는다
#----------------------------------------------------------------------
import argparse
import io
import json
import math
import os
import re
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"      # 실행 중 인터넷 접속 막기

MAX_BODY = 64 * 1024 * 1024             # 16kHz 모노로 약 35분
SAMPLE_RATE = 16000


# 보낸 쪽 잘못 (400)
class InputError(Exception):
    pass


#------------------------------------------------------------------
# multipart 본문 나누기
# -out: fields:dict = {'file': b'RIFF…', 'model': b'whisper…'}
#------------------------------------------------------------------
def read_form(content_type:str, body:bytes)->dict:
    found = re.search(r'boundary="?([^";]+)"?', content_type)
    if not content_type.startswith("multipart/form-data") or found is None:
        raise InputError("multipart/form-data 가 아님")
    fields:dict = {}
    for part in (b"\r\n" + body).split(b"\r\n--" + found.group(1).encode("latin-1"))[1:-1]:
        header, _, content = part.partition(b"\r\n\r\n")
        name = re.search(rb'name="([^"]*)"', header)
        if name is not None:
            fields[name.group(1).decode("utf-8", "replace")] = content
    return fields


# WAV → 숫자 배열 (-1 ~ 1)
def read_wav(data:bytes):
    try:
        with wave.open(io.BytesIO(data)) as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, SAMPLE_RATE):
                raise InputError("16kHz 모노 16비트 WAV 만 받음")
            frames = f.readframes(f.getnframes())
    except (wave.Error, EOFError) as e:
        raise InputError(f'WAV 를 읽을 수 없음: {e}') from e
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


class Transcriber:

    def __init__(self, model_path:str, name:str):
        assert os.path.isdir(model_path), f'model_path is wrong:{model_path}'
        self.model_path = model_path
        self.name = name
        self.lock = threading.Lock()                    # 모델은 한 번에 하나씩
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="ko")     # 미리 올려 둠

    def transcribe(self, audio, language:str)->dict:
        import mlx.core as mx
        import mlx_whisper
        if len(audio) == 0:
            return {"text": "", "language": language, "duration": 0.0, "segments": []}
        with self.lock:
            result = mlx_whisper.transcribe(audio, path_or_hf_repo=self.model_path, language=language or None, temperature=0.0,
                                            condition_on_previous_text=False,       # 앞 글을 힌트로 쓰지 않음 => 되풀이가 줄어듦
                                            verbose=None)
            mx.clear_cache()                            # 쓰지 않는 GPU 메모리 돌려주기
        segments:list = []
        for segment in result["segments"]:
            # 말 없는 소리에서는 확률이 숫자가 아닌 값(NaN)으로 나올 때가 있음 => 믿을 수 없는 글이라 버림 (JSON 도 깨짐)
            if not math.isfinite(segment["avg_logprob"]) or not math.isfinite(segment["no_speech_prob"]):
                continue
            segments.append({"id": len(segments), "start": float(segment["start"]), "end": float(segment["end"]), "text": segment["text"],
                             "no_speech_prob": float(segment["no_speech_prob"]), "avg_logprob": float(segment["avg_logprob"])})
        return {"task": "transcribe", "text": "".join(segment["text"] for segment in segments), "language": result["language"],
                "duration": len(audio) / SAMPLE_RATE, "segments": segments}


def make_handler(transcriber:Transcriber):

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 120

        def answer(self, status:int, body:dict):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if status != 200:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.answer(200, {"status": "ok", "model": transcriber.name})
            else:
                self.answer(404, {"error": "없는 주소"})

        def do_POST(self):
            if self.path != "/v1/audio/transcriptions":
                return self.answer(404, {"error": "없는 주소"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if size <= 0 or size > MAX_BODY:
                return self.answer(413, {"error": "본문 크기가 0 이거나 너무 큼"})
            start_time = time.time()
            try:
                fields = read_form(self.headers.get("Content-Type", ""), self.rfile.read(size))
                model = fields.get("model", b"").decode("utf-8", "replace")
                if model != transcriber.name:
                    raise InputError(f'모델이 다름: 서버는 {transcriber.name}')
                language = fields.get("language", b"").decode("utf-8", "replace")
                if re.fullmatch(r'([a-z]{2,3})?', language) is None:
                    raise InputError("language 는 ko 같은 두세 글자")
                if "file" not in fields:
                    raise InputError("file 이 없음")
                result = transcriber.transcribe(read_wav(fields["file"]), language=language)
            except InputError as e:
                return self.answer(400, {"error": str(e)})
            except Exception as e:
                print(f'[error][stt]{type(e).__name__}', flush=True)
                return self.answer(500, {"error": type(e).__name__})
            print(f'*받아쓰기:{result["duration"]:.0f}초 소리 {time.time() - start_time:.1f}초', flush=True)
            self.answer(200, result)

        def log_message(self, *_args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--name", required=True, help="라이브러리 설정 media.av.transcribe.model 과 같아야 함")
    parser.add_argument("--host", default="127.0.0.1", help="다른 컴퓨터에서 부르게 하려면 바꿈. 로그인이 없으므로 사내망에서만")
    parser.add_argument("--port", type=int, default=8092)
    args = parser.parse_args()
    transcriber = Transcriber(model_path=args.model_path, name=args.name)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(transcriber))
    server.daemon_threads = True
    print(f'*받아쓰기 서버:http://{args.host}:{args.port} 모델:{args.name}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
