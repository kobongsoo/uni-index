#----------------------------------------------------------------------
# UNI-INDEX 매체 임베딩 서버 — 그림 · 글을 같은 자리의 벡터로 (EmbeddingGemma 2)
# - 설치 : pip install sentence-transformers torch torchvision pillow   (시험한 판은 사용설명서)
# - 실행 : python media_embed_server.py --model-path ../models/embeddinggemma-2 --name embeddinggemma-2@f9972ac2 --port 8091
# - 확인 : curl http://127.0.0.1:8091/health
# - 출처 : https://huggingface.co/google/embeddinggemma-2
# - 요청 : POST /v1/embeddings {"model": …, "input": [{"image": "<base64>"} | {"text": "…"}], "task": "document" | "query"}
# - 주의 : 그림은 본문에 담은 것만 받는다 (주소를 받아 내려받지 않음). 로그에 내용을 남기지 않는다
#          float16 은 값이 깨지므로 float32 로 돌린다 (모델 카드)
#----------------------------------------------------------------------
import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["HF_HUB_OFFLINE"] = "1"      # 실행 중 인터넷 접속 막기

MAX_BODY = 128 * 1024 * 1024            # 요청 하나의 크기 상한
MAX_ITEMS = 64
MAX_PIXELS = 40_000_000


# 보낸 쪽 잘못 (400)
class InputError(Exception):
    pass


#------------------------------------------------------------------
# 요청 항목 → 모델에 넣을 것
# -in : item = {'image': 'iVBOR…'} | {'text': '굴착기 팔'} | '굴착기 팔'
#------------------------------------------------------------------
def read_item(item):
    from PIL import Image
    if isinstance(item, str):
        item = {"text": item}
    if not isinstance(item, dict):
        raise InputError("input 항목의 모양이 다름")
    if isinstance(item.get("text"), str) and item["text"].strip() != "":
        return item["text"]
    if not isinstance(item.get("image"), str):
        raise InputError("input 항목에는 image 나 text 가 있어야 함")
    try:
        picture = Image.open(io.BytesIO(base64.b64decode(item["image"], validate=True)))
        if picture.width * picture.height > MAX_PIXELS:
            raise InputError("그림이 너무 큼")
        return {"image": picture.convert("RGB")}
    except (ValueError, OSError, SyntaxError) as e:
        raise InputError(f'그림을 읽을 수 없음: {e}') from e


class Embedder:

    #------------------------------------------------------------------
    # 클래스 초기화
    # -in : model_path = 모델 폴더, name = 'embeddinggemma-2@f9972ac2', device = 'mps' | 'cuda' | 'cpu'
    #------------------------------------------------------------------
    def __init__(self, model_path:str, name:str, device:str, batch:int):
        assert os.path.isdir(model_path), f'model_path is wrong:{model_path}'
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch = torch
        self.name = name
        self.device = device
        self.batch = batch
        self.lock = threading.Lock()                    # 모델은 한 번에 하나씩
        self.model = SentenceTransformer(model_path, device=device, model_kwargs={"torch_dtype": torch.float32})

    def embed(self, items:list, task:str)->list:
        inputs = [read_item(item) for item in items]    # 잘못된 항목은 모델을 돌리기 전에 거절
        encode = self.model.encode_query if task == "query" else self.model.encode_document
        # 글과 그림은 섞지 않고 종류별로
        vectors:list = [None] * len(inputs)
        with self.lock:
            for is_text in [True, False]:
                positions = [position for position, value in enumerate(inputs) if isinstance(value, str) == is_text]
                if len(positions) == 0:
                    continue
                result = encode([inputs[position] for position in positions], batch_size=self.batch,
                                normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                for position, vector in zip(positions, result):
                    vectors[position] = [float(value) for value in vector]
            if self.device == "mps":
                self.torch.mps.empty_cache()            # 비우지 않으면 맥에서 GPU 메모리가 계속 쌓임
        return vectors


def make_handler(embedder:Embedder):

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
                self.answer(200, {"status": "ok", "model": embedder.name})
            else:
                self.answer(404, {"error": "없는 주소"})

        def do_POST(self):
            if self.path != "/v1/embeddings":
                return self.answer(404, {"error": "없는 주소"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if size <= 0 or size > MAX_BODY:
                return self.answer(413, {"error": "본문 크기가 0 이거나 너무 큼"})
            start_time = time.time()
            try:
                body = json.loads(self.rfile.read(size))
                items = body.get("input") if isinstance(body, dict) else None
                if not isinstance(items, list) or not 0 < len(items) <= MAX_ITEMS:
                    raise InputError(f'input 은 1 ~ {MAX_ITEMS}개 목록')
                if body.get("model") != embedder.name:
                    raise InputError(f'모델이 다름: 서버는 {embedder.name}')
                if body.get("task", "document") not in ["document", "query"]:
                    raise InputError("task 는 document 나 query")
                vectors = embedder.embed(items=items, task=body.get("task", "document"))
            except (InputError, ValueError) as e:
                return self.answer(400, {"error": str(e)})
            except Exception as e:
                print(f'[error][embed]{type(e).__name__}', flush=True)
                return self.answer(500, {"error": type(e).__name__})
            print(f'*임베딩:{len(items)}개 {time.time() - start_time:.2f}초', flush=True)
            self.answer(200, {"model": embedder.name, "data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]})

        def log_message(self, *_args):
            pass

    return Handler


def pick_device()->str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--name", required=True, help="모델 이름@판. 라이브러리 설정 media.embed.model 과 같아야 함")
    parser.add_argument("--host", default="127.0.0.1", help="다른 컴퓨터에서 부르게 하려면 바꿈. 로그인이 없으므로 사내망에서만")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--device", default="", help="mps | cuda | cpu (비우면 알아서)")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    embedder = Embedder(model_path=args.model_path, name=args.name, device=args.device or pick_device(), batch=args.batch)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(embedder))
    server.daemon_threads = True
    print(f'*매체 임베딩 서버:http://{args.host}:{args.port} 모델:{args.name} 장치:{embedder.device}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
