#----------------------------------------------------------------------
# 임베딩 · 리랭커 대리 서버 — 같은 글이면 늘 같은 벡터 · 점수를 돌려준다
# - 실행 : source ../servers.env 뒤 ../../../deepagent/.venv/bin/python cache_server.py      (8098, 끄기 전까지 돎)
#          … cache_server.py media      (8099, 매체 임베딩 8091 의 답을 data/cache_media.db 에)
# - 까닭 : 저장소만 바꿔 견주려면 벡터와 리랭커 점수가 같아야 한다. 1단계 색인에 든 벡터를 그대로 쓰고,
#          없는 것(질문)은 진짜 서버에 한 번만 물어 data/cache.db 에 둔다
#----------------------------------------------------------------------
import hashlib
import json
import os
import sqlite3
import struct
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
IS_MEDIA = len(sys.argv) > 1 and sys.argv[1] == "media"
PORT = 8099 if IS_MEDIA else 8098
MEDIA_URL = "http://127.0.0.1:8091/v1/embeddings"
DIM = 1024
SOURCES = [f'{HERE}/../stage1/data/uni_v2.db', f'{HERE}/../stage1/data/uni_gov.db']
g_vectors:dict = {}
g_scores:dict = {}
g_lock = threading.Lock()
g_cache = sqlite3.connect(f'{HERE}/data/cache{"_media" if IS_MEDIA else ""}.db', check_same_thread=False)


def key_of(*texts)->str:
    return hashlib.sha256("\0".join(texts).encode()).hexdigest()


def ask(url:str, body:dict)->dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def embed(body:dict)->dict:
    # 매체는 항목이 {"image": …} | {"text": …} 이고 쓰임(task)에 따라 벡터가 다름 => 그것까지 열쇠에
    texts, extra = body["input"], {}
    originals:dict = {}
    if IS_MEDIA:
        extra = {"task": body.get("task", "document")}
        texts = [extra["task"] + json.dumps(item) for item in body["input"]]
        originals = dict(zip(texts, body["input"]))
    missing = [text for text in dict.fromkeys(texts) if key_of(text) not in g_vectors]
    if missing:
        url = MEDIA_URL if IS_MEDIA else os.environ["UNI_EMBED_URL"]
        answer = ask(url, {"model": body["model"], "input": [originals.get(text, text) for text in missing], **extra})
        with g_lock:
            for item in answer["data"]:
                key = key_of(missing[item["index"]])
                g_vectors[key] = item["embedding"]
                g_cache.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (key, json.dumps(item["embedding"])))
            g_cache.commit()
    return {"data": [{"index": index, "embedding": list(g_vectors[key_of(text)])} for index, text in enumerate(texts)]}


def rerank(body:dict)->dict:
    query, documents = body["query"], body["documents"]
    missing = [text for text in documents if key_of(query, text) not in g_scores]
    if missing:
        answer = ask(os.environ["UNI_RERANK_URL"], {"model": body["model"], "query": query, "documents": missing})
        with g_lock:
            for item in answer["results"]:
                key = key_of(query, missing[item["index"]])
                g_scores[key] = item["relevance_score"]
                g_cache.execute("INSERT OR REPLACE INTO scores VALUES (?, ?)", (key, item["relevance_score"]))
            g_cache.commit()
    return {"results": [{"index": index, "relevance_score": g_scores[key_of(query, text)]} for index, text in enumerate(documents)]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            data, status = json.dumps(embed(body) if self.path == "/embed" else rerank(body)).encode(), 200
        except Exception as e:
            data, status = f'[error]{type(e).__name__}'.encode(), 500       # 주소가 드러나지 않게 종류만
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


def main():
    g_cache.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value TEXT)")
    g_cache.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, value REAL)")
    g_vectors.update({key: json.loads(value) for key, value in g_cache.execute("SELECT key, value FROM vectors")})
    g_scores.update(dict(g_cache.execute("SELECT key, value FROM scores")))
    for source in [] if IS_MEDIA else SOURCES:
        with sqlite3.connect(f'file:{source}?mode=ro', uri=True) as connection:
            for text, vector in connection.execute("SELECT text, vector FROM chunks"):
                g_vectors[key_of(text)] = struct.unpack(f'<{DIM}f', vector)
    print(f'*벡터:{len(g_vectors)} 점수:{len(g_scores)} 포트:{PORT}', flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
