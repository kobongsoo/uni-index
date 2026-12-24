#----------------------------------------------------------------------
# 메모리 방식(local)의 한계 — 조각 수에 따라 처음 읽는 시간 · 메모리 · 찾는 시간
# - 실행 : ../.venv/bin/python local_scale.py 10000 50000 100000   (numpy · pymongo 필요)     (시험용 MongoDB 에 지어낸 글을 넣고 끝나면 지움)
# - 메모리는 크기마다 명령을 따로 돌려 잴 것 (앞 크기에서 쓰고 비운 자리를 다시 써서 작게 나옴)
# - 글은 지어낸 낱말 120개짜리, 벡터는 아무 값 1024차원. 문서 하나에 조각 50개
#----------------------------------------------------------------------
import json
import os
import random
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pymongo
from bson.binary import Binary, BinaryVectorDtype

from common import LIBRARY, MONGO, open_index

DIM, PER_DOC = 1024, 50
SYLLABLES = "가나다라마바사아자차카타파하거너더러머버서어저처커터퍼허고노도로모보소오조초코토포호구누두루무부수우주추쿠투푸후"


def store(name:str)->dict:
    return {"type": "mongo", "url": MONGO, "database": name, "source": "측정", "search_mode": "local", "local_max_chunks": 1_000_000}


def fill(name:str, count:int):
    rng, numbers = random.Random(1), np.random.default_rng(1)
    words = ["".join(rng.choices(SYLLABLES, k=3)) for _ in range(20000)]
    with pymongo.MongoClient(MONGO) as client:
        database = client[name]
        for doc in range(count // PER_DOC):
            vectors = numbers.standard_normal((PER_DOC, DIM)).astype(np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            doc_id, version = f'd_{doc:016x}', doc + 1
            database.chunks.insert_many([{
                "_id": f'{doc_id}:{no}:{version}', "chunk_id": f'{doc_id}:{no}', "doc_id": doc_id, "no": no, "version": version, "title": f'문서{doc}',
                "path": [], "text": " ".join(rng.choices(words, k=120)), "body_hash": "", "tokens": 200, "kind": "document", "groups": ["all"],
                "model": "fake", "vector": Binary.from_vector(vector.tolist(), BinaryVectorDtype.FLOAT32)} for no, vector in enumerate(vectors)], ordered=False)
            database.documents.insert_one({"_id": doc_id, "title": f'문서{doc}', "path": f'/{doc}', "format": "md", "kind": "document", "status": "ok",
                                           "chunks": PER_DOC, "warnings": "[]", "groups": ["all"], "source": "측정", "version": version,
                                           "vector_model": "fake", "media_model": "", "images": 0})
        database.meta.update_one({"_id": "revision"}, {"$inc": {"value": 1}}, upsert=True)
    return words


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        data = json.dumps({"data": [{"index": 0, "embedding": np.random.default_rng().standard_normal(DIM).tolist()}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


def memory_mb()->float:
    return int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout) / 1024


def main():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = {"embed": {"url": f'http://127.0.0.1:{server.server_port}', "model": "fake", "dim": DIM}}
    print("| 조각 | 처음 읽기 | 늘어난 메모리 | 찾기 중앙 · p90 | 문서 하나 바뀐 뒤 첫 찾기 |\n|--:|--:|--:|--:|--:|", flush=True)
    for count in [int(value) for value in sys.argv[1:]]:
        name = f'uni_index_test_scale_{count}'
        with open_index({**options, "store": store(name)}):
            pass                                                # DB 와 표시 만들기
        words = fill(name, count)
        index = open_index({**options, "store": store(name)}, library=LIBRARY)
        before, start_time = memory_mb(), time.time()
        assert index.call("search", {"query": words[0], "groups": ["all"]})["status"] in ["ok", "degraded"]
        load_sec, load_mb = time.time() - start_time, memory_mb() - before
        times:list = []
        for number in range(40):
            result = index.call("search", {"query": " ".join(words[number * 5:number * 5 + 5]), "groups": ["all"]})
            times.append(result["timings_ms"]["search"])
        with pymongo.MongoClient(MONGO) as client:              # 문서 하나를 지운 셈
            client[name].documents.delete_one({"_id": f'd_{0:016x}'})
            client[name].meta.update_one({"_id": "revision"}, {"$inc": {"value": 1}})
        start_time = time.time()
        index.call("search", {"query": words[1], "groups": ["all"]})
        print(f'| {count:,} | {load_sec:.1f}초 | {load_mb:,.0f}MB | {np.median(times):.0f} · {np.percentile(times, 90):.0f}ms | {(time.time() - start_time) * 1000:.0f}ms |', flush=True)
        index.close()
        with pymongo.MongoClient(MONGO) as client:
            client.drop_database(name)


main()
