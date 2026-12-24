#----------------------------------------------------------------------
# 시험할 저장소 고르기 — 같은 시험 묶음을 저장소만 바꿔 돌린다
# - 실행 : UNI_TEST_STORE=mongo python -m pytest bindings/python/tests     (sqlite · mongo · local · qdrant, 기본 sqlite)
# - 위치 : UNI_TEST_MONGO · UNI_TEST_QDRANT (서버 주소. 기본 이 컴퓨터)
# - MongoDB 는 'uni_index_test' DB 만, Qdrant 는 'uni_index_test_…' 컬렉션만 만들고 지운다
#   => 시험마다 비우고 새로 만들므로, 함께 돌리려면 UNI_TEST_NAME 을 서로 다르게 줄 것
# - MongoDB 는 반드시 시험용으로 따로 띄운 것을 쓸 것 (기본 27117 포트). 다른 일에 쓰는 서버에 돌리면 만들고 지우기를 되풀이하다
#   열 수 있는 파일 수(흔히 1024)를 넘겨 서버가 꺼진다. 실제로 그런 적이 있음
#   docker run -d --name uni-index-test-mongo -p 127.0.0.1:27117:27017 --memory 1800m --ulimit nofile=64000:64000 mongodb/mongodb-atlas-local
# - 설치 : pip install pymongo     (mongo · local 만)
#----------------------------------------------------------------------
import json
import os
import urllib.request

STORE = os.environ.get("UNI_TEST_STORE", "sqlite")
MONGO = os.environ.get("UNI_TEST_MONGO", "mongodb://127.0.0.1:27117/?directConnection=true")
QDRANT = os.environ.get("UNI_TEST_QDRANT", "http://127.0.0.1:6333")
NAME = os.environ.get("UNI_TEST_NAME", "uni_index_test")       # 이름을 달리하면 같은 서버에서 함께 돌려도 됨
COLLECTIONS = ["docs", "chunks", "media"]


#------------------------------------------------------------------
# 저장소 설정
# -in : path = SQLite 파일 자리
#------------------------------------------------------------------
def store_options(path:str)->dict:
    if STORE == "sqlite":
        return {"db": path}
    if STORE == "qdrant":
        return {"store": {"type": "qdrant", "url": QDRANT, "collection": NAME, "source": "시험"}}
    mode = "local" if STORE == "local" else "server"
    return {"store": {"type": "mongo", "url": MONGO, "database": NAME, "source": "시험", "search_mode": mode}}


def qdrant(method:str, path:str, body:dict | None=None)->dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(QDRANT + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


# 시험용으로 만든 것만 지움
def clear_store():
    if STORE == "qdrant":
        for name in COLLECTIONS:
            qdrant("DELETE", f'/collections/{NAME}_{name}')
    elif STORE in ["mongo", "local"]:
        import pymongo
        with pymongo.MongoClient(MONGO) as client:
            client.drop_database(NAME)
