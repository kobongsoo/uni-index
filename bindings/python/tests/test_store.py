#----------------------------------------------------------------------
# 저장소 설정과 서버 저장소의 약속 (UI-002) — 있던 데이터 보호 · 컴퓨터 이름 · 비밀번호 · 암호화 · 중간에 꺼짐
# - 실행 : UNI_TEST_STORE=mongo python -m pytest bindings/python/tests/test_store.py     (sqlite 면 설정 시험만)
#----------------------------------------------------------------------
import json
import os
import subprocess
import sys

import pytest

from stores import MONGO, NAME, STORE, qdrant, store_options
from test_uni_index import docs, make_index, run_index, search, server           # noqa: F401 (pytest 가 씀)
from uni_index import UniIndexError

HERE = os.path.dirname(os.path.abspath(__file__))
only_server = pytest.mark.skipif(STORE == "sqlite", reason="서버 저장소의 시험")
CRASH = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/../.."]
from uni_index import UniIndex
from test_uni_index import LIB_PATH
UniIndex(LIB_PATH, options=json.loads(sys.argv[2])).call("index", {"path": sys.argv[3], "groups": ["all"], "force": True},
    on_progress=lambda line: print("진행", flush=True))
"""


def with_store(**changes)->dict:
    return {"store": {**store_options(path="")["store"], **changes}}


#----------------------------------------------------------------------
# 설정
#----------------------------------------------------------------------
def test_store_and_db_are_alternatives(make_index, docs, tmp_path):               # noqa: F811
    path = str(tmp_path / "같은.db")
    run_index(make_index(db=path, store=None), docs)
    assert search(make_index(db=None, store={"type": "sqlite", "path": path}), "숙박비 한도")["hits"][0]["title"] == "출장비"
    with pytest.raises(UniIndexError, match="하나만"):
        make_index(db=path, store={"type": "sqlite", "path": path})
    with pytest.raises(UniIndexError, match="db 나 store"):
        make_index(db=None, store=None)


def test_wrong_settings_are_refused(make_index):                                  # noqa: F811
    mongo = {"type": "mongo", "url": "mongodb://db.example.com:27017", "database": NAME, "source": "시험"}
    point = {"type": "qdrant", "url": "http://db.example.com:6333", "collection": NAME, "source": "시험"}
    wrong = [({"type": "oracle"}, "oracle"),
             ({**mongo, "source": ""}, "비어 있음"), ({**point, "source": " "}, "비어 있음"),
             ({**mongo, "오타": 1}, "오타"),
             (mongo, "allow_insecure"), (point, "allow_insecure"),                 # 다른 컴퓨터인데 암호화가 없음
             ({**mongo, "url": "mongodb://127.0.0.1:1", "username": "u"}, "password_env"),
             ({**mongo, "url": "mongodb://127.0.0.1:1", "username": "u", "password_env": "UNI_NO_SUCH"}, "UNI_NO_SUCH"),
             ({**point, "url": "https://127.0.0.1:6333", "api_key_env": "UNI_NO_SUCH"}, "UNI_NO_SUCH")]
    for store, reason in wrong:
        with pytest.raises(UniIndexError, match=reason):
            make_index(db=None, store=store)


# 비밀번호 · 키는 오류 글 어디에도 나오지 않음
def test_secrets_do_not_leak(make_index, monkeypatch):                            # noqa: F811
    monkeypatch.setenv("UNI_TEST_SECRET", "s3cr3t-value")
    wrong = [{"type": "mongo", "url": "mongodb://u:s3cr3t-value@127.0.0.1:1/?directConnection=true", "database": NAME, "source": "시험"},
             {"type": "mongo", "url": "mongodb://u:s3cr3t-value@", "database": NAME, "source": "시험"},
             {"type": "mongo", "url": "mongodb://u:s3cr3t-value@db.example.com/", "database": NAME, "source": "시험"},
             {"type": "qdrant", "url": "http://u:s3cr3t-value@127.0.0.1:1", "collection": NAME, "source": "시험"},
             {"type": "qdrant", "url": "http://127.0.0.1:1", "collection": NAME, "source": "시험", "api_key_env": "UNI_TEST_SECRET"}]
    for store in wrong:
        with pytest.raises(UniIndexError) as caught:
            make_index(db=None, store=store)
        assert "s3cr3t" not in str(caught.value)


#----------------------------------------------------------------------
# 서버 저장소
#----------------------------------------------------------------------
@only_server
def test_status_tells_the_store(make_index, docs):                                # noqa: F811
    index = make_index()
    run_index(index, docs)
    status = index.call("status")
    assert (status["db"], status["documents"], status["chunks"] > 0) == (None, 2, True)
    assert status["store"]["type"] == store_options(path="")["store"]["type"] and status["store"]["source"] == "시험"
    assert status["store"]["search_mode"] == ("local" if STORE == "local" else "server")
    assert "url" not in status["store"]


# 우리가 만들지 않은 것이 있으면 열지 않고, 있던 것은 그대로
@only_server
def test_existing_data_is_not_touched(make_index):                                # noqa: F811
    if STORE == "qdrant":
        qdrant("PUT", f'/collections/{NAME}_docs', {"vectors": {"size": 2, "distance": "Cosine"}})
        qdrant("PUT", f'/collections/{NAME}_docs/points?wait=true', {"points": [{"id": 1, "vector": [1, 0], "payload": {"고객": "자료"}}]})
        with pytest.raises(UniIndexError, match="만든 것이 아니라"):
            make_index()
        assert qdrant("GET", f'/collections/{NAME}_docs/points/1')["result"]["payload"] == {"고객": "자료"}
        assert f'{NAME}_chunks' not in json.dumps(qdrant("GET", "/collections"))
        return
    import pymongo
    with pymongo.MongoClient(MONGO) as client:
        client[NAME]["chunks"].insert_one({"_id": 1, "고객": "자료"})
        with pytest.raises(UniIndexError, match="만들지 않은 것"):
            make_index()
        assert client[NAME].list_collection_names() == ["chunks"] and client[NAME]["chunks"].find_one() == {"_id": 1, "고객": "자료"}


# 컴퓨터가 다르면 같은 경로도 다른 문서. 지우기 · 비교는 자기 것만
@only_server
def test_sources_do_not_mix(make_index, docs):                                    # noqa: F811
    first, second = make_index(), make_index(**with_store(source="다른PC"))
    run_index(first, docs)
    os.remove(docs / "하위" / "휴가.md")
    assert run_index(second, docs, prune=True)["removed"] == 0
    documents = first.call("list_documents")["documents"]
    assert sorted((d["title"], d["source"]) for d in documents) == [("출장비", "다른PC"), ("출장비", "시험"), ("휴가", "시험")]
    assert len({d["doc_id"] for d in documents}) == 3
    assert run_index(first, docs, prune=True)["removed"] == 1
    path = [d["path"] for d in documents if d["title"] == "출장비"][0]
    third = make_index(**with_store(source="셋째PC"))
    assert third.call("check_file", {"path": path, "content_hash": "0", "groups": ["all"]})["state"] == "none"
    assert first.call("check_file", {"path": path, "content_hash": "0", "groups": ["all"]})["state"] == "changed"


# 색인하던 프로그램을 억지로 끔 => 앞 색인이 그대로 나오고, 다음 색인이 남은 것을 치움
@only_server
def test_killed_while_indexing(make_index, docs):                                 # noqa: F811
    index = make_index()
    run_index(index, docs)
    before = index.call("status")["chunks"]
    for number in range(30):
        (docs / f'추가{number}.md').write_text(f'# 추가 {number}\n\n더한 글 {number}번입니다.\n', encoding="utf-8")
    options = {**make_index.options, **store_options(path="")}
    child = subprocess.Popen([sys.executable, "-c", CRASH, HERE, json.dumps(options), str(docs)], stdout=subprocess.PIPE, text=True)
    for _ in range(12):
        child.stdout.readline()
    child.kill()
    child.wait()
    assert "십만원" in search(index, "숙박비 한도")["hits"][0]["text"]
    assert index.call("status")["chunks"] >= before
    assert "다른 색인이 진행 중" in run_index(index, docs)["stopped"]           # 꺼진 쪽의 잠금이 아직 남음
    release_lock()
    assert run_index(index, docs)["stopped"] == ""
    assert index.call("status")["documents"] == 32
    assert_no_leftover(index)


# 꺼진 프로그램의 잠금은 기한(2분)이 지나야 풀리므로 시험에서는 지운 셈 침
def release_lock():
    if STORE == "qdrant":
        rows = qdrant("POST", f'/collections/{NAME}_docs/points/scroll', {"filter": {"must": [{"key": "t", "match": {"value": "lock"}}]}})
        qdrant("POST", f'/collections/{NAME}_docs/points/payload?wait=true', {"payload": {"expires_at": 0.0}, "points": [rows["result"]["points"][0]["id"]]})
        return
    import datetime
    import pymongo
    with pymongo.MongoClient(MONGO) as client:
        client[NAME]["meta"].update_one({"_id": "lock"}, {"$set": {"expires_at": datetime.datetime(1970, 1, 1)}})


# DB 에 든 조각 수 = 문서 기록의 조각 수, 쓰는 중 표시 없음
def assert_no_leftover(index):
    wanted = index.call("status")["chunks"]
    if STORE == "qdrant":
        stored = qdrant("POST", f'/collections/{NAME}_chunks/points/count', {"exact": True})["result"]["count"]
        writing = qdrant("POST", f'/collections/{NAME}_docs/points/count', {"exact": True, "filter": {"must": [{"key": "t", "match": {"value": "writing"}}]}})
        assert (stored, writing["result"]["count"]) == (wanted, 0)
        return
    import pymongo
    with pymongo.MongoClient(MONGO) as client:
        assert client[NAME]["chunks"].count_documents({}) == wanted
        assert client[NAME]["meta"].count_documents({"writing": {"$exists": True}}) == 0
