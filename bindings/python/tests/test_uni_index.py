#----------------------------------------------------------------------
# UNI-INDEX 시험 — 실제 파서 · 실제 저장소(기본 SQLite, stores.py), 임베딩 · 리랭커만 가짜 서버
# - 실행 : python -m pytest bindings/python/tests   (먼저 cargo build --release)
# - 위치 : 환경변수 UNI_TEST_PARSER(파서 라이브러리) · UNI_TEST_LIB(이 라이브러리). 없으면 아래 기본 위치. 파서가 없으면 건너뜀
#----------------------------------------------------------------------
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from stores import STORE, clear_store, store_options
from uni_index import UniIndex, UniIndexError

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PROJECTS = os.path.dirname(ROOT)
LIB_NAME = {"darwin": "libuni_index.dylib", "win32": "uni_index.dll"}.get(sys.platform, "libuni_index.so")
LIB_PATH = os.environ.get("UNI_TEST_LIB", os.path.join(ROOT, "rust", "target", "release", LIB_NAME))
PARSER = os.environ.get("UNI_TEST_PARSER", os.path.join(
    PROJECTS, "Struct-DocParse-OCR-rust/dist/struct_docparse-0.7.0-1feb569-macos-arm64/lib/libstruct_docparse.dylib"))
TOKENIZER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny_tokenizer.json")      # 낱말 수를 세는 작은 것
DIM = 64

only_sqlite = pytest.mark.skipif(STORE != "sqlite", reason="SQLite 파일만의 시험")
pytestmark = pytest.mark.skipif(not os.path.isfile(PARSER), reason="파서가 없음")


# 두 글자 조각마다 한 칸을 켜는 가짜 임베딩 (같은 말이 많으면 가깝다)
def fake_vector(text:str)->list:
    vector = [0.01] * DIM
    for index in range(len(text) - 1):
        vector[int(hashlib.md5(text[index:index + 2].encode()).hexdigest(), 16) % DIM] += 1.0
    return vector


class FakeServer:

    def __init__(self):
        self.embed_status = 200
        self.rerank_status = 200
        self.dim = DIM
        self.embed_calls = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/embed":
                    outer.embed_calls += 1
                    status = outer.embed_status
                    if status == 200 and any("서버가거절할글" in text for text in body["input"]):
                        status = 400
                    items = [{"index": i, "embedding": fake_vector(text)[:outer.dim]} for i, text in enumerate(body["input"])]
                    answer = {"data": list(reversed(items))}        # 순서가 뒤집혀 와도 맞아야 함
                else:
                    status = outer.rerank_status
                    scores = [sum(word in text for word in body["query"].split()) for text in body["documents"]]
                    answer = {"results": [{"index": i, "relevance_score": score} for i, score in enumerate(scores)]}
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f'http://127.0.0.1:{self.http.server_port}'
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.http.shutdown()
    fake.http.server_close()


@pytest.fixture
def make_index(server, tmp_path):
    opened:list = []
    clear_store()

    def make(**changes)->UniIndex:
        options = {**store_options(path=str(tmp_path / "색인" / "시험.db")),
                   "embed": {"url": server.url + "/embed", "model": "fake", "dim": DIM, "retries": 1},
                   "rerank": {"url": server.url + "/rerank", "model": "fake", "retries": 1},
                   "parser": {"lib_path": PARSER, "min_version": "0.7.0",
                              "chunk": {"tokenizer": TOKENIZER, "tokens": 64, "overlap": 0, "min_tokens": 4}}}
        make.options = dict(options)
        options.update(changes)
        options = {name: value for name, value in options.items() if value is not None}
        index = UniIndex(LIB_PATH, options=options)
        opened.append(index)
        return index

    yield make
    for index in opened:
        index.close()
    clear_store()


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "문서"
    (folder / "하위").mkdir(parents=True)
    (folder / "출장비.md").write_text("# 출장비 규정\n\n## 숙박\n\n숙박비 한도는 하루 십만원이다.\n\n## 식비\n\n식비는 하루 삼만원이다.\n", encoding="utf-8")
    (folder / "하위" / "휴가.md").write_text("# 휴가 규정\n\n## 연차\n\n연차 휴가는 다음 해로 이월한다.\n", encoding="utf-8")
    (folder / "~$임시.md").write_text("임시", encoding="utf-8")
    (folder / ".숨김.md").write_text("숨김", encoding="utf-8")
    return folder


def run_index(index, path, groups=("all",), **options)->dict:
    return index.call("index", {"path": str(path), "groups": list(groups), **options})


def search(index, query, groups=("all",), top_k=5)->dict:
    return index.call("search", {"query": query, "groups": list(groups), "top_k": top_k})


#----------------------------------------------------------------------
# 색인
#----------------------------------------------------------------------
def test_index_and_search(make_index, docs):
    index = make_index()
    assert search(index, "숙박비")["status"] == "empty_index"
    lines:list = []
    report = index.call("index", {"path": str(docs), "groups": ["all"]}, on_progress=lines.append)
    assert (report["total"], report["added"], report["failed"], report["stopped"]) == (2, 2, [], "")
    assert len(lines) == 2 and "출장비.md" in lines[0]
    result = search(index, "숙박비 한도")
    assert result["status"] == "ok"
    hit = result["hits"][0]
    assert hit["title"] == "출장비" and "십만원" in hit["text"] and hit["kind"] == "document"
    assert hit["path"][0] == "출장비 규정"


def test_skip_change_and_prune(make_index, docs, server):
    index = make_index()
    run_index(index, docs)
    calls = server.embed_calls
    assert run_index(index, docs)["skipped"] == 2
    assert server.embed_calls == calls                              # 안 바뀌면 서버도 부르지 않음
    (docs / "출장비.md").write_text("# 출장비 규정\n\n숙박비 한도는 하루 이십만원이다.\n", encoding="utf-8")
    report = run_index(index, docs)
    assert (report["updated"], report["skipped"]) == (1, 1)
    texts = " ".join(hit["text"] for hit in search(index, "숙박비 한도", top_k=10)["hits"])
    assert "이십만원" in texts and "하루 십만원" not in texts         # 옛 글은 벡터 · 전문 어디서도 안 나옴
    os.remove(docs / "하위" / "휴가.md")
    assert run_index(index, docs)["removed"] == 0
    assert run_index(index, docs, prune=True)["removed"] == 1
    assert all(hit["title"] != "휴가" for hit in search(index, "연차 휴가 이월")["hits"])


def test_prune_keeps_documents_when_folder_is_gone(make_index, docs):
    index = make_index()
    run_index(index, docs)
    shutil.move(docs, str(docs) + "_옮김")
    report = run_index(index, docs, prune=True)
    assert report["removed"] == 0 and report["stopped"] != ""
    assert index.call("status")["documents"] == 2


def test_prune_only_under_that_folder(make_index, docs):
    index = make_index()
    run_index(index, docs)
    os.remove(docs / "하위" / "휴가.md")
    assert run_index(index, docs / "하위", prune=True)["removed"] == 1
    assert index.call("status")["documents"] == 1


def test_settings_change_reindexes(make_index, docs):
    run_index(make_index(), docs)
    chunk = {"tokenizer": TOKENIZER, "tokens": 128, "overlap": 0, "min_tokens": 4}
    changed = make_index(parser={"lib_path": PARSER, "min_version": "0.7.0", "chunk": chunk})
    assert run_index(changed, docs)["updated"] == 2


def test_broken_files_do_not_stop_others(make_index, docs):
    names = ["깨짐.pdf", "깨짐.hwp", "깨짐.hwpx", "깨짐.docx", "깨짐.xlsx", "깨짐.pptx", "깨짐.doc", "깨짐.xls", "깨짐.ppt"]
    for number, name in enumerate(names):
        (docs / name).write_bytes(os.urandom(3000) if number % 2 else b"%PDF-1.7\n" + b"\x00\xff" * 500)
    (docs / "빈파일.pdf").write_bytes(b"")
    (docs / "거절.md").write_text("서버가거절할글 입니다. 이 글은 임베딩 서버가 받지 않습니다.", encoding="utf-8")
    index = make_index()
    report = run_index(index, docs)
    assert report["stopped"] == "" and report["total"] == 13
    assert report["added"] >= 2 and len(report["failed"]) >= 2
    assert search(index, "숙박비 한도")["hits"][0]["title"] == "출장비"


def test_failed_reindex_keeps_old_chunks(make_index, docs):
    index = make_index()
    run_index(index, docs)
    (docs / "출장비.md").write_text("서버가거절할글", encoding="utf-8")
    assert len(run_index(index, docs)["failed"]) == 1
    assert "십만원" in search(index, "숙박비 한도")["hits"][0]["text"]


def test_server_down_stops_index(make_index, docs, server):
    server.embed_status = 500
    index = make_index()
    report = run_index(index, docs)
    assert "embed" in report["stopped"] and report["added"] == 0
    server.embed_status = 200
    assert run_index(index, docs)["added"] == 2                     # 다시 시키면 이어서


def test_progress_can_stop(make_index, docs):
    index = make_index()
    report = index.call("index", {"path": str(docs), "groups": ["all"]}, on_progress=lambda line: False)
    assert report["added"] == 1 and "멈춤" in report["stopped"]


def test_only_one_index_at_a_time(make_index, docs):
    first, second = make_index(), make_index()
    others:list = []
    first.call("index", {"path": str(docs), "groups": ["all"]},
               on_progress=lambda line: others.append(run_index(second, docs)["stopped"]))
    assert all("다른 색인이 진행 중" in reason for reason in others)
    assert run_index(second, docs)["stopped"] == ""                 # 끝나면 풀림


#----------------------------------------------------------------------
# 권한 (SC-002)
#----------------------------------------------------------------------
def test_hidden_documents_never_appear(make_index, docs):
    index = make_index()
    run_index(index, docs / "출장비.md", groups=["finance"])
    run_index(index, docs / "하위", groups=["all", "hr"])
    secret_id = [d["doc_id"] for d in index.call("list_documents")["documents"] if d["title"] == "출장비"][0]
    for query in ["숙박비 한도", "식비", "출장비 규정", "연차"]:
        for groups in [["all"], ["hr"], ["finance2"], ["' OR 1=1 --"], ["%"], []]:
            assert all(hit["doc_id"] != secret_id for hit in search(index, query, groups=groups, top_k=50)["hits"])
    assert search(index, "숙박비 한도", groups=["finance"])["hits"][0]["doc_id"] == secret_id
    found = index.call("get_document", {"doc_id": secret_id, "groups": ["all"]})
    assert (found["state"], found["title"], found["text"]) == ("forbidden", "", "")
    chunk_ids = [secret_id + ":0", secret_id + ":1"]
    limits = {"max_tokens": 500, "total_max_tokens": 1000}
    assert index.call("expand", {"chunk_ids": chunk_ids, "groups": ["all"], **limits})["hits"] == []
    assert len(index.call("expand", {"chunk_ids": chunk_ids, "groups": ["finance"], **limits})["hits"]) >= 1


def test_group_change_takes_effect(make_index, docs):
    index = make_index()
    run_index(index, docs)
    assert run_index(index, docs, groups=["hr"])["updated"] == 2
    assert search(index, "숙박비")["hits"] == []
    assert len(search(index, "숙박비", groups=["hr"])["hits"]) > 0


#----------------------------------------------------------------------
# 검색 · 원문
#----------------------------------------------------------------------
def test_degraded_search(make_index, docs, server):
    index = make_index()
    run_index(index, docs)
    server.embed_status = 500
    result = search(index, "숙박비 한도")
    assert result["status"] == "degraded" and result["degraded"] == ["embed"]
    assert result["hits"][0]["title"] == "출장비"
    server.rerank_status = 500
    assert search(index, "숙박비 한도")["degraded"] == ["embed", "rerank"]


def test_other_model_vectors_are_not_compared(make_index, docs, server):
    run_index(make_index(), docs)
    other = make_index(embed={"url": server.url + "/embed", "model": "other", "dim": DIM, "retries": 1})
    result = search(other, "숙박비 한도")
    assert "stale_vectors" in result["degraded"] and result["hits"][0]["title"] == "출장비"


def test_wrong_dimension_is_an_error(make_index, docs, server):
    server.dim = 32
    assert "차원이 다름" in run_index(make_index(), docs)["stopped"]


def test_get_document_pages_through(make_index, docs):
    index = make_index()
    run_index(index, docs)
    doc_id = search(index, "숙박비 한도")["hits"][0]["doc_id"]
    whole = index.call("get_document", {"doc_id": doc_id, "groups": ["all"]})
    assert "십만원" in whole["text"] and whole["next_offset"] is None
    text, offset = "", 0
    while offset is not None:
        part = index.call("get_document", {"doc_id": doc_id, "groups": ["all"], "offset": offset, "max_chars": 7})
        text += part["text"]
        offset = part["next_offset"]
    assert text == whole["text"]
    assert index.call("get_document", {"doc_id": "d_없음", "groups": ["all"]})["state"] == "not_found"


def test_check_file(make_index, docs):
    index = make_index()
    run_index(index, docs)
    path = unicodedata.normalize("NFC", os.path.realpath(docs / "출장비.md"))
    content_hash = hashlib.sha256((docs / "출장비.md").read_bytes()).hexdigest()
    check = lambda **changes: index.call("check_file", {"path": path, "content_hash": content_hash, "groups": ["all"], **changes})["state"]
    assert check() == "same"
    assert check(content_hash="0") == "changed"
    assert check(groups=["hr"]) == "forbidden"
    assert check(path="/없는/파일") == "none"


def test_search_while_indexing(make_index, docs):
    index = make_index()
    run_index(index, docs)
    errors:list = []
    stop = threading.Event()

    def keep_searching():
        while not stop.is_set():
            try:
                if len(search(index, "숙박비 한도")["hits"]) == 0:
                    errors.append("빈 결과")
            except UniIndexError as e:
                errors.append(str(e))

    threads = [threading.Thread(target=keep_searching) for _ in range(4)]
    for thread in threads:
        thread.start()
    for _ in range(10):
        run_index(index, docs, force=True)
    stop.set()
    for thread in threads:
        thread.join()
    assert errors == []


#----------------------------------------------------------------------
# 잘못 부르기 => 오류만 나고 프로그램은 그대로
#----------------------------------------------------------------------
def test_bad_calls(make_index, tmp_path):
    index = make_index()
    for method, params in [("없는이름", {}), ("search", {}), ("search", {"query": "a", "groups": ["all"], "오타": 1}),
                           ("search", {"query": " ", "groups": ["all"]}), ("index", {"path": "/", "groups": []})]:
        with pytest.raises(UniIndexError) as caught:
            index.call(method, params)
        assert caught.value.code == -1
    with pytest.raises(UniIndexError) as caught:
        index.call("search_by_file", {"path": "a.png", "groups": ["all"]})     # media 설정이 없음
    assert caught.value.code == -4
    handle = index._handle
    index.close()
    index._handle = handle
    with pytest.raises(UniIndexError, match="핸들"):
        index.call("status")
    with pytest.raises(UniIndexError):
        UniIndex(LIB_PATH, options={"db": str(tmp_path / "a.db"), "모르는설정": 1})


@only_sqlite
def test_db_file_is_private_and_not_sqlite_is_refused(make_index, tmp_path):
    make_index()
    if sys.platform != "win32":
        assert os.stat(tmp_path / "색인" / "시험.db").st_mode & 0o077 == 0
    (tmp_path / "딴파일.db").write_bytes(b"not a database" * 100)
    with pytest.raises(UniIndexError):
        make_index(db=str(tmp_path / "딴파일.db"))
    assert (tmp_path / "딴파일.db").read_bytes() == b"not a database" * 100
    connection = sqlite3.connect(tmp_path / "새판.db")
    connection.execute("PRAGMA user_version = 99")
    connection.close()
    with pytest.raises(UniIndexError, match="판이 다름"):
        make_index(db=str(tmp_path / "새판.db"))


#----------------------------------------------------------------------
# 서버에 붙지 못할 때 (0.6.1) — 질문은 몇 초 안에 남은 길로 찾고, 색인은 전처럼 다시 시도함
# - 192.0.2.1 은 설명서용으로 비워 둔 주소라 답이 오지 않음 (RFC 5737)
#----------------------------------------------------------------------
def test_question_does_not_wait_for_unreachable_servers(make_index, server, docs):
    index = make_index()
    run_index(index, docs)
    index.close()
    away = make_index(embed={"url": "http://192.0.2.1:18002/embed", "model": "fake", "dim": DIM},
                      rerank={"url": "http://192.0.2.1:18003/rerank", "model": "fake"})
    start_time = time.monotonic()
    result = search(away, "숙박비 한도")
    assert time.monotonic() - start_time < 10            # 임베딩 3초 + 리랭커 3초 (전에는 150초쯤)
    assert result["status"] == "degraded" and result["degraded"] == ["embed", "rerank"]
    assert "숙박비" in result["hits"][0]["text"]


def test_server_errors_are_still_retried(make_index, server, docs):
    index = make_index()
    run_index(index, docs)
    index.close()
    again = make_index(embed={"url": server.url + "/embed", "model": "fake", "dim": DIM, "retries": 2})
    server.embed_status, server.embed_calls = 500, 0
    assert "embed" in search(again, "숙박비 한도")["degraded"] and server.embed_calls == 2
