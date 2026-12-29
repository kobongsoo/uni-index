#----------------------------------------------------------------------
# 이미지 · 도면 시험 (2단계) — 실제 파서 · 실제 SQLite, 처리기와 임베딩 서버는 가짜
# - 실행 : python -m pytest bindings/python/tests
# - 진짜 처리기의 시험은 worker/tests 에 있다
#----------------------------------------------------------------------
import base64
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_uni_index import DIM, fake_vector, make_index, run_index, server          # noqa: F401 (pytest 가 씀)
from test_uni_index import only_sqlite
from uni_index import UniIndexError

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_worker.py")
MEDIA_DIM = 48


# 그림 바이트를 글로 보고 벡터를 만드는 가짜 매체 서버 (글 서버와 차원이 다름)
class FakeMediaServer:

    def __init__(self):
        self.status = 200
        self.bodies:list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                rows:list = []
                for index, item in enumerate(body["input"]):
                    text = item["text"] if "text" in item else base64.b64decode(item["image"]).decode("utf-8")
                    rows.append({"index": index, "embedding": fake_vector(text)[:MEDIA_DIM]})
                data = json.dumps({"data": rows}).encode()
                self.send_response(outer.status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f'http://127.0.0.1:{self.http.server_port}/v1/embeddings'
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def media_server():
    fake = FakeMediaServer()
    yield fake
    fake.http.shutdown()
    fake.http.server_close()


@pytest.fixture
def worker_log(tmp_path, monkeypatch):
    path = tmp_path / "처리기.log"
    monkeypatch.setenv("FAKE_WORKER_LOG", str(path))
    return path


@pytest.fixture
def make_media(make_index, media_server, worker_log):                               # noqa: F811
    def make(model:str="gemma@1", timeout_sec:float=20, **changes):
        media = {"embed": {"url": media_server.url, "model": model, "dim": MEDIA_DIM, "retries": 1},
                 "worker": {"command": [sys.executable, WORKER], "timeout_sec": timeout_sec}}
        return make_index(media=media, **changes)
    return make


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "자료"
    folder.mkdir()
    (folder / "펌프.dxf").write_text("ok 원심펌프 조립도 축 임펠러 케이싱", encoding="utf-8")
    (folder / "창고.dxf").write_text("ok 물류창고 배치도 선반 지게차 통로", encoding="utf-8")
    (folder / "사진.png").write_text("ok 바닷가 노을 갈매기 사진", encoding="utf-8")
    (folder / "규정.md").write_text("# 규정\n\n숙박비 한도는 하루 십만원이다.\n", encoding="utf-8")
    return folder


def by_file(index, path, groups=("all",), **options)->dict:
    return index.call("search_by_file", {"path": str(path), "groups": list(groups), **options})


def assert_no_temp_left(worker_log):
    folders = worker_log.read_text(encoding="utf-8").split("\n")[:-1]
    assert len(folders) > 0
    for path in folders:
        assert not os.path.exists(path), f'임시 폴더가 남음:{path}'


#----------------------------------------------------------------------
# 색인과 글로 찾기
#----------------------------------------------------------------------
def test_media_index_and_separate_results(make_media, folder, worker_log):
    index = make_media()
    report = run_index(index, folder)
    assert (report["added"], report["images"], report["failed"]) == (4, 3, [])
    kinds = {document["title"]: document["kind"] for document in index.call("list_documents")["documents"]}
    assert kinds == {"펌프": "cad", "창고": "cad", "사진": "image", "규정": "document"}

    # 도면 글자는 글 검색에도, 모습이 비슷한 것은 따로
    result = index.call("search", {"query": "원심펌프 임펠러", "groups": ["all"], "media_top_k": 2})
    assert result["hits"][0]["title"] == "펌프" and result["hits"][0]["kind"] == "cad"
    assert result["media_hits"][0]["title"] == "펌프" and len(result["media_hits"]) == 2
    assert result["media_hits"][0]["path"].endswith("펌프.dxf") and result["media_hits"][0]["has_preview"]
    # 달라고 하지 않으면 매체 모델을 부르지 않음
    result = index.call("search", {"query": "원심펌프", "groups": ["all"]})
    assert result["media_hits"] == [] and "media" not in result["timings_ms"]
    # 종류를 정하면 글 결과도 그 종류만
    result = index.call("search", {"query": "숙박비 한도", "groups": ["all"], "kinds": ["cad", "image"], "media_top_k": 3})
    assert {hit["kind"] for hit in result["hits"] + result["media_hits"]} == {"cad", "image"}
    # 글을 읽지 못한 그림도 파일 이름으로 찾음
    assert any(hit["title"] == "사진" for hit in index.call("search", {"query": "사진", "groups": ["all"]})["hits"])
    # 두 번째에는 처리기를 띄우지 않음
    calls = len(worker_log.read_text(encoding="utf-8").split("\n"))
    assert run_index(index, folder)["skipped"] == 4
    assert len(worker_log.read_text(encoding="utf-8").split("\n")) == calls
    assert_no_temp_left(worker_log)


def test_light_bundle_reports_unsupported(make_index, folder, worker_log):        # noqa: F811
    # 처리기가 없는 설정 => 매체는 "지원 안 함"으로 알리고 문서는 색인 (US4)
    for name in ["회의.mp4", "부품.STEP", "메모.xyz", ".숨김.mp4"]:
        (folder / name).write_text("ok 내용", encoding="utf-8")
    index = make_index()
    report = run_index(index, folder)
    assert (report["total"], report["added"], report["failed"]) == (1, 1, [])
    assert report["unsupported"] == {".dxf": 2, ".mp4": 1, ".png": 1, ".step": 1}
    report = run_index(index, folder / "회의.mp4")
    assert report["unsupported"] == {".mp4": 1} and "색인할 수 있는 파일이 없음" in report["stopped"]
    assert not worker_log.exists()


# 3D 캐드는 도면 · 사진과 따로 나옴 => 3D 가 많아도 도면이 밀려나지 않음
def test_cad3d_results_are_separate(make_media, folder):
    for number, name in enumerate(["첫째 소형", "둘째 수중", "셋째 화학공정", "넷째 소방"]):
        (folder / f'펌프{number}.STP').write_text(f'ok 원심펌프 조립도 축 임펠러 {name}', encoding="utf-8")
    index = make_media()
    report = run_index(index, folder)
    assert (report["added"], report["unsupported"]) == (8, {})
    result = by_file(index, folder / "펌프2.STP", top_k=2)
    assert [hit["title"] for hit in result["model_hits"]][0] == "펌프2" and len(result["model_hits"]) == 2
    assert {hit["kind"] for hit in result["model_hits"]} == {"cad3d"}
    assert result["hits"][0]["title"] == "펌프" and len(result["hits"]) == 2
    result = by_file(index, folder / "펌프2.STP", kinds=["cad"])
    assert result["model_hits"] == [] and [hit["kind"] for hit in result["hits"]] == ["cad", "cad"]
    # 말로 찾을 때도 같음. 부품 이름 같은 글은 글 결과에 함께
    result = index.call("search", {"query": "원심펌프 임펠러", "groups": ["all"], "media_top_k": 1})
    assert [len(result["media_hits"]), len(result["model_hits"])] == [1, 1]
    assert {"cad", "cad3d"} <= {hit["kind"] for hit in result["hits"]}
    # 볼 수 없는 3D 는 드러나지 않음
    result = by_file(index, folder / "펌프2.STP", groups=["다른부서"])
    assert (result["status"], result["hits"], result["model_hits"]) == ("no_media", [], [])


def test_media_server_down_keeps_text_results(make_media, media_server, folder):
    index = make_media()
    run_index(index, folder)
    media_server.status = 500
    result = index.call("search", {"query": "원심펌프", "groups": ["all"], "media_top_k": 3})
    assert result["status"] == "degraded" and result["degraded"] == ["media"]
    assert result["hits"][0]["title"] == "펌프" and result["media_hits"] == []
    # 색인은 서버 문제로 멈추고, 앞서 색인한 것은 그대로
    assert "embed" in run_index(index, folder, force=True)["stopped"]
    assert len(index.call("list_documents")["documents"]) == 4


#----------------------------------------------------------------------
# 그림으로 찾기
#----------------------------------------------------------------------
def test_search_by_file(make_media, media_server, folder, tmp_path, worker_log):
    index = make_media()
    run_index(index, folder)
    question = tmp_path / "질문.png"
    question.write_text("ok 원심펌프 조립도 축 임펠러", encoding="utf-8")
    before = index.call("status")
    result = by_file(index, question)
    assert result["status"] == "ok" and result["hits"][0]["title"] == "펌프"
    scores = [hit["score"] for hit in result["hits"]]
    assert scores == sorted(scores, reverse=True) and len(scores) == 3
    assert [hit["kind"] for hit in by_file(index, question, kinds=["image"])["hits"]] == ["image"]
    assert media_server.bodies[-1]["task"] == "document"        # 색인한 그림과 같은 방식
    # 질문은 남지 않음 (FR-014)
    assert index.call("status") == before
    assert_no_temp_left(worker_log)


def test_search_by_file_hides_other_groups(make_media, folder, tmp_path):
    (folder / "비밀.dxf").write_text("ok 유도탄 발사포대 배치도", encoding="utf-8")
    index = make_media()
    run_index(index, folder / "비밀.dxf", groups=["보안"])
    run_index(index, folder / "펌프.dxf", groups=["all"])
    question = tmp_path / "질문.dxf"
    question.write_text("ok 유도탄 발사포대 배치도", encoding="utf-8")
    secret = by_file(index, question, groups=["보안"])["hits"]
    assert [hit["title"] for hit in secret] == ["비밀"] and secret[0]["score"] > 0.99
    assert [hit["title"] for hit in by_file(index, question)["hits"]] == ["펌프"]
    result = index.call("search", {"query": "유도탄 발사포대", "groups": ["all"], "media_top_k": 5})
    assert "비밀" not in json.dumps(result, ensure_ascii=False)
    # 미리보기도 권한을 봄. 없는 번호와 볼 수 없는 번호의 답이 같음
    media_id = secret[0]["media_id"]
    shown = index.call("get_preview", {"media_id": media_id, "groups": ["보안"]})
    assert "유도탄" in base64.b64decode(shown["data"]).decode("utf-8")
    assert index.call("get_preview", {"media_id": media_id, "groups": ["all"]}) == {"state": "not_found"}
    assert index.call("get_preview", {"media_id": 99999, "groups": ["all"]}) == {"state": "not_found"}
    # 볼 수 있는 것이 없음
    assert by_file(index, question, groups=[])["status"] == "no_media"


def test_other_model_is_not_compared(make_media, folder, tmp_path):
    index = make_media(model="gemma@1")
    run_index(index, folder)
    newer = make_media(model="gemma@2")                         # 이름은 같고 판만 다름
    result = by_file(newer, folder / "펌프.dxf")
    assert (result["status"], result["degraded"], result["hits"]) == ("degraded", ["stale_media"], [])
    # 문서는 그대로 두고 매체만 다시 색인
    report = run_index(newer, folder)
    assert (report["updated"], report["skipped"]) == (3, 1)
    assert by_file(newer, folder / "펌프.dxf")["hits"][0]["title"] == "펌프"


def test_many_pages_give_one_hit(make_media, folder, tmp_path):
    (folder / "여러장.tiff").write_text("two 첫째 장 표지---둘째 장 원심펌프 조립도", encoding="utf-8")
    index = make_media()
    run_index(index, folder)
    question = tmp_path / "질문.png"
    question.write_text("둘째 장 원심펌프 조립도", encoding="utf-8")
    hits = by_file(index, question)["hits"]
    assert hits[0]["title"] == "여러장" and hits[0]["page"] == 2
    assert [hit["title"] for hit in hits].count("여러장") == 1


#----------------------------------------------------------------------
# 잘못된 파일 · 처리기
#----------------------------------------------------------------------
def test_broken_files_do_not_stop_indexing(make_media, folder, worker_log):
    (folder / "가_죽음.dxf").write_text("die", encoding="utf-8")
    (folder / "나_멈춤.dxf").write_text("sleep", encoding="utf-8")
    (folder / "다_탈출.dxf").write_text("escape", encoding="utf-8")
    index = make_media(timeout_sec=1.5)
    start_time = time.time()
    report = run_index(index, folder)
    assert report["added"] == 4 and report["stopped"] == "" and time.time() - start_time < 15
    reasons = {os.path.basename(failure["path"]): failure["reason"] for failure in report["failed"]}
    assert "처리기 안에서 난 오류" in reasons["가_죽음.dxf"]
    assert "시간 상한" in reasons["나_멈춤.dxf"]
    assert "이름이 잘못됨" in reasons["다_탈출.dxf"]
    assert_no_temp_left(worker_log)
    # 처리기가 띄운 프로그램까지 끝났는지
    child_pid = int((worker_log.parent / (worker_log.name + ".pid")).read_text(encoding="utf-8"))
    if sys.platform != "win32":
        time.sleep(0.2)
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)


def test_missing_worker_and_wrong_input(make_media, make_index, media_server, folder, tmp_path):   # noqa: F811
    broken = {"embed": {"url": media_server.url, "model": "m", "dim": MEDIA_DIM}, "worker": {"command": ["/없는/처리기"]}}
    assert "처리기를 실행할 수 없음" in run_index(make_index(media=broken), folder)["stopped"]
    with pytest.raises(UniIndexError):
        make_index(media={**broken, "worker": {"command": []}})
    index = make_media()
    with pytest.raises(UniIndexError, match="지원하지 않는 형식"):
        by_file(index, folder / "규정.md")
    with pytest.raises(UniIndexError, match="파일 없음"):
        by_file(index, folder / "없음.png")
    with pytest.raises(UniIndexError, match="media 가 없어"):
        by_file(make_index(), folder / "펌프.dxf")


#----------------------------------------------------------------------
# 1단계에서 만든 DB 파일
#----------------------------------------------------------------------
@only_sqlite
def test_opens_stage1_database(make_media, make_index, folder, tmp_path):           # noqa: F811
    old = make_index()
    run_index(old, folder)                                      # media 설정이 없으면 문서만
    assert [document["title"] for document in old.call("list_documents")["documents"]] == ["규정"]
    old.close()
    db = sqlite3.connect(tmp_path / "색인" / "시험.db")
    db.executescript("ALTER TABLE media_vectors DROP COLUMN label; ALTER TABLE media_vectors DROP COLUMN preview; PRAGMA user_version = 1;")
    db.close()
    index = make_media()
    assert index.call("search", {"query": "숙박비", "groups": ["all"]})["hits"][0]["title"] == "규정"
    assert by_file(index, folder / "펌프.dxf")["status"] == "no_media"
    report = run_index(index, folder)
    assert (report["added"], report["skipped"]) == (3, 1)


#----------------------------------------------------------------------
# 글자가 없는 PDF 는 그림으로 (FR-017). 처리기는 가짜 — 진짜 PDF 를 그리는 시험은 worker/tests/test_pdf_worker.py
#----------------------------------------------------------------------
# 흰 종이 한 쪽 => 문서 파서가 글자를 찾지 못함
BLANK_PDF = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
             b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>endobj\ntrailer<</Size 4/Root 1 0 R>>\n%%EOF")


def test_picture_pdf(make_media, make_index, tmp_path, media_server, worker_log, monkeypatch):      # noqa: F811
    folder = tmp_path / "PDF"
    folder.mkdir()
    (folder / "ok_노란_크레인_조립_그림.pdf").write_bytes(BLANK_PDF)
    (folder / "fail_빈쪽.PDF").write_bytes(BLANK_PDF)
    (folder / "규정.md").write_text("# 규정\n\n숙박비 한도는 하루 십만원이다.\n", encoding="utf-8")

    # 1) 그림 색인을 끄면 까닭을 알려 주고 실패
    plain = make_index()
    reasons = [failure["reason"] for failure in run_index(plain, folder)["failed"]]
    assert len(reasons) == 2 and all("글자가 없는 PDF" in reason for reason in reasons)

    # 2) 켜면 그림으로. 그림도 없으면 처리기의 까닭으로 실패
    index = make_media()
    report = run_index(index, folder)
    assert report["images"] == 1 and [failure["reason"].count("내용이 없는 PDF") for failure in report["failed"]] == [1]
    found = index.call("search", {"query": "노란 크레인", "groups": ["all"], "kinds": ["image"], "media_top_k": 3})["media_hits"]
    assert [(hit["title"], hit["kind"], hit["format"], hit["page"], hit["has_preview"]) for hit in found] == [("ok_노란_크레인_조립_그림", "image", "pdf", 1, True)]
    assert index.call("search", {"query": "노란 크레인", "groups": ["다른"], "media_top_k": 3})["media_hits"] == []

    # 3) 다시 색인해도 건너뜀, 처리기 판이 바뀌면 다시
    assert run_index(index, folder)["skipped"] == 2
    monkeypatch.setenv("FAKE_WORKER_VERSION", "2")
    index = make_media()
    assert run_index(index, folder)["updated"] == 1
    assert_no_temp_left(worker_log)


# 그림 임베딩 서버가 꺼져 있으면 이 PDF 만 실패하고 문서는 계속. 서버를 켜고 다시 하면 됨
def test_picture_pdf_server_down(make_media, tmp_path, media_server):
    folder = tmp_path / "PDF"
    folder.mkdir()
    (folder / "ok_크레인.pdf").write_bytes(BLANK_PDF)
    (folder / "하_규정.md").write_text("# 규정\n\n숙박비 한도는 하루 십만원이다.\n", encoding="utf-8")
    index = make_media()
    media_server.status = 500
    report = run_index(index, folder)
    assert (report["stopped"], report["added"], len(report["failed"])) == ("", 1, 1)
    media_server.status = 200
    report = run_index(index, folder)
    assert (report["images"], report["skipped"], report["failed"]) == (1, 1, [])
