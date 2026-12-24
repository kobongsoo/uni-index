#----------------------------------------------------------------------
# 음성 · 동영상 시험 (3단계) — 처리기 · 받아쓰기 · 임베딩 서버는 가짜, 색인과 검색은 진짜
# - 실행 : python -m pytest bindings/python/tests
#----------------------------------------------------------------------
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_media import MEDIA_DIM, WORKER, assert_no_temp_left, by_file, media_server, worker_log      # noqa: F401 (pytest 가 씀)
from test_uni_index import make_index, run_index, server                                             # noqa: F401
from uni_index import UniIndexError


# 소리 바이트를 글로 보고 그대로 돌려주는 가짜 받아쓰기 서버. '(잡음)' 은 말이 아닌 것으로 답함
class FakeSpeechServer:

    def __init__(self):
        self.status = 200
        self.bodies:list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
                outer.bodies.append(body)
                text = body.split('name="file"')[1].split("\r\n\r\n", 1)[1].split("\r\n--")[0]
                is_noise = text.startswith("(잡음)")
                chance = float("nan") if text.startswith("(이상한 답)") else 0.1
                data = json.dumps({"text": text, "segments": [{"start": 1.0, "end": 8.0, "text": text, "no_speech_prob": 0.9 if is_noise else chance,
                                                               "avg_logprob": -1.5 if is_noise else -0.2}]}).encode()
                self.send_response(outer.status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f'http://127.0.0.1:{self.http.server_port}/v1/audio/transcriptions'
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def speech_server():
    fake = FakeSpeechServer()
    yield fake
    fake.http.shutdown()
    fake.http.server_close()


@pytest.fixture
def make_av(make_index, media_server, speech_server, worker_log):                   # noqa: F811
    def make(stt_model:str="whisper@1", has_av:bool=True, **changes):
        worker = {"command": [sys.executable, WORKER], "timeout_sec": 20}
        media = {"embed": {"url": media_server.url, "model": "gemma@1", "dim": MEDIA_DIM, "retries": 1}, "worker": worker}
        if has_av:
            media["av"] = {"worker": worker, "transcribe": {"url": speech_server.url, "model": stt_model, "language": "ko", "retries": 1}}
        return make_index(media=media, **changes)
    return make


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "자료"
    folder.mkdir()
    lines = ["주간 시설 회의를 시작하겠습니다", "주차장 조명은 다음 달에 모두 바꾸겠습니다", "(잡음) 시청해 주셔서 감사합니다", "승강기 점검 업체를 새로 골랐습니다", "감사합니다",
             "화장실 배관 누수 공사는 목요일 저녁에 합니다", "옥상 정원은 봄까지 닫아 두겠습니다"]
    (folder / "회의.mp3").write_text("\n".join(lines), encoding="utf-8")
    (folder / "행사.mp4").write_text("바다 축제 안내 방송을 시작합니다---바닷가 노을 갈매기---산꼭대기 눈밭 스키장", encoding="utf-8")
    (folder / "펌프.dxf").write_text("ok 원심펌프 조립도 축 임펠러 케이싱", encoding="utf-8")
    return folder


def test_speech_is_found_with_time(make_av, folder, speech_server, worker_log):     # noqa: F811
    index = make_av()
    report = run_index(index, folder)
    assert (report["added"], report["images"], report["failed"]) == (3, 3, [])
    kinds = {document["title"]: document["kind"] for document in index.call("list_documents")["documents"]}
    assert kinds == {"회의": "audio", "행사": "video", "펌프": "cad"}
    hit = index.call("search", {"query": "배관 누수 공사", "groups": ["all"]})["hits"][0]
    assert hit["title"] == "회의" and hit["kind"] == "audio" and "배관 누수" in hit["text"]
    assert hit["start_ms"] <= 51000 and hit["end_ms"] >= 58000 and hit["end_ms"] - hit["start_ms"] <= 40000
    # 도면 · 문서에는 시간이 없음
    assert index.call("search", {"query": "원심펌프 임펠러", "groups": ["all"]})["hits"][0]["start_ms"] is None
    # 원문에는 시간이 줄마다 붙고, 말이 아닌 것으로 본 구간은 없음
    text = index.call("get_document", {"doc_id": hit["doc_id"], "groups": ["all"]})
    assert "[00:51] 화장실 배관" in json.dumps(text, ensure_ascii=False) and "시청해 주셔서" not in json.dumps(text, ensure_ascii=False)
    assert 'name="language"' in speech_server.bodies[0] and "whisper@1" in speech_server.bodies[0]
    assert_no_temp_left(worker_log)


def test_scene_is_found_with_time(make_av, folder):
    index = make_av()
    run_index(index, folder)
    hit = index.call("search", {"query": "산꼭대기 눈밭 스키장", "groups": ["all"], "media_top_k": 3, "kinds": ["video"]})["media_hits"][0]
    assert (hit["title"], hit["kind"], hit["start_ms"], hit["end_ms"]) == ("행사", "video", 20000, 40000)


def test_unchanged_and_changed_model(make_av, folder, speech_server):
    index = make_av()
    run_index(index, folder)
    calls = len(speech_server.bodies)
    assert run_index(index, folder)["skipped"] == 3 and len(speech_server.bodies) == calls
    # 받아쓰기 모델을 바꾸면 음성 · 동영상만 다시
    report = run_index(make_av(stt_model="whisper@2"), folder)
    assert (report["updated"], report["skipped"]) == (2, 1)


def test_speech_server_down_stops_without_losing(make_av, folder, speech_server):
    index = make_av()
    run_index(index, folder)
    speech_server.status = 500
    assert run_index(index, folder, force=True)["stopped"] != ""
    assert index.call("search", {"query": "배관 누수 공사", "groups": ["all"]})["hits"][0]["title"] == "회의"


# 한 파일의 소리에서만 답이 깨져 오면 (JSON 이 아닌 NaN) 그 파일만 실패
def test_bad_answer_fails_one_file(make_av, folder):
    (folder / "가_이상.mp3").write_text("(이상한 답) 삐이", encoding="utf-8")
    report = run_index(make_av(), folder)
    assert (report["added"], report["stopped"]) == (3, "")
    assert [os.path.basename(failure["path"]) for failure in report["failed"]] == ["가_이상.mp3"]


def test_groups_and_question_file(make_av, folder):
    index = make_av()
    run_index(index, folder / "회의.mp3", groups=["보안"])
    run_index(index, folder / "행사.mp4", groups=["all"])
    result = index.call("search", {"query": "배관 누수 공사", "groups": ["all"], "media_top_k": 5})
    assert "배관" not in json.dumps(result["hits"], ensure_ascii=False) and "회의" not in [hit["title"] for hit in result["hits"]]
    # 볼 수 없는 녹음은 비슷한 것으로도 나오지 않음 (녹음으로 찾기의 시험은 test_similar.py)
    assert "회의" not in json.dumps(by_file(index, folder / "회의.mp3"), ensure_ascii=False)


def test_without_av_setting_files_are_ignored(make_av, folder):
    index = make_av(has_av=False)
    assert run_index(index, folder)["added"] == 1
    assert os.path.exists(folder / "회의.mp3")
