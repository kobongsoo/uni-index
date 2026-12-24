#----------------------------------------------------------------------
# 동영상 · 녹음 파일로 비슷한 것 찾기 (0.6.0, deepagent DA-024 3단계)
# - 실행 : UNI_TEST_STORE=mongo python -m pytest bindings/python/tests/test_similar.py
# - 가짜 처리기는 말 한 줄을 10초, 장면 하나를 20초로 봄. 얼마나 잘 찾는지는 eval/da024 에서 잰다
#----------------------------------------------------------------------
import pytest

from test_av import make_av, speech_server                                           # noqa: F401 (pytest 가 씀)
from test_media import assert_no_temp_left, media_server, worker_log                 # noqa: F401
from test_uni_index import make_index, run_index, server                             # noqa: F401
from uni_index import UniIndexError

BLACK = "까만 화면 까만 화면"
SEA = "바다 축제 이야기를 시작하겠습니다---" + BLACK + "---바닷가 노을 갈매기---방파제 등대 불빛"
SNOW = "겨울 산행 이야기를 시작하겠습니다---" + BLACK + "---산꼭대기 눈밭 스키장---얼어붙은 폭포 절벽"


def similar(index, path, groups=("all",), **options)->dict:
    return index.call("search_by_file", {"path": str(path), "groups": list(groups), **options})


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "자료"
    folder.mkdir()
    (folder / "바다.mp4").write_text(SEA, encoding="utf-8")
    (folder / "겨울산.mp4").write_text(SNOW, encoding="utf-8")
    speech = ["주간 시설 회의를 시작하겠습니다", "주차장 조명은 다음 달에 모두 바꾸겠습니다", "승강기 점검 업체를 새로 골랐습니다", "화장실 배관 누수 공사는 목요일 저녁에 합니다",
              "옥상 정원은 봄까지 닫아 두겠습니다", "지하 창고 열쇠는 경비실에 맡기겠습니다"]
    (folder / "회의.mp3").write_text("\n".join(speech), encoding="utf-8")
    (folder / "요리.mp3").write_text("들깨 칼국수 국물을 끓이는 방법입니다\n멸치와 다시마를 넣고 한 시간 끓입니다", encoding="utf-8")
    (folder / "까만도면.dxf").write_text("ok " + BLACK, encoding="utf-8")
    return folder


# 까만 화면 하나가 똑같아도, 여러 장면이 함께 맞는 동영상이 앞에
def test_video_by_scenes(make_av, folder, tmp_path, worker_log):                     # noqa: F811
    index = make_av()
    run_index(index, folder)
    asked = tmp_path / "질문.mp4"
    asked.write_text("---" + BLACK + "---산꼭대기 눈밭 스키장 사람---얼어붙은 폭포 절벽 길", encoding="utf-8")
    result = similar(index, asked)
    assert (result["status"], result["question"]) == ("ok", {"kind": "video", "scenes": 3, "speech": 0, "same_file": []})
    assert [hit["title"] for hit in result["scene_hits"]] == ["겨울산", "바다"] and result["speech_hits"] == []      # 도면은 나오지 않음
    first = result["scene_hits"][0]
    assert (first["kind"], first["format"], first["asked"], first["matched"]) == ("video", "mp4", 3, 3)
    pairs = {(span["asked_start_ms"], span["start_ms"], span["end_ms"]) for span in first["spans"]}
    assert pairs == {(0, 0, 20000), (20000, 20000, 40000), (40000, 40000, 60000)}
    assert_no_temp_left(worker_log)


# 같은 화면이 여러 번 나오면, 앞뒤 장면과 시간 간격이 맞는 때를 고름
def test_repeated_scene_uses_neighbors(make_av, folder, tmp_path):                   # noqa: F811
    logo = "회사 이름 제목 화면"
    (folder / "교육.mp4").write_text(f'---{logo}---지게차 안전 교육---{logo}---소화기 쓰는 방법---{logo}---사다리 오르는 방법', encoding="utf-8")
    index = make_av()
    run_index(index, folder)
    asked = tmp_path / "질문.mp4"
    asked.write_text(f'---{logo}---소화기 쓰는 방법 안내', encoding="utf-8")
    first = similar(index, asked)["scene_hits"][0]
    assert first["title"] == "교육"
    assert {(span["asked_start_ms"], span["start_ms"]) for span in first["spans"]} == {(0, 40000), (20000, 60000)}


def test_recording_by_speech(make_av, folder, tmp_path):
    index = make_av()
    run_index(index, folder)
    asked = tmp_path / "질문.mp3"
    asked.write_text("화장실 배관 누수 공사는 목요일 저녁에 합니다\n옥상 정원은 봄까지 닫아 두겠습니다", encoding="utf-8")
    result = similar(index, asked)
    assert result["question"]["kind"] == "audio" and result["question"]["scenes"] == 0 and result["question"]["speech"] >= 1
    assert result["scene_hits"] == [] and result["speech_hits"][0]["title"] == "회의"
    span = result["speech_hits"][0]["spans"][0]
    assert span["start_ms"] <= 51000 <= span["end_ms"]
    # 동영상의 말도 견줌
    asked.write_text("바다 축제 이야기를 시작하겠습니다", encoding="utf-8")
    assert similar(index, asked)["speech_hits"][0]["title"] == "바다"
    assert "바다" not in [hit["title"] for hit in similar(index, asked, kinds=["audio"])["speech_hits"]]
    assert len(similar(index, asked, top_k=1)["speech_hits"]) == 1


# 내용이 똑같은 파일은 이름 · 자리가 달라도 빼고 알림
def test_same_file_is_left_out(make_av, folder, tmp_path):
    index = make_av()
    run_index(index, folder)
    asked = tmp_path / "다른이름.mp4"
    asked.write_text(SEA, encoding="utf-8")
    result = similar(index, asked)
    assert result["question"]["same_file"] == ["바다"]
    assert "바다" not in [hit["title"] for hit in result["scene_hits"] + result["speech_hits"]] and result["scene_hits"][0]["title"] == "겨울산"


def test_hidden_files(make_av, folder, tmp_path):
    index = make_av()
    run_index(index, folder / "바다.mp4", groups=["보안"])
    run_index(index, folder / "겨울산.mp4", groups=["all"])
    result = similar(index, folder / "바다.mp4")
    assert result["question"]["same_file"] == [] and [hit["title"] for hit in result["scene_hits"]] == ["겨울산"]     # 똑같은 것이 있다는 것도 알리지 않음
    assert similar(index, folder / "겨울산.mp4", groups=["영업"])["scene_hits"] == []
    assert similar(index, folder / "겨울산.mp4", groups=["보안"])["scene_hits"][0]["title"] == "바다"


# 받아쓰기 · 매체 임베딩 서버 가운데 하나가 꺼지면 남은 쪽만
def test_one_server_down(make_av, folder, tmp_path, speech_server, media_server):    # noqa: F811
    index = make_av()
    run_index(index, folder)
    asked = tmp_path / "질문.mp4"
    asked.write_text("바다 축제 이야기를 시작하겠습니다---바닷가 노을 갈매기 떼", encoding="utf-8")
    speech_server.status = 500
    result = similar(index, asked)
    assert (result["status"], result["degraded"], result["speech_hits"]) == ("degraded", ["transcribe"], []) and result["scene_hits"][0]["title"] == "바다"
    speech_server.status = 200
    media_server.status = 500
    result = similar(index, asked)
    assert (result["degraded"], result["scene_hits"]) == (["media"], []) and result["speech_hits"][0]["title"] == "바다"


def test_bad_questions(make_av, folder, tmp_path):
    index = make_av()
    assert similar(index, folder / "바다.mp4")["scene_hits"] == []                    # 색인한 것이 없음
    run_index(index, folder)
    with pytest.raises(UniIndexError, match="파일 없음"):
        similar(index, folder / "없음.mp4")
    with pytest.raises(UniIndexError, match="지원하지 않는 형식"):
        similar(index, folder / "글.txt")
    with pytest.raises(UniIndexError, match="top_k"):
        similar(index, folder / "바다.mp4", top_k=0)
    broken = tmp_path / "깨짐.mp4"
    broken.write_text("die", encoding="utf-8")
    with pytest.raises(UniIndexError, match="도중에 끝남"):
        similar(index, broken)
