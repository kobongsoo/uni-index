#----------------------------------------------------------------------
# 정한 문서 안에서만 찾기 · 한 동영상의 여러 장면 · 색인 중 하는 일 알리기 (0.6.0, deepagent DA-024)
# - 실행 : UNI_TEST_STORE=mongo python -m pytest bindings/python/tests/test_scope.py
#----------------------------------------------------------------------
import pytest

from stores import MONGO, NAME, STORE
from test_av import folder, make_av, speech_server                                  # noqa: F401 (pytest 가 씀)
from test_media import media_server, worker_log                                     # noqa: F401
from test_uni_index import make_index, run_index, server                            # noqa: F401
from uni_index import UniIndexError


def doc_ids(index)->dict:
    return {document["title"]: document["doc_id"] for document in index.call("list_documents")["documents"]}


def find(index, query:str, **options)->dict:
    return index.call("search", {"query": query, "groups": ["all"], **options})


def test_only_in_given_documents(make_av, folder):                                   # noqa: F811
    for number in range(12):                                                         # 같은 말을 한 다른 녹음이 앞자리를 차지함
        (folder / f'다른_{number}.mp3').write_text("\n".join(["배관 누수 공사 배관 누수 공사"] * 5), encoding="utf-8")
    index = make_av(search={"branch_limit": 5})
    run_index(index, folder)
    ids = doc_ids(index)
    assert "회의" not in [hit["title"] for hit in find(index, "배관 누수 공사", top_k=3)["hits"]]
    hits = find(index, "배관 누수 공사", top_k=3, doc_ids=[ids["회의"]], media_top_k=5)
    assert hits["hits"] and {hit["title"] for hit in hits["hits"]} == {"회의"} and hits["media_hits"] == []
    # 둘을 정하면 둘에서만
    titles = {hit["title"] for hit in find(index, "배관 누수 공사", top_k=20, doc_ids=[ids["회의"], ids["다른_1"]])["hits"]}
    assert titles == {"회의", "다른_1"}
    # 빈 목록은 '모두'가 아니라 '없음'
    for wanted in [[], ["d_없는번호"]]:
        empty = find(index, "배관 누수 공사", doc_ids=wanted, media_top_k=5)
        assert (empty["hits"], empty["media_hits"], empty["model_hits"]) == ([], [], [])


def test_doc_ids_do_not_open_hidden_documents(make_av, folder):                      # noqa: F811
    index = make_av()
    run_index(index, folder / "회의.mp3", groups=["보안"])
    run_index(index, folder / "행사.mp4", groups=["보안"])
    ids = list(doc_ids(index).values())
    hidden = find(index, "배관 누수 공사 바다 축제", doc_ids=ids, media_top_k=5)
    assert (hidden["hits"], hidden["media_hits"]) == ([], [])
    assert index.call("search", {"query": "배관 누수 공사", "groups": ["보안"], "doc_ids": ids})["hits"]


def test_many_scenes_of_one_video(make_av, folder):                                  # noqa: F811
    (folder / "산.mp4").write_text("산 이야기---산꼭대기 눈밭 스키장---산꼭대기 눈밭 스키장 야간---바닷가 노을", encoding="utf-8")
    index = make_av()
    run_index(index, folder)
    query = "산꼭대기 눈밭 스키장"
    one = find(index, query, media_top_k=5, kinds=["video"])["media_hits"]
    assert sorted(hit["title"] for hit in one) == ["산", "행사"]                        # 기본은 문서마다 하나
    wanted = [doc_ids(index)["산"]]
    many = find(index, query, media_top_k=5, media_per_doc=5, doc_ids=wanted)["media_hits"]
    assert {hit["title"] for hit in many} == {"산"} and len(many) == 3 and len({hit["start_ms"] for hit in many}) == 3
    assert [hit["score"] for hit in many] == sorted([hit["score"] for hit in many], reverse=True)
    two = find(index, query, media_top_k=5, media_per_doc=2, kinds=["video"])["media_hits"]
    assert sorted(hit["title"] for hit in two) == ["산", "산", "행사", "행사"]


def test_title_and_steps(make_av, folder):                                           # noqa: F811
    index = make_av()
    lines:list = []
    request = {"path": str(folder / "회의.mp3"), "groups": ["all"], "title": "주간 회의", "show_steps": True}
    report = index.call("index", request, on_progress=lambda line: lines.append(line))
    assert (report["added"], report["titles"]) == (1, ["주간 회의"])
    assert any("받아쓰기" in line for line in lines) and lines[-1].startswith("1/1")
    assert index.call("index", request)["skipped"] == 1
    assert find(index, "배관 누수 공사")["hits"][0]["title"] == "주간 회의"
    # 안 켜면 파일마다 한 줄 그대로
    lines.clear()
    index.call("index", {"path": str(folder), "groups": ["all"]}, on_progress=lambda line: lines.append(line))
    assert len(lines) == 3
    with pytest.raises(UniIndexError, match="파일 하나"):
        index.call("index", {"path": str(folder), "groups": ["all"], "title": "제목"})


# 0.5.0 이 만든 MongoDB 검색 색인에는 문서 번호 칸이 없음 => 열 때 고쳐 쓰고, 문서는 다시 색인하지 않음
@pytest.mark.skipif(STORE != "mongo", reason="MongoDB 서버 검색만")
def test_old_mongo_search_index_is_upgraded(make_av, folder):                        # noqa: F811
    import time
    import pymongo
    run_index(make_av(), folder)
    with pymongo.MongoClient(MONGO) as client:
        for name in ["chunks", "media"]:
            rows = client[NAME][name]
            for index in list(rows.list_search_indexes()):
                old = index["latestDefinition"]
                if "mappings" in old:
                    del old["mappings"]["fields"]["doc_id"]
                else:
                    old["fields"] = [field for field in old["fields"] if field["path"] != "doc_id"]
                rows.update_search_index(index["name"], old)
        time.sleep(3)
    index = make_av()
    ids = doc_ids(index)
    found = find(index, "산꼭대기 눈밭 스키장", doc_ids=[ids["행사"]], media_top_k=5, media_per_doc=5)
    assert {hit["title"] for hit in found["hits"]} == {"행사"} and len(found["media_hits"]) == 2
    assert run_index(index, folder)["skipped"] == 3


# 허락한 폴더 안에 밖을 가리키는 바로가기가 있어도 딸려 들어오지 않게
def test_skip_links(make_av, folder, tmp_path):                                      # noqa: F811
    outside = tmp_path / "밖.mp3"
    outside.write_text("밖에 있는 녹음입니다 배관 이야기", encoding="utf-8")
    try:
        (folder / "링크.mp3").symlink_to(outside)
    except OSError:
        pytest.skip("바로가기를 만들 수 없는 컴퓨터")
    index = make_av()
    assert len(index.call("scan", {"path": str(folder)})["files"]) == 4                # 기본은 지금까지와 같음
    assert len(index.call("scan", {"path": str(folder), "skip_links": True})["files"]) == 3
    assert run_index(index, folder, skip_links=True)["total"] == 3
