#----------------------------------------------------------------------
# SC-002 — 저장 코드를 나누기 전 · 후 라이브러리가 같은 색인 파일에서 똑같은 결과를 내는지
# - 실행 : deepagent/.venv/bin/python same_as_before.py <옛 라이브러리>      (약 20초, cache_server.py 필요)
#----------------------------------------------------------------------
import json
import shutil
import sys

from common import HERE, LIBRARY, open_index, text_options

for name in ["v2", "gov"]:
    with open(f'{HERE}/../stage1/data/{name}.json', encoding="utf-8") as f:
        questions = [query["question"] for query in json.load(f)["queries"]]
    results:list = []
    for library in [sys.argv[1], LIBRARY]:
        path = f'{HERE}/data/before_{name}.db'
        shutil.copy(f'{HERE}/../stage1/data/uni_{name}.db', path)
        with open_index(text_options({"db": path}), library=library) as index:
            rows:list = []
            for question in questions:
                found = index.call("search", {"query": question, "groups": ["all"], "top_k": 30})
                assert found["status"] == "ok", found["degraded"]
                rows.append([(hit["chunk_id"], hit["score"]) for hit in found["hits"]])
            results.append((rows, index.call("status")))
    same = sum(before == after for before, after in zip(results[0][0], results[1][0]))
    print(f'*{name}: 문항 {len(questions)} 가운데 순서 · 점수가 모두 같은 것 {same}  판 {results[0][1]["version"]} → {results[1][1]["version"]}')
