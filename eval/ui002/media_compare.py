#----------------------------------------------------------------------
# SC-009 — 저장소만 바꿔 도면 · 사진 · 장면 · 3D 를 그림(파일)으로 찾기 비교
# - 준비 : 2 · 4단계 자료(../stage2/data · ../stage4/data), server/media_embed_server.py 를 8091 에, cache_server.py 와 cache_server.py media
# - 실행 : ../.venv/bin/python media_compare.py run <저장소>     → runs/media_<저장소>.json
#          ../.venv/bin/python media_compare.py report           → 표
# - 대상 · 질문 · 짝은 4단계 측정과 같음 (도면 48 · 그림 252 · 3D 36, 짝 A ~ E · G ~ K)
#----------------------------------------------------------------------
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE2, STAGE4 = f'{HERE}/../stage2', f'{HERE}/../stage4'
TOP_K = 20
NON_INFERIOR, FLOOR = -0.03, 0.80           # 재기 전에 정함


def load_module(name:str, path:str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(store:str):
    sys.path[:0] = [STAGE2, f'{HERE}/..', f'{HERE}/../../bindings/python']
    stage4 = load_module("stage4_measure", f'{STAGE4}/engine_measure.py')
    from common import open_index, store_options
    with open(f'{STAGE4}/data/parts.json', encoding="utf-8") as f:
        parts = list(json.load(f))

    # 1) 대상 파일 모으기 (3D 부품은 글 대신 진짜 3D 파일)
    docs = f'{HERE}/data/media_docs'
    if not os.path.isdir(docs):
        os.makedirs(docs)
        for folder in [f'{STAGE2}/data/engine_docs', f'{STAGE4}/data/docs']:
            for name in os.listdir(folder):
                title = os.path.splitext(name)[0]
                if not (title.endswith("__글") and title.split("__")[0] in parts):
                    shutil.copyfile(f'{folder}/{name}', f'{docs}/{name}')

    # 2) 색인
    options = json.loads(json.dumps(stage4.OPTIONS))
    options.pop("db")
    options.update(store_options(store, "media"))
    options["embed"]["url"], options["rerank"]["url"] = "http://127.0.0.1:8098/embed", "http://127.0.0.1:8098/rerank"
    options["media"]["embed"]["url"] = "http://127.0.0.1:8099/embed"
    worker = options["media"]["worker"]
    os.makedirs(f'{HERE}/data/worker_cache', exist_ok=True)
    worker["command"] = [worker["command"][0], f'{HERE}/cached_worker.py', f'{HERE}/data/worker_cache', *worker["command"][1:]]
    worker["timeout_sec"] = 120
    index = open_index(options)
    report = index.call("index", {"path": docs, "groups": ["all"]})
    print(f'*{store}', {key: report[key] for key in ["total", "added", "chunks", "images", "stopped", "elapsed_sec"]}, len(report["failed"]), flush=True)

    # 3) 파일로 찾기 (하나씩 => 시간도 잼)
    files = {name.split(".")[0]: f'{STAGE4}/data/docs/{name}' for name in os.listdir(f'{STAGE4}/data/docs')}
    rows:list = []
    for query in stage4.make_queries(parts, files):
        found = index.call("search_by_file", {"path": query["path"], "groups": ["all"], "top_k": TOP_K})
        assert found["status"] == "ok", found["status"]
        hits = found["model_hits" if query["pair"] in "GHI" else "hits"]
        titles = [stage4.doc_id_of(hit["title"]) for hit in hits]
        rank = min(stage4.rank_of(titles, query["gold"]), 999)
        hidden = index.call("search_by_file", {"path": query["path"], "groups": ["다른그룹"], "top_k": TOP_K}) if len(rows) % 10 == 0 else {}
        rows.append({"qid": query["qid"], "pair": query["pair"], "rank": rank, "titles": [hit["title"] for hit in hits],
                     "timings": found["timings_ms"], "leaked": len(hidden.get("hits", [])) + len(hidden.get("model_hits", []))})
    with open(f'{HERE}/runs/media_{store}.json', "w", encoding="utf-8") as f:
        json.dump({"index": report, "rows": rows}, f, ensure_ascii=False)
    print(f'*{store} 질문:{len(rows)} 시간 칸:{rows[0]["timings"]}', flush=True)
    index.close()


def report():
    sys.path.insert(0, f'{HERE}/..')
    from score import compare
    results:dict = {}
    for store in ["sqlite", "local", "mongo", "qdrant"]:
        with open(f'{HERE}/runs/media_{store}.json', encoding="utf-8") as f:
            results[store] = json.load(f)
    pairs = sorted({row["pair"] for row in results["sqlite"]["rows"]})
    print("| 저장소 | " + " | ".join(pairs) + " | 모두 | 앞 3개 순서가 같음 | 권한 밖 |\n|---|" + "--:|" * (len(pairs) + 3))
    base = results["sqlite"]["rows"]
    for store, result in results.items():
        rows = result["rows"]
        assert [row["qid"] for row in rows] == [row["qid"] for row in base]
        cells = [np.mean([row["rank"] <= 3 for row in rows if row["pair"] == pair]) for pair in pairs]
        same = np.mean([a["titles"][:3] == b["titles"][:3] for a, b in zip(rows, base)])
        print(f'| {store} | ' + " | ".join(f'{cell:.3f}' for cell in cells) + f' | {np.mean([row["rank"] <= 3 for row in rows]):.3f} | {same:.3f} | {sum(row["leaked"] for row in rows)} |')
    print(f'\n질문 {len(base)}개 (' + " · ".join(f'{pair} {sum(row["pair"] == pair for row in base)}' for pair in pairs) + ")")
    print("\n| 비교 (모두, R@3) | 차이 | 95% 구간 | 이김:짐 | 판정 |\n|---|--:|---|--:|---|")
    for store in ["local", "mongo", "qdrant"]:
        r = compare(np.array([float(row["rank"] <= 3) for row in results[store]["rows"]]), np.array([float(row["rank"] <= 3) for row in base]))
        print(f'| {store} − sqlite | {r["diff"]:+.3f} | [{r["ci95"][0]:+.3f}, {r["ci95"][1]:+.3f}] | {r["wins"]}:{r["losses"]} | {"떨어지지 않음" if r["ci95"][0] > NON_INFERIOR else "미달"} |')


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(store=sys.argv[2])
