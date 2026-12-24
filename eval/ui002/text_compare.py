#----------------------------------------------------------------------
# SC-003 · SC-004 — 저장소만 바꿔 같은 문서 · 같은 벡터 · 같은 질문으로 근거 찾기 비교
# - 준비 : cache_server.py 를 띄움 (벡터 · 리랭커 점수를 고정)
# - 실행 : deepagent/.venv/bin/python text_compare.py run <저장소> <v2|gov>    → runs/text_<저장소>_<셋>.json
#          eval/.venv/bin/python text_compare.py report                       → 표
# - 근거로 치는 것 : 평가셋의 근거 문장이 들어 있는 같은 문서의 조각 (1단계와 같음)
#----------------------------------------------------------------------
import json
import os
import re
import sys
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
EVALSETS = {"v2": "evalset_v2", "gov": "evalset_gov_v2"}
NON_INFERIOR = -0.03            # 재기 전에 정함 : 차이의 95% 구간 아래 끝이 이보다 크면 '떨어지지 않음'


# 빈칸 · 표 기호를 없앤 글 (1단계 dump_mongo.squeeze 와 같음)
def squeeze(text:str)->str:
    return re.sub(r"[\s|#*>\-·ㆍ]", "", unicodedata.normalize("NFC", text))


def base_name(path:str)->str:
    return unicodedata.normalize("NFC", os.path.basename(path))


def run(store:str, name:str):
    from common import PROJECTS, SOURCES, open_index, store_options, text_options
    index = open_index(text_options(store_options(store, name)))

    # 1) 색인
    start_time = time.time()
    chunks = 0
    for source in SOURCES[name]:
        report = index.call("index", {"path": f'{PROJECTS}/{source}', "groups": ["all"]})
        assert report["stopped"] == "", report["stopped"]
        chunks += report["chunks"]
    index_sec = time.time() - start_time
    status = index.call("status")
    print(f'*{store} {name} 색인:{index_sec:.0f}초 문서:{status["documents"]} 조각:{status["chunks"]}', flush=True)

    # 2) 질문마다 앞 30개
    path_by_id = {document["doc_id"]: base_name(document["path"]) for document in index.call("list_documents")["documents"]}
    with open(f'/Volumes/데이터/project/dataset/eval/{EVALSETS[name]}.jsonl', encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    rows:list = []
    index.call("search", {"query": "준비", "groups": ["all"]})          # 메모리에 올리는 시간은 빼고 잼
    for item in items:
        evidence = [(base_name(one["doc_path"]), squeeze(one["quote"])) for one in item.get("evidence") or [] if squeeze(one["quote"])]
        if len(evidence) == 0:
            continue
        index.call("search", {"query": item["question"], "groups": ["all"], "top_k": 30})      # 임베딩 · 리랭커 답을 먼저 채워 둠
        start_time = time.perf_counter()
        found = index.call("search", {"query": item["question"], "groups": ["all"], "top_k": 30})
        elapsed = time.perf_counter() - start_time
        assert found["status"] == "ok", (found["status"], found["degraded"])
        rank = 0
        for position, hit in enumerate(found["hits"]):
            if any(path_by_id[hit["doc_id"]] == doc and quote in squeeze(hit["text"]) for doc, quote in evidence):
                rank = position + 1
                break
        hidden = index.call("search", {"query": item["question"], "groups": ["다른그룹"], "top_k": 30})
        rows.append({"id": item["id"], "rank": rank, "sec": elapsed, "timings": found["timings_ms"], "leaked": len(hidden["hits"]),
                     "keys": [f'{path_by_id[hit["doc_id"]]}:{hit["chunk_id"].rsplit(":", 1)[1]}' for hit in found["hits"]]})
    with open(f'{HERE}/runs/text_{store}_{name}.json', "w", encoding="utf-8") as f:
        json.dump({"index_sec": index_sec, "status": status, "rows": rows}, f, ensure_ascii=False)
    print(f'*{store} {name} 문항:{len(rows)} 권한 밖:{sum(row["leaked"] for row in rows)}', flush=True)
    index.close()


def report():
    import numpy as np
    sys.path.insert(0, f'{HERE}/..')
    from score import compare
    results:dict = {}
    for name in ["v2", "gov"]:
        for store in ["sqlite", "local", "mongo", "qdrant"]:
            path = f'{HERE}/runs/text_{store}_{name}.json'
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    results[(store, name)] = json.load(f)
    print("| 셋 | 저장소 | 문항 | R@5 | MRR | 앞 5개가 SQLite 와 같음 | 색인 | 찾기 중앙 · p90 | 권한 밖 |\n|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for (store, name), result in results.items():
        rows, base = result["rows"], results[("sqlite", name)]["rows"]
        assert [row["id"] for row in rows] == [row["id"] for row in base]
        rank = np.array([row["rank"] for row in rows])
        sec = np.array([row["sec"] for row in rows]) * 1000
        same = np.mean([len(set(a["keys"][:5]) & set(b["keys"][:5])) / 5 for a, b in zip(rows, base)])
        mrr = np.where(rank > 0, 1 / np.maximum(rank, 1), 0)
        print(f'| {name} | {store} | {len(rows)} | {((rank > 0) & (rank <= 5)).mean():.3f} | {mrr.mean():.3f} | {same:.3f} | {result["index_sec"]:.0f}초 | '
              f'{np.median(sec):.0f} · {np.percentile(sec, 90):.0f}ms | {sum(row["leaked"] for row in rows)} |')
    print("\n| 셋 | 비교 | 값 | 차이 | 95% 구간 | 이김:짐 | 판정 |\n|---|---|---|--:|---|--:|---|")
    for store in ["local", "mongo", "qdrant"]:
        for names in [["v2"], ["gov"], ["v2", "gov"]]:
            if any((store, name) not in results for name in names):
                continue
            for label in ["R@5", "MRR"]:
                values:list = []
                for side in [store, "sqlite"]:
                    rank = np.array([row["rank"] for name in names for row in results[(side, name)]["rows"]])
                    values.append(((rank > 0) & (rank <= 5)).astype(float) if label == "R@5" else np.where(rank > 0, 1 / np.maximum(rank, 1), 0))
                r = compare(values[0], values[1])
                verdict = "떨어지지 않음" if r["ci95"][0] > NON_INFERIOR else "미달"
                print(f'| {"+".join(names)} | {store} − sqlite | {label} | {r["diff"]:+.3f} | [{r["ci95"][0]:+.3f}, {r["ci95"][1]:+.3f}] | {r["wins"]}:{r["losses"]} | {verdict} |')


if __name__ == "__main__":
    os.makedirs(f'{HERE}/runs', exist_ok=True)
    report() if sys.argv[1] == "report" else run(store=sys.argv[2], name=sys.argv[3])
