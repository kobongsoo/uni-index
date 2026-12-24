#----------------------------------------------------------------------
# 검색 비교 — 같은 질문을 지금 방식(MongoDB)과 UNI-INDEX 에 물어 근거가 몇 번째로 나오는지 (SC-001 · SC-002)
# - 실행 : deepagent/.venv/bin/python compare_search.py v2   → runs/search_v2.json
#          ../.venv/bin/python compare_report.py v2           → 표 (numpy 가 있는 환경)
# - 근거로 치는 것 : 평가셋의 근거 문장(quote)이 들어 있는 같은 문서의 청크 (저장소마다 따로 찾음)
# - 두 쪽을 번갈아 물어 서버 상태가 한쪽에만 유리하지 않게 한다
#----------------------------------------------------------------------
import asyncio
import json
import os
import sys
import time
import unicodedata

from da_app.app import App
from da_app.config import load_config

from common import HERE
from dump_mongo import squeeze

EVALSETS = {"v2": "evalset_v2", "gov": "evalset_gov_v2"}
DBS = {"v2": "deepagent_uni_v2_tmp", "gov": "deepagent_uni_gov_tmp"}


def open_app(name:str, backend:str)->App:
    config = load_config()
    config["mongo"]["db"] = DBS[name]
    config["store"]["backend"] = backend
    if backend == "uni":
        config["store"]["uni"]["dir"] = os.path.join(HERE, "data")
        config["mongo"]["db"] = f'uni_{name}'
    return App(config=config, notify=print)


# 근거 문장 하나의 정답 청크들
def gold_chunks(texts_by_doc:dict, doc_id:str, quote:str)->list:
    found:list = []
    for chunk_id, text in texts_by_doc.get(doc_id, []):
        if quote != "" and quote in text:
            found.append(chunk_id)
    return found


async def main():
    name = sys.argv[1]
    if len(sys.argv) > 2:                       # 'same' 이면 청크 · 벡터가 같은 MongoDB 와 견줌 (copy_to_mongo.py)
        DBS[name] = f'deepagent_uni_{name}_{sys.argv[2]}'
    with open(f'/Volumes/데이터/project/dataset/eval/{EVALSETS[name]}.jsonl', encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    apps = {"mongo": open_app(name=name, backend="mongo"), "uni": open_app(name=name, backend="uni")}

    # 1) 저장소마다 청크 글 (빈칸 · 표 기호를 없앤 것)
    texts:dict = {"mongo": {}, "uni": {}}
    documents = await apps["mongo"].store.list_documents()
    for doc_id in documents:
        rows = await apps["mongo"].store.get_chunks(doc_id=doc_id)
        texts["mongo"][doc_id] = [(row.chunk_id, squeeze(row.text)) for row in rows]
    import sqlite3
    connection = sqlite3.connect(os.path.join(HERE, "data", f'uni_{name}.db'))
    for chunk_id, doc_id, text in connection.execute("SELECT chunk_id, doc_id, text FROM chunks ORDER BY id"):
        texts["uni"].setdefault(doc_id, []).append((chunk_id, squeeze(text)))
    id_by_file = {unicodedata.normalize("NFC", os.path.basename(row["path"])): doc_id for doc_id, row in documents.items()}

    # 2) 문항마다 번갈아 묻기
    rows:list = []
    for number, item in enumerate(items):
        golds:dict = {"mongo": [], "uni": []}
        for evidence in item.get("evidence") or []:
            doc_id = id_by_file.get(unicodedata.normalize("NFC", os.path.basename(evidence["doc_path"])), "")
            for side in golds:
                golds[side] += gold_chunks(texts_by_doc=texts[side], doc_id=doc_id, quote=squeeze(evidence["quote"]))
        if len(golds["mongo"]) == 0 or len(golds["uni"]) == 0:
            continue
        row = {"id": item["id"], "question": item["question"]}
        order = ["mongo", "uni"] if number % 2 == 0 else ["uni", "mongo"]
        for side in order:
            start_time = time.perf_counter()
            result = await apps[side].retriever.search(query=item["question"], top_k=30, groups=["all"])
            assert result.status == "ok", (side, result.status, result.error, result.degraded)
            ids = [hit.chunk_id for hit in result.hits]
            rank = next((position + 1 for position, chunk_id in enumerate(ids) if chunk_id in golds[side]), 0)
            row[side] = {"rank": rank, "ids": ids, "sec": time.perf_counter() - start_time, **result.timings_ms}
            # 3) 권한 : 볼 수 없는 그룹으로 물으면 아무것도 안 나와야 함 (SC-002)
            if side == "uni":
                hidden = await apps[side].retriever.search(query=item["question"], top_k=30, groups=["다른그룹"])
                row["leaked"] = len(hidden.hits)
        rows.append(row)
    os.makedirs("runs", exist_ok=True)
    with open(f'runs/search_{"_".join(sys.argv[1:])}.json', "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    for app in apps.values():
        await app.aclose()
    print(f'*{name}: 문항 {len(rows)}개, 권한 밖 결과 {sum(row["leaked"] for row in rows)}건')

asyncio.run(main())
