#----------------------------------------------------------------------
# 1단계 설계 시험 — MongoDB 색인에서 청크 · 벡터와 nori 전문 검색 순위를 꺼냄 (읽기만 함)
# - 실행 : deepagent/.venv/bin/python dump_mongo.py <DB 이름> <평가셋.jsonl> <출력 이름>
# - 정답 청크 : 평가셋의 근거 문장(quote)이 들어 있는 같은 문서의 청크
#----------------------------------------------------------------------
import asyncio
import json
import os
import re
import sys
import unicodedata
import urllib.request
from array import array

from da_adapters import MongoDocStore


# 빈칸 · 표 기호 차이를 없앤 글
def squeeze(text:str)->str:
    return re.sub(r"[\s|#*>\-·ㆍ]", "", unicodedata.normalize("NFC", text))


def embed(texts:list)->list:
    body = json.dumps({"model": "bge-m3-ko", "input": texts}).encode()
    request = urllib.request.Request(os.environ.get("UNI_EMBED_URL", "http://127.0.0.1:18002/v1/embeddings"), data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return [row["embedding"] for row in sorted(json.load(response)["data"], key=lambda row: row["index"])]


async def main():
    db_name, evalset, name = sys.argv[1:4]
    store = MongoDocStore(uri="mongodb://127.0.0.1:27017/?directConnection=true", db=db_name)
    documents = await store.list_documents()
    chunks:list = []
    vectors:list = []
    async for row in store.db["chunks"].find({}).sort([("doc_id", 1), ("no", 1)]):
        vectors.append(row["embedding"])
        chunks.append({"_id": row["_id"], "doc_id": row["doc_id"], "doc_title": row["doc_title"], "text": row["text"]})
    id_by_file = {unicodedata.normalize("NFC", os.path.basename(document["path"])): doc_id for doc_id, document in documents.items()}
    queries:list = []
    missing:int = 0
    with open(evalset, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for row in rows:
        gold:list = []
        for evidence in row.get("evidence") or []:
            doc_id = id_by_file.get(unicodedata.normalize("NFC", os.path.basename(evidence["doc_path"])))
            quote = squeeze(evidence["quote"])
            for chunk in chunks:
                if chunk["doc_id"] == doc_id and quote != "" and quote in squeeze(chunk["text"]):
                    gold.append(chunk["_id"])
        if len(gold) == 0:
            missing += 1
            continue
        queries.append({"id": row["id"], "question": row["question"], "gold": gold})
    print(f'*문항 {len(rows)} → 쓸 수 있는 것 {len(queries)} (정답 청크를 못 찾음 · 답 없는 문항 {missing})')
    nori = [[hit.chunk_id for hit in await store.text_search(query=query["question"], allowed=["all"], limit=30)] for query in queries]
    query_vectors:list = []
    for start in range(0, len(queries), 32):
        query_vectors += embed([query["question"] for query in queries[start:start + 32]])
    os.makedirs("data", exist_ok=True)
    with open(f'data/{name}.json', "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "queries": queries, "nori": nori}, f, ensure_ascii=False)
    # 벡터는 float32 그대로 이어 붙여 저장 (deepagent 환경에 numpy 가 없음)
    for suffix, rows in [("chunks", vectors), ("queries", query_vectors)]:
        with open(f'data/{name}.{suffix}.f32', "wb") as f:
            for row in rows:
                array("f", row).tofile(f)
    await store.aclose()

if __name__ == "__main__":
    asyncio.run(main())
