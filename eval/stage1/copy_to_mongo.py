#----------------------------------------------------------------------
# UNI-INDEX 의 청크 · 벡터를 그대로 임시 MongoDB 에 넣기 => 검색 엔진의 차이만 보려고
# - 실행 : deepagent/.venv/bin/python copy_to_mongo.py v2    (DB: deepagent_uni_v2_same, 비교가 끝나면 지움)
#----------------------------------------------------------------------
import asyncio
import json
import os
import sqlite3
import sys
from array import array

from da_adapters import MongoDocStore

from common import HERE


async def main():
    name = sys.argv[1]
    uni = sqlite3.connect(os.path.join(HERE, "data", f'uni_{name}.db'))
    store = MongoDocStore(uri="mongodb://127.0.0.1:27017/?directConnection=true", db=f'deepagent_uni_{name}_same')
    await store.ensure_schema(dim=1024)
    last:tuple = ()
    for doc_id, title, path in uni.execute("SELECT doc_id, title, path FROM documents").fetchall():
        chunks:list = []
        rows = uni.execute("SELECT chunk_id, no, section_id, path, page_from, page_to, tokens, text, body_hash, vector FROM chunks WHERE doc_id = ? ORDER BY no", (doc_id,))
        for chunk_id, no, section_id, section_path, page_from, page_to, tokens, text, body_hash, vector in rows:
            values = array("f")
            values.frombytes(vector)
            chunks.append({"_id": chunk_id, "doc_id": doc_id, "doc_title": title, "no": no, "section_id": section_id,
                           "path": json.loads(section_path), "page_from": page_from, "page_to": page_to, "tokens": tokens,
                           "text": text, "body_hash": body_hash, "acl_groups": ["all"], "rev": "copy", "embedding": values.tolist()})
        document = {"_id": doc_id, "title": title, "path": path, "format": "", "status": "ok", "error": None, "content_hash": "x",
                    "index_hash": "x", "acl_groups": ["all"], "chunks": len(chunks), "warnings": []}
        await store.replace_document(document=document, chunks=chunks, markdown="")
        last = (doc_id, len(chunks), chunks[0]["embedding"])
    found = await store.wait_searchable(doc_id=last[0], rev="copy", chunk_count=last[1], vector=last[2], timeout_sec=120)
    print(f'*{name}: 넣음 · 검색됨 {found}')
    await store.aclose()

asyncio.run(main())
