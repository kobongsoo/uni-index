#----------------------------------------------------------------------
# 두 저장소의 문서 · 청크가 같은지 견주기
# - 실행 : deepagent/.venv/bin/python check_same.py v2
#----------------------------------------------------------------------
import os
import sqlite3
import sys

from pymongo import MongoClient

from common import HERE, MONGO_DBS

name = sys.argv[1]
mongo = MongoClient("mongodb://127.0.0.1:27017/?directConnection=true")[MONGO_DBS[name]]
uni = sqlite3.connect(os.path.join(HERE, "data", f'uni_{name}.db'))
mongo_docs = {row["_id"]: row for row in mongo.documents.find({})}
uni_docs = {row[0]: row for row in uni.execute("SELECT doc_id, title, content_hash, chunks, path FROM documents")}
print(f'*문서 수:mongo {len(mongo_docs)} · uni {len(uni_docs)} · 같은 id {len(set(mongo_docs) & set(uni_docs))}')
different = 0
for doc_id in sorted(set(mongo_docs) | set(uni_docs)):
    old, new = mongo_docs.get(doc_id), uni_docs.get(doc_id)
    if old is None or new is None:
        print(f'  한쪽에만 있음:{doc_id} {(old or {}).get("path") or new[4]}')
        continue
    old_texts = [row["text"] for row in mongo.chunks.find({"doc_id": doc_id}).sort("no", 1)]
    new_texts = [row[0] for row in uni.execute("SELECT text FROM chunks WHERE doc_id = ? ORDER BY no", (doc_id,))]
    if old_texts != new_texts:
        different += 1
        print(f'  다름:{new[1][:40]} mongo {len(old_texts)} · uni {len(new_texts)} · 파일 같음 {old["content_hash"] == new[2]} · mongo 색인 {old.get("indexed_at")}')
print(f'*청크가 다른 문서:{different}')
