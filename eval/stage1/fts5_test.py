#----------------------------------------------------------------------
# 1단계 설계 시험 — SQLite FTS5 + 두 글자 조각이 nori 만큼 되는지
# - 실행 : eval/.venv/bin/python fts5_test.py v2
#----------------------------------------------------------------------
import json
import sqlite3
import sys

from analyzer_test import bigram
from score import compare, first_rank, metrics

name = sys.argv[1]
with open(f'data/{name}.json', encoding="utf-8") as f:
    dump = json.load(f)
db = sqlite3.connect(":memory:")
db.execute("CREATE VIRTUAL TABLE fts USING fts5(title, body, tokenize='unicode61 remove_diacritics 0', content='')")
for row, chunk in enumerate(dump["chunks"]):
    db.execute("INSERT INTO fts(rowid, title, body) VALUES (?,?,?)", (row + 1, " ".join(bigram(chunk["doc_title"])), " ".join(bigram(chunk["text"]))))
golds = [query["gold"] for query in dump["queries"]]
nori = metrics([first_rank(row, gold) for row, gold in zip(dump["nori"], golds)])["mrr"]
print(f'nori {nori.mean():.3f}')
for title_weight in [1.0, 0.5, 2.0]:
    ranks:list = []
    for query, gold in zip(dump["queries"], golds):
        terms = " OR ".join(f'"{term}"' for term in dict.fromkeys(bigram(query["question"])))
        rows = db.execute(f'SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, {title_weight}, 1.0), rowid LIMIT 30', (terms,)).fetchall()
        ranks.append(first_rank([dump["chunks"][row[0] - 1]["_id"] for row in rows], gold))
    value = metrics(ranks)["mrr"]
    result = compare(value, nori)
    print(f'fts5 제목 가중치 {title_weight}: {value.mean():.3f}  차이 {result["diff"]:+.3f} [{result["ci95"][0]:+.3f}, {result["ci95"][1]:+.3f}]')
