#----------------------------------------------------------------------
# 놓치는 까닭 가르기 — 같은 조각에 '받아쓴 글' 대신 '실제로 말한 글'을 넣으면 몇 개를 찾는지
# - 실행 : ../.venv/bin/python cause.py     (measure.py 다음, 사내 임베딩 · 리랭커 필요)
# - 순위 : 라이브러리와 같게 (리랭커 순위 + 벡터 순위). 키워드 후보 고르기는 뺌 => 라이브러리 값과 조금 다를 수 있음
#----------------------------------------------------------------------
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from measure import HERE, covers, interval
from tune import EMBED, RERANK, post


def embed(texts:list):
    rows = [row["embedding"] for first in range(0, len(texts), 32) for row in post(EMBED, {"model": "bge-m3-ko", "input": texts[first:first + 32]})["data"]]
    matrix = np.array(rows)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def order_of(scores):
    ranks = np.empty(len(scores))
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return ranks


def find(chunks:list, texts:list, questions:list):
    vector_scores = embed([item["question"] for item in questions]) @ embed(texts).T

    def rank(number):
        item = questions[number]
        scores = np.zeros(len(texts))
        for row in post(RERANK, {"model": "bge-reranker-v2-m3-ko", "query": item["question"], "documents": texts})["results"]:
            scores[row["index"]] = row["relevance_score"]
        fused = 1 / (60 + order_of(vector_scores[number])) + 1 / (60 + order_of(scores))
        for position, index in enumerate(np.argsort(-fused, kind="stable"), start=1):
            if chunks[index]["title"] == item["doc"] and covers(chunks[index], item["start_ms"], item["end_ms"]):
                return position
        return 999
    with ThreadPoolExecutor(6) as pool:
        return np.array(list(pool.map(rank, range(len(questions)))))


def main():
    with open(f'{HERE}/data/truth.json', encoding="utf-8") as f:
        utterances = json.load(f)["utterances"]
    questions = [item for item in utterances if item["question"] != ""]
    db = sqlite3.connect(f'{HERE}/data/long.db')
    chunks = [dict(zip(["title", "text", "start_ms", "end_ms"], row)) for row in
              db.execute("SELECT d.title, c.text, c.start_ms, c.end_ms FROM chunks c JOIN documents d USING(doc_id) ORDER BY c.id")]
    heard = [chunk["text"] for chunk in chunks]
    spoken:list = []
    for chunk in chunks:
        lines = [item["text"] for item in utterances if item["doc"] == chunk["title"] and covers(chunk, item["start_ms"], item["end_ms"])]
        spoken.append(f'[{chunk["title"]}]\n{" ".join(lines)}' if len(lines) > 0 else chunk["text"])
    fresh = np.array([int(item["doc"].split("_")[1]) >= 9 for item in questions])
    result = {name: find(chunks, texts, questions) <= 3 for name, texts in [("받아쓴 글", heard), ("말한 글", spoken)]}
    for name, hits in result.items():
        print(f'{name}: 전체 {interval(hits)} · 녹음 9 ~ 16 {interval(hits[fresh])}')
    print(f'차이(말한 글 - 받아쓴 글): {interval(result["말한 글"].astype(float) - result["받아쓴 글"])}')


if __name__ == "__main__":
    main()
