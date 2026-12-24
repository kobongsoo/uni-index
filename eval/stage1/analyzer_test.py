#----------------------------------------------------------------------
# 1단계 설계 시험 — DLL 전문 검색에 쓸 한국어 분석기 고르기
# - 실행 : deepagent/.venv/bin/python dump_mongo.py  →  eval/.venv/bin/python analyzer_test.py
# - 비교 : nori(지금 MongoDB) ↔ 부분단어(bge 토크나이저) ↔ 두 글자(bigram) ↔ kiwi
# - 같은 청크 · 같은 벡터를 쓰므로 차이는 전문 검색 분석기뿐이다
#----------------------------------------------------------------------
import json
import math
import re
import sys
from collections import Counter

import numpy as np
from kiwipiepy import Kiwi
from tokenizers import Tokenizer

sys.path.insert(0, "..")
from score import compare, first_rank, fuse, metrics, rerank_one      # 0단계 채점 함수를 그대로 씀

TOKENIZER = "/Volumes/데이터/project/deepagent/models/bge-m3-ko/tokenizer.json"
K1, B = 1.2, 0.75               # Lucene(MongoDB 전문 검색)의 기본값
KEPT_TAGS = ("NN", "NR", "VV", "VA", "SL", "SN", "XR")
g_tokenizer = Tokenizer.from_file(TOKENIZER)
g_tokenizer.no_truncation()
g_kiwi = Kiwi()


def subword(text:str)->list:
    return [token for token in g_tokenizer.encode(text.lower(), add_special_tokens=False).tokens if token != "▁"]


# 한글은 두 글자씩, 영문 · 숫자는 낱말째 ('경조금 50만원' → 경조 조금 50 만원)
def bigram(text:str)->list:
    terms:list = []
    for word in re.findall(r"[가-힣]+|[a-z]+|[0-9]+", text.lower()):
        if re.match(r"[가-힣]", word) and len(word) > 2:
            terms += [word[position:position + 2] for position in range(len(word) - 1)]
        else:
            terms.append(word)
    return terms


def kiwi(text:str)->list:
    return [token.form.lower() for token in g_kiwi.tokenize(text) if token.tag.startswith(KEPT_TAGS)]


# 칸(본문 · 제목)마다 BM25 를 내어 더함 (Lucene 의 여러 칸 검색과 같은 방식)
def text_rankings(analyze, chunks:list, questions:list)->list:
    fields:list = []
    for name in ["text", "doc_title"]:
        counts = [Counter(analyze(chunk[name])) for chunk in chunks]
        lengths = np.array([sum(count.values()) for count in counts], float)
        postings:dict = {}
        for row, count in enumerate(counts):
            for term, frequency in count.items():
                postings.setdefault(term, []).append((row, frequency))
        fields.append((postings, lengths, lengths.mean()))
    rankings:list = []
    for question in questions:
        scores = np.zeros(len(chunks))
        for postings, lengths, average in fields:
            for term, repeat in Counter(analyze(question)).items():
                rows = postings.get(term, [])
                idf = math.log(1 + (len(chunks) - len(rows) + 0.5) / (len(rows) + 0.5))
                for row, frequency in rows:
                    scores[row] += repeat * idf * frequency / (frequency + K1 * (1 - B + B * lengths[row] / average))
        order = np.argsort(-scores, kind="stable")[:30]
        rankings.append([chunks[row]["_id"] for row in order if scores[row] > 0])
    return rankings


def main():
    name = sys.argv[1]
    with open(f'data/{name}.json', encoding="utf-8") as f:
        dump = json.load(f)
    vectors:dict = {}
    for suffix in ["chunks", "queries"]:
        matrix = np.fromfile(f'data/{name}.{suffix}.f32', dtype=np.float32).reshape(-1, 1024)
        vectors[suffix] = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)       # 길이 1로
    chunks, queries = dump["chunks"], dump["queries"]
    questions = [query["question"] for query in queries]
    ids = [chunk["_id"] for chunk in chunks]
    order = np.argsort(-(vectors["queries"] @ vectors["chunks"].T), axis=1)[:, :30]
    vector_ranking = [[ids[position] for position in row] for row in order]
    chunks_by_id = {chunk["_id"]: [(chunk["text"], vector)] for chunk, vector in zip(chunks, vectors["chunks"])}

    text_by_name = {"nori": dump["nori"]}
    for label, analyze in [("subword", subword), ("bigram", bigram), ("kiwi", kiwi)]:
        text_by_name[label] = text_rankings(analyze, chunks, questions)
    golds = [query["gold"] for query in queries]
    from concurrent.futures import ThreadPoolExecutor
    results:dict = {}
    print(f'\n### {name} {len(queries)}문항 · 청크 {len(chunks)}\n| 분석기 | 전문만 MRR | R@5 | 합침 MRR | R@30 | 리랭크 MRR | R@5 |\n|---|--:|--:|--:|--:|--:|--:|')
    for label, ranking in text_by_name.items():
        fused = fuse(vector_ranking, ranking)
        jobs = [(question, vector, rows, chunks_by_id) for question, vector, rows in zip(questions, vectors["queries"], fused)]
        with ThreadPoolExecutor(4) as pool:
            reranked = list(pool.map(rerank_one, jobs))
        cells = []
        for rows in [ranking, fused, reranked]:
            ranks = [first_rank(row, gold) for row, gold in zip(rows, golds)]
            hit = np.array(ranks)
            results[(label, len(cells))] = metrics(ranks)["mrr"]
            limit = 30 if len(cells) == 1 else 5
            cells.append((metrics(ranks)["mrr"].mean(), ((hit > 0) & (hit <= limit)).mean()))
        print(f'| {label} | ' + " | ".join(f'{a:.3f} | {b:.3f}' for a, b in cells) + " |")
    for label in list(text_by_name)[1:]:
        for stage, stage_name in enumerate(["전문만", "합침", "리랭크"]):
            r = compare(results[(label, stage)], results[("nori", stage)])
            print(f'{label} − nori {stage_name}: {r["diff"]:+.3f} [{r["ci95"][0]:+.3f}, {r["ci95"][1]:+.3f}] {r["wins"]}:{r["losses"]}')


if __name__ == "__main__":
    main()
