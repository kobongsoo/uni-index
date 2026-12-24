#----------------------------------------------------------------------
# 0단계 검증 — 조건별 순위를 내고 채점 · 비교
# - 설치 : pip install numpy rank-bm25 kiwipiepy
# - 실행 : eval/.venv/bin/python score.py
# - 출력 : eval/runs/stage0.json (질문마다 순위) · stage0.md (표)
# - 조건 : specs/UI-001-uni-index/spec.md 5절. 상수는 결과를 보기 전에 정한 값이며 고치지 않는다
#----------------------------------------------------------------------
import json
import math
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from kiwipiepy import Kiwi              # pip install kiwipiepy (한국어 형태소 분석)
from rank_bm25 import BM25Okapi         # pip install rank-bm25

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = f'{EVAL_DIR}/data'
RERANK_URL = os.environ.get("UNI_RERANK_URL", "http://127.0.0.1:18003/v1/rerank")
RRF_K = 60                      # 순위 합치기 상수 (deepagent 와 같음)
BRANCH_LIMIT = 30               # 갈래마다 가져올 수 (deepagent 와 같음)
RERANK_CHUNKS = 3               # 문서 하나에서 리랭커에 보일 조각 수 => 가장 높은 점수를 씀
BOOTSTRAP = 10000
MODELS = ["gemma", "wemm"]
# 색인에 쓸 형태소 : 체언 · 용언 · 외국어 · 숫자 · 어근
KEPT_TAGS = ("NN", "NR", "VV", "VA", "SL", "SN", "XR")
g_kiwi = Kiwi()


def read_jsonl(path:str)->list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_vectors(name:str)->tuple:
    data = np.load(f'{DATA_DIR}/vec/{name}.npz')
    return data["ids"], data["vectors"]


# 형태소로 나누기 ('도면을 찾아' → ['도면', '찾'])
def tokenize_all(texts:list)->list:
    results:list = []
    for tokens in g_kiwi.tokenize(texts):
        results.append([token.form.lower() for token in tokens if token.tag.startswith(KEPT_TAGS)])
    return results


#------------------------------------------------------------------
# 벡터 순위 => 문서 점수 = 그 문서의 벡터들 중 가장 높은 유사도
# -out: rankings:list = 질문마다 문서 id 목록 (앞 30개)
#------------------------------------------------------------------
def vector_rankings(query_vectors, ids, vectors)->list:
    unique_ids, inverse = np.unique(ids, return_inverse=True)
    similarities = query_vectors @ vectors.T
    rankings:list = []
    for row in similarities:
        best = np.full(len(unique_ids), -9.0)
        np.maximum.at(best, inverse, row)
        order = np.argsort(-best, kind="stable")[:BRANCH_LIMIT]
        rankings.append([str(unique_ids[position]) for position in order])
    return rankings


def bm25_rankings(questions:list, rows:list)->list:
    rows = [row for row in rows if row["text"].strip() != ""]
    engine = BM25Okapi([tokens or ["-"] for tokens in tokenize_all([row["text"] for row in rows])])
    rankings:list = []
    for tokens in tokenize_all(questions):
        scores = engine.get_scores(tokens)
        order = np.argsort(-scores, kind="stable")[:BRANCH_LIMIT]
        rankings.append([rows[position]["id"] for position in order if scores[position] > 0])    # 맞는 낱말이 없으면 뺌
    return rankings


# 순위 합치기 (RRF)
def fuse(*branches)->list:
    fused:list = []
    for lists in zip(*branches):
        scores:dict = {}
        for ranking in lists:
            for rank, doc_id in enumerate(ranking):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
        fused.append(sorted(scores, key=lambda doc_id: -scores[doc_id])[:BRANCH_LIMIT])
    return fused


#------------------------------------------------------------------
# 리랭커로 다시 정렬 (질문 하나)
# -in : job = (질문, 질문 벡터, 문서 id 목록, {문서 id: [(조각 글, 조각 벡터)]})
#------------------------------------------------------------------
def rerank_one(job:tuple)->list:
    question, query_vector, ranking, chunks_by_doc = job
    documents:list = []
    owners:list = []
    for doc_id in ranking:
        chunks = chunks_by_doc.get(doc_id, [])
        ordered = sorted(chunks, key=lambda chunk: -float(query_vector @ chunk[1]))
        for text, _ in ordered[:RERANK_CHUNKS]:
            documents.append(text)
            owners.append(doc_id)
    if len(documents) == 0:
        return ranking
    body = json.dumps({"model": "bge-reranker-v2-m3-ko", "query": question, "documents": documents}).encode("utf-8")
    request = urllib.request.Request(RERANK_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        results = json.load(response)["results"]
    best:dict = {}
    for result in results:
        owner = owners[result["index"]]
        best[owner] = max(best.get(owner, -99.0), result["relevance_score"])
    return sorted(ranking, key=lambda doc_id: -best.get(doc_id, -99.0))


#------------------------------------------------------------------
# 채점 => 정답이 여럿이면 가장 먼저 나온 것으로
#------------------------------------------------------------------
def first_rank(ranking:list, gold:list)->int:
    for position, doc_id in enumerate(ranking):
        if doc_id in gold:
            return position + 1
    return 0


def metrics(ranks:list)->dict:
    ranks = np.array(ranks)
    hit = ranks > 0
    reciprocal = np.where(hit & (ranks <= 10), 1.0 / np.maximum(ranks, 1), 0.0)
    return {"mrr": reciprocal, "r1": (hit & (ranks <= 1)).astype(float), "r3": (hit & (ranks <= 3)).astype(float)}


#------------------------------------------------------------------
# 짝지은 비교 => 차이 · 95% · 97.5% 구간 · 부호 검정 p
#------------------------------------------------------------------
def compare(new, old)->dict:
    difference = new - old
    random = np.random.default_rng(20261224)
    samples = random.integers(0, len(difference), (BOOTSTRAP, len(difference)))
    means = difference[samples].mean(axis=1)
    wins = int((difference > 1e-9).sum())
    losses = int((difference < -1e-9).sum())
    total = wins + losses
    tail = sum(math.comb(total, k) for k in range(min(wins, losses) + 1)) / 2 ** total if total > 0 else 1.0
    return {"diff": float(difference.mean()), "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
            "ci975": np.percentile(means, [1.25, 98.75]).tolist(), "p": min(1.0, 2 * tail), "wins": wins, "losses": losses}


def run_set(name:str, rows:list, queries:list)->dict:
    media_part = "kopub_img" if name == "kopub" else "media"
    questions = [query["question"] for query in queries]
    wanted = [query["qid"] for query in queries]

    # 질문 벡터를 질문 순서대로
    def query_matrix(model:str):
        ids, vectors = load_vectors(f'{model}_queries')
        position_by_id = {str(qid): position for position, qid in enumerate(ids)}
        return vectors[[position_by_id[qid] for qid in wanted]]

    # 1) 글 갈래
    bge_queries = query_matrix("bge")
    chunk_ids, chunk_vectors = load_vectors(f'bge_{name}_text')
    bge = vector_rankings(bge_queries, chunk_ids, chunk_vectors)
    bm25 = bm25_rankings(questions, rows)
    systems = {"bge 벡터": bge, "BM25": bm25, "T": fuse(bge, bm25)}

    # 2) 리랭커
    chunks_by_doc:dict = {}
    for chunk, vector in zip(read_jsonl(f'{DATA_DIR}/{name}_text_chunks.jsonl'), chunk_vectors):
        chunks_by_doc.setdefault(chunk["id"], []).append((chunk["text"], vector))
    jobs = [(question, vector, ranking, chunks_by_doc) for question, vector, ranking in zip(questions, bge_queries, systems["T"])]
    with ThreadPoolExecutor(4) as pool:
        systems["TR"] = list(pool.map(rerank_one, jobs))

    # 3) 매체 벡터와 합치기, 모델 하나로 글까지 (O)
    for model in MODELS:
        if not os.path.exists(f'{DATA_DIR}/vec/{model}_{media_part}.npz'):
            continue
        model_queries = query_matrix(model)
        media = vector_rankings(model_queries, *load_vectors(f'{model}_{media_part}'))
        systems[f'M {model}'] = media
        systems[f'T+M {model}'] = fuse(systems["T"], media)
        systems[f'TR+M {model}'] = fuse(systems["TR"], media)
        systems[f'O {model}'] = vector_rankings(model_queries, *load_vectors(f'{model}_{name}_text'))
    ranks:dict = {}
    for system, rankings in systems.items():
        ranks[system] = [first_rank(ranking, query["gold"]) for ranking, query in zip(rankings, queries)]
    return ranks


def main():
    all_queries = read_jsonl(f'{DATA_DIR}/queries.jsonl')
    rows_by_set = {"kopub": read_jsonl(f'{DATA_DIR}/kopub/pages.jsonl'), "media": read_jsonl(f'{DATA_DIR}/media.jsonl')}
    output:dict = {}
    lines:list = []
    for name, rows in rows_by_set.items():
        queries = [query for query in all_queries if query["set"] == name]
        ranks = run_set(name=name, rows=rows, queries=queries)
        output[name] = {"qids": [query["qid"] for query in queries], "ranks": ranks}
        types = ["전체"] + sorted(set(query["type"] for query in queries))
        for query_type in types:
            kept = [position for position, query in enumerate(queries) if query_type in ["전체", query["type"]]]
            scores = {system: metrics([values[position] for position in kept]) for system, values in ranks.items()}
            lines += [f'\n### {name} · {query_type} ({len(kept)}문항)\n', "| 조건 | MRR@10 | R@1 | R@3 |", "|---|---:|---:|---:|"]
            for system, value in scores.items():
                lines.append(f'| {system} | {value["mrr"].mean():.3f} | {value["r1"].mean():.3f} | {value["r3"].mean():.3f} |')
            lines += ["\n| 비교 (MRR@10) | 차이 | 95% 구간 | 97.5% 구간 | 이김:짐 | 부호 p |", "|---|---:|---|---|---|---:|"]
            for model in MODELS:
                for new, old in [(f'T+M {model}', "T"), (f'TR+M {model}', "TR"), (f'O {model}', "bge 벡터")]:
                    if new not in scores:
                        continue
                    result = compare(scores[new]["mrr"], scores[old]["mrr"])
                    lines.append(f'| {new} − {old} | {result["diff"]:+.3f} | [{result["ci95"][0]:+.3f}, {result["ci95"][1]:+.3f}] | '
                                 f'[{result["ci975"][0]:+.3f}, {result["ci975"][1]:+.3f}] | {result["wins"]}:{result["losses"]} | {result["p"]:.3f} |')
    os.makedirs(f'{EVAL_DIR}/runs', exist_ok=True)
    with open(f'{EVAL_DIR}/runs/stage0.json', "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    with open(f'{EVAL_DIR}/runs/stage0.md', "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
