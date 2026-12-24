#----------------------------------------------------------------------
# 2단계 구현 전 시험 — 그림으로 찾기(T202) · 따로 보여 주기(T203) 재기
# - 실행 : ../.venv/bin/python measure.py
# - 출력 : runs/t202.json · 화면의 표
# - 기준 : specs/UI-001-uni-index/spec.md 5-2절 (결과를 보기 전에 정함)
#----------------------------------------------------------------------
import json
import os
import random
import sys
import time
import urllib.request

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from score import bm25_rankings, compare, fuse, load_vectors, read_jsonl, rerank_one, vector_rankings   # noqa: E402

STAGE0 = f'{HERE}/../data'
EMBED_URL = os.environ.get("UNI_EMBED_URL", "http://127.0.0.1:18002/v1/embeddings")
BATCH = 8


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(f'{HERE}/../../models/embeddinggemma-2', device="mps", model_kwargs={"torch_dtype": torch.float32})


# 벡터 만들기 (한 번 만든 것은 다시 만들지 않음)
def encode(model, name:str, inputs:list, is_query:bool=False):
    path = f'{HERE}/data/vec_{name}.npy'
    if os.path.exists(path):
        vectors = np.load(path)
        assert len(vectors) == len(inputs), f'{name}: 개수가 다름 => 지우고 다시'
        return vectors
    import torch
    start_time = time.time()
    parts:list = []
    for start in range(0, len(inputs), 32):
        function = model.encode_query if is_query else model.encode_document
        parts.append(function(inputs[start:start + 32], batch_size=BATCH, show_progress_bar=False, convert_to_numpy=True))
        torch.mps.empty_cache()
    vectors = np.concatenate(parts).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    print(f'*{name}: {len(inputs)}개 하나에 {(time.time() - start_time) / len(inputs):.2f}초', flush=True)
    np.save(path, vectors)
    return vectors


def embed_text(texts:list):
    body = json.dumps({"model": "bge-m3-ko", "input": texts}).encode()
    request = urllib.request.Request(EMBED_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        items = sorted(json.load(response)["data"], key=lambda item: item["index"])
    vectors = np.array([item["embedding"] for item in items], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


#------------------------------------------------------------------
# T202 그림으로 찾기
#------------------------------------------------------------------
def measure_images(model):
    corpus = read_jsonl(f'{HERE}/data/corpus.jsonl')
    queries = read_jsonl(f'{HERE}/data/queries.jsonl')
    # 0단계에서 만든 벡터를 그대로 씀 (같은 모델 · 같은 방식)
    known:dict = {}
    media_ids, media_vectors = load_vectors("gemma_media")
    position = 0
    for item in read_jsonl(f'{STAGE0}/media.jsonl'):
        for path in item["images"]:
            assert media_ids[position] == item["id"]
            known[path] = media_vectors[position]
            position += 1
        position += item["audio"] != ""
    page_ids, page_vectors = load_vectors("gemma_kopub_img")
    known.update(zip([page["image"] for page in read_jsonl(f'{STAGE0}/kopub/pages.jsonl')], page_vectors))
    fresh = [row["image"] for row in corpus if row["image"] not in known]
    known.update(zip(fresh, encode(model, "corpus_new", [{"image": path} for path in fresh])))
    vectors = np.stack([known[row["image"]] for row in corpus])
    ids = np.array([row["id"] for row in corpus])
    query_vectors = encode(model, "queries", [{"image": query["image"]} for query in queries])

    similarity = query_vectors @ vectors.T
    rows:list = []
    for query, scores in zip(queries, similarity):
        best:dict = {}
        for doc_id, score in zip(ids, scores):
            best[doc_id] = max(best.get(doc_id, -9.0), float(score))
        order = sorted(best, key=lambda doc_id: -best[doc_id])
        rank = min(order.index(gold) for gold in query["gold"]) + 1
        # 정답을 뺐을 때의 1등 점수 => '색인에 없는 그림' 흉내
        absent = next(best[doc_id] for doc_id in order if doc_id not in query["gold"])
        rows.append({"qid": query["qid"], "pair": query["pair"], "rank": rank, "top": order[:3], "gold": query["gold"],
                     "score": best[order[0]], "absent": absent})
    print("\n| 짝 | 질문 | R@1 | R@3 | R@10 | MRR@10 | 1등 유사도 중앙 | 정답 뺀 1등 중앙 |\n|---|--:|--:|--:|--:|--:|--:|--:|")
    for pair in "ABCDEF":
        part = [row for row in rows if row["pair"] == pair]
        ranks = np.array([row["rank"] for row in part])
        mrr = np.where(ranks <= 10, 1 / ranks, 0).mean()
        print(f'| {pair} | {len(part)} | {(ranks <= 1).mean():.3f} | {(ranks <= 3).mean():.3f} | {(ranks <= 10).mean():.3f} | {mrr:.3f} | '
              f'{np.median([row["score"] for row in part]):.3f} | {np.median([row["absent"] for row in part]):.3f} |')
    print("틀린 것:", [(row["qid"], row["rank"], row["top"][0]) for row in rows if row["rank"] > 3][:40])

    # 문턱 => 절반으로 고르고 나머지 절반으로 확인
    shuffled = rows[:]
    random.Random(20261224).shuffle(shuffled)
    halves = [shuffled[::2], shuffled[1::2]]

    def rates(part:list, threshold:float)->tuple:
        right = [row["score"] for row in part if row["rank"] == 1]
        return np.mean([score >= threshold for score in right]), np.mean([row["absent"] < threshold for row in part])
    threshold = max((value for value in np.arange(0, 1, 0.005) if rates(halves[0], value)[0] >= 0.90))
    print(f'문턱 {threshold:.3f}: 고른 절반 (살림, 거름) = {rates(halves[0], threshold)}, 확인 절반 = {rates(halves[1], threshold)}')
    for pair in "ABCDEF":
        print("  ", pair, "살림 %.2f 거름 %.2f" % rates([row for row in rows if row["pair"] == pair], threshold))
    with open(f'{HERE}/runs/t202.json', "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


#------------------------------------------------------------------
# T203 글 결과와 매체 결과를 따로 보여 주기 (글은 공공문서 2,499쪽도 함께 찾음)
#------------------------------------------------------------------
def measure_split(model):
    with open(f'{HERE}/questions_t203.tsv', encoding="utf-8") as f:
        table = [line.rstrip("\n").split("\t") for line in f]
    questions = [row[2] for row in table]
    gold = [row[1].split(",") for row in table]
    rows = read_jsonl(f'{STAGE0}/media.jsonl') + read_jsonl(f'{STAGE0}/kopub/pages.jsonl')
    loaded = [load_vectors(f'bge_{name}_text') for name in ["media", "kopub"]]
    chunk_ids = np.concatenate([part[0] for part in loaded])
    chunk_vectors = np.concatenate([part[1] for part in loaded])
    chunks = read_jsonl(f'{STAGE0}/media_text_chunks.jsonl') + read_jsonl(f'{STAGE0}/kopub_text_chunks.jsonl')
    chunks_by_doc:dict = {}
    for chunk, vector in zip(chunks, chunk_vectors):
        chunks_by_doc.setdefault(chunk["id"], []).append((chunk["text"], vector))
    query_vectors = embed_text(questions)
    fused = fuse(vector_rankings(query_vectors, chunk_ids, chunk_vectors), bm25_rankings(questions, rows))
    text = [rerank_one((question, vector, ranking, chunks_by_doc)) for question, vector, ranking in zip(questions, query_vectors, fused)]
    media = vector_rankings(encode(model, "questions_t203", questions, is_query=True), *load_vectors("gemma_media"))
    hit = lambda ranking, answers: float(any(doc_id in answers for doc_id in ranking))     # 정답이 하나라도 있는지
    now = np.array([hit(ranking[:6], answers) for ranking, answers in zip(text, gold)])
    split = np.array([hit(first[:3] + second[:3], answers) for first, second, answers in zip(text, media, gold)])
    print("\n| 질문 | 수 | 지금 방식 앞 6개 | 글 3 + 매체 3 | 글 3만 | 매체 3만 |\n|---|--:|--:|--:|--:|--:|")
    for kind in ["전체", "content", "look"]:
        kept = np.array([kind in ["전체", row[0]] for row in table])
        only_text = np.array([hit(ranking[:3], answers) for ranking, answers in zip(text, gold)])
        only_media = np.array([hit(ranking[:3], answers) for ranking, answers in zip(media, gold)])
        print(f'| {kind} | {kept.sum()} | {now[kept].mean():.3f} | {split[kept].mean():.3f} | {only_text[kept].mean():.3f} | {only_media[kept].mean():.3f} |')
        print("  비교", compare(split[kept], now[kept]))
    print("못 찾은 것:", [row[2] for row, value in zip(table, split) if value == 0])


if __name__ == "__main__":
    os.makedirs(f'{HERE}/runs', exist_ok=True)
    loaded_model = load_model()
    measure_images(loaded_model)
    measure_split(loaded_model)
