#----------------------------------------------------------------------
# 2단계 구현 뒤 시험 — 진짜 라이브러리 · 처리기 · 임베딩 서버로 다시 재기
# - 준비 : server/media_embed_server.py 를 8091 에 띄움
# - 실행 : ../.venv/bin/python engine_measure.py [--keep]     (--keep = 앞서 만든 색인을 그대로 쓰고 찾기만 다시)
# - 출력 : runs/engine.json · 화면의 표
# - 대상 : 도면 파일 48개(원본 DXF · DWG) + 3D 부품 선 도면 23장 + 동영상 장면(하나에 최대 3장, 정답 장면은 모두)
#          + 나머지 매체 71개의 글(.md, 글로 찾기의 방해물)
# - 비교 : 구현 전에 잰 방식(measure.py 의 벡터)을 같은 대상으로 좁혀 다시 계산한 값
#----------------------------------------------------------------------
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../..')
PROJECT = os.path.dirname(ROOT)
sys.path[:0] = [f'{HERE}/..', f'{ROOT}/bindings/python']
from score import load_vectors, read_jsonl      # noqa: E402
from uni_index import UniIndex                  # noqa: E402

STAGE0 = f'{HERE}/../data'
DOCS = f'{HERE}/data/engine_docs'
DB = f'{HERE}/data/engine.db'
MAX_FRAMES = 3
OPTIONS = {
    "db": DB,
    "embed": {"url": os.environ.get("UNI_EMBED_URL", "http://127.0.0.1:18002/v1/embeddings"), "model": "bge-m3-ko", "dim": 1024},
    "rerank": {"url": os.environ.get("UNI_RERANK_URL", "http://127.0.0.1:18003/v1/rerank"), "model": "bge-reranker-v2-m3-ko"},
    "parser": {"lib_path": f'{PROJECT}/Struct-DocParse-OCR-rust/dist/struct_docparse-0.7.0-1feb569-macos-arm64/lib/libstruct_docparse.dylib',
               "min_version": "0.7.0", "chunk": {"tokenizer": f'{PROJECT}/deepagent/models/bge-m3-ko/tokenizer.json',
                                                 "unit": "tokens", "mode": "structured", "tokens": 256}},
    "media": {"embed": {"url": "http://127.0.0.1:8091/v1/embeddings", "model": "embeddinggemma-2@f9972ac2", "dim": 768, "batch": 8},
              "worker": {"command": [f'{PROJECT}/cli_decide/moai_decide/.venv_cad/bin/python', f'{ROOT}/worker/uni_media_worker.py',
                                     "--dwg2dxf", "/opt/homebrew/bin/dwg2dxf"], "timeout_sec": 60}}}


# 색인할 파일을 한 폴더에 모음 => 제목이 답을 알려 주지 않게 번호로 이름 지음
def build_docs(corpus:list, queries:list)->list:
    shutil.rmtree(DOCS, ignore_errors=True)
    os.makedirs(DOCS)
    raws = read_jsonl(f'{STAGE0}/media_raw.jsonl')
    texts = {row["id"]: row["text"] for row in read_jsonl(f'{STAGE0}/media.jsonl')}
    for raw in raws:
        extension = os.path.splitext(raw["src"])[1].lower()
        if extension in [".dxf", ".dwg"]:
            shutil.copyfile(raw["src"], f'{DOCS}/{raw["id"]}{extension}')
        else:
            with open(f'{DOCS}/{raw["id"]}__글.md', "w", encoding="utf-8") as f:
                f.write(texts[raw["id"]] or raw["id"])
    gold_ids:set = set()
    for query in queries:
        gold_ids.update(query["gold"])
    kept:list = []                                  # 구현 전 방식과 견줄 대상 (corpus 의 줄 번호)
    frame_counts:dict = {}
    for number, row in enumerate(corpus):
        if row["group"] == "drawing":
            kept.append(number)                     # 도면은 원본 파일로 색인함
            continue
        if row["group"] not in ["part", "video"]:
            continue
        frame_counts[row["id"]] = frame_counts.get(row["id"], 0) + 1
        if row["group"] == "video" and row["id"] not in gold_ids and frame_counts[row["id"]] > MAX_FRAMES:
            continue
        kept.append(number)
        shutil.copyfile(row["image"], f'{DOCS}/{row["id"]}__{number}{os.path.splitext(row["image"])[1]}')
    return kept


# 구현 전 방식의 순위 (같은 대상만)
def offline_ranks(corpus:list, queries:list, kept:list)->dict:
    known:dict = {}
    _, media_vectors = load_vectors("gemma_media")
    position = 0
    for item in read_jsonl(f'{STAGE0}/media.jsonl'):
        for path in item["images"]:
            known[path] = media_vectors[position]
            position += 1
        position += item["audio"] != ""
    fresh:list = []
    pages = set(page["image"] for page in read_jsonl(f'{STAGE0}/kopub/pages.jsonl'))
    for row in corpus:
        if row["image"] not in known and row["image"] not in pages:
            fresh.append(row["image"])
    known.update(zip(fresh, np.load(f'{HERE}/data/vec_corpus_new.npy')))
    vectors = np.stack([known[corpus[number]["image"]] for number in kept])
    query_vectors = np.load(f'{HERE}/data/vec_queries.npy')
    ranks:dict = {}
    for query, vector in zip(queries, query_vectors):
        order = np.argsort(-(vectors @ vector), kind="stable")
        ranks[query["qid"]] = rank_of([corpus[kept[index]]["id"] for index in order], query["gold"])
    return ranks


# 정답의 순위 (같은 것은 한 번만 셈, 없으면 999)
def rank_of(ids:list, gold:list)->int:
    unique = list(dict.fromkeys(ids))
    for position, doc_id in enumerate(unique, start=1):
        if doc_id in gold:
            return position
    return 999


def doc_id_of(title:str)->str:
    return title.split("__")[0]


def main():
    corpus = read_jsonl(f'{HERE}/data/corpus.jsonl')
    queries = read_jsonl(f'{HERE}/data/queries.jsonl')
    is_keep = "--keep" in sys.argv
    kept = build_docs(corpus=corpus, queries=queries)
    for suffix in ["", "-wal", "-shm"]:
        if os.path.exists(DB + suffix) and not is_keep:
            os.remove(DB + suffix)
    index = UniIndex(f'{ROOT}/rust/target/release/libuni_index.dylib', options=OPTIONS)

    # 1) 색인
    start_time = time.time()
    lines:list = []

    def show(line):
        lines.append(line)
        if len(lines) % 50 == 0:
            print(line, f'{time.time() - start_time:.0f}초', flush=True)
    report = index.call("index", {"path": DOCS, "groups": ["all"]}, on_progress=show)
    seconds:dict = {}
    for line in lines:
        name = line.split("  ")[1]
        seconds.setdefault(os.path.splitext(name)[1], []).append(float(line.rsplit(" · ", 1)[1][:-1]))
    print({key: report[key] for key in ["total", "added", "chunks", "images", "stopped", "elapsed_sec"]}, report["failed"])
    print({key: (len(value), round(float(np.median(value)), 2), max(value)) for key, value in seconds.items()}, flush=True)

    # 2) 그림으로 찾기
    before = offline_ranks(corpus=corpus, queries=queries, kept=kept)
    rows:list = []
    for query in [query for query in queries if query["pair"] != "F"]:
        start_time = time.time()
        result = index.call("search_by_file", {"path": query["image"], "groups": ["all"], "top_k": 1000})
        elapsed = time.time() - start_time
        ids = [doc_id_of(hit["title"]) for hit in result["hits"]]
        rows.append({"qid": query["qid"], "pair": query["pair"], "rank": rank_of(ids, query["gold"]), "offline": before[query["qid"]],
                     "score": result["hits"][0]["score"], "seconds": elapsed, "timings": result["timings_ms"]})
    print("\n| 짝 | 질문 | 엔진 R@1 | 엔진 R@3 | 구현 전 방식 R@1 | 구현 전 방식 R@3 |\n|---|--:|--:|--:|--:|--:|")
    for pair in "ABCDE":
        new = np.array([row["rank"] for row in rows if row["pair"] == pair])
        old = np.array([row["offline"] for row in rows if row["pair"] == pair])
        print(f'| {pair} | {len(new)} | {(new <= 1).mean():.3f} | {(new <= 3).mean():.3f} | {(old <= 1).mean():.3f} | {(old <= 3).mean():.3f} |')
    times = np.array([row["seconds"] for row in rows])
    print(f'한 번에 중앙 {np.median(times):.2f}초 p90 {np.percentile(times, 90):.2f}초', flush=True)

    # 3) 글로 도면 찾기 (정답이 2D 도면인 질문만. 0단계 값 TR 은 runs/stage0.json)
    drawings = set(name.split(".")[0] for name in os.listdir(DOCS) if name.endswith((".dxf", ".dwg")))
    questions:list = []
    for row in read_jsonl(f'{STAGE0}/queries.jsonl'):
        if row["set"] == "media" and set(row["gold"]) <= drawings:
            questions.append((row["qid"], row["type"], row["question"], row["gold"]))
    with open(f'{HERE}/questions_t203.tsv', encoding="utf-8") as f:
        for number, line in enumerate(f):
            kind, gold, question = line.rstrip("\n").split("\t")
            if set(gold.split(",")) <= drawings:
                questions.append((f't203-{number}', kind, question, gold.split(",")))
    text_rows:list = []
    for qid, kind, question, gold in questions:
        start_time = time.time()
        result = index.call("search", {"query": question, "groups": ["all"], "top_k": 20, "media_top_k": 3})
        text_rows.append({"qid": qid, "type": kind, "status": result["status"], "seconds": time.time() - start_time,
                          "text": rank_of([doc_id_of(hit["title"]) for hit in result["hits"]], gold),
                          "media": rank_of([doc_id_of(hit["title"]) for hit in result["media_hits"]], gold)})
    print("\n| 질문 | 수 | 글 결과 R@3 | 매체 결과 R@3 | 둘 중 하나 |\n|---|--:|--:|--:|--:|")
    for kind in ["전체", "content", "look"]:
        part = [row for row in text_rows if kind in ["전체", row["type"]]]
        text = np.array([row["text"] <= 3 for row in part])
        media = np.array([row["media"] <= 3 for row in part])
        print(f'| {kind} | {len(part)} | {text.mean():.3f} | {media.mean():.3f} | {(text | media).mean():.3f} |')
    print("상태", set(row["status"] for row in text_rows), f'중앙 {np.median([row["seconds"] for row in text_rows]):.2f}초')

    # 4) 권한 밖은 0건 · 임시 파일
    leaked = index.call("search_by_file", {"path": queries[0]["image"], "groups": ["다른부서"]})
    print("다른 그룹:", leaked["status"], len(leaked["hits"]))
    name = "engine_keep" if is_keep else "engine"
    with open(f'{HERE}/runs/{name}.json', "w", encoding="utf-8") as f:
        json.dump({"index": {key: report[key] for key in ["total", "added", "chunks", "images", "failed", "elapsed_sec"]},
                   "file": rows, "text": text_rows}, f, ensure_ascii=False)
    index.close()


if __name__ == "__main__":
    main()
