#----------------------------------------------------------------------
# 0단계 검증 자료 준비 — 색인 글 · 글 조각 · 질문 · bge-m3-ko 벡터
# - 실행 : eval/.venv/bin/python prep_text.py      (prep_media.py · prep_kopub.py 다음)
# - 서버 : 사내 임베딩 서버 (deepagent 설정과 같은 곳, 환경변수 UNI_EMBED_URL)
# - 출력 : eval/data/media.jsonl · kopub_text_chunks.jsonl · media_text_chunks.jsonl · queries.jsonl
#          eval/data/vec/bge_kopub_text.npz · bge_media_text.npz · bge_queries.npz
# - 매체 글 : 캐드 = 도면 글자, 동영상 = 받아쓴 말 + 화면 글자(OCR), 음성 = 받아쓴 말
#----------------------------------------------------------------------
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = f'{EVAL_DIR}/data'
PROJECT = "/Volumes/데이터/project"
SDP = f'{PROJECT}/Struct-DocParse-OCR-rust/dist/struct_docparse-0.7.0-1feb569-macos-arm64/lib/sdp'
KOPUB_QUESTIONS = f'{PROJECT}/dataset/eval/evalset_kopub_sub62.jsonl'
EMBED_URL = os.environ.get("UNI_EMBED_URL", "http://127.0.0.1:18002/v1/embeddings")
CHUNK_CHARS = 500               # 한국어 약 256토큰 => deepagent 의 조각 크기와 비슷하게
CHUNK_OVERLAP = 60


def read_jsonl(path:str)->list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path:str, rows:list):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# 그림 속 글자 읽기 (글자가 없으면 '')
def read_image_text(image_path:str)->str:
    result = subprocess.run([SDP, "md", image_path], capture_output=True, text=True, timeout=60)
    return result.stdout.strip() if result.returncode == 0 else ""


#------------------------------------------------------------------
# 매체마다 색인할 글 만들기
#------------------------------------------------------------------
def build_media()->list:
    rows = read_jsonl(f'{DATA_DIR}/media_raw.jsonl')
    # 1) 같은 장면은 한 번만 읽도록 파일 지문으로 묶음
    path_by_hash:dict = {}
    hash_by_path:dict = {}
    for row in rows:
        for image_path in row["images"]:
            with open(image_path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            hash_by_path[image_path] = digest
            path_by_hash[digest] = image_path
    with ThreadPoolExecutor(4) as pool:
        texts = list(pool.map(read_image_text, path_by_hash.values()))
    text_by_hash = dict(zip(path_by_hash.keys(), texts))

    # 2) 종류별로 글 합치기
    items:list = []
    for row in rows:
        images = row["images"]
        pieces:list = []
        if row["kind"] == "cad":
            raw = row.get("raw") or {}
            pieces = [str(text) for text in raw.get("texts") or []]
            image_path = raw.get("image_path") or ""
            images = [image_path] if image_path != "" else []
        else:
            pieces.append(row["text"])
            for path in images:
                screen_text = text_by_hash[hash_by_path[path]]
                if screen_text != "" and screen_text not in pieces:      # 되풀이되는 화면은 한 번만
                    pieces.append(screen_text)
        text = "\n".join(piece for piece in pieces if piece != "")
        items.append({"id": row["id"], "kind": row["kind"], "text": text, "images": images, "audio": row["audio"]})
    write_jsonl(f'{DATA_DIR}/media.jsonl', items)
    return items


# 글을 겹치게 잘라 조각으로 (빈 글이면 조각 없음)
def make_chunks(rows:list)->list:
    chunks:list = []
    for row in rows:
        text = row["text"].strip()
        start:int = 0
        while start < len(text):
            chunks.append({"id": row["id"], "text": text[start:start + CHUNK_CHARS]})
            if start + CHUNK_CHARS >= len(text):
                break
            start += CHUNK_CHARS - CHUNK_OVERLAP
    return chunks


#------------------------------------------------------------------
# 질문 모으기 => KoPub 는 데이터셋 것, 매체는 media_queries.tsv
#------------------------------------------------------------------
def build_queries(pages:list, items:list)->list:
    page_ids:dict = {}
    for page in pages:
        page_ids[(page["doc"], page["page"])] = page["id"]
    queries:list = []
    for row in read_jsonl(KOPUB_QUESTIONS):
        gold = row["gold_pages"][0]
        queries.append({"qid": row["id"], "set": "kopub", "type": row["type"], "question": row["question"],
                        "gold": [page_ids[(gold["doc"], gold["page"])]]})
    known_ids = set(item["id"] for item in items)
    with open(f'{DATA_DIR}/media_queries.tsv', encoding="utf-8") as f:
        for number, line in enumerate(f):
            query_type, gold_text, question = line.rstrip("\n").split("\t")
            gold_ids = gold_text.split(",")
            for gold_id in gold_ids:
                assert gold_id in known_ids, f'gold id is wrong:{gold_id}'
            queries.append({"qid": f'media-{number:03d}', "set": "media", "type": query_type, "question": question, "gold": gold_ids})
    write_jsonl(f'{DATA_DIR}/queries.jsonl', queries)
    return queries


def embed_batch(texts:list)->list:
    body = json.dumps({"model": "bge-m3-ko", "input": texts}).encode("utf-8")
    request = urllib.request.Request(EMBED_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.load(response)["data"]
    return [row["embedding"] for row in sorted(data, key=lambda row: row["index"])]


def save_bge(name:str, ids:list, texts:list):
    start_time = time.time()
    batches = [texts[start:start + 32] for start in range(0, len(texts), 32)]
    with ThreadPoolExecutor(3) as pool:          # 사내 서버에 부담을 주지 않게 3개까지만
        results = list(pool.map(embed_batch, batches))
    vectors:list = []
    for result in results:
        vectors.extend(result)
    matrix = np.array(vectors, dtype=np.float32)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    seconds = time.time() - start_time
    np.savez(f'{DATA_DIR}/vec/bge_{name}.npz', ids=np.array(ids), vectors=matrix, seconds=seconds)
    print(f'*bge {name}: {matrix.shape} {seconds:.1f}초')


def main():
    os.makedirs(f'{DATA_DIR}/vec', exist_ok=True)
    pages = read_jsonl(f'{DATA_DIR}/kopub/pages.jsonl')
    items = build_media()
    queries = build_queries(pages=pages, items=items)
    for name, rows in [("kopub_text", pages), ("media_text", items)]:
        chunks = make_chunks(rows)
        write_jsonl(f'{DATA_DIR}/{name}_chunks.jsonl', chunks)
        save_bge(name=name, ids=[chunk["id"] for chunk in chunks], texts=[chunk["text"] for chunk in chunks])
    save_bge(name="queries", ids=[query["qid"] for query in queries], texts=[query["question"] for query in queries])
    no_text = [item["id"] for item in items if item["text"] == ""]
    print(f'*질문:{len(queries)} 매체:{len(items)} 글 없는 매체:{no_text}')


if __name__ == "__main__":
    main()
