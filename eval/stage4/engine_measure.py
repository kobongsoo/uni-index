#----------------------------------------------------------------------
# 4단계 측정 — 3D 캐드를 색인하고 그림 · 말 · 3D 파일로 찾기 (진짜 라이브러리 · 처리기 · 임베딩 서버)
# - 준비 : prep_models.py, 2단계 색인(../stage2/data/engine.db), server/media_embed_server.py 를 8091 에, source ../servers.env
# - 실행 : ../.venv/bin/python engine_measure.py [--keep]     (약 5분, --keep = 앞서 만든 색인으로 찾기만)
# - 출력 : runs/engine.json · 화면의 표
# - 대상 : 2단계 색인(도면 48개 · 부품 선 도면 · 동영상 장면 · 나머지 매체의 글) + 3D 파일 36개
# - 셈법 : 정답이 3D 인 짝(G · H · I)은 3D 목록에서, 나머지는 도면 · 사진 목록에서 순위를 본다 (라이브러리가 따로 돌려줌)
#----------------------------------------------------------------------
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2                      # pip install opencv-python-headless
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f'{HERE}/../stage2', f'{HERE}/..', f'{HERE}/../../bindings/python']
from engine_measure import OPTIONS, doc_id_of, rank_of      # noqa: E402  (2단계 것)
from prep_queries import photograph, read_image             # noqa: E402
from score import read_jsonl                                # noqa: E402
from uni_index import UniIndex                              # noqa: E402

DATA = f'{HERE}/data'
STAGE2 = f'{HERE}/../stage2'
DB = f'{DATA}/engine.db'
SEED = 20261224
SAME_PARTS = [["new_000", "new_016"]]      # 눈으로 봐서 같은 부품 (bearing.iges · bearing.stl)
LIBRARY = os.environ.get("UNI_LIB", f'{HERE}/../../rust/target/release/libuni_index.dylib')


def save_photo(name:str, path:str, number:int)->str:
    photo_path = f'{DATA}/query/{name}.jpg'
    photo = photograph(read_image(path), np.random.default_rng([SEED, number]))
    cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(photo_path)
    return photo_path


#------------------------------------------------------------------
# 질문 만들기
# -out: queries:list = [{"pair", "qid", "path", "gold"}]
#------------------------------------------------------------------
def make_queries(parts:list, files:dict)->list:
    same:dict = {name: [name] for name in parts}
    for group in SAME_PARTS:
        for name in group:
            same[name] = group
    queries:list = []
    for number, name in enumerate(parts):
        line = f'{STAGE2}/data/line/{name}.png'
        line_ids = [f'line_{name}']
        queries.append({"pair": "G", "qid": f'G_{name}', "path": save_photo(f'G_{name}', f'{DATA}/shade/{name}.png', number), "gold": same[name]})
        queries.append({"pair": "I", "qid": f'I_{name}', "path": f'{DATA}/turned/{name}.stl', "gold": same[name]})
        if os.path.exists(line):
            queries.append({"pair": "H", "qid": f'H_{name}', "path": save_photo(f'H_{name}', line, 100 + number), "gold": same[name]})
            queries.append({"pair": "K", "qid": f'K_{name}', "path": files[name], "gold": line_ids})
    # 2단계의 짝 => 3D 를 섞어도 그대로인지
    for query in read_jsonl(f'{STAGE2}/data/queries.jsonl'):
        if query["pair"] != "F":
            queries.append({"pair": query["pair"], "qid": query["qid"], "path": query["image"], "gold": query["gold"]})
    return queries


def main():
    os.makedirs(f'{DATA}/query', exist_ok=True)
    os.makedirs(f'{HERE}/runs', exist_ok=True)
    with open(f'{DATA}/parts.json', encoding="utf-8") as f:
        parts = list(json.load(f))
    files = {name.split(".")[0]: f'{DATA}/docs/{name}' for name in os.listdir(f'{DATA}/docs')}

    # 1) 2단계 색인을 복사하고, 3D 부품의 글(.md)을 뺀 다음 진짜 3D 파일을 더함
    if "--keep" not in sys.argv:
        for suffix in ["-wal", "-shm", ""]:
            if os.path.exists(DB + suffix):
                os.remove(DB + suffix)
        with sqlite3.connect(f'{STAGE2}/data/engine.db') as source, sqlite3.connect(DB) as target:
            source.backup(target)
    options = json.loads(json.dumps(OPTIONS))
    options["db"] = DB
    options["media"]["worker"]["timeout_sec"] = 120
    index = UniIndex(LIBRARY, options=options)
    for document in index.call("list_documents")["documents"]:
        title = document["title"]
        if title.endswith("__글") and doc_id_of(title) in parts:
            index.call("remove_document", {"doc_id": document["doc_id"]})
    lines:list = []
    report = index.call("index", {"path": f'{DATA}/docs', "groups": ["all"]}, on_progress=lines.append)
    seconds = np.array([float(line.rsplit(" · ", 1)[1][:-1]) for line in lines])     # 파일마다 걸린 시간
    print({key: report[key] for key in ["total", "added", "chunks", "images", "failed", "stopped", "elapsed_sec"]})
    print(f'파일 하나 중앙 {np.median(seconds):.1f}초 p90 {np.percentile(seconds, 90):.1f}초 최대 {seconds.max():.1f}초', flush=True)

    # 2) 파일로 찾기 (여섯 개씩 함께)
    def ask(query:dict)->dict:
        start_time = time.time()
        result = index.call("search_by_file", {"path": query["path"], "groups": ["all"], "top_k": 1000})
        hits = result["model_hits" if query["pair"] in "GHI" else "hits"]
        kept = [doc_id_of(hit["title"]) for hit in hits]
        labels = [hit.get("label") for hit in hits if doc_id_of(hit["title"]) in query["gold"]]
        return {"qid": query["qid"], "pair": query["pair"], "rank": rank_of(kept, query["gold"]), "top": list(dict.fromkeys(kept))[:3],
                "label": labels[0] if labels else "", "seconds": time.time() - start_time}
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(ask, make_queries(parts, files)))
    print("\n| 짝 | 질문 | R@1 | R@3 | 못 찾은 것 (앞 3개 밖) |\n|---|--:|--:|--:|---|")
    for pair in "GHIKABCDE":
        part = [row for row in rows if row["pair"] == pair]
        ranks = np.array([row["rank"] for row in part])
        missed = [f'{row["qid"][2:]}({row["rank"]}등)' for row in part if row["rank"] > 3]
        print(f'| {pair} | {len(part)} | {(ranks <= 1).mean():.3f} | {(ranks <= 3).mean():.3f} | {" ".join(missed)} |')

    # 3) 말로 찾기 (정답이 3D 인 질문 · 정답이 2D 도면인 질문)
    drawings = {name.split(".")[0] for name in os.listdir(f'{STAGE2}/data/engine_docs') if name.endswith((".dxf", ".dwg"))}
    questions:list = []
    for row in read_jsonl(f'{STAGE2}/../data/queries.jsonl'):
        if row["set"] == "media":
            questions.append((row["type"], row["gold"], row["question"]))
    with open(f'{STAGE2}/questions_t203.tsv', encoding="utf-8") as f:
        for line in f:
            kind, gold, question = line.rstrip("\n").split("\t")
            questions.append((kind, gold.split(","), question))

    def ask_words(row:tuple)->dict | None:
        kind, gold, question = row
        is_model = set(gold) <= set(parts)
        if not is_model and not set(gold) <= drawings:
            return None
        result = index.call("search", {"query": question, "groups": ["all"], "top_k": 20, "media_top_k": 3})
        media_ids = [doc_id_of(hit["title"]) for hit in result["model_hits" if is_model else "media_hits"]]
        return {"type": kind, "question": question, "gold": gold, "is_model": is_model, "status": result["status"],
                "text": rank_of([doc_id_of(hit["title"]) for hit in result["hits"]], gold), "media": rank_of(media_ids, gold), "media_top": media_ids}
    with ThreadPoolExecutor(6) as pool:
        texts = [row for row in pool.map(ask_words, questions) if row is not None]
    print("\n| 말로 찾기 | 수 | 글 R@3 | 모습 R@3 | 둘 중 하나 |\n|---|--:|--:|--:|--:|")
    for name, is_model in [("3D", True), ("2D 도면", False)]:
        for kind in ["전체", "content", "look"]:
            part = [row for row in texts if row["is_model"] == is_model and kind in ["전체", row["type"]]]
            text = np.array([row["text"] <= 3 for row in part])
            media = np.array([row["media"] <= 3 for row in part])
            print(f'| {name} {kind} | {len(part)} | {text.mean():.3f} | {media.mean():.3f} | {(text | media).mean():.3f} |')
    for row in texts:
        if row["is_model"] and row["text"] > 3 and row["media"] > 3:
            print("  못 찾음:", row["question"], row["gold"], "→", row["media_top"])
    print("상태", {row["status"] for row in texts})
    with open(f'{HERE}/runs/engine.json', "w", encoding="utf-8") as f:
        json.dump({"index": report, "seconds": seconds.tolist(), "file": rows, "text": texts}, f, ensure_ascii=False)
    index.close()


if __name__ == "__main__":
    main()
