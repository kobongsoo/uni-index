#----------------------------------------------------------------------
# 0단계 검증 — 멀티모달 모델로 그림 · 소리 · 글 · 질문을 벡터로 만들기
# - 설치 : eval/.venv (EmbeddingGemma 2), eval/.venv_wemm (WeMM, transformers 5.11.0 고정)
# - 실행 : eval/.venv/bin/python embed.py --model gemma --part kopub_img
#          eval/.venv_wemm/bin/python embed.py --model wemm --part media
# - 출처 : https://huggingface.co/google/embeddinggemma-2
#          https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B
# - 출력 : eval/data/vec/<model>_<part>.npz {ids, vectors}
#          같은 id 가 여러 번 나올 수 있다 (동영상 장면마다 · 글 조각마다 벡터 하나)
# - 주의 : EmbeddingGemma 2 는 float16 을 쓰면 값이 깨지므로 float32 로 돌린다 (모델 카드)
#----------------------------------------------------------------------
import argparse
import hashlib
import json
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"          # 실행 중 인터넷 접속 막기

import numpy as np
import torch
from sentence_transformers import SentenceTransformer   # pip install sentence-transformers

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATHS = {"gemma": f'{EVAL_DIR}/../models/embeddinggemma-2',
               "wemm": f'{EVAL_DIR}/../models/WeMM-Embedding-Omni-0.9B'}
SAVE_EVERY = 32                 # 이만큼마다 중간 저장하고 GPU 캐시를 비움
PARTS = ["kopub_img", "kopub_text", "media", "media_text", "queries"]


# jsonl 한 줄씩 읽기
def read_jsonl(path:str)->list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


#------------------------------------------------------------------
# 이번에 임베딩할 것 모으기
# -in : part = 'kopub_img' | 'kopub_text' | 'media' | 'media_text' | 'queries'
# -out: ids:list, inputs:list (그림 · 소리는 {'image': 경로}, 글은 글자)
#------------------------------------------------------------------
def collect(part:str)->tuple:
    ids:list = []
    inputs:list = []
    if part == "kopub_img":
        for page in read_jsonl(f'{EVAL_DIR}/data/kopub/pages.jsonl'):
            ids.append(page["id"])
            inputs.append({"image": page["image"]})
    elif part == "media":
        for item in read_jsonl(f'{EVAL_DIR}/data/media.jsonl'):
            for image_path in item["images"]:
                ids.append(item["id"])
                inputs.append({"image": image_path})
            if item["audio"] != "":
                ids.append(item["id"])
                inputs.append({"audio": item["audio"]})
    elif part in ["kopub_text", "media_text"]:
        for chunk in read_jsonl(f'{EVAL_DIR}/data/{part}_chunks.jsonl'):
            ids.append(chunk["id"])
            inputs.append(chunk["text"])
    else:
        for query in read_jsonl(f'{EVAL_DIR}/data/queries.jsonl'):
            ids.append(query["qid"])
            inputs.append(query["question"])
    return ids, inputs


#------------------------------------------------------------------
# 입력의 지문 => 내용이 똑같은 그림 · 소리 · 글은 한 번만 계산하려고 씀
#------------------------------------------------------------------
def fingerprint(item)->str:
    if isinstance(item, str):
        content = item.encode("utf-8")
    else:
        with open(list(item.values())[0], "rb") as f:
            content = f.read()
    return hashlib.sha256(content).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_PATHS), required=True)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    # 1) 모델 열기 (WeMM 은 모델에 든 코드를 써야 열린다)
    dtype = torch.float32 if args.model == "gemma" else torch.bfloat16
    model = SentenceTransformer(MODEL_PATHS[args.model], device="mps", trust_remote_code=args.model == "wemm",
                                model_kwargs={"torch_dtype": dtype})
    ids, all_inputs = collect(args.part)
    assert len(ids) > 0, f'inputs is empty'
    # 같은 입력 묶기 (동영상은 같은 장면이 여러 번 나옴)
    unique_position:dict = {}
    inputs:list = []
    source:list = []                    # id 마다 어느 입력을 쓰는지
    for item in all_inputs:
        key = fingerprint(item)
        if key not in unique_position:
            unique_position[key] = len(inputs)
            inputs.append(item)
        source.append(unique_position[key])

    # 2) 벡터 만들기 => 소리와 그림은 섞지 않고 종류별로 묶음
    start_time = time.time()
    groups:dict = {}
    for position, item in enumerate(inputs):
        kind = "text" if isinstance(item, str) else list(item)[0]
        groups.setdefault(kind, []).append(position)
    vectors:list = [None] * len(inputs)
    done_count:int = 0
    encode = model.encode_query if args.part == "queries" else model.encode_document
    for kind, positions in groups.items():
        batch_size = 1 if kind == "audio" else args.batch
        for start in range(0, len(positions), SAVE_EVERY):
            part_positions = positions[start:start + SAVE_EVERY]
            # 중간 저장본이 있으면 다시 계산하지 않음
            part_path = f'{EVAL_DIR}/data/vec/parts/{args.model}_{args.part}_{kind}_{start}.npy'
            if os.path.exists(part_path):
                result = np.load(part_path)
            else:
                part_inputs = [inputs[position] for position in part_positions]
                result = encode(part_inputs, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
                os.makedirs(os.path.dirname(part_path), exist_ok=True)
                np.save(part_path, result)
                torch.mps.empty_cache()     # 비우지 않으면 GPU 캐시가 20GB 넘게 쌓여 맥 전체가 느려짐
            for position, vector in zip(part_positions, result):
                vectors[position] = vector / np.linalg.norm(vector)
            done_count += len(part_positions)
            print(f'진행 {args.model} {args.part}: {done_count}/{len(inputs)} {time.time() - start_time:.0f}초', flush=True)
    elapsed_time = time.time() - start_time

    # 3) 저장
    matrix = np.stack([vectors[position] for position in source]).astype(np.float32)
    assert np.isfinite(matrix).all(), f'vector is wrong (NaN)'
    os.makedirs(f'{EVAL_DIR}/data/vec', exist_ok=True)
    np.savez(f'{EVAL_DIR}/data/vec/{args.model}_{args.part}.npz', ids=np.array(ids), vectors=matrix, seconds=elapsed_time)
    print(f'*{args.model} {args.part}: {matrix.shape} {elapsed_time:.1f}초 · 하나에 {elapsed_time / len(inputs):.3f} (서로 다른 입력 {len(inputs)}개)초')


if __name__ == "__main__":
    main()
