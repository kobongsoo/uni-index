#----------------------------------------------------------------------
# 0단계 검증 자료 준비 — KoPub 62문서의 쪽 그림 2,499장과 OCR 글
# - 설치 : pip install pyarrow pillow
# - 실행 : UNI-INDEX/eval/.venv/bin/python UNI-INDEX/eval/prep_kopub.py
# - 출처 : KoPub-VDR (SamsungSDS-Research, CC BY-SA 4.0)
# - 출력 : eval/data/kopub/pages.jsonl {id, doc, page, text, image}, eval/data/kopub/img/<id>.jpg
# - 주의 : OCR 글은 앞서 우리 파서(struct_docparse)로 읽어 둔 것을 그대로 쓴다 (AR-013)
#----------------------------------------------------------------------
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq    # pip install pyarrow
from PIL import Image           # pip install pillow

#----------------------------------------------------------------------
# 전역 변수들 선언
#----------------------------------------------------------------------
SOURCE = "/Volumes/데이터/project/dataset/KoPub_VDR"
OUT_DIR = "/Volumes/데이터/project/UNI-INDEX/eval/data/kopub"
MAX_SIDE = 1280                 # 그림 긴 변 픽셀 => 두 모델이 안에서 다시 줄이므로 이보다 크게 둘 필요 없음
PROCESSES = 6


#------------------------------------------------------------------
# 줄 묶음 하나에서 필요한 쪽 그림만 꺼내 저장
# -in : job = (묶음 번호, 묶음의 첫 줄 번호, {줄 번호 집합})
# -out: count:int = 저장한 그림 수
#------------------------------------------------------------------
def extract_group(job:tuple)->int:
    group_number, first_row, wanted_rows = job
    reader = pq.ParquetFile(f'{SOURCE}/_raw/SDS-KoPub-corpus.parquet')
    count:int = 0
    row_number = first_row
    # 조금씩 읽어 메모리를 아낌
    for batch in reader.iter_batches(batch_size=16, row_groups=[group_number], columns=["image"]):
        images = batch.column(0)
        for position in range(len(images)):
            if row_number in wanted_rows:
                image = Image.open(io.BytesIO(images[position]["bytes"].as_py())).convert("RGB")
                image.thumbnail((MAX_SIDE, MAX_SIDE))
                image.save(f'{OUT_DIR}/img/{row_number}.jpg', quality=88)
                count += 1
            row_number += 1
    return count


def main():
    os.makedirs(f'{OUT_DIR}/img', exist_ok=True)
    # 1) 쪽 번호 → (문서, 쪽)
    with open(f'{SOURCE}/_our_ocr/subset.json', encoding="utf-8") as f:
        page_rows = json.load(f)["page_rows"]
    # 2) OCR 글
    text_by_row:dict = {}
    for number in range(3):
        with open(f'{SOURCE}/_our_ocr/sub_ocr_{number}.jsonl', encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                text_by_row[row["page"]] = row["text"]
    # 3) 그림 꺼내기 (줄 묶음마다 프로세스 하나)
    metadata = pq.ParquetFile(f'{SOURCE}/_raw/SDS-KoPub-corpus.parquet').metadata
    wanted = set(int(key) for key in page_rows)     # 필요한 줄 번호
    jobs:list = []
    first_row:int = 0
    for group_number in range(metadata.num_row_groups):
        row_count = metadata.row_group(group_number).num_rows
        group_wanted = wanted & set(range(first_row, first_row + row_count))
        if len(group_wanted) > 0:
            jobs.append((group_number, first_row, group_wanted))
        first_row += row_count
    with ProcessPoolExecutor(PROCESSES) as pool:
        image_count = sum(pool.map(extract_group, jobs))
    # 4) 목록 저장
    with open(f'{OUT_DIR}/pages.jsonl', "w", encoding="utf-8") as f:
        for key, (doc, page) in page_rows.items():
            row = {"id": f'p{key}', "doc": doc, "page": page, "text": text_by_row[int(key)], "image": f'{OUT_DIR}/img/{key}.jpg'}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f'*쪽:{len(page_rows)} 그림:{image_count} 글 있는 쪽:{len(text_by_row)}')


if __name__ == "__main__":
    main()
