#----------------------------------------------------------------------
# 그림으로 찾기 시험 자료 2 — 찾을 대상 목록과 질문 그림(사진 흉내) 만들기
# - 실행 : ../.venv/bin/python prep_queries.py   (prep_drawings.py 다음)
# - 출력 : data/corpus.jsonl {id, group, image} · data/queries.jsonl {qid, pair, gold, image}
# - 주의 : 사진은 진짜로 찍은 것이 아니라 만든 것이다 (비스듬함 · 그림자 · 흐림 · 잡음)
#----------------------------------------------------------------------
import glob
import json
import os
import random

import cv2                      # pip install opencv-python-headless
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = f'{HERE}/data'
STAGE0 = f'{HERE}/../data'
SEED = 20261224
MIN_STDDEV = 3.0                # 이보다 밋밋하면 빈 그림
SAME_SCENE = 6.0                # 32×32 회색으로 줄였을 때 평균 차이가 이보다 작으면 같은 장면


def read_jsonl(path:str)->list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_image(path:str):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


#------------------------------------------------------------------
# 카메라로 찍은 것처럼 => 책상 위에 비스듬히 놓고 그림자 · 색 · 흐림 · 잡음 · JPEG 손실
#------------------------------------------------------------------
def photograph(image, rng):
    scale = 1000 / max(image.shape[:2])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    margin = 90
    size = (width + 2 * margin, height + 2 * margin)
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    moved = corners + margin + rng.uniform(-70, 70, (4, 2)).astype(np.float32)
    angle = np.deg2rad(rng.uniform(-8, 8))
    center = np.float32([size[0] / 2, size[1] / 2])
    turn = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = ((moved - center) @ turn.T + center).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(corners, moved)
    desk = np.full((size[1], size[0], 3), rng.uniform(70, 150, 3), np.float32)
    desk += cv2.GaussianBlur(rng.normal(0, 40, desk.shape).astype(np.float32), (0, 0), 6)
    paper = cv2.warpPerspective(image.astype(np.float32), matrix, size)
    mask = cv2.warpPerspective(np.ones((height, width), np.float32), matrix, size)[..., None]
    result = paper * mask + desk * (1 - mask)
    # 한쪽이 어두운 조명 + 누런 빛
    xs, ys = np.meshgrid(np.linspace(-1, 1, size[0]), np.linspace(-1, 1, size[1]))
    direction = rng.uniform(0, 2 * np.pi)
    shade = 0.78 + 0.22 * (xs * np.cos(direction) + ys * np.sin(direction))
    result = result * shade[..., None] * np.array([rng.uniform(0.82, 0.95), 0.95, 1.0])
    result = cv2.GaussianBlur(result, (0, 0), rng.uniform(0.8, 1.4)) + rng.normal(0, 6, result.shape)
    encoded = cv2.imencode(".jpg", result.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 70])[1]
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


# 가로 · 세로 ratio 만큼 잘라내기. tries 번 중 그린 것이 가장 많은 자리
def crop(image, ratio:float, rng, tries:int=1):
    height, width = image.shape[:2]
    crop_h, crop_w = int(height * ratio), int(width * ratio)
    best, best_ink = None, -1.0
    for _ in range(tries):
        top, left = rng.integers(0, height - crop_h + 1), rng.integers(0, width - crop_w + 1)
        part = image[top:top + crop_h, left:left + crop_w]
        ink = float((part.min(axis=2) < 128).mean())
        if ink > best_ink:
            best, best_ink = part, ink
    return best


def main():
    os.makedirs(f'{DATA}/query', exist_ok=True)
    corpus:list = []
    queries:list = []
    media = read_jsonl(f'{STAGE0}/media.jsonl')
    sources = {row["id"]: row["src"] for row in read_jsonl(f'{STAGE0}/media_raw.jsonl')}

    # 질문 그림 하나 저장
    def add_query(pair:str, name:str, gold:list, image):
        path = f'{DATA}/query/{pair}_{name}.jpg'
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(path)
        queries.append({"qid": f'{pair}_{name}', "pair": pair, "gold": gold, "image": path})

    # 1) 2D 도면 => 완전히 같은 그림은 한 정답 묶음
    drawings:dict = {}
    for item in media:
        if item["kind"] == "cad" and sources[item["id"]].lower().endswith((".dxf", ".dwg")):
            image = read_image(item["images"][0])
            if image.std() >= MIN_STDDEV:
                drawings[item["id"]] = image
                corpus.append({"id": item["id"], "group": "drawing", "image": item["images"][0]})
    same:dict = {}
    for name, image in drawings.items():
        small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA).astype(float)
        same[name] = [other for other, picture in drawings.items()
                      if np.abs(small - cv2.resize(picture, (64, 64), interpolation=cv2.INTER_AREA)).mean() < 0.5]
    asked:set = set()
    for name, image in drawings.items():
        if name in asked:
            continue                        # 같은 그림은 한 번만 물음
        asked.update(same[name])
        rng = np.random.default_rng([SEED, int(name[-3:])])
        add_query("A", name, same[name], photograph(image, rng))
        add_query("C", name, same[name], photograph(crop(image, 0.55, rng, tries=20), rng))
        edited = read_image(f'{DATA}/edited/{name}.png')
        if edited.std() >= MIN_STDDEV:
            add_query("B", name, same[name], edited)

    # 2) 부품 선 도면
    for path in sorted(glob.glob(f'{DATA}/line/*.png')):
        name = os.path.basename(path)[:-4]
        shade = read_image(f'{DATA}/shade/{name}.png')
        if read_image(path).std() < MIN_STDDEV or not os.path.exists(f'{DATA}/shade/{name}.png') or shade.std() < MIN_STDDEV:
            continue
        gold = [f'line_{name}']
        corpus.append({"id": gold[0], "group": "part", "image": path})
        rng = np.random.default_rng([SEED, int(name[-3:])])
        add_query("D", name, gold, cv2.GaussianBlur(shade, (0, 0), 0.8))

    # 3) 동영상 장면 => 같은 장면이 나오는 동영상은 모두 정답
    scenes:list = []                        # [(작은 그림, 원래 그림, {동영상 id})]
    for item in media:
        if item["kind"] != "video":
            continue
        for number, path in enumerate(item["images"]):
            image = read_image(path)
            corpus.append({"id": item["id"], "group": "video", "image": path})
            small = cv2.cvtColor(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(float)
            for scene in scenes:
                if np.abs(scene[0] - small).mean() < SAME_SCENE:
                    scene[2].add(item["id"])
                    break
            else:
                if image.std() >= 10:
                    scenes.append((small, image, {item["id"]}))
    used:dict = {}                          # 같은 동영상 묶음에서 물은 수 => 비슷한 장면만 여러 번 묻지 않게
    for number, (_, image, owners) in enumerate(scenes):
        key = tuple(sorted(owners))
        # 흰 바탕 발표 화면은 글자만 다른 것끼리 같은 장면으로 묶이므로 뺌
        if image.mean() > 205 or used.get(key, 0) >= 2:
            continue
        used[key] = used.get(key, 0) + 1
        rng = np.random.default_rng([SEED, 900 + number])
        part = crop(image, 0.75, rng).astype(np.float32) * rng.uniform(0.7, 1.2) + rng.uniform(-15, 15, 3)
        add_query("E", f'{number:02d}', sorted(owners), photograph(part.clip(0, 255).astype(np.uint8), rng))

    # 4) 공공문서 쪽
    pages = [page for page in read_jsonl(f'{STAGE0}/kopub/pages.jsonl')]
    for page in pages:
        corpus.append({"id": page["id"], "group": "page", "image": page["image"]})
    candidates = [page for page in pages if len(page["text"]) > 200]
    for page in random.Random(SEED).sample(candidates, 40):
        rng = np.random.default_rng([SEED, int(page["id"][1:])])
        add_query("F", page["id"], [page["id"]], photograph(read_image(page["image"]), rng))

    for name, rows in [("corpus", corpus), ("queries", queries)]:
        with open(f'{DATA}/{name}.jsonl', "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    counts:dict = {}
    for query in queries:
        counts[query["pair"]] = counts.get(query["pair"], 0) + 1
    print(f'*대상 {len(corpus)} · 질문 {counts} · 같은 도면 묶음 {[group for group in same.values() if len(group) > 1]}')


if __name__ == "__main__":
    main()
