#----------------------------------------------------------------------
# DA-024 3단계 — 비슷한 동영상 · 녹음의 셈법 비교 (저장된 벡터만으로 셈. 라이브러리와 따로)
# - 실행 : ../.venv/bin/python compare.py [tune|judge]     (build.py 다음)
# - 질문의 장면(조각)마다 이웃을 모은 뒤 문서 점수를 매기는 방법을 견줌
#   가장비슷 = 제일 비슷한 장면 하나 / 평균 = 장면마다 그 문서의 가장 비슷한 것을 평균
#   차이평균 = 장면마다 (그 문서 - 그 장면에서 둘째로 좋은 문서) 를 평균 / 순위합 = 장면마다 문서 순위의 1/(10+순위) 를 더함
#----------------------------------------------------------------------
import json
import os
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEAR_DOCS = 20                          # 장면마다 모을 문서 수 (라이브러리가 실제로 모을 만큼)


# 벡터 읽기 -out: rows:list = [(제목, 시작ms, 끝ms)], vectors (길이 1)
def load(name:str, table:str):
    db = sqlite3.connect(f'file:{HERE}/data/{name}.db?mode=ro', uri=True)
    found = db.execute(f'SELECT d.path, v.start_ms, v.end_ms, v.vector FROM {table} v JOIN documents d ON d.doc_id = v.doc_id WHERE v.start_ms IS NOT NULL ORDER BY v.id').fetchall()
    vectors = np.array([np.frombuffer(row[3], dtype="<f4") for row in found])
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return [(os.path.splitext(os.path.basename(row[0]))[0], row[1], row[2]) for row in found], vectors


# 문서마다 점수 -in : table = 장면 × 문서 (가장 비슷한 값) -out: {방법: 문서 점수들}
def score_all(table)->dict:
    count = table.shape[1]
    kept = np.full_like(table, np.nan)
    order = np.argsort(-table, axis=1)[:, :NEAR_DOCS]
    np.put_along_axis(kept, order, np.take_along_axis(table, order, axis=1), axis=1)
    floor = np.nanmin(kept, axis=1, keepdims=True)
    kept = np.where(np.isnan(kept), floor, kept)                    # 모으지 못한 문서는 모은 것 가운데 가장 낮은 값
    ranked = np.sort(table, axis=1)
    rival = np.where(table == ranked[:, -1:], ranked[:, -2:-1], ranked[:, -1:])
    ranks = np.empty_like(table)
    np.put_along_axis(ranks, np.argsort(-table, axis=1), np.broadcast_to(np.arange(1, count + 1), table.shape).astype(float), axis=1)
    return {"가장비슷": kept.max(axis=0), "평균": kept.mean(axis=0), "차이평균": (kept - rival).mean(axis=0), "순위합": (1 / (10 + ranks)).sum(axis=0)}


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "tune"
    with open(f'{HERE}/data/truth.json', encoding="utf-8") as f:
        questions = [row for row in json.load(f) if row["split"] == split]
    for label, table_name, groups in [("장면", "media_vectors", ["동영상 일부", "긴 동영상 구간"]), ("말", "chunks", ["동영상 일부", "긴 동영상 구간", "녹음 일부", "같은 주제"])]:
        doc_rows, doc_vectors = load("docs", table_name)
        asked_rows, asked_vectors = load("questions", table_name)
        titles = sorted({row[0] for row in doc_rows})
        owner = np.array([titles.index(row[0]) for row in doc_rows])
        print(f'== {label}  (색인 {len(titles)}개 · {len(doc_rows)}줄)')
        for group in groups:
            hits:dict = {}
            errors:list = []; any_errors:list = []; missing:int = 0; rows = [row for row in questions if row["group"] == group]
            for question in rows:
                stem = os.path.splitext(question["file"])[0]
                mine = [index for index, row in enumerate(asked_rows) if row[0] == stem]
                if not mine:
                    missing += 1
                    continue
                scores = asked_vectors[mine] @ doc_vectors.T
                table = np.array([[scores[i, owner == doc].max() for doc in range(len(titles))] for i in range(len(mine))])
                truth = {titles.index(name): start for name, start in question["truth"].items() if name in titles}
                for method, values in score_all(table).items():
                    top = np.argsort(-values, kind="stable")
                    row = hits.setdefault(method, [])
                    row.append((top[0] in truth, any(doc in truth for doc in top[:3]), all(doc in truth for doc in top[:len(truth)])))
                # 자리 => 정답 문서마다, 가장 비슷한 한 쌍 · 앞 세 쌍의 시작 시간 오차
                for doc, start in truth.items():
                    if start is None:
                        continue
                    pairs:list = []
                    for i, asked in enumerate(mine):
                        best = max(np.flatnonzero(owner == doc), key=lambda index: scores[i, index])
                        pairs.append((scores[i, best], abs(doc_rows[best][1] - (start + asked_rows[asked][1])) / 1000))
                    pairs.sort(reverse=True)
                    errors.append(pairs[0][1])
                    any_errors.append(min(error for _, error in pairs[:3]))
            for method, row in hits.items():
                first, top3, both = np.mean(row, axis=0)
                print(f'  {group:9} {method:5} 앞1 {first:.3f}  앞3 {top3:.3f}  정답모두앞 {both:.3f}  (n={len(row)}, 견줄 것 없음 {missing})')
            if errors:
                print(f'  {group:9} 자리 10초 안: 가장 비슷한 쌍 {np.mean(np.array(errors) <= 10):.3f} · 앞 세 쌍 {np.mean(np.array(any_errors) <= 10):.3f}  중앙 {np.median(errors):.1f}초 (n={len(errors)})')


if __name__ == "__main__":
    main()
