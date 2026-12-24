#----------------------------------------------------------------------
# DA-024 3단계 — 맞는 자리 고르기 비교 : 가장 비슷한 한 쌍 대 '시간 어긋남이 서로 맞는' 쌍
# - 실행 : ../.venv/bin/python place.py [tune|judge]
# - 어긋남 = 찾은 자리 - 질문 자리. 진짜로 이어진 구간이면 여러 장면의 어긋남이 같다
#----------------------------------------------------------------------
import json
import os
import sys

import numpy as np

from compare import HERE, load

split = sys.argv[1] if len(sys.argv) > 1 else "tune"
with open(f'{HERE}/data/truth.json', encoding="utf-8") as f:
    questions = [row for row in json.load(f) if row["split"] == split]
for label, table_name, groups in [("장면", "media_vectors", ["동영상 일부", "긴 동영상 구간"]), ("말", "chunks", ["동영상 일부", "긴 동영상 구간", "녹음 일부"])]:
    docs, doc_vectors = load("docs", table_name)
    asked_rows, asked_vectors = load("questions", table_name)
    for group in groups:
        for per_doc, near_ms in [(1, 0), (3, 5000), (3, 10000), (5, 5000), (5, 10000)]:
            errors:list = []
            for question in [row for row in questions if row["group"] == group]:
                mine = [index for index, row in enumerate(asked_rows) if row[0] == os.path.splitext(question["file"])[0]]
                for doc, start in question["truth"].items():
                    pairs:list = []                                    # (질문 자리 번호, 어긋남, 비슷한 정도)
                    for number, asked in enumerate(mine):
                        own = [index for index, row in enumerate(docs) if row[0] == doc]
                        scored = sorted(((float(asked_vectors[asked] @ doc_vectors[index]), index) for index in own), reverse=True)[:per_doc]
                        pairs += [(number, docs[index][1] - asked_rows[asked][1], score) for score, index in scored]
                    if not pairs:
                        continue
                    best, best_value = None, -1.0
                    for number, offset, score in pairs:
                        value = score                                  # 다른 자리에서 어긋남이 비슷한 쌍을 하나씩 더함
                        for other in {pair[0] for pair in pairs if pair[0] != number}:
                            value += max([pair[2] for pair in pairs if pair[0] == other and abs(pair[1] - offset) <= near_ms], default=0)
                        if value > best_value:
                            best, best_value = offset, value
                    errors.append(abs(best - start) / 1000)
            errors = np.array(errors)
            print(f'{label} {group:9} 후보 {per_doc} · 허용 {near_ms // 1000:2}초 : 10초 안 {np.mean(errors <= 10):.3f}  중앙 {np.median(errors):.1f}초 (n={len(errors)})')
