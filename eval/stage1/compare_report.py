#----------------------------------------------------------------------
# compare_search.py 결과를 표로
# - 실행 : ../.venv/bin/python compare_report.py v2 gov
#----------------------------------------------------------------------
import json
import sys

import numpy as np

sys.path.insert(0, "..")
from score import compare, metrics

for name in sys.argv[1:]:
    with open(f'runs/search_{name}.json', encoding="utf-8") as f:
        rows = json.load(f)
    result = {side: metrics([row[side]["rank"] for row in rows]) for side in ["mongo", "uni"]}
    print(f'\n### {name} ({len(rows)}문항)\n\n| 지표 | 지금 | UNI | 차이 | 95% 구간 | 이김/짐 | 부호 p |\n|---|--:|--:|--:|---|--:|--:|')
    for side in result:
        result[side]["r5"] = np.array([float(0 < row[side]["rank"] <= 5) for row in rows])
        result[side]["r30"] = np.array([float(row[side]["rank"] > 0) for row in rows])
    for key in ["mrr", "r1", "r5", "r30"]:
        new, old = result["uni"][key], result["mongo"][key]
        found = compare(new, old)
        print(f'| {key} | {old.mean():.3f} | {new.mean():.3f} | {found["diff"]:+.3f} | [{found["ci95"][0]:+.3f}, {found["ci95"][1]:+.3f}] | {found["wins"]}/{found["losses"]} | {found["p"]:.3f} |')
    for key, label in [("search", "찾기 ms"), ("rerank", "리랭크 ms"), ("sec", "전체 초")]:
        cells = [f'{side} 중앙 {np.median([row[side][key] for row in rows]):.3f} · p90 {np.percentile([row[side][key] for row in rows], 90):.3f}' for side in result]
        print(f'- {label}: ' + " / ".join(cells))
    same_top5 = np.mean([row["mongo"]["ids"][:5] == row["uni"]["ids"][:5] for row in rows])
    print(f'- 앞 5개가 순서까지 같은 문항 {same_top5:.0%}')
