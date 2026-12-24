#----------------------------------------------------------------------
# 0단계 검증 — 참고 분석 (결과를 본 뒤에 만든 비교라 판정에는 쓰지 않는다)
# - 실행 : eval/.venv/bin/python extra.py     (score.py 다음)
# - 출력 : eval/runs/stage0_extra.md
# - 내용 : 두 모델 직접 비교 · 매체 종류별 점수 · 따로 보여 주기 · 질문별 순위 사례
#----------------------------------------------------------------------
import json

import numpy as np

from score import DATA_DIR, EVAL_DIR, compare, metrics, read_jsonl

SHOWN_SYSTEMS = ["T", "TR", "M gemma", "M wemm", "T+M gemma", "TR+M gemma", "TR+M wemm"]
PAIRS = [("M gemma", "M wemm"), ("T+M gemma", "T+M wemm"), ("TR+M gemma", "TR+M wemm"), ("O gemma", "O wemm"),
         ("M gemma", "T"), ("TR+M gemma", "T"), ("TR+M wemm", "T"), ("TR", "T")]


# 비교 결과 한 줄 ('| A − B | +0.010 | [..] | 3:1 | 0.500 |')
def compare_line(label:str, new, old)->str:
    result = compare(new, old)
    low, high = result["ci95"]
    return f'| {label} | {result["diff"]:+.3f} | [{low:+.3f}, {high:+.3f}] | {result["wins"]}:{result["losses"]} | {result["p"]:.3f} |'


def main():
    with open(f'{EVAL_DIR}/runs/stage0.json', encoding="utf-8") as f:
        output = json.load(f)
    query_by_id = {query["qid"]: query for query in read_jsonl(f'{DATA_DIR}/queries.jsonl')}
    lines:list = []

    # 1) 두 모델 직접 비교와 그 밖의 짝
    for name, data in output.items():
        lines += [f'\n### {name} 직접 비교 (MRR@10)', "| 비교 | 차이 | 95% 구간 | 이김:짐 | 부호 p |", "|---|---:|---|---|---:|"]
        for new, old in PAIRS:
            lines.append(compare_line(f'{new} − {old}', metrics(data["ranks"][new])["mrr"], metrics(data["ranks"][old])["mrr"]))

    # 2) 매체 종류별 (질문 종류 × 캐드 · 동영상 · 음성)
    media = output["media"]
    lines += ["\n### 매체 종류별 MRR@10", "| 묶음 | 문항 | " + " | ".join(SHOWN_SYSTEMS) + " |", "|---|---:|" + "---:|" * len(SHOWN_SYSTEMS)]
    for query_type in ["content", "look"]:
        for prefix in ["cad", "vid", "aud"]:
            kept:list = []
            for position, qid in enumerate(media["qids"]):
                query = query_by_id[qid]
                if query["type"] == query_type and query["gold"][0].startswith(prefix):
                    kept.append(position)
            if len(kept) == 0:
                continue
            values = [f'{metrics([media["ranks"][system][position] for position in kept])["mrr"].mean():.3f}' for system in SHOWN_SYSTEMS]
            lines.append(f'| {query_type} {prefix} | {len(kept)} | ' + " | ".join(values) + " |")

    # 3) 섞지 않고 따로 보여 주기 : 글 결과 앞 3개 + 매체 결과 앞 3개 ↔ 글 결과만 6개 (보여 주는 수를 같게)
    lines += ["\n### 따로 보여 주기 (6개 안에 정답이 있는 비율)", "| 묶음 | 문항 | 글만 6개 | 합친 순위 6개 gemma | 글 3 + 매체 3 gemma | 글 3 + 매체 3 wemm |", "|---|---:|---:|---:|---:|---:|"]
    for name, data in output.items():
        types = np.array([query_by_id[qid]["type"] for qid in data["qids"]])
        ranks = {system: np.array(values) for system, values in data["ranks"].items()}
        def within(system:str, limit:int):
            return (ranks[system] > 0) & (ranks[system] <= limit)
        for query_type in ["전체"] + sorted(set(types)):
            mask = np.ones(len(types), bool) if query_type == "전체" else types == query_type
            values = [within("T", 6), within("T+M gemma", 6), within("T", 3) | within("M gemma", 3), within("T", 3) | within("M wemm", 3)]
            lines.append(f'| {name} {query_type} | {mask.sum()} | ' + " | ".join(f'{value[mask].mean():.3f}' for value in values) + " |")

    # 4) 매체 질문별 순위 (0 = 30등 안에 없음)
    lines += ["\n### 매체 질문별 정답 순위 (0 = 없음)", "| 질문 | T | M gemma | M wemm | T+M gemma |", "|---|---:|---:|---:|---:|"]
    for position, qid in enumerate(media["qids"]):
        values = [str(media["ranks"][system][position]) for system in ["T", "M gemma", "M wemm", "T+M gemma"]]
        lines.append(f'| {query_by_id[qid]["question"]} | ' + " | ".join(values) + " |")

    with open(f'{EVAL_DIR}/runs/stage0_extra.md', "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
