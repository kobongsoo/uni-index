#----------------------------------------------------------------------
# 눈가림 채점 — 두 방식의 답을 섞어 어느 쪽인지 모르게 판정하고, 판정 뒤 방식별 파일로 되돌림
# - 만들기 : python3 blind.py make    → runs/judge/packets_01.jsonl … (AgenticRAG 의 판정 지침 모양)
# - 되돌리기: python3 blind.py split   → AgenticRAG/eval/ac/verdicts_ui001_<방식>_v2_01.jsonl
#----------------------------------------------------------------------
# - 같은 문항의 두 답은 같은 묶음에 넣어 같은 판정자가 본다. 글자까지 같은 답은 한 번만 판정한다
#----------------------------------------------------------------------
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AC_DIR = os.path.join(HERE, "..", "..", "..", "AgenticRAG", "eval", "ac")
JUDGE_DIR = os.path.join(HERE, "runs", "judge")
SIDES = ["uni", "mongo"]
BATCHES = 5


def read_rows(path:str)->list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path:str, rows:list):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# 방식별 원래 판정 묶음 → {문항 id: 묶음 줄}
def read_side(side:str)->dict:
    found:dict = {}
    for number in [1, 2, 3]:
        for row in read_rows(f'{AC_DIR}/packets_ui001_{side}_v2_{number:02d}.jsonl'):
            found[row["pid"].split("-", 1)[1]] = row
    return found


def make():
    os.makedirs(JUDGE_DIR, exist_ok=True)
    packets = {side: read_side(side) for side in SIDES}
    assert set(packets["uni"]) == set(packets["mongo"]), "문항이 다름"
    random_order = random.Random(20261224)
    item_ids = sorted(packets["uni"])
    random_order.shuffle(item_ids)
    batches:list = [[] for _ in range(BATCHES)]
    key:dict = {}                                       # 가린 번호 → [(방식, 원래 번호)]
    for index, item_id in enumerate(item_ids):
        rows = {side: packets[side][item_id] for side in SIDES}
        same = rows["uni"]["answer"].strip() == rows["mongo"]["answer"].strip()
        groups = [SIDES] if same else [[side] for side in random_order.sample(SIDES, 2)]
        for group in groups:
            blind_id = f'x{len(key) + 1:04d}'
            key[blind_id] = [(side, rows[side]["pid"]) for side in group]
            batches[index % BATCHES].append({**rows[group[0]], "pid": blind_id})
    for number, batch in enumerate(batches):
        random_order.shuffle(batch)
        write_rows(f'{JUDGE_DIR}/packets_{number + 1:02d}.jsonl', batch)
    with open(f'{JUDGE_DIR}/key.json', "w", encoding="utf-8") as f:
        json.dump(key, f)
    same_count = sum(len(sides) == 2 for sides in key.values())
    print(f'*문항 {len(item_ids)} · 글자까지 같은 답 {same_count} · 판정할 답 {len(key)} · 묶음 {[len(batch) for batch in batches]}')


def split():
    with open(f'{JUDGE_DIR}/key.json', encoding="utf-8") as f:
        key = json.load(f)
    results:dict = {side: [] for side in SIDES}
    seen:set = set()
    for number in range(1, BATCHES + 1):
        for row in read_rows(f'{JUDGE_DIR}/verdicts_{number:02d}.jsonl'):
            assert row["pid"] not in seen, row["pid"]
            assert len(row["tp"]) + len(row["fn"]) > 0, f'정답 사실이 없음:{row["pid"]}'
            seen.add(row["pid"])
            for side, pid in key[row["pid"]]:
                results[side].append({**row, "pid": pid})
    assert seen == set(key), f'빠진 판정:{set(key) - seen}'
    for side in SIDES:
        write_rows(f'{AC_DIR}/verdicts_ui001_{side}_v2_01.jsonl', results[side])
        print(f'*{side}: {len(results[side])}개')


{"make": make, "split": split}[sys.argv[1]]()
