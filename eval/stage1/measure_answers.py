#----------------------------------------------------------------------
# 답 정답률 측정 — deepagent 의 measure_v2.py 를 저장 방식만 바꿔 그대로 돌림
# - 실행 : deepagent/.venv/bin/python measure_answers.py uni   |   … measure_answers.py mongo   [--limit 3]
# - 결과 : runs/ui001_<방식>_v2.jsonl   (100문항 약 20분, 8085 를 혼자 써야 함)
#----------------------------------------------------------------------
import asyncio
import os
import sys

from common import HERE, PROJECTS

sys.path.insert(0, os.path.join(PROJECTS, "deepagent", "tests", "eval"))
import measure_v2

backend = sys.argv[1]
load_original = measure_v2.load_config


# 설정에서 저장 방식만 바꿈
def load_with_backend()->dict:
    config = load_original()
    config["store"]["backend"] = backend
    config["store"]["uni"]["dir"] = os.path.join(HERE, "data")
    return config


measure_v2.load_config = load_with_backend
db_name = {"uni": "uni_v2", "mongo": "deepagent_uni_v2_nfc"}[backend]
sys.argv = ["measure_v2.py", "--db", db_name, "--name", f'ui001_{backend}_v2', "--out", os.path.join(HERE, "runs")] + sys.argv[2:]
asyncio.run(measure_v2.main())
