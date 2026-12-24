#----------------------------------------------------------------------
# 평가 문서를 UNI-INDEX 로 색인하고 시간을 잰다
# - 실행 : deepagent/.venv/bin/python index_uni.py v2 gov
#----------------------------------------------------------------------
import json
import os
import sys

from common import PROJECTS, SOURCES, open_uni

for name in sys.argv[1:]:
    with open_uni(name) as index:
        for source in SOURCES[name]:
            report = index.call("index", {"path": os.path.join(PROJECTS, source), "groups": ["all"]},
                                on_progress=lambda line: print(line, flush=True))
            print(f'*{name}:{json.dumps(report, ensure_ascii=False)}', flush=True)
        print(f'*상태:{json.dumps(index.call("status"), ensure_ascii=False)}', flush=True)
