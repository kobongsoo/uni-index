#----------------------------------------------------------------------
# DA-024 3단계 — 색인할 것과 질문을 각각 색인 (질문의 장면 · 받아쓴 조각과 벡터를 얻으려고)
# - 준비 : prep.py, 서버 8091 · 8092, 사내 임베딩 (source eval/servers.env)
# - 실행 : ../.venv/bin/python build.py docs   |   ../.venv/bin/python build.py questions
# - 출력 : data/docs.db · data/questions.db
#----------------------------------------------------------------------
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f'{HERE}/../stage3', f'{HERE}/../stage2', f'{HERE}/../../bindings/python']
from engine_measure import OPTIONS, ROOT             # noqa: E402
from measure import AV                               # noqa: E402
from uni_index import UniIndex                       # noqa: E402


def open_index(name:str):
    return UniIndex(f'{ROOT}/rust/target/release/libuni_index.dylib', options={**OPTIONS, "db": f'{HERE}/data/{name}.db', "media": {**OPTIONS["media"], "av": AV}})


if __name__ == "__main__":
    name = sys.argv[1]
    with open_index(name) as index:
        report = index.call("index", {"path": f'{HERE}/data/{name}', "groups": ["all"]})
    print(name, {key: report[key] for key in ["total", "added", "skipped", "chunks", "images", "stopped", "elapsed_sec"]}, report["failed"])
