#----------------------------------------------------------------------
# 1단계 비교에 함께 쓰는 것 — deepagent 설정 그대로 UNI-INDEX 열기
#----------------------------------------------------------------------
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROJECTS = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "bindings", "python"))

from da_app.config import load_config       # deepagent/.venv 의 파이썬으로 실행
from uni_index import UniIndex

SOURCES = {"v2": ["dataset/회사문서", "dataset/회사문서_방해문서"], "gov": ["dataset/정부문서"]}
MONGO_DBS = {"v2": "deepagent_uni_v2_nfc", "gov": "deepagent_uni_gov_tmp"}


# -in : name = 'v2' | 'gov'
def open_uni(name:str)->UniIndex:
    config = load_config()
    embed, rerank, retrieve = config["embed"], config["rerank"], config["retrieve"]
    options = {"db": os.path.join(HERE, "data", f'uni_{name}.db'),
               "embed": {"url": embed["url"], "model": embed["model"], "dim": embed["dim"]},
               "rerank": {"url": rerank["url"], "model": rerank["model"]},
               "parser": {"lib_path": config["parser"]["lib_path"], "min_version": config["parser"]["min_version"],
                          "chunk": config["parser"]["chunk"]},
               "extensions": config["index"]["extensions"],
               "search": {"branch_limit": retrieve["branch_limit"], "rrf_k": retrieve["rrf_k"], "candidates": retrieve["candidates"]}}
    return UniIndex(os.path.join(ROOT, "rust", "target", "release", "libuni_index.dylib"), options=options)
