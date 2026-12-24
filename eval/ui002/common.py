#----------------------------------------------------------------------
# UI-002 측정에 함께 쓰는 것 — 저장소마다 여는 설정
#----------------------------------------------------------------------
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROJECTS = os.path.dirname(ROOT)
sys.path.insert(0, f'{ROOT}/bindings/python')

from uni_index import UniIndex                              # noqa: E402

LIBRARY = os.environ.get("UNI_LIB", f'{ROOT}/rust/target/release/libuni_index.dylib')
MONGO = "mongodb://127.0.0.1:27117/?directConnection=true"
QDRANT = "http://127.0.0.1:6333"
STORES = ["sqlite", "mongo", "qdrant", "local"]
SOURCES = {"v2": ["dataset/회사문서", "dataset/회사문서_방해문서"], "gov": ["dataset/정부문서"]}


#------------------------------------------------------------------
# 저장소 설정
# => MongoDB 는 시험용으로 따로 띄운 것 (띄우는 법은 bindings/python/tests/stores.py)
# -in : store = 'mongo', name = 'v2'
#------------------------------------------------------------------
def store_options(store:str, name:str)->dict:
    if store == "sqlite":
        return {"store": {"type": "sqlite", "path": f'{HERE}/data/{name}.db'}}
    if store == "qdrant":
        return {"store": {"type": "qdrant", "url": QDRANT, "collection": f'uni_index_test_{name}', "source": "측정"}}
    mode = "local" if store == "local" else "server"
    return {"store": {"type": "mongo", "url": MONGO, "database": f'uni_index_test_{name}_{mode}', "source": "측정", "search_mode": mode}}


# 글 색인용 전체 설정 (벡터 · 리랭커는 대리 서버)
def text_options(store_part:dict)->dict:
    parser = f'{PROJECTS}/Struct-DocParse-OCR-rust/dist/struct_docparse-0.7.0-1feb569-macos-arm64/lib/libstruct_docparse.dylib'
    from da_app.config import load_config       # deepagent/.venv 의 파이썬으로 실행
    config = load_config()
    retrieve = config["retrieve"]
    return {**store_part,
            "embed": {"url": "http://127.0.0.1:8098/embed", "model": config["embed"]["model"], "dim": config["embed"]["dim"]},
            "rerank": {"url": "http://127.0.0.1:8098/rerank", "model": config["rerank"]["model"]},
            "parser": {"lib_path": parser, "min_version": "0.7.0", "chunk": config["parser"]["chunk"]},
            "extensions": config["index"]["extensions"],
            "search": {"branch_limit": retrieve["branch_limit"], "rrf_k": retrieve["rrf_k"], "candidates": retrieve["candidates"]}}


def open_index(options:dict, library:str=LIBRARY)->UniIndex:
    return UniIndex(library, options=options)
