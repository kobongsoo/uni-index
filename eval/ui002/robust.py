#----------------------------------------------------------------------
# SC-005 · SC-006 — 색인하는 프로그램을 억지로 끄기 20번, 색인 잠금을 여덟이 동시에 다투기 50번
# - 실행 : deepagent/.venv/bin/python robust.py qdrant      (sqlite · mongo · local · qdrant)
# - 자료 : 임시 폴더의 짧은 글 40개, 임베딩은 시험용 가짜 서버
# - 끄기 : 문서 1 ~ 38개가 끝난 때 가운데 아무 때나 끄고 (이미 끝난 뒤에 끈 것은 세지 않음), 끌 때마다 앞 색인이 빠짐없이 나오는지, 다음 색인 뒤 남은 줄이 없는지 봄
#----------------------------------------------------------------------
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = f'{HERE}/../../bindings/python/tests'
STORE = sys.argv[1]
os.environ["UNI_TEST_STORE"] = STORE
os.environ["UNI_TEST_NAME"] = f'uni_index_test_robust_{STORE}'
sys.path[:0] = [TESTS, f'{TESTS}/../..', f'{TESTS}/..']

import test_store                                                   # noqa: E402
from stores import clear_store, store_options                       # noqa: E402
from test_uni_index import DIM, LIB_PATH, PARSER, TOKENIZER, FakeServer      # noqa: E402
from uni_index import UniIndex                                      # noqa: E402

CRASHES, LOCK_ROUNDS, RIVALS = 20, 50, 8
LONGEST_WAIT = 5.0 if STORE == "mongo" else 0.01      # MongoDB 는 모아 쓴 뒤 몇 초 기다렸다가 바꾸므로 그때도 끄게


def write_files(folder:str, number:int):
    for index in range(40):
        with open(f'{folder}/문서{index:02d}.md', "w", encoding="utf-8") as f:
            f.write(f'# 문서 {index}\n\n## 내용\n\n고유번호 가{index}나 문서의 {number}번째 고침입니다.\n')


# 꺼진 프로그램의 잠금은 2분 뒤 풀리므로 시험에서는 바로 지남
def expire_lock(path:str):
    if STORE == "sqlite":
        # 다른 프로그램으로 => 한 프로그램 안에서 SQLite 라이브러리 둘(파이썬 것 · UNI-INDEX 것)이 같은 파일을 열면 파일 잠금이 깨짐
        code = "import sqlite3, sys; c = sqlite3.connect(sys.argv[1]); c.execute('UPDATE locks SET expires_at = 0'); c.commit(); c.close()"
        subprocess.run([sys.executable, "-c", code, path], check=True)
        return
    test_store.release_lock()


def main():
    start_time = time.time()
    server = FakeServer()
    clear_store()
    with tempfile.TemporaryDirectory() as folder:
        path = f'{folder}/시험.db'
        os.mkdir(f'{folder}/문서')
        options = {**store_options(path=path), "embed": {"url": server.url + "/embed", "model": "fake", "dim": DIM, "retries": 1},
                   "parser": {"lib_path": PARSER, "min_version": "0.7.0", "chunk": {"tokenizer": TOKENIZER, "tokens": 64, "overlap": 0, "min_tokens": 4}}}
        write_files(f'{folder}/문서', number=0)
        index = UniIndex(LIB_PATH, options=options)
        request = {"path": f'{folder}/문서', "groups": ["all"]}
        assert index.call("index", request)["added"] == 40

        # 1) 억지로 끄기
        rng = random.Random(20261224)
        missing = leftover = interrupted = 0
        number = 0
        while interrupted < CRASHES and number < CRASHES * 6:
            number += 1
            write_files(f'{folder}/문서', number=number)
            child = subprocess.Popen([sys.executable, "-c", test_store.CRASH, TESTS, json.dumps(options), request["path"]], stdout=subprocess.PIPE, text=True)
            for _ in range(rng.randint(1, 38)):             # 문서 1 ~ 38개가 끝난 뒤
                child.stdout.readline()
            time.sleep(rng.uniform(0, LONGEST_WAIT))
            interrupted += child.poll() is None
            child.kill()
            child.wait()
            documents = index.call("list_documents")["documents"]
            missing += 40 - sum(document["status"] == "ok" for document in documents)
            for document in documents:                      # 문서마다 원문과 조각이 짝이 맞는지
                text = index.call("get_document", {"doc_id": document["doc_id"], "groups": ["all"]})["text"]
                missing += document["title"].replace("문서", "문서 ").replace(" 0", " ") not in text.replace("\n", " ")
            found = index.call("search", {"query": "고유번호 문서의 고침", "groups": ["all"], "top_k": 100})
            missing += len(found["hits"]) == 0
            expire_lock(path)
            if number % 5 == 0:                             # 가끔은 이어서 끝내고, 나머지는 꺼진 채로 또 끔
                report = index.call("index", request)
                assert report["stopped"] == "" and report["failed"] == [], report
                if STORE != "sqlite":
                    try:
                        test_store.assert_no_leftover(index)
                    except AssertionError as e:
                        leftover += 1
                        print("남은 줄:", str(e)[:200])
        print(f'*{STORE} 색인 중에 끔:{interrupted}번(시도 {number}) 사라진 문서:{missing} 치운 뒤 남은 줄:{leftover}', flush=True)

        # 2) 잠금 다투기 => 얻은 쪽이 첫 문서를 끝낼 때 겹친 것이 있는지 셈
        rivals = [UniIndex(LIB_PATH, options=options) for _ in range(RIVALS)]
        small = {**request, "path": f'{folder}/문서/문서00.md', "force": True}
        overlaps = nobody = 0
        for _ in range(LOCK_ROUNDS):
            gate, busy, lock = threading.Barrier(RIVALS), [0, 0, 0], threading.Lock()

            def fight(rival:UniIndex):
                def on_progress(_line:str):
                    with lock:                              # busy = [지금 색인하는 수, 가장 많을 때, 얻은 수]
                        busy[0] += 1
                        busy[1] = max(busy[1], busy[0])
                        busy[2] += 1
                    time.sleep(0.03)
                    with lock:
                        busy[0] -= 1
                gate.wait()
                rival.call("index", small, on_progress=on_progress)
            threads = [threading.Thread(target=fight, args=(rival,)) for rival in rivals]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            overlaps += busy[1] > 1
            nobody += busy[2] == 0
        print(f'*{STORE} 잠금:{LOCK_ROUNDS}번 × {RIVALS} 겹침:{overlaps} 아무도 못 얻음:{nobody}  {time.time() - start_time:.0f}초', flush=True)
        for opened in [index, *rivals]:
            opened.close()
    clear_store()
    server.http.shutdown()


if __name__ == "__main__":
    main()
