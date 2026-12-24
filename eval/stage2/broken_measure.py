#----------------------------------------------------------------------
# 깨진 파일 시험 (SC-005) — 진짜 도면 · 그림을 자르거나 망가뜨려 진짜 처리기로 색인
# - 실행 : ../.venv/bin/python broken_measure.py      (임베딩 서버 8091 필요)
# - 확인 : 이 프로그램이 끝나지 않고, 실패한 파일마다 이유가 있고, 성한 파일은 그대로 찾아짐
#----------------------------------------------------------------------
import glob
import os
import random
import shutil
import tempfile

from engine_measure import DOCS, OPTIONS, ROOT, UniIndex


def main():
    random.seed(20261224)
    folder = tempfile.mkdtemp(prefix="깨진파일_")
    sources = []
    for pattern in ["*.dxf", "*.dwg", "*.png", "*.jpg"]:
        sources += sorted(glob.glob(f'{DOCS}/{pattern}'))[3:5]
    for number, path in enumerate(sources):
        extension = os.path.splitext(path)[1]
        with open(path, "rb") as f:
            data = f.read()
        shutil.copyfile(path, f'{folder}/성한것{number}{extension}')
        for percent in [10, 60]:                                    # 앞부분만 남김
            with open(f'{folder}/잘림{number}_{percent}{extension}', "wb") as f:
                f.write(data[:len(data) * percent // 100])
        noisy = bytearray(data)                                     # 1% 를 아무 값으로
        for _ in range(max(len(data) // 100, 1)):
            noisy[random.randrange(len(noisy))] = random.randrange(256)
        with open(f'{folder}/잡음{number}{extension}', "wb") as f:
            f.write(noisy)
        with open(f'{folder}/엉뚱{number}{extension}', "wb") as f:
            f.write(random.randbytes(3000))
    index = UniIndex(f'{ROOT}/rust/target/release/libuni_index.dylib', options={**OPTIONS, "db": f'{folder}/시험.db'})
    report = index.call("index", {"path": folder, "groups": ["all"]})
    failed = {os.path.basename(item["path"]): item["reason"] for item in report["failed"]}
    print({key: report[key] for key in ["total", "added", "stopped", "elapsed_sec"]}, "실패", len(failed))
    for name, reason in failed.items():
        print("  ", name, "|", reason[:110])
    whole = [name for name in os.listdir(folder) if name.startswith("성한것")]
    print("성한 파일", len(whole), "가운데 실패", [name for name in whole if name in failed])
    hit = index.call("search_by_file", {"path": f'{folder}/{sorted(whole)[0]}', "groups": ["all"]})["hits"][0]
    print("찾기:", hit["title"], round(hit["score"], 3))
    index.close()
    shutil.rmtree(folder)


if __name__ == "__main__":
    main()
