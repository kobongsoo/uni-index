#----------------------------------------------------------------------
# 매체 처리기 대리 — 한 번 푼 파일의 결과를 두었다가 그대로 돌려줌 (측정용)
# - 까닭 : 저장소 넷이 똑같은 그림을 받게 하고, 3D 를 네 번 그리는 시간을 줄인다
# - 쓰임 : 설정 media.worker.command = [파이썬, cached_worker.py, 둘 폴더, 진짜 처리기 …]
#----------------------------------------------------------------------
import hashlib
import os
import shutil
import subprocess
import sys


def main():
    cache_dir, command, arguments = sys.argv[1], [sys.executable, sys.argv[2]], sys.argv[3:]
    if "--version" in arguments:
        sys.exit(subprocess.run(command + arguments).returncode)
    path = arguments[arguments.index("--input") + 1]
    out_dir = arguments[arguments.index("--out-dir") + 1]
    with open(path, "rb") as f:
        name = hashlib.sha256(f.read()).hexdigest() + os.path.splitext(path)[1].lower()
    kept = os.path.join(cache_dir, name)
    if not os.path.isdir(kept):
        code = subprocess.run(command + arguments).returncode
        if code != 0:
            sys.exit(code)
        shutil.copytree(out_dir, f'{kept}.{os.getpid()}')
        os.replace(f'{kept}.{os.getpid()}', kept)
        return
    shutil.copytree(kept, out_dir, dirs_exist_ok=True)


main()
