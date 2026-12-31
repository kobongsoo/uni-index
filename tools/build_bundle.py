#----------------------------------------------------------------------
# 배포 묶음 만들기 — 가벼운 묶음(문서)과 매체 묶음(파이썬 + 처리기)
# - 준비 : cargo build --release · 문서 파서 0.8.0 묶음 · uv (매체 묶음을 만들 때)
# - 실행 : python tools/build_bundle.py --parser ../Struct-DocParse-OCR-rust/dist/struct_docparse-0.8.0-cfc4666-macos-arm64
#          [--python-home <옮겨도 도는 파이썬 폴더>]  주면 매체 묶음도 만듦      [--offline]  새로 내려받지 않음
# - 출력 : dist/uni_index-<판>-<OS>/ · dist/uni_index-media-<판>-<OS>/ 와 각각의 압축 파일 (.tgz, 윈도우는 .zip)
# - 출처 : 파이썬은 https://github.com/astral-sh/python-build-standalone (uv python install 이 받는 것)
# - 주의 : 도는 운영체제의 묶음만 만든다. GPL 구성요소가 보이면 멈춘다 (스펙 FR-012)
#----------------------------------------------------------------------
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email import message_from_string

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SYSTEMS = {"darwin": ("macos", "libuni_index.dylib"), "win32": ("windows", "uni_index.dll"), "linux": ("linux", "libuni_index.so")}
# 처리기가 쓰지 않는 파이썬 부분
UNUSED_PYTHON = ["include", "share", "tcl", "libs", "Scripts", "BUILD", "lib/pkgconfig", "Lib/test", "Lib/idlelib", "Lib/tkinter", "Lib/ensurepip",
                 "Lib/turtledemo", "Lib/lib2to3", "Lib/pydoc_data", "Lib/site-packages"]
UNUSED_PATTERN = re.compile(r"^(itcl|tcl\d|tk\d|thread\d|libtcl|libtk|config-3|_tkinter|readline|_test|_ctypes_test|_dbm|_gdbm)", re.IGNORECASE)
SHARED_PATTERN = re.compile(r"\.(so|dylib|dll|pyd)(\.[\d.]+)?$", re.IGNORECASE)
SUFFIX_PATTERN = re.compile(rb"\.(?:dylib|dll|pyd|so[.\d]*)", re.IGNORECASE)
TAIL_PATTERN = re.compile(rb"[\w.+-]+$")
GPL_PATTERN = re.compile(r"(?<!L)(?<!Lesser )GPL|(?<!Lesser )General Public License", re.IGNORECASE)
GPL_FILES = re.compile(r"readline(?!.*edit)|gdbm|x264|x265|xvid|libredwg", re.IGNORECASE)


def system_name()->tuple:
    name, library = SYSTEMS[sys.platform]
    machine = {"arm64": "arm64", "aarch64": "arm64"}.get(platform.machine().lower(), "x64")
    return f'{name}-{machine}', library


def fresh_folder(path:str)->str:
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


# 여러 라이선스 가운데 고를 수 있으면(OR) 하나만 GPL 이 아니어도 됨
def check_license(name:str, text:str):
    choices = re.split(r"\s+OR\s+|/", text)
    if all(GPL_PATTERN.search(choice) for choice in choices):
        sys.exit(f'[error] GPL 구성요소가 있음:{name} ({text})')


def copy_licenses(source:str, target:str):
    for name in sorted(os.listdir(source)):
        path = os.path.join(source, name)
        is_license = re.match(r"(licen[cs]e|copying|notice|copyright)", name, re.IGNORECASE)
        if is_license and os.path.isfile(path):
            os.makedirs(target, exist_ok=True)
            shutil.copy(path, os.path.join(target, name))


#------------------------------------------------------------------
# 라이브러리에 들어간 Rust 묶음의 라이선스
# -out: rows = [('serde', '1.0.1', 'MIT OR Apache-2.0')]
#------------------------------------------------------------------
def rust_licenses(target:str, is_offline:bool)->list:
    host = re.search(r"host: (\S+)", subprocess.run(["rustc", "-vV"], capture_output=True, text=True, check=True).stdout).group(1)
    command = ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", host]
    output = subprocess.run(command + (["--offline"] if is_offline else []), cwd=os.path.join(ROOT, "rust"), capture_output=True, check=True)
    metadata = json.loads(output.stdout)
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    # 시험 · 빌드 때만 쓰는 것은 빼고 따라감
    found:set = set()
    waiting = [metadata["resolve"]["root"]]
    while waiting:
        node_id = waiting.pop()
        for dependency in nodes[node_id]["deps"]:
            is_normal = any(kind["kind"] is None for kind in dependency["dep_kinds"])
            if is_normal and dependency["pkg"] not in found:
                found.add(dependency["pkg"])
                waiting.append(dependency["pkg"])
    rows:list = []
    for package in sorted((packages[package_id] for package_id in found), key=lambda package: package["name"]):
        license_text = package["license"] or "확인 필요"
        check_license(package["name"], license_text)
        copy_licenses(os.path.dirname(package["manifest_path"]), os.path.join(target, f'{package["name"]}-{package["version"]}'))
        rows.append((package["name"], package["version"], license_text))
    return rows


# 파이썬 묶음의 라이선스 (휠에 적힌 것)
def python_licenses(site:str, target:str)->list:
    rows:list = []
    for name in sorted(os.listdir(site)):
        if not name.endswith(".dist-info"):
            continue
        folder = os.path.join(site, name)
        with open(os.path.join(folder, "METADATA"), encoding="utf-8") as f:
            metadata = message_from_string(f.read())
        classifiers = [value.split(" :: ")[-1] for value in metadata.get_all("Classifier", []) if value.startswith("License ::")]
        license_text = metadata.get("License-Expression") or ", ".join(classifiers) or (metadata.get("License") or "확인 필요").split("\n")[0]
        check_license(metadata["Name"], license_text)
        for parent, _, _ in os.walk(folder):
            copy_licenses(parent, os.path.join(target, name[:-len(".dist-info")], os.path.relpath(parent, folder)))
        rows.append((metadata["Name"], metadata["Version"], license_text))
    return rows


def write_license_table(path:str, title:str, rows:list, notes:str=""):
    lines = [f'# {title}', "", "| 이름 | 판 | 라이선스 |", "|---|---|---|"]
    for name, version, license_text in rows:
        lines.append(f'| {name} | {version} | {license_text} |')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n" + notes)


#------------------------------------------------------------------
# 압축 · 지문. 폴더 안 SHA256SUMS 로 옮긴 뒤 깨졌는지 볼 수 있다
#------------------------------------------------------------------
def pack(folder:str)->str:
    files:list = []
    for parent, _, names in os.walk(folder):
        files += [os.path.join(parent, name) for name in names]
    with open(os.path.join(folder, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        for path in sorted(files):
            if not os.path.islink(path):
                with open(path, "rb") as opened:
                    digest = hashlib.file_digest(opened, "sha256").hexdigest()
                f.write(f'{digest}  {os.path.relpath(path, folder).replace(os.sep, "/")}\n')
    base = os.path.basename(folder)
    if sys.platform == "win32":
        archive = f'{folder}.zip'
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as opened:
            for path in sorted(files) + [os.path.join(folder, "SHA256SUMS")]:
                opened.write(path, os.path.join(base, os.path.relpath(path, folder)))
    else:
        archive = f'{folder}.tgz'
        with tarfile.open(archive, "w:gz", compresslevel=6) as opened:
            opened.add(folder, base)
    size = sum(os.path.getsize(path) for path in files if not os.path.islink(path))
    print(f'*{base}:{size / 1e6:.0f}MB 압축 {os.path.getsize(archive) / 1e6:.0f}MB')
    return archive


#==============================================================
# 가벼운 묶음
#==============================================================
def build_light(folder:str, version:str, library:str, parser:str, is_offline:bool):
    fresh_folder(folder)
    os.makedirs(f'{folder}/lib')
    shutil.copy(os.path.join(ROOT, "rust", "target", "release", library), f'{folder}/lib')
    shutil.copytree(os.path.join(ROOT, "include"), f'{folder}/include')
    os.makedirs(f'{folder}/bindings/python')
    for name in ["uni_index.py", "pyproject.toml"]:
        shutil.copy(os.path.join(ROOT, "bindings", "python", name), f'{folder}/bindings/python')
    shutil.copytree(parser, f'{folder}/parser', ignore=shutil.ignore_patterns("examples", "__pycache__"))
    rows = rust_licenses(target=f'{folder}/licenses/rust', is_offline=is_offline)
    write_license_table(f'{folder}/licenses/THIRD_PARTY.md', "UNI-INDEX 라이브러리에 든 것", rows,
                        "\nSQLite(공유 저작물)가 rusqlite 안에 들어 있다. 문서 파서의 것은 `parser/licenses` 를 볼 것.\n")
    shutil.copy(os.path.join(ROOT, "tools", "BUNDLE_README.md"), f'{folder}/README.md')
    with open(f'{folder}/VERSION', "w", encoding="utf-8") as f:
        f.write(version + "\n")


#==============================================================
# 매체 묶음
#==============================================================
#------------------------------------------------------------------
# OpenCASCADE 가 부르지 않는 VTK 조각 지우기
# => 라이브러리 파일 안에는 부르는 라이브러리의 이름이 글자로 들어 있다. 그 이름을 따라가 닿지 않는 것만 지운다
# -out: (남긴 수, 지운 수)
#------------------------------------------------------------------
def trim_vtk(site:str)->tuple:
    libraries:dict = {}                     # {소문자 이름: 경로}
    for parent, _, names in os.walk(site):
        for name in names:
            if SHARED_PATTERN.search(name):
                libraries[name.lower()] = os.path.join(parent, name)
    waiting = [name for name, path in libraries.items() if os.path.relpath(path, site).startswith("OCP")]
    assert len(waiting) > 0, f'OCP is empty'
    needed:set = set(waiting)
    while waiting:
        with open(libraries[waiting.pop()], "rb") as f:
            data = f.read()
        # 확장자를 먼저 찾고 그 앞의 이름을 읽음 (수백 MB 를 빨리 훑으려고)
        mentioned:set = set()
        for match in SUFFIX_PATTERN.finditer(data):
            stem = TAIL_PATTERN.search(data[max(0, match.start() - 120):match.start()])
            if stem:
                mentioned.add((stem.group() + match.group()).decode().lower())
        fresh = (mentioned & set(libraries)) - needed
        needed |= fresh
        waiting += fresh
    kept = removed = 0
    for name, path in libraries.items():
        relative = os.path.relpath(path, site).lower()
        if not relative.startswith("vtk"):
            continue
        if name in needed:
            kept += 1
        else:
            os.remove(path)
            removed += 1
    return kept, removed


def build_media(folder:str, version:str, python_home:str, is_offline:bool):
    fresh_folder(folder)
    # 1) 파이썬
    python = f'{folder}/media/python'
    shutil.copytree(python_home, python, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    is_windows = sys.platform == "win32"
    library = f'{python}/Lib' if is_windows else f'{python}/lib/python3.12'
    for name in UNUSED_PYTHON:
        path = f'{library}/{name[4:]}' if name.startswith("Lib/") else f'{python}/{name}'
        shutil.rmtree(path, ignore_errors=True)
        if os.path.isfile(path):
            os.remove(path)
    for parent in [f'{python}/lib', f'{python}/DLLs', library, f'{library}/lib-dynload']:
        for name in os.listdir(parent) if os.path.isdir(parent) else []:
            path = os.path.join(parent, name)
            if UNUSED_PATTERN.match(name):
                shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    if not is_windows:
        for name in os.listdir(f'{python}/bin'):
            if name not in ["python3", "python3.12"]:
                os.remove(f'{python}/bin/{name}')
    program = f'{python}/python.exe' if is_windows else f'{python}/bin/python3.12'
    probe = "try:\n import readline\n print(readline.__doc__)\nexcept ImportError:\n print('libedit')"
    if "libedit" not in subprocess.run([program, "-c", probe], capture_output=True, text=True, check=True).stdout:
        sys.exit("[error] 파이썬에 GNU readline 이 들어 있음")

    # 2) 처리기가 쓰는 묶음
    site = f'{library}/site-packages'
    command = ["uv", "pip", "install", "--quiet", "--python", program, "--target", site, "--link-mode", "copy", "--only-binary", ":all:",
               "-r", os.path.join(ROOT, "worker", "requirements.txt")]
    subprocess.run(command + (["--offline"] if is_offline else []), check=True)
    kept, removed = trim_vtk(site)
    print(f'*VTK 조각:{kept}개 남김 · {removed}개 지움')
    shutil.rmtree(f'{site}/bin', ignore_errors=True)
    shutil.rmtree(f'{site}/matplotlib/tests', ignore_errors=True)

    # 3) 처리기와 라이선스
    os.makedirs(f'{folder}/media/worker')
    for name in ["uni_media_worker.py", "uni_cad3d.py", "uni_pdf.py", "uni_av_worker.py", "requirements.txt"]:
        shutil.copy(os.path.join(ROOT, "worker", name), f'{folder}/media/worker')
    licenses = f'{folder}/licenses-media'
    rows = python_licenses(site=site, target=f'{licenses}/python')
    shutil.copy(f'{library}/LICENSE.txt' if os.path.exists(f'{library}/LICENSE.txt') else f'{python}/LICENSE.txt', f'{licenses}/PYTHON.txt')
    for name in os.listdir(os.path.join(ROOT, "licenses")):
        shutil.copy(os.path.join(ROOT, "licenses", name), licenses)
    for parent, _, names in os.walk(f'{folder}/media'):
        for name in names:
            if SHARED_PATTERN.search(name) and GPL_FILES.search(name):
                sys.exit(f'[error] GPL 로 보이는 파일:{os.path.join(parent, name)}')
    write_license_table(f'{licenses}/THIRD_PARTY.md', "매체 묶음에 든 것", [("Python", "3.12", "PSF-2.0")] + rows,
                        "\n- `cadquery-ocp` 안의 OpenCASCADE 는 LGPL 2.1 이다 → [OPENCASCADE.md](OPENCASCADE.md)\n"
                        "- 리눅스 · 윈도우의 numpy 에는 GCC 실행 라이브러리(libgfortran 등, GPL-3.0 + GCC Runtime Library Exception)가 함께 들어 있다. "
                        "이 예외 덕분에 부르는 프로그램에는 GPL 이 적용되지 않는다.\n")
    # 읽기 전용 폴더에 두어도 빨리 뜨게 미리 번역. 압축을 풀며 시간이 바뀌어도 쓰게 시간은 보지 않음
    subprocess.run([program, "-m", "compileall", "-q", "--invalidation-mode", "unchecked-hash", library], stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parser", required=True, help="struct_docparse 0.8.0 묶음 폴더")
    parser.add_argument("--python-home", default="", help="옮겨도 도는 파이썬 3.12 폴더. 비우면 매체 묶음은 만들지 않음")
    parser.add_argument("--out", default=os.path.join(ROOT, "dist"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-pack", action="store_true", help="압축하지 않음")
    args = parser.parse_args()
    assert os.path.isdir(f'{args.parser}/lib'), f'parser is wrong'
    with open(os.path.join(ROOT, "rust", "Cargo.toml"), "rb") as f:
        version = tomllib.load(f)["package"]["version"]
    system, library = system_name()
    folders = [os.path.join(args.out, f'uni_index-{version}-{system}')]
    build_light(folder=folders[0], version=version, library=library, parser=args.parser, is_offline=args.offline)
    if args.python_home != "":
        folders.append(os.path.join(args.out, f'uni_index-media-{version}-{system}'))
        build_media(folder=folders[1], version=version, python_home=os.path.realpath(args.python_home), is_offline=args.offline)
    if not args.no_pack:
        for folder in folders:
            pack(folder)


if __name__ == "__main__":
    main()
