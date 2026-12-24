#----------------------------------------------------------------------
# 3D 캐드 풀기 — STEP · IGES · STL 하나를 글(부품 이름)과 그림 세 장으로
# - 설치 : pip install numpy pillow cadquery-ocp      (STL 만 쓰면 cadquery-ocp 없이도 됨)
# - 실행 : 직접 실행하지 않는다. uni_media_worker.py 가 3D 파일일 때만 불러 씀
# - 출처 : https://dev.opencascade.org/doc/overview/html/   글 뽑기는 cli_decide/src/cad/cad_worker.py 를 참고
# - 주의 : 상용 원본(SLDPRT · CATPart · IPT 등)은 읽을 수 없다 => STEP 으로 내보내 넣는다
#          작성자 이름과 파일 경로는 글에 넣지 않는다 => 검색 결과에 사람 이름이 드러나지 않게
#----------------------------------------------------------------------
import os
import re

import numpy as np
from PIL import Image

from uni_media_worker import MAX_TEXT_CHARS, MAX_TEXTS, MediaError, save_picture

STEP_EXTENSIONS = [".step", ".stp"]
IGES_EXTENSIONS = [".iges", ".igs"]
MAX_FILE_BYTES = 500_000_000
MAX_TEXT_BYTES = 30_000_000         # 글을 찾을 앞부분
MAX_TRIANGLES = 4_000_000
VIEW_SIZE = 1200                    # 이 크기로 그린 뒤 반으로 줄임 (계단 모양을 없앰)
SAMPLE_BLOCK = 4_000_000            # 한 번에 계산할 점의 수 (메모리)
CREASE = 0.90                       # 이웃한 점의 면 방향(내적)이 이보다 다르면 모서리 (약 25도)
DEPTH_STEP = 0.012                  # 깊이가 이만큼(모델 크기 비율) 뛰면 윤곽선
STEP_NAMES = ["PRODUCT", "ORGANIZATION", "DOCUMENT", "DESCRIPTIVE_REPRESENTATION_ITEM", "TEXT_LITERAL", "FILE_DESCRIPTION"]
SECURITY_NAMES = ["SECURITY_CLASSIFICATION", "SECURITY_CLASSIFICATION_LEVEL"]
PATH_PATTERN = re.compile(r"[A-Za-z]:[\\/]|\\\\|/(?:Users|home)/")


#==============================================================
# 글
#==============================================================
class TextList:

    def __init__(self):
        self.texts:dict = {}                    # 순서를 지키는 집합처럼 씀

    def add(self, text:str, prefix:str=""):
        cleaned = " ".join(text.split())[:MAX_TEXT_CHARS]
        has_letter = any(letter.isalpha() for letter in cleaned)
        if has_letter and len(self.texts) < MAX_TEXTS and not PATH_PATTERN.search(cleaned):
            self.texts.setdefault(prefix + cleaned, None)


# 앞부분을 글로 => 규격은 ASCII 이지만 한글을 그대로 쓴 파일도 있음
def read_text(path:str)->str:
    with open(path, "rb") as f:
        data = f.read(MAX_TEXT_BYTES)
    for encoding in ["utf-8", "cp949"]:
        # 앞부분만 읽어 마지막 글자가 잘렸을 수 있으므로 끝 몇 바이트를 떼고도 해 본다
        for cut in range(4):
            try:
                return data[:len(data) - cut].decode(encoding)
            except UnicodeDecodeError:
                continue
    return data.decode("latin-1")


#------------------------------------------------------------------
# STEP 문자열의 특수 부호 풀기 (ISO 10303-21)
# -in : raw = "\\X2\\B3C4BA74\\X0\\ 01"
# -out: '도면 01'
#------------------------------------------------------------------
def decode_step(raw:str)->str:
    def wide(match):
        return bytes.fromhex(match.group(1)).decode("utf-16-be", "replace")

    def widest(match):
        return bytes.fromhex(match.group(1)).decode("utf-32-be", "replace")

    raw = re.sub(r"\\X2\\((?:[0-9A-Fa-f]{4})*)\\X0\\", wide, raw)
    raw = re.sub(r"\\X4\\((?:[0-9A-Fa-f]{8})*)\\X0\\", widest, raw)
    raw = re.sub(r"\\X\\([0-9A-Fa-f]{2})", lambda match: chr(int(match.group(1), 16)), raw)
    raw = re.sub(r"\\S\\(.)", lambda match: chr(ord(match.group(1)) + 128), raw)
    return raw.replace("''", "'").replace("\\\\", "\\")


# STEP 에서 부품 이름 · 설명 · 조직 · 보안 표시
def step_texts(path:str, found:TextList):
    names = "|".join(STEP_NAMES + SECURITY_NAMES)
    # 이름( … ); 한 덩어리. 문자열 안의 괄호와 ; 는 문자열째 건너뜀
    pattern = re.compile(r"\b(" + names + r")\s*\(((?:[^';]|'(?:[^']|'')*')*)\)\s*;")
    for match in pattern.finditer(read_text(path)):
        strings = [decode_step(raw) for raw in re.findall(r"'((?:[^']|'')*)'", match.group(2))]
        for value in strings:
            found.add(value, prefix="보안 분류: " if match.group(1) in SECURITY_NAMES else "")


#------------------------------------------------------------------
# IGES 에서 시작 구역의 설명 글 · 제품 이름 · 조직 · 주석
# => 한 줄이 80칸이고 73번째 칸이 구역 이름. 글은 '5HHELLO' 처럼 길이를 앞에 적음
#------------------------------------------------------------------
def iges_texts(path:str, found:TextList):
    sections:dict = {"S": [], "G": [], "P": []}
    for line in read_text(path).splitlines():
        if len(line) >= 73 and line[72] in sections:
            width = 64 if line[72] == "P" else 72
            sections[line[72]].append(line[:width])
    found.add(" ".join(sections["S"]))

    # 전역 구역 => 3 제품, 22 조직 (21 작성자와 4 파일 이름은 넣지 않음)
    text = "".join(sections["G"])
    values:list = []
    position = 0
    while position < len(text):
        match = re.compile(r"\s*(\d+)H").match(text, position)
        if match:
            end = match.end() + int(match.group(1))
            values.append(text[match.end():end])
            position = end + 1
            continue
        end = text.find(",", position)
        if end == -1:
            break
        values.append(text[position:end])
        position = end + 1
    for number in [3, 22]:
        if number <= len(values) and values[number - 1].lower() != "unknown":
            found.add(values[number - 1])

    # 주석 글
    text = "".join(sections["P"])
    for match in re.finditer(r"(?<![0-9A-Za-z.])(\d{1,4})H", text):
        found.add(text[match.end():match.end() + int(match.group(1))])


#==============================================================
# 모양 → 삼각형
#==============================================================
#------------------------------------------------------------------
# STL 읽기
# -out: triangles = (N, 3, 3) 실수
#------------------------------------------------------------------
def read_stl(path:str, found:TextList | None=None):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(84)
        count = int.from_bytes(head[80:84], "little")
        is_binary = len(head) == 84 and size >= 84 + count * 50 and count > 0
        if is_binary and count > MAX_TRIANGLES:
            raise MediaError(f'3D 모델이 너무 큼: 삼각형 {count:,}개')
        if is_binary:
            row = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("extra", "<u2")])
            triangles = np.frombuffer(f.read(count * 50), dtype=row)["points"].astype(np.float64)
            name = head[:80].split(b"\0")[0]
        else:
            data = head + f.read()
            if b"facet" not in data[:4096].lower():
                raise MediaError("STL 파일이 아님")
            name = data.split(b"\n", 1)[0].strip()[5:]
            numbers = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data, re.IGNORECASE)
            if len(numbers) > MAX_TRIANGLES * 3:
                raise MediaError(f'3D 모델이 너무 큼: 삼각형 {len(numbers) // 3:,}개')
            try:
                points = np.array(numbers, dtype="S32").astype(np.float64)
            except ValueError as e:
                raise MediaError(f'STL 의 숫자가 잘못됨: {e}') from e
            triangles = points[:len(points) // 3 * 3].reshape(-1, 3, 3)
    if found is not None:
        found.add(name.decode("utf-8", "replace"))
    return triangles


#------------------------------------------------------------------
# STEP · IGES → 삼각형 (OpenCASCADE 로 읽어 STL 로 나눈 뒤 다시 읽음)
#------------------------------------------------------------------
def read_brep(path:str, out_dir:str, is_step:bool):
    try:
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.IGESControl import IGESControl_Reader
        from OCP.STEPControl import STEPControl_Reader
        from OCP.StlAPI import StlAPI_Writer
    except ImportError as e:
        raise MediaError(f'3D 캐드(STEP · IGES)를 푸는 프로그램이 없음: {e}') from e
    reader = STEPControl_Reader() if is_step else IGESControl_Reader()
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise MediaError("3D 파일을 읽을 수 없음")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise MediaError("3D 파일에 모양이 없음")
    BRepMesh_IncrementalMesh(shape, 0.01, True, 0.5, True)      # 모서리 길이의 1%, 각도 0.5 라디안 안쪽으로 나눔
    mesh_path = os.path.abspath(os.path.join(out_dir, "mesh.stl"))
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    # 윈도우의 OpenCASCADE 는 한글이 든 경로에 쓰지 못함 => 그 폴더로 옮겨 가 이름만 넘김
    before = os.getcwd()
    os.chdir(out_dir)
    try:
        is_written = writer.Write(shape, "mesh.stl")
    finally:
        os.chdir(before)
    if not is_written:
        raise MediaError("3D 모양에 면이 없음 (선만 있는 파일)")
    return read_stl(mesh_path)


#==============================================================
# 그리기 (깊이 버퍼)
#==============================================================
#------------------------------------------------------------------
# 한 방향에서 보이는 면 찾기
# -in : triangles = (N, 3, 3) 가운데를 0, 가장 긴 쪽 절반을 1 로 맞춘 것
# -in : right · up · toward = 화면의 오른쪽 · 위 · 보는 사람 쪽 방향
# -out: face = (크기, 크기) 보이는 삼각형 번호 (없으면 -1), depth = 깊이 (클수록 가까움)
#------------------------------------------------------------------
def rasterize(triangles, right, up, toward, size:int):
    points = triangles @ np.stack([right, up, toward], axis=1)
    span = float(np.abs(points[..., :2]).max()) or 1.0          # 이 방향에서 화면에 꽉 차게
    scale = size * 0.46 / span
    x = size / 2 + points[..., 0] * scale
    y = size / 2 - points[..., 1] * scale
    z = points[..., 2]
    left = np.floor(x.min(axis=1)).astype(np.int64)
    top = np.floor(y.min(axis=1)).astype(np.int64)
    width = np.floor(x.max(axis=1)).astype(np.int64) - left + 1
    height = np.floor(y.max(axis=1)).astype(np.int64) - top + 1
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    depth = np.full(size * size, -np.inf)
    face = np.full(size * size, -1, np.int64)

    # 비슷한 크기의 삼각형끼리 한꺼번에 (칸 수를 2배씩 올린 묶음)
    longest = np.maximum(width, height)
    side = 2
    while side // 2 < size + 2:
        in_group = np.flatnonzero((longest <= side) & (longest > (side // 2 if side > 2 else 0)) & (np.abs(area) > 1e-9))
        grid_y, grid_x = [axis.ravel() for axis in np.mgrid[0:side, 0:side]]
        block = max(1, SAMPLE_BLOCK // (side * side))
        for start in range(0, len(in_group), block):
            rows = in_group[start:start + block]
            pixel_x = left[rows, None] + grid_x
            pixel_y = top[rows, None] + grid_y
            sample_x, sample_y = pixel_x + 0.5, pixel_y + 0.5
            # 점이 삼각형 안인지 => 세 꼭짓점의 몫이 모두 0 이상
            x0, x1, x2 = [x[rows, corner, None] for corner in range(3)]
            y0, y1, y2 = [y[rows, corner, None] for corner in range(3)]
            share1 = ((sample_x - x0) * (y2 - y0) - (x2 - x0) * (sample_y - y0)) / area[rows, None]
            share2 = ((x1 - x0) * (sample_y - y0) - (sample_x - x0) * (y1 - y0)) / area[rows, None]
            is_inside = (share1 >= -1e-6) & (share2 >= -1e-6) & (share1 + share2 <= 1 + 1e-6)
            is_inside &= (pixel_x >= 0) & (pixel_x < size) & (pixel_y >= 0) & (pixel_y < size)
            z0, z1, z2 = [z[rows, corner, None] for corner in range(3)]
            value = (z0 + share1 * (z1 - z0) + share2 * (z2 - z0))[is_inside]
            place = (pixel_y * size + pixel_x)[is_inside]
            owner = np.broadcast_to(rows[:, None], is_inside.shape)[is_inside]
            # 이미 있는 것보다 가까운 점만, 먼 것부터 => 같은 자리에 여럿이면 마지막에 쓴 가장 가까운 것이 남음
            is_nearer = value > depth[place]
            value, place, owner = value[is_nearer], place[is_nearer], owner[is_nearer]
            order = np.argsort(value, kind="stable")
            depth[place[order]] = value[order]
            face[place[order]] = owner[order]
        side *= 2
    return face.reshape(size, size), depth.reshape(size, size)


# 앞쪽에서 비춘 회색 그림
def shade_view(triangles, normals, right, up, toward):
    face, _ = rasterize(triangles, right, up, toward, VIEW_SIZE)
    light = toward * 0.75 + up * 0.55 - right * 0.35
    light = light / np.linalg.norm(light)
    facing = normals * np.sign(normals @ toward)[:, None]       # 면이 뒤집힌 파일도 보는 쪽을 밝게
    level = 70 + 165 * np.clip(facing @ light, 0, 1)
    picture = np.where(face >= 0, level[face], 255).astype(np.uint8)
    # 윤곽을 조금 어둡게 => 흰 바탕과 밝은 면이 섞이지 않게
    return Image.fromarray(np.where(find_lines(face, None, normals), 40, picture).astype(np.uint8))


#------------------------------------------------------------------
# 선이 될 자리 => 바탕과의 경계 · 면이 꺾인 곳 · 깊이가 뛰는 곳
#------------------------------------------------------------------
def find_lines(face, depth, normals):
    is_line = np.zeros(face.shape, bool)
    for axis in [0, 1]:
        here = [slice(None), slice(None)]
        there = [slice(None), slice(None)]
        here[axis], there[axis] = slice(None, -1), slice(1, None)
        here, there = tuple(here), tuple(there)
        first, second = face[here], face[there]
        is_edge = (first >= 0) != (second >= 0)
        if depth is not None:
            is_both = (first >= 0) & (second >= 0) & (first != second)
            same = np.abs(np.einsum("ij,ij->i", normals[first[is_both]], normals[second[is_both]]))
            jump = np.abs(depth[here][is_both] - depth[there][is_both])
            is_edge[is_both] = (same < CREASE) | (jump > DEPTH_STEP * 2)
        is_line[here] |= is_edge
        is_line[there] |= is_edge
    return is_line


# 정면 · 윗면 · 옆면을 한 장에 (도면의 삼면도처럼)
def line_sheet(triangles, normals):
    x, y, z = np.eye(3)
    size = VIEW_SIZE // 2
    sheet = Image.new("L", (VIEW_SIZE, VIEW_SIZE), 255)
    for number, (right, up, toward) in enumerate([(x, z, -y), (y, z, x), (x, y, z)]):
        face, depth = rasterize(triangles, right, up, toward, size)
        picture = Image.fromarray(np.where(find_lines(face, depth, normals), 0, 255).astype(np.uint8))
        sheet.paste(picture, (size * (number % 2), size * (number // 2)))
    return sheet


#------------------------------------------------------------------
# 3D 파일 하나
# -out: 처리기 결과 사전 (kind 는 2D 도면과 다른 'cad3d' => 찾은 결과도 따로 나옴)
#------------------------------------------------------------------
def process_cad3d(path:str, out_dir:str)->dict:
    extension = os.path.splitext(path)[1].lower()
    size = os.path.getsize(path)
    if size == 0:
        raise MediaError("빈 파일")
    if size > MAX_FILE_BYTES:
        raise MediaError(f'3D 파일이 너무 큼: {size // 1_000_000:,}MB')
    found = TextList()
    warnings:list = []

    # 1) 글과 모양. 모양을 못 읽어도 글이 있으면 글로는 찾을 수 있게
    if extension in STEP_EXTENSIONS:
        step_texts(path, found)
    elif extension in IGES_EXTENSIONS:
        iges_texts(path, found)
    images:list = []
    try:
        if extension == ".stl":
            triangles = read_stl(path, found)
        else:
            triangles = read_brep(path, out_dir, is_step=extension in STEP_EXTENSIONS)
        images = draw(triangles, out_dir, found, has_unit=extension in STEP_EXTENSIONS)
    except MediaError as e:
        if len(found.texts) == 0:
            raise
        warnings.append(f'그림으로 그리지 못함: {e}')
    return {"kind": "cad3d", "format": extension[1:], "texts": list(found.texts), "images": images, "warnings": warnings}


# 그림 세 장. 크기의 단위는 STEP 만 믿을 수 있음 (IGES 는 단위를 안 적은 파일이 있음)
def draw(triangles, out_dir:str, found:TextList, has_unit:bool)->list:
    triangles = triangles[np.isfinite(triangles).all(axis=(1, 2))]
    if len(triangles) == 0:
        raise MediaError("3D 모양에 면이 없음")
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    half = float((high - low).max()) / 2
    if half <= 0:
        raise MediaError("3D 모양의 크기가 0")
    found.add("크기 " + " × ".join(f'{length:.4g}' for length in high - low) + (" mm" if has_unit else ""))
    triangles = (triangles - (low + high) / 2) / half
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    triangles, normals = triangles[lengths > 0], normals[lengths > 0] / lengths[lengths > 0, None]
    if len(triangles) == 0:
        raise MediaError("3D 모양에 면이 없음")

    images:list = []
    pictures:list = []
    for label, angle, height in [("앞쪽", -60, 25), ("뒤쪽", 120, -25)]:
        around, rise = np.deg2rad(angle), np.deg2rad(height)
        toward = np.array([np.cos(rise) * np.cos(around), np.cos(rise) * np.sin(around), np.sin(rise)])
        right = np.array([-np.sin(around), np.cos(around), 0.0])
        pictures.append((label, shade_view(triangles, normals, right, np.cross(toward, right), toward)))
    pictures.append(("삼면도", line_sheet(triangles, normals)))
    for number, (label, picture) in enumerate(pictures, start=1):
        half_size = (picture.width // 2, picture.height // 2)
        if label != "삼면도":                       # 선은 줄이면 흐려지므로 그대로
            picture = picture.resize(half_size, Image.Resampling.LANCZOS)
        row = save_picture(picture, out_dir, number, label=label)
        if row is not None:
            images.append({**row, "page": None})
    return images
