#----------------------------------------------------------------------
# 4단계 시험 자료 1 — 3D 파일 모으기 · 다른 각도의 음영 그림(G) · 축을 바꾼 STL(I)
# - 실행 : ../../../cli_decide/moai_decide/.venv_cad/bin/python prep_models.py      (약 1분)
# - 출력 : data/docs/<id>.<확장자> · data/shade/<id>.png · data/turned/<id>.stl · data/parts.json {id: {src, extents}}
# - 주의 : 시험용이며 제품에 들어가지 않는다. 원본은 읽기만 한다
#          음영 그림은 제품과 다른 그리기 프로그램(matplotlib)으로, 색인하지 않는 각도에서 그린다
#----------------------------------------------------------------------
import glob
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = f'{HERE}/data'
DATASET = os.path.abspath(f'{HERE}/../../../dataset')
sys.path.insert(0, f'{HERE}/../../worker')
from uni_cad3d import read_brep, read_stl       # noqa: E402


# 3D 파일 {id: 경로} => 0단계에서 쓴 것은 같은 번호, 나머지는 새 번호
def list_parts()->dict:
    known:dict = {}
    with open(f'{HERE}/../data/media_raw.jsonl', encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            known[os.path.realpath(row["src"])] = row["id"]
    paths:list = []
    for extension in ["step", "stp", "iges", "stl"]:
        paths += glob.glob(f'{DATASET}/캐드/**/*.{extension}', recursive=True)
    parts:dict = {}
    for path in sorted(paths):
        if "상용원본" not in path:                 # 같은 NIST 부품의 사본
            parts[known.get(os.path.realpath(path), f'new_{len(parts):03d}')] = path
    return parts


def make(job:tuple)->tuple:
    part_id, source = job
    extension = os.path.splitext(source)[1].lower()
    shutil.copyfile(source, f'{DATA}/docs/{part_id}{extension}')
    if extension == ".stl":
        triangles = read_stl(source)
    else:
        with tempfile.TemporaryDirectory() as folder:
            triangles = read_brep(source, folder, is_step=extension != ".iges")
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))

    # 1) 축을 바꾸고(Y 가 위) 인치로 줄이고 점을 0.5% 눈금에 맞춰 거칠게
    grid = (high - low).max() * 0.005
    turned = np.round(triangles / grid) * grid
    turned = np.stack([turned[..., 0], turned[..., 2], -turned[..., 1]], axis=-1) / 25.4
    rows = np.zeros(len(turned), dtype=[("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("extra", "<u2")])
    rows["points"] = turned
    with open(f'{DATA}/turned/{part_id}.stl', "wb") as f:
        f.write(b"part".ljust(80, b"\0") + len(rows).to_bytes(4, "little") + rows.tobytes())

    # 2) 음영 그림
    triangles = triangles[::max(1, len(triangles) // 40000 + 1)] if len(triangles) > 80000 else triangles
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    gray = 0.2 + 0.7 * np.abs(normals @ np.array([0.5, -0.4, 0.77]))
    figure = plt.figure(figsize=(8, 8))
    axes = figure.add_axes([0, 0, 1, 1], projection="3d")
    axes.add_collection3d(Poly3DCollection(triangles, facecolors=np.stack([gray * 0.95, gray * 0.97, gray], axis=1)))
    center, half = (low + high) / 2, (high - low).max() / 2
    for setter, middle in zip([axes.set_xlim, axes.set_ylim, axes.set_zlim], center):
        setter(middle - half, middle + half)
    axes.set_box_aspect((1, 1, 1), zoom=1.3)
    axes.view_init(elev=35, azim=-125)
    axes.set_axis_off()
    axes.set_facecolor("#b9a88f")
    figure.savefig(f'{DATA}/shade/{part_id}.png', dpi=110, facecolor="#b9a88f")
    plt.close(figure)
    return part_id, {"src": os.path.relpath(source, DATASET), "extents": sorted((high - low).tolist())}


if __name__ == "__main__":
    for name in ["docs", "shade", "turned"]:
        os.makedirs(f'{DATA}/{name}', exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        parts = dict(pool.map(make, list_parts().items()))
    with open(f'{DATA}/parts.json', "w", encoding="utf-8") as f:
        json.dump(parts, f, ensure_ascii=False, indent=1)
    print(f'*부품:{len(parts)}')
    # 가로세로 비율이 같은 짝 => 같은 부품인지 눈으로 볼 것
    names = list(parts)
    for number, first in enumerate(names):
        for second in names[number + 1:]:
            one, other = np.array(parts[first]["extents"]), np.array(parts[second]["extents"])
            if np.abs(one / one[-1] - other / other[-1]).max() < 0.02:
                print("비슷한 비율:", first, parts[first]["src"], "/", second, parts[second]["src"])
