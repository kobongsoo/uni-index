#----------------------------------------------------------------------
# 그림으로 찾기 시험 자료 1 — 고친 도면(B) · 부품 선 도면과 음영 그림(D) 만들기
# - 실행 : ../../../cli_decide/moai_decide/.venv_cad/bin/python prep_drawings.py
# - 출력 : data/edited/<id>.png · data/line/<id>.png · data/shade/<id>.png
# - 주의 : 시험용이며 제품에 들어가지 않는다. 원본은 읽기만 한다
#----------------------------------------------------------------------
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MEDIA = os.path.join(HERE, "..", "data")
SEED = 20261224
TEXT_TYPES = ("TEXT", "MTEXT", "ATTRIB", "ATTDEF")


# 매체 원본 목록 {id: 원본 경로}
def read_sources()->dict:
    with open(f'{MEDIA}/media_raw.jsonl', encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {row["id"]: row["src"] for row in rows if row["kind"] == "cad"}


#------------------------------------------------------------------
# 고친 도면 => 도형 20% · 글자 절반을 지우고 검은 바탕에 흰 선으로
#------------------------------------------------------------------
def make_edited(item_id:str, source:str)->str:
    import ezdxf
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    if source.endswith(".dwg"):
        source = f'{MEDIA}/media/{item_id}/converted_from_dwg.dxf'
    from ezdxf import recover
    doc, _ = recover.readfile(source)
    layout = doc.modelspace()
    choice = random.Random(f'{SEED}{item_id}')
    for is_text, ratio in [(False, 0.2), (True, 0.5)]:
        entities = [entity for entity in layout if (entity.dxftype() in TEXT_TYPES) == is_text]
        for entity in choice.sample(entities, int(len(entities) * ratio)):
            layout.delete_entity(entity)
    figure = plt.figure(figsize=(10, 10))
    axes = figure.add_axes([0, 0, 1, 1])
    config = Configuration(background_policy=BackgroundPolicy.BLACK, color_policy=ColorPolicy.WHITE)
    Frontend(RenderContext(doc), MatplotlibBackend(axes), config=config).draw_layout(layout, finalize=True)
    figure.savefig(f'{DATA}/edited/{item_id}.png', dpi=120, facecolor="black")
    plt.close(figure)
    return "ok"


#------------------------------------------------------------------
# 부품 선 도면 (정면 · 윗면 · 옆면, 숨은 선은 점선) 과 비스듬한 음영 그림
#------------------------------------------------------------------
def make_part(item_id:str, source:str)->str:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepLib import BRepLib
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    reader = STEPControl_Reader()
    reader.ReadFile(source)
    reader.TransferRoots()
    shape = reader.OneShape()

    # 1) 선 도면
    figure, plots = plt.subplots(2, 2, figsize=(11, 8))
    views = [((0, -1, 0), (1, 0, 0)), ((1, 0, 0), (0, 1, 0)), ((0, 0, 1), (1, 0, 0))]
    for plot, (direction, right) in zip(plots.flat, views):
        algorithm = HLRBRep_Algo()
        algorithm.Add(shape)
        algorithm.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*direction), gp_Dir(*right))))
        algorithm.Update()
        algorithm.Hide()
        result = HLRBRep_HLRToShape(algorithm)
        for compound, style, width in [(result.VCompound(), "-", 0.9), (result.OutLineVCompound(), "-", 0.9), (result.HCompound(), ":", 0.4)]:
            if compound is None or compound.IsNull():
                continue
            BRepLib.BuildCurves3d_s(compound)
            explorer = TopExp_Explorer(compound, TopAbs_EDGE)
            while explorer.More():
                curve = BRepAdaptor_Curve(TopoDS.Edge_s(explorer.Current()) if hasattr(TopoDS, "Edge_s") else TopoDS.Edge(explorer.Current()))
                points = GCPnts_QuasiUniformDeflection(curve, 0.1)
                if points.IsDone():
                    xy = [(points.Value(i).X(), points.Value(i).Y()) for i in range(1, points.NbPoints() + 1)]
                    plot.plot(*zip(*xy), style, color="black", linewidth=width)
                explorer.Next()
        plot.set_aspect("equal")
        plot.axis("off")
    plots.flat[3].axis("off")
    figure.savefig(f'{DATA}/line/{item_id}.png', dpi=110, facecolor="white")
    plt.close(figure)

    # 2) 음영 그림 => 도면에 없는 각도에서
    import trimesh
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    mesh = trimesh.load(f'{MEDIA}/media/{item_id}/converted_mesh.stl', force="mesh")
    triangles = mesh.triangles[::max(1, len(mesh.faces) // 60000 + 1)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    light = np.array([0.5, -0.4, 0.77])
    gray = 0.2 + 0.7 * np.abs(normals @ light)
    figure = plt.figure(figsize=(8, 8))
    axes = figure.add_axes([0, 0, 1, 1], projection="3d")
    axes.add_collection3d(Poly3DCollection(triangles, facecolors=np.stack([gray * 0.95, gray * 0.97, gray], axis=1)))
    center, half = mesh.bounds.mean(axis=0), (mesh.bounds[1] - mesh.bounds[0]).max() / 2
    for setter, middle in zip([axes.set_xlim, axes.set_ylim, axes.set_zlim], center):
        setter(middle - half, middle + half)
    axes.set_box_aspect((1, 1, 1), zoom=1.3)
    axes.view_init(elev=35, azim=-125)
    axes.set_axis_off()
    axes.set_facecolor("#b9a88f")
    figure.savefig(f'{DATA}/shade/{item_id}.png', dpi=110, facecolor="#b9a88f")
    plt.close(figure)
    return "ok"


def run(job:tuple)->tuple:
    kind, item_id, source = job
    try:
        return kind, item_id, (make_edited if kind == "edited" else make_part)(item_id, source)
    except Exception as e:
        return kind, item_id, f'{type(e).__name__}: {e}'


if __name__ == "__main__":
    for name in ["edited", "line", "shade"]:
        os.makedirs(f'{DATA}/{name}', exist_ok=True)
    jobs:list = []
    for item_id, source in read_sources().items():
        extension = os.path.splitext(source)[1].lower()
        if extension in [".dxf", ".dwg"]:
            jobs.append(("edited", item_id, source))
        elif extension in [".step", ".stp"]:
            jobs.append(("part", item_id, source))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for kind, item_id, state in pool.map(run, jobs):
            if state != "ok":
                print(kind, item_id, state[:150])
    print({name: len(os.listdir(f'{DATA}/{name}')) for name in ["edited", "line", "shade"]})
