#----------------------------------------------------------------------
# 3D 캐드 풀기 시험 (작은 상자 · 관을 만들어 돌림)
# - 실행 : python -m pytest worker/tests      (STEP · IGES 시험은 cadquery-ocp 가 있을 때만)
#----------------------------------------------------------------------
import os
import struct

import numpy as np
import pytest
from PIL import Image

from test_worker import run
from uni_media_worker import MediaError
from uni_cad3d import TextList, decode_step, iges_texts, rasterize, read_stl, step_texts

STEP_HEAD = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('받침대 설명'),'2;1');\nFILE_NAME('C:\\\\Users\\\\hong\\\\a.stp','',('홍길동'),(''),'','','');\nENDSEC;\nDATA;\n"


# 가로 20 · 세로 10 · 높이 5 상자의 삼각형 12개
def box_triangles():
    corners = np.array([[x, y, z] for x in (0, 20) for y in (0, 10) for z in (0, 5)], float)
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    rows:list = []
    for a, b, c, d in sides:
        rows += [corners[[a, b, c]], corners[[a, c, d]]]
    return np.array(rows)


def write_binary(path, triangles, header=b"bracket"):
    with open(path, "wb") as f:
        f.write(header.ljust(80, b"\0") + struct.pack("<I", len(triangles)))
        for triangle in triangles:
            f.write(struct.pack("<12fH", 0, 0, 0, *triangle.ravel(), 0))


def write_ascii(path, triangles):
    lines = ["solid 받침대"]
    for triangle in triangles:
        lines += ["facet normal 0 0 0", "outer loop"] + [f'vertex {x} {y} {z}' for x, y, z in triangle] + ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid"]), encoding="utf-8")


@pytest.mark.parametrize("is_binary", [True, False])
def test_stl_gives_three_pictures(tmp_path, is_binary):
    path = tmp_path / "받침대.STL"
    (write_binary if is_binary else write_ascii)(path, box_triangles())
    result = run(path, tmp_path)
    assert (result["kind"], result["format"], result["error"], result["warnings"]) == ("cad3d", "stl", "", [])
    assert result["texts"] == ["bracket" if is_binary else "받침대", "크기 20 × 10 × 5"]
    assert [image["label"] for image in result["images"]] == ["앞쪽", "뒤쪽", "삼면도"]
    for image in result["images"]:
        assert os.path.getsize(tmp_path / "결과" / image["preview"]) > 0
    # 삼면도의 정면은 20 : 5, 윗면은 20 : 10 (화면의 왼쪽 위 · 왼쪽 아래)
    with Image.open(tmp_path / "결과" / "3.png") as picture:
        ink = np.asarray(picture.convert("L")) < 128
    half = ink.shape[0] // 2
    for part, ratio in [(ink[:half, :half], 4), (ink[half:, :half], 2)]:
        rows, columns = np.flatnonzero(part.any(axis=1)), np.flatnonzero(part.any(axis=0))
        assert abs((columns[-1] - columns[0]) / (rows[-1] - rows[0]) - ratio) < 0.1


def test_nearest_face_wins():
    # 큰 면 뒤에 작은 면 => 앞의 것만 보임. 돌아서면 작은 면이 보임
    far = np.array([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0, 0.5, -0.5]])
    near = np.array([[-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5]])
    triangles = np.stack([far, near])
    x, y, z = np.eye(3)
    assert set(np.unique(rasterize(triangles, x, y, z, 100)[0])) == {-1, 1}
    assert set(np.unique(rasterize(triangles, -x, y, -z, 100)[0])) == {-1, 0, 1}


def test_step_texts_without_person_and_path(tmp_path):
    path = tmp_path / "a.stp"
    path.write_text(STEP_HEAD + "#1=PRODUCT('BR-22','\\X2\\BCA0C5B4B9C1\\X0\\ 하우징; (좌)','it''s',(#2));\n#3=PERSON('홍길동','','',$,$,$);\n"
                    "#4=SECURITY_CLASSIFICATION('','confidential',#5);\nENDSEC;\nEND-ISO-10303-21;\n", encoding="utf-8")
    found = TextList()
    step_texts(str(path), found)
    assert list(found.texts) == ["받침대 설명", "BR-22", "베어링 하우징; (좌)", "it's", "보안 분류: confidential"]
    assert decode_step("\\X\\E9 \\X4\\0001F600\\X0\\ \\S\\i") == "é 😀 é"


def test_iges_texts(tmp_path):
    def lines(text:str, section:str, width:int)->str:
        parts = [text[start:start + width] for start in range(0, len(text), width)]
        return "".join(f'{part:<72}{section}{number:>7}\n' for number, part in enumerate(parts, start=1))
    values = ["1H,", "1H;", "9HGripper,G", "9H/Users/me", "3HCAD"] + ["1"] * 15 + ["6HAuthor", "9HACME, Inc"]
    path = tmp_path / "a.igs"
    path.write_text(lines("Prototype gripper", "S", 72) + lines(",".join(values) + ";", "G", 72) + lines("212,1,8,4HNOTE;", "P", 64), encoding="ascii")
    found = TextList()
    iges_texts(str(path), found)
    assert list(found.texts) == ["Prototype gripper", "Gripper,G", "ACME, Inc", "NOTE"]


@pytest.mark.parametrize("name,data", [("빈.stl", b""), ("잡음.stl", bytes(range(256)) * 20), ("글.stl", b"solid x\nfacet normal\nvertex a b c\n"),
                                       ("거짓말.stl", b"\0" * 80 + b"\xff\xff\xff\xff" + b"\0" * 100), ("빈.step", b""), ("잡음.step", bytes(range(256)) * 20),
                                       ("머리만.stp", STEP_HEAD.replace("받침대 설명", "").encode()), ("잡음.iges", b"x" * 500),
                                       ("점하나.stl", b"solid \n" + b"facet normal 0 0 0\nvertex 1 1 1\nvertex 1 1 1\nvertex 1 1 1\n")])
def test_broken_model_gives_reason(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    error = run(tmp_path / name, tmp_path)["error"]
    assert error != "" and error.isprintable() and len(error) <= 200


def test_too_many_triangles(tmp_path, monkeypatch):
    monkeypatch.setattr("uni_cad3d.MAX_TRIANGLES", 10)
    write_binary(tmp_path / "큼.stl", box_triangles())
    with pytest.raises(MediaError, match="너무 큼"):
        read_stl(str(tmp_path / "큼.stl"))


@pytest.mark.parametrize("extension", ["step", "igs"])
def test_step_and_iges_shape(tmp_path, extension):
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.IGESControl import IGESControl_Writer
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    folder = tmp_path / "한글 폴더"
    folder.mkdir()
    path = folder / f'상자.{extension}'
    shape = BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape()
    if extension == "step":
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
    else:
        writer = IGESControl_Writer()
        writer.AddShape(shape)
    writer.Write(str(path))
    result = run(path, tmp_path)
    assert (result["kind"], result["format"], result["error"], result["warnings"]) == ("cad3d", extension, "", [])
    assert len(result["images"]) == 3
    assert ("크기 20 × 10 × 5 mm" if extension == "step" else "크기 20 × 10 × 5") in result["texts"]
