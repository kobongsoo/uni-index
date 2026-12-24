#----------------------------------------------------------------------
# 진짜 매체 처리기 시험 (작은 그림 · 도면을 만들어 돌림)
# - 실행 : python -m pytest worker/tests      (pillow · ezdxf · matplotlib 가 있는 파이썬)
#----------------------------------------------------------------------
import json
import os
import subprocess
import sys

import ezdxf
import pytest
from PIL import Image, ImageDraw

# 묶음에 든 처리기 · 파이썬으로 돌려 볼 때는 환경변수로 준다
WORKER_DIR = os.environ.get("UNI_TEST_WORKER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PYTHON = os.environ.get("UNI_TEST_WORKER_PYTHON", sys.executable)
WORKER = os.path.join(WORKER_DIR, "uni_media_worker.py")


def run(path, tmp_path, *options)->dict:
    out_dir = tmp_path / "결과"
    out_dir.mkdir(exist_ok=True)
    result = subprocess.run([PYTHON, WORKER, "--input", str(path), "--out-dir", str(out_dir), *options], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads((out_dir / "result.json").read_text(encoding="utf-8"))


def draw(size=(400, 200), color="red"):
    picture = Image.new("RGB", size, "white")
    ImageDraw.Draw(picture).rectangle([20, 20, 120, 90], fill=color)
    return picture


def test_image_turns_and_shrinks(tmp_path):
    exif = Image.Exif()
    exif[274] = 6                                               # 휴대폰을 세워 찍은 사진
    draw(size=(3000, 1500)).save(tmp_path / "사진.jpg", exif=exif)
    result = run(tmp_path / "사진.jpg", tmp_path)
    assert (result["kind"], result["format"], result["error"]) == ("image", "jpeg", "")
    with Image.open(tmp_path / "결과" / "1.png") as picture:
        assert picture.size == (640, 1280)
    with Image.open(tmp_path / "결과" / "1.jpg") as preview:
        assert max(preview.size) == 480


def test_transparent_background_becomes_white(tmp_path):
    picture = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(picture).line([10, 10, 90, 90], fill=(0, 0, 0, 255), width=5)
    picture.save(tmp_path / "선.png")
    run(tmp_path / "선.png", tmp_path)
    with Image.open(tmp_path / "결과" / "1.png") as saved:
        assert saved.getpixel((90, 5)) == (255, 255, 255)


def test_tiff_pages(tmp_path):
    draw().save(tmp_path / "여러장.tif", save_all=True, append_images=[draw(color="blue"), Image.new("RGB", (400, 200), "white")])
    result = run(tmp_path / "여러장.tif", tmp_path)
    assert [image["page"] for image in result["images"]] == [1, 2]             # 셋째는 빈 장


@pytest.mark.parametrize("name,data", [("깨짐.png", b"\x89PNG\r\n\x1a\nxxxx"), ("깨짐.dxf", b"not a dxf"), ("빈.dxf", b""), ("빈.jpg", b""),
                                       ("잡음.dxf", bytes(range(256)) * 20)])
def test_broken_file_gives_reason(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    error = run(tmp_path / name, tmp_path)["error"]
    assert error != "" and error.isprintable() and len(error) <= 200


def test_blank_image(tmp_path):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "빈.png")
    assert run(tmp_path / "빈.png", tmp_path)["error"] == "빈 그림"


def test_cad_texts_and_picture(tmp_path):
    doc = ezdxf.new()
    space = doc.modelspace()
    space.add_line((0, 0), (100, 50))
    space.add_text("베어링 하우징", height=5).set_placement((10, 10))
    space.add_mtext("재질: SUS304")
    block = doc.blocks.new("표제란")
    block.add_attdef("도면번호", (0, 0))
    space.add_blockref("표제란", (0, 60)).add_attrib("도면번호", "BR-22", (0, 60))
    doc.saveas(tmp_path / "부품.dxf")
    result = run(tmp_path / "부품.dxf", tmp_path)
    assert (result["kind"], result["format"], result["error"]) == ("cad", "dxf", "")
    assert set(result["texts"]) == {"베어링 하우징", "재질: SUS304", "도면번호: BR-22"}
    assert result["images"][0]["label"] == "Model"


def test_dwg_needs_converter(tmp_path):
    (tmp_path / "a.dwg").write_bytes(b"AC1032")
    assert "변환 프로그램이 설정되지 않음" in run(tmp_path / "a.dwg", tmp_path)["error"]
    assert "실행할 수 없음" in run(tmp_path / "a.dwg", tmp_path, "--dwg2dxf", "/없는/프로그램")["error"]
