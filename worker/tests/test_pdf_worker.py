#----------------------------------------------------------------------
# 글자가 없는 PDF 를 그림으로 푸는 시험 (진짜 pdfium. 작은 PDF 를 만들어 돌림)
# - 실행 : python -m pytest worker/tests
# - 위치 : pdfium 은 문서 파서와 같은 폴더의 것 (환경변수 UNI_TEST_PARSER). 없으면 건너뜀
#----------------------------------------------------------------------
import os
import sys

import pytest
from PIL import Image

from test_worker import draw, run

PROJECTS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
PARSER = os.environ.get("UNI_TEST_PARSER", os.path.join(
    PROJECTS, "Struct-DocParse-OCR-rust/dist/struct_docparse-0.7.0-1feb569-macos-arm64/lib/libstruct_docparse.dylib"))
PDFIUM_NAME = {"darwin": "libpdfium.dylib", "win32": "pdfium.dll"}.get(sys.platform, "libpdfium.so")
PDFIUM = os.path.join(os.path.dirname(PARSER), PDFIUM_NAME)

pytestmark = pytest.mark.skipif(not os.path.isfile(PDFIUM), reason="pdfium 이 없음")


def run_pdf(path, tmp_path)->dict:
    return run(path, tmp_path, "--pdfium", PDFIUM)


#------------------------------------------------------------------
# 손으로 만든 한 쪽짜리 PDF
# -in : content = 쪽에 그리는 명령, annotation = 주석 층에 그리는 명령
#------------------------------------------------------------------
def make_pdf(path, content:str="", annotation:str="", extra:str=""):
    objects = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
               "<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 200]/Contents 4 0 R/Annots[5 0 R]/Resources<</Font<</F 7 0 R>>>>>>",
               f'<</Length {len(content)}>>stream\n{content}\nendstream',
               "<</Type/Annot/Subtype/Stamp/F 4/Rect[100 50 300 150]/AP<</N 6 0 R>>>>",
               f'<</Type/XObject/Subtype/Form/BBox[0 0 200 100]/Length {len(annotation)}>>stream\n{annotation}\nendstream',
               "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    data = b"%PDF-1.7\n"
    places:list = []
    for number, text in enumerate(objects, start=1):
        places.append(len(data))
        data += f'{number} 0 obj\n{text}\nendobj\n'.encode()
    start = len(data)
    data += f'xref\n0 {len(objects) + 1}\n0000000000 65535 f \n'.encode()
    data += "".join(f'{place:010d} 00000 n \n' for place in places).encode()
    data += f'trailer<</Size {len(objects) + 1}/Root 1 0 R{extra}>>\nstartxref\n{start}\n%%EOF'.encode()
    path.write_bytes(data)
    return path


def test_picture_pages(tmp_path):
    draw().save(tmp_path / "사진들.PDF", format="PDF", save_all=True, append_images=[Image.new("RGB", (400, 200), "white"), draw(color="blue")])
    result = run_pdf(tmp_path / "사진들.PDF", tmp_path)
    assert (result["kind"], result["format"], result["error"]) == ("image", "pdf", "")
    assert [image["page"] for image in result["images"]] == [1, 3]                         # 둘째는 빈 쪽
    with Image.open(tmp_path / "결과" / "1.png") as picture:
        assert max(picture.size) == 1280
        red, green, blue = picture.getpixel((200, 200))
        assert red > 200 and green < 60 and blue < 60                                      # 색이 뒤바뀌지 않음
    with Image.open(tmp_path / "결과" / "1.jpg") as preview:
        assert max(preview.size) == 480


# 3D PDF 의 그림은 주석 층에만 있다
def test_annotation_is_drawn(tmp_path):
    path = make_pdf(tmp_path / "주석.pdf", annotation="0 0 1 rg 0 0 200 100 re f")
    run_pdf(path, tmp_path)
    with Image.open(tmp_path / "결과" / "1.png") as picture:
        assert picture.getpixel((640, 320)) == (0, 0, 255) and picture.getpixel((10, 10)) == (255, 255, 255)


def test_page_limit(tmp_path):
    draw().save(tmp_path / "많음.pdf", save_all=True, append_images=[draw()] * 21)
    result = run_pdf(tmp_path / "많음.pdf", tmp_path)
    assert len(result["images"]) == 20 and "22쪽 가운데 20쪽만 봄" in result["warnings"]


def test_reasons(tmp_path):
    text = "BT /F 20 Tf 20 100 Td (This page has plenty of letters) Tj ET"
    assert "글자가 있는 PDF" in run_pdf(make_pdf(tmp_path / "글.pdf", content=text), tmp_path)["error"]
    assert run_pdf(make_pdf(tmp_path / "쪽번호.pdf", content="BT /F 20 Tf 20 100 Td (12) Tj ET"), tmp_path)["error"] == ""
    assert "내용이 없는 PDF" in run_pdf(make_pdf(tmp_path / "빈쪽.pdf"), tmp_path)["error"]
    locked = f'/Encrypt<</Filter/Standard/V 1/R 2/P -4/O<{"11" * 32}>/U<{"22" * 32}>>>/ID[<00><00>]'
    assert run_pdf(make_pdf(tmp_path / "암호.pdf", extra=locked), tmp_path)["error"] == "암호가 걸린 PDF"
    for name, data in [("깨짐.pdf", b"%PDF-1.7\n" + bytes(range(256)) * 9), ("없음.pdf", b"")]:
        (tmp_path / name).write_bytes(data)
        assert "PDF 를 열 수 없음" in run_pdf(tmp_path / name, tmp_path)["error"]
    assert "pdfium 이 없음" in run(tmp_path / "빈쪽.pdf", tmp_path)["error"]
    assert "pdfium 을 열 수 없음" in run(tmp_path / "빈쪽.pdf", tmp_path, "--pdfium", str(tmp_path / "없는것"))["error"]
