#----------------------------------------------------------------------
# UNI-INDEX 매체 처리기 — 이미지 · 도면(DXF · DWG) · 3D 캐드(STEP · IGES · STL) 하나를 글과 그림으로 풀기
# - 설치 : pip install pillow ezdxf matplotlib       (이미지만 쓰면 pillow 만. 3D 는 uni_cad3d.py 를 볼 것)
# - 실행 : python uni_media_worker.py --input 도면.dxf --out-dir /임시/폴더
#          => /임시/폴더/result.json 과 그림 파일. 라이브러리가 파일마다 새로 띄우고, 오래 걸리면 끝낸다
# - 출처 : https://ezdxf.readthedocs.io/  (그리는 방법은 cli_decide/src/cad/cad_worker.py 를 참고)
# - [bong][2026-12-29] 글자가 없는 PDF 도 그림으로 푼다 (uni_pdf.py). 다른 결과는 그대로라 VERSION 은 올리지 않음
# - 주의 : DWG 는 바깥 변환 프로그램(--dwg2dxf)을 줬을 때만 된다. LibreDWG 는 GPL 이라 함께 넣지 않는다
#----------------------------------------------------------------------
# result.json : {"kind": "image" | "cad" | "cad3d", "format": "dxf", "texts": ["…"], "error": "",
#                "images": [{"file": "1.png", "preview": "1.jpg", "label": "Model", "page": 1}], "warnings": []}
#   texts 는 도면 글자만. 이미지 속 글자는 라이브러리가 문서 파서(OCR)로 읽는다
#----------------------------------------------------------------------
import argparse
import json
import os
import subprocess
import sys
import tempfile

VERSION = "1"                       # 결과가 달라지게 고치면 올린다 => 색인한 매체를 다시 처리함
CAD_EXTENSIONS = [".dxf", ".dwg"]
CAD3D_EXTENSIONS = [".step", ".stp", ".iges", ".igs", ".stl"]
MAX_SIDE = 1280                     # 임베딩 · OCR 에 줄 그림의 긴 변
PREVIEW_SIDE = 480
MAX_PIXELS = 120_000_000            # 이보다 큰 그림은 거절 (메모리 보호)
MAX_PAGES = 20                      # 여러 장짜리 TIFF 에서 볼 장 수
MAX_TEXTS = 3000
MAX_TEXT_CHARS = 300                # 글 하나의 길이
MAX_ENTITIES = 300_000              # 블록을 펼친 도형 수의 상한
MAX_REASON_CHARS = 200              # 실패 이유의 길이
BLANK_STDDEV = 0.5                  # 밝기 차이가 이보다 작으면 빈 그림


# 다시 해도 같은 문제 (이유를 그대로 보여 줌)
class MediaError(Exception):
    pass


#------------------------------------------------------------------
# 그림 한 장 저장 => 임베딩용 PNG 와 미리보기 JPEG
# -in : picture = PIL 그림, number = 1
# -out: row:dict = {'file': '1.png', 'preview': '1.jpg', …}, 빈 그림이면 None
#------------------------------------------------------------------
def save_picture(picture, out_dir:str, number:int, label:str)->dict | None:
    from PIL import Image, ImageStat

    # 투명한 곳은 흰색으로
    if picture.mode in ["RGBA", "LA", "PA"] or "transparency" in picture.info:
        picture = picture.convert("RGBA")
        paper = Image.new("RGBA", picture.size, "white")
        picture = Image.alpha_composite(paper, picture)
    picture = picture.convert("RGB")
    if max(ImageStat.Stat(picture.convert("L")).stddev) < BLANK_STDDEV:
        return None
    if max(picture.size) > MAX_SIDE:
        picture.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    picture.save(os.path.join(out_dir, f'{number}.png'))
    picture.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.Resampling.LANCZOS)
    picture.save(os.path.join(out_dir, f'{number}.jpg'), quality=80)
    return {"file": f'{number}.png', "preview": f'{number}.jpg', "label": label, "page": number}


#------------------------------------------------------------------
# 이미지 => 휴대폰 사진은 찍은 방향대로 돌림
#------------------------------------------------------------------
def process_image(path:str, out_dir:str)->dict:
    from PIL import Image, ImageOps, ImageSequence
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    images:list = []
    warnings:list = []
    try:
        with Image.open(path) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                raise MediaError(f'그림이 너무 큼: {opened.width}×{opened.height}')
            page_count = getattr(opened, "n_frames", 1)
            is_pages = opened.format == "TIFF"          # GIF · WebP 의 움직임은 첫 장면만
            for number, frame in enumerate(ImageSequence.Iterator(opened), start=1):
                if number > MAX_PAGES or (number > 1 and not is_pages):
                    break
                row = save_picture(ImageOps.exif_transpose(frame), out_dir, number, label="")
                if row is not None:
                    images.append(row)
            if is_pages and page_count > MAX_PAGES:
                warnings.append(f'{page_count}장 가운데 {MAX_PAGES}장만 봄')
            file_format = (opened.format or "").lower()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
        raise MediaError(f'그림을 열 수 없음: {e}') from e
    if len(images) == 0:
        raise MediaError("빈 그림")
    return {"kind": "image", "format": file_format, "texts": [], "images": images, "warnings": warnings}


#------------------------------------------------------------------
# DWG → DXF (바깥 변환 프로그램)
# -out: dxf_path:str
#------------------------------------------------------------------
def convert_dwg(path:str, work_dir:str, dwg2dxf:str)->str:
    if dwg2dxf == "":
        raise MediaError("DWG 변환 프로그램이 설정되지 않음 (처리기 명령에 --dwg2dxf 를 주세요)")
    dxf_path = os.path.join(work_dir, "converted.dxf")
    try:
        result = subprocess.run([dwg2dxf, "-y", "-o", dxf_path, path], capture_output=True, stdin=subprocess.DEVNULL)
    except OSError as e:
        raise MediaError(f'DWG 변환 프로그램을 실행할 수 없음: {e}') from e
    # 경고만 있어도 0 이 아닌 값을 주므로 결과 파일이 있는지로 판단
    if not os.path.exists(dxf_path) or os.path.getsize(dxf_path) == 0:
        reason = result.stderr.decode("utf-8", "replace").strip()[-200:]
        raise MediaError(f'DWG 를 바꾸지 못함: {reason}')
    return dxf_path


#------------------------------------------------------------------
# 도면 글자 모으기 => 블록 안까지 펼쳐서, 같은 글은 한 번만
#------------------------------------------------------------------
def collect_texts(layout, warnings:list)->list:
    from ezdxf import disassemble
    texts:dict = {}                                     # 순서를 지키는 집합처럼 씀

    def add(text):
        cleaned = " ".join(str(text or "").split())[:MAX_TEXT_CHARS]
        if any(letter.isalnum() for letter in cleaned):
            texts.setdefault(cleaned, None)

    entities = iter(disassemble.recursive_decompose(layout))
    count:int = 0
    while len(texts) < MAX_TEXTS:
        try:
            entity = next(entities)
        except StopIteration:
            break
        except Exception as e:                          # 깨진 블록이 있으면 여기까지 모은 것만
            warnings.append(f'일부 글자를 읽지 못함: {type(e).__name__}')
            break
        count += 1
        if count > MAX_ENTITIES:
            warnings.append("도형이 너무 많아 일부 글자만 읽음")
            break
        kind = entity.dxftype()
        if kind == "ATTRIB":                            # 표제란 칸 => '도면번호: RDR-ST-0457'
            value = str(entity.dxf.text or "").strip()
            if value != "":
                add(f'{entity.dxf.tag}: {value}')
        elif kind == "TEXT":
            add(entity.plain_text())
        elif kind == "MTEXT":
            add(entity.plain_text())
    return list(texts)


#------------------------------------------------------------------
# 2D 도면 => 모델 공간을 흰 바탕 검은 선으로 그림 (비었으면 종이 배치 가운데 첫 것)
#------------------------------------------------------------------
def process_cad(path:str, out_dir:str, dwg2dxf:str)->dict:
    import logging
    logging.disable(logging.CRITICAL)                   # 도면마다 나오는 경고가 화면을 채우지 않게
    import matplotlib
    matplotlib.use("Agg")                               # 화면 없이 파일로만
    import matplotlib.pyplot as plt
    from ezdxf import DXFError, recover
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    from PIL import Image

    warnings:list = []
    file_format = os.path.splitext(path)[1].lower()[1:]
    if file_format == "dwg":
        path = convert_dwg(path, out_dir, dwg2dxf)

    # 1) 열기 (조금 깨진 도면은 고쳐서)
    try:
        doc, _ = recover.readfile(path)
    except (OSError, DXFError, ValueError, UnicodeError) as e:
        raise MediaError(f'도면을 열 수 없음: {e}') from e
    layout = doc.modelspace()
    if len(layout) == 0:
        for other in doc.layouts:
            if other.name != "Model" and len(other) > 0:
                layout = other
                break
    if len(layout) == 0:
        raise MediaError("도면에 그린 것이 없음")

    # 2) 글자
    texts = collect_texts(layout, warnings)

    # 3) 그림 => 못 그려도 글자가 있으면 글자로는 찾을 수 있게
    images:list = []
    figure = plt.figure(figsize=(10, 10))
    try:
        axes = figure.add_axes([0, 0, 1, 1])
        config = Configuration(background_policy=BackgroundPolicy.WHITE, color_policy=ColorPolicy.BLACK)
        Frontend(RenderContext(doc), MatplotlibBackend(axes), config=config).draw_layout(layout, finalize=True)
        drawn_path = os.path.join(out_dir, "drawn.png")
        figure.savefig(drawn_path, dpi=120, facecolor="white")
        with Image.open(drawn_path) as drawn:
            row = save_picture(drawn, out_dir, 1, label=layout.name)
        if row is not None:
            images.append(row)
        else:
            warnings.append("그린 것이 보이지 않음")
    except Exception as e:
        warnings.append(f'그림으로 그리지 못함: {type(e).__name__}: {str(e)[:150]}')
    finally:
        plt.close(figure)
    if len(images) == 0 and len(texts) == 0:
        raise MediaError("도면에서 글자도 그림도 얻지 못함: " + "; ".join(warnings))
    return {"kind": "cad", "format": file_format, "texts": texts, "images": images, "warnings": warnings}


def process(path:str, out_dir:str, dwg2dxf:str, pdfium:str="")->dict:
    extension = os.path.splitext(path)[1].lower()
    if extension in CAD_EXTENSIONS:
        return process_cad(path, out_dir, dwg2dxf)
    if extension in CAD3D_EXTENSIONS:
        from uni_cad3d import process_cad3d             # 무거운 라이브러리는 3D 일 때만
        return process_cad3d(path, out_dir)
    if extension == ".pdf":
        from uni_pdf import process_pdf
        return process_pdf(path, out_dir, pdfium)
    return process_image(path, out_dir)


#------------------------------------------------------------------
# 일을 하고 result.json 쓰기 => 풀지 못했으면 이유를 적음 (음성 · 동영상 처리기도 씀)
# -in : work = 결과 사전을 주는 함수
#------------------------------------------------------------------
def write_result(out_dir:str, work):
    try:
        result = work()
        result["error"] = ""
    except MediaError as e:
        # 깨진 파일의 내용이 오류 글에 섞여 나오므로, 보이는 글자만 짧게
        reason = "".join(letter if letter.isprintable() else " " for letter in str(e))
        result = {"error": " ".join(reason.split())[:MAX_REASON_CHARS]}
    except (ImportError, MemoryError, RecursionError) as e:
        result = {"error": f'{type(e).__name__}: {e}'}
    # 깨진 도면의 글에는 UTF-8 로 쓸 수 없는 글자가 섞여 있어 '?' 로 바꿔 씀
    data = json.dumps(result, ensure_ascii=False).encode("utf-8", "replace")
    with open(os.path.join(out_dir, "result.json"), "wb") as f:
        f.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--dwg2dxf", default="", help="DWG → DXF 변환 프로그램 경로")
    parser.add_argument("--pdfium", default="", help="PDF 를 그릴 pdfium 경로 (라이브러리가 문서 파서의 것을 줌)")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args()
    if args.version:
        print(VERSION)
        return
    assert args.input, f'input is empty'
    assert args.out_dir, f'out_dir is empty'
    # matplotlib 가 글꼴 목록을 저장할 곳 => 홈 폴더에 쓸 수 없는 계정에서도 되게
    if "MPLCONFIGDIR" not in os.environ and not os.access(os.path.expanduser("~"), os.W_OK):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "uni-index-matplotlib")
    write_result(args.out_dir, lambda: process(args.input, args.out_dir, args.dwg2dxf, args.pdfium))


if __name__ == "__main__":
    sys.modules["uni_media_worker"] = sys.modules["__main__"]     # uni_cad3d · uni_pdf 가 같은 MediaError 를 쓰게
    sys.exit(main())
