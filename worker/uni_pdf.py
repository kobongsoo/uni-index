#----------------------------------------------------------------------
# 글자가 없는 PDF 를 그림으로 풀기 => 3D 그림 · 사진만 든 PDF 도 이미지처럼 생김새로 찾고 미리보기를 보임 (UI-001 FR-017)
# - 설치 : 따로 없음. 문서 파서(Struct-DocParse-OCR)와 함께 온 pdfium 을 씀 (BSD-3-Clause · Apache-2.0)
# - 실행 : python uni_media_worker.py --input 그림.pdf --out-dir /임시/폴더 --pdfium /파서/lib/libpdfium.dylib
#          => 라이브러리가 문서 파서로 글을 뽑지 못한 PDF 에만 부른다
# - 출처 : https://pdfium.googlesource.com/pdfium/+/refs/heads/main/public/
#----------------------------------------------------------------------
import ctypes

from uni_media_worker import MAX_PAGES, MAX_SIDE, MediaError, save_picture

MIN_TEXT_LETTERS = 20               # 글자가 이만큼 있으면 그림 PDF 가 아님 => 글을 못 뽑은 까닭이 따로 있으므로 실패로 둠
MAX_TEXT_CHARS = 2000               # 쪽마다 세어 볼 글자 수
DRAW_ANNOTATIONS = 1                # FPDF_ANNOT. 3D PDF 의 그림은 주석 층에 있어 이것이 없으면 흰 종이로 나옴
WHITE = 0xFFFFFFFF
PASSWORD_ERROR = 4                  # FPDF_ERR_PASSWORD

POINTER = ctypes.c_void_p
INT = ctypes.c_int
# {함수 이름: (돌려주는 형, 받는 형들)}
FUNCTIONS = {
    "FPDF_InitLibrary": (None, []),
    "FPDF_LoadMemDocument64": (POINTER, [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]),
    "FPDF_GetLastError": (ctypes.c_ulong, []),
    "FPDF_GetPageCount": (INT, [POINTER]),
    "FPDF_LoadPage": (POINTER, [POINTER, INT]),
    "FPDF_ClosePage": (None, [POINTER]),
    "FPDF_GetPageWidthF": (ctypes.c_float, [POINTER]),
    "FPDF_GetPageHeightF": (ctypes.c_float, [POINTER]),
    "FPDFText_LoadPage": (POINTER, [POINTER]),
    "FPDFText_ClosePage": (None, [POINTER]),
    "FPDFText_CountChars": (INT, [POINTER]),
    "FPDFText_GetUnicode": (ctypes.c_uint, [POINTER, INT]),
    "FPDFBitmap_Create": (POINTER, [INT, INT, INT]),
    "FPDFBitmap_FillRect": (None, [POINTER, INT, INT, INT, INT, ctypes.c_ulong]),
    "FPDFBitmap_GetBuffer": (POINTER, [POINTER]),
    "FPDFBitmap_GetStride": (INT, [POINTER]),
    "FPDFBitmap_Destroy": (None, [POINTER]),
    "FPDF_RenderPageBitmap": (None, [POINTER, POINTER, INT, INT, INT, INT, INT, INT]),
}


def open_pdfium(path:str):
    if path == "":
        raise MediaError("PDF 를 그릴 pdfium 이 없음 (처리기에 --pdfium 을 주세요)")
    try:
        pdfium = ctypes.CDLL(path)
        for name, (result_type, argument_types) in FUNCTIONS.items():
            function = getattr(pdfium, name)
            function.restype = result_type
            function.argtypes = argument_types
    except (OSError, AttributeError) as e:
        raise MediaError(f'pdfium 을 열 수 없음: {e}') from e
    pdfium.FPDF_InitLibrary()
    return pdfium


# 쪽에 든 글자(한글 · 영문 · 숫자) 수
def count_letters(pdfium, page)->int:
    text_page = pdfium.FPDFText_LoadPage(page)
    if not text_page:
        return 0
    count:int = 0
    for index in range(min(pdfium.FPDFText_CountChars(text_page), MAX_TEXT_CHARS)):
        code = pdfium.FPDFText_GetUnicode(text_page, index)
        if code <= 0x10FFFF and chr(code).isalnum():
            count += 1
    pdfium.FPDFText_ClosePage(text_page)
    return count


#------------------------------------------------------------------
# 쪽 하나 그리기 => 흰 종이에, 긴 변이 MAX_SIDE 가 되게 (쪽이 아무리 커도 메모리가 정해짐)
# -out: picture = PIL 그림
#------------------------------------------------------------------
def draw_page(pdfium, page):
    from PIL import Image
    page_width = pdfium.FPDF_GetPageWidthF(page)
    page_height = pdfium.FPDF_GetPageHeightF(page)
    if not (page_width > 0 and page_height > 0):
        raise MediaError("쪽 크기가 잘못됨")
    scale = MAX_SIDE / max(page_width, page_height)
    width = max(round(page_width * scale), 1)
    height = max(round(page_height * scale), 1)
    bitmap = pdfium.FPDFBitmap_Create(width, height, 0)
    if not bitmap:
        raise MemoryError("PDF 쪽을 그릴 메모리가 없음")
    pdfium.FPDFBitmap_FillRect(bitmap, 0, 0, width, height, WHITE)
    pdfium.FPDF_RenderPageBitmap(bitmap, page, 0, 0, width, height, 0, DRAW_ANNOTATIONS)
    stride = pdfium.FPDFBitmap_GetStride(bitmap)
    pixels = ctypes.string_at(pdfium.FPDFBitmap_GetBuffer(bitmap), stride * height)
    pdfium.FPDFBitmap_Destroy(bitmap)
    return Image.frombuffer("RGB", (width, height), pixels, "raw", "BGRX", stride, 1)


#------------------------------------------------------------------
# PDF → 쪽마다 그림 한 장 (빈 쪽은 뺌, MAX_PAGES 쪽까지)
# -in : pdfium_path = '/파서/lib/libpdfium.dylib'
# -out: result:dict = {'kind': 'image', 'format': 'pdf', …}
#------------------------------------------------------------------
def process_pdf(path:str, out_dir:str, pdfium_path:str)->dict:
    # 1) 열기 => 경로 대신 내용을 넘겨 한글 경로 걱정을 없앰
    pdfium = open_pdfium(pdfium_path)
    with open(path, "rb") as f:
        data = f.read()
    document = pdfium.FPDF_LoadMemDocument64(data, len(data), None)
    if not document:
        if pdfium.FPDF_GetLastError() == PASSWORD_ERROR:
            raise MediaError("암호가 걸린 PDF")
        raise MediaError("PDF 를 열 수 없음 (깨졌거나 PDF 가 아님)")

    # 2) 쪽마다 글자를 세고 그림으로
    page_count = pdfium.FPDF_GetPageCount(document)
    images:list = []
    warnings:list = ["글자가 없는 PDF 라 그림으로 색인함"]
    letters:int = 0
    broken_pages:int = 0
    for index in range(min(page_count, MAX_PAGES)):
        page = pdfium.FPDF_LoadPage(document, index)
        if not page:
            broken_pages += 1
            continue
        letters += count_letters(pdfium, page)
        if letters >= MIN_TEXT_LETTERS:
            raise MediaError("글자가 있는 PDF 인데 글을 뽑지 못함")
        row = save_picture(draw_page(pdfium, page), out_dir, index + 1, label="")
        pdfium.FPDF_ClosePage(page)
        if row is not None:
            images.append(row)

    # 3) 알릴 것
    if broken_pages > 0:
        warnings.append(f'{broken_pages}쪽을 열지 못함')
    if page_count > MAX_PAGES:
        warnings.append(f'{page_count}쪽 가운데 {MAX_PAGES}쪽만 봄')
    if len(images) == 0:
        if broken_pages > 0 or page_count <= 0:
            raise MediaError("PDF 의 쪽을 열 수 없음")
        raise MediaError("내용이 없는 PDF (빈 쪽만 있음)")
    return {"kind": "image", "format": "pdf", "texts": [], "images": images, "warnings": warnings}
