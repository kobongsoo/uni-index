#----------------------------------------------------------------------
# UNI-INDEX 파이썬 연결 (표준 라이브러리만 씀)
# - 설치 : pip install bindings/python     (라이브러리 파일은 들어 있지 않음 => 경로로 준다)
# - 호출 예시
#     from uni_index import UniIndex
#     index = UniIndex("…/libuni_index.dylib", options={"db": "…/내문서.db", "embed": {…}, "rerank": {…}, "parser": {…}})
#     report = index.call("index", {"path": "/문서", "groups": ["all"]}, on_progress=print)
#     result = index.call("search", {"query": "숙박비 한도", "top_k": 5, "groups": ["all"]})
#     index.close()
# - 부르는 동안 파이썬 잠금(GIL)이 풀리므로 여러 스레드에서 함께 부를 수 있다
#----------------------------------------------------------------------
import ctypes
import json

__all__ = ["UniIndex", "UniIndexError", "ABI_VERSION"]

ABI_VERSION = 1         # 이 파일이 아는 C 함수 약속의 번호
PROGRESS_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_char_p, ctypes.c_void_p)


#----------------------------------------------------------------------
# 호출 실패
# -필드: code = -3, service = 'embed' | 'store' | 'parser' | 'input' …, message = 이유
#----------------------------------------------------------------------
class UniIndexError(Exception):

    def __init__(self, code:int, service:str, message:str):
        super().__init__(f'{service}: {message}')
        self.code = code
        self.service = service
        self.message = message


class UniIndex:

    #------------------------------------------------------------------
    # 열기
    # -in : lib_path = '…/libuni_index.dylib'
    # -in : options = 설정 사전 (사용설명서 4장)
    # -out: error = 라이브러리나 설정이 잘못됐으면 UniIndexError
    #------------------------------------------------------------------
    def __init__(self, lib_path:str, options:dict):
        assert lib_path, f'lib_path is empty'
        assert options, f'options is empty'
        self._handle = 0
        try:
            self._dll = ctypes.CDLL(lib_path)
            self._declare_functions()
        except (OSError, AttributeError) as e:
            raise UniIndexError(-1, "library", f'라이브러리를 열 수 없음: {e}') from e
        if self._dll.uni_abi_version() != ABI_VERSION:
            raise UniIndexError(-1, "library", f'라이브러리 약속 번호가 다름: {self._dll.uni_abi_version()} (필요 {ABI_VERSION})')
        handle = ctypes.c_uint64()
        self._check(self._dll.uni_open(self._encode(options), ctypes.byref(handle)))
        self._handle = handle.value

    # C 함수마다 받는 값 · 주는 값의 모양
    def _declare_functions(self):
        self._dll.uni_abi_version.restype = ctypes.c_uint32
        self._dll.uni_version.restype = ctypes.c_char_p
        self._dll.uni_last_error.restype = ctypes.c_char_p
        self._dll.uni_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64)]
        self._dll.uni_open.restype = ctypes.c_int32
        self._dll.uni_close.argtypes = [ctypes.c_uint64]
        self._dll.uni_close.restype = None
        self._dll.uni_call.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p, PROGRESS_FN,
                                       ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self._dll.uni_call.restype = ctypes.c_int32
        self._dll.uni_free.argtypes = [ctypes.c_void_p]
        self._dll.uni_free.restype = None

    @staticmethod
    def _encode(value:dict)->bytes:
        return json.dumps(value, ensure_ascii=False).encode("utf-8")

    # 0 이 아니면 마지막 오류를 읽어 예외로
    def _check(self, code:int):
        if code == 0:
            return
        error = json.loads(self._dll.uni_last_error().decode("utf-8"))
        raise UniIndexError(error["code"], error["service"], error["message"])

    def version(self)->str:
        return self._dll.uni_version().decode("utf-8")

    #------------------------------------------------------------------
    # 이름으로 부르기
    # -in : method = 'search', params = {"query": "숙박비", "groups": ["all"]}
    # -option : on_progress = 진행 상황 한 줄을 받는 함수. False 를 주면 다음 파일 앞에서 멈춤
    # -out: 결과 사전
    #------------------------------------------------------------------
    def call(self, method:str, params:dict | None=None, on_progress=None)->dict:
        assert method, f'method is empty'

        def report(message, _user)->int:
            try:
                is_stop = on_progress(message.decode("utf-8")) is False
            except Exception:                   # 진행 표시가 잘못돼도 색인은 계속
                is_stop = False
            return int(is_stop)

        progress = PROGRESS_FN()                # 비어 있는 함수 (= 널)
        if on_progress is not None:
            progress = PROGRESS_FN(report)
        output = ctypes.c_void_p()
        self._check(self._dll.uni_call(self._handle, method.encode("utf-8"), self._encode(params or {}),
                                       progress, None, ctypes.byref(output)))
        try:
            return json.loads(ctypes.string_at(output).decode("utf-8"))
        finally:
            self._dll.uni_free(output)

    # 닫기 (두 번 불러도 됨)
    def close(self):
        if self._handle != 0:
            self._dll.uni_close(self._handle)
            self._handle = 0

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        self.close()
