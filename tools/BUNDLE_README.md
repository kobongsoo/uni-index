# UNI-INDEX 묶음

문서 · 매체를 색인하고 찾는 라이브러리입니다. 사용법: https://github.com/kobongsoo/uni-index 의 `doc/`

| 폴더 | 내용 |
|---|---|
| `lib/` | 라이브러리 (`uni_index.dll` · `libuni_index.dylib` · `libuni_index.so`) |
| `include/` | C 함수 약속 |
| `bindings/python/` | 파이썬 연결 (`pip install bindings/python`) |
| `parser/` | 문서 파서 (설정 `parser.lib_path` 에 `parser/lib/` 안의 라이브러리를 적음) |
| `licenses/` | 들어 있는 것의 라이선스 |
| `media/` | **매체 묶음**(`uni_index-media-…`)을 같은 폴더에 풀면 생김. 이미지 · 도면 · 3D 캐드 처리기 |

매체 묶음이 없으면 문서만 색인하고, 매체 파일은 색인 결과의 `unsupported` 에 개수로 알립니다.

매체 처리기 명령 (설정 `media.worker.command`):

- macOS · Linux: `["…/media/python/bin/python3.12", "…/media/worker/uni_media_worker.py"]`
- Windows: `["…\\media\\python\\python.exe", "…\\media\\worker\\uni_media_worker.py"]`

리눅스에서 STEP · IGES를 읽으려면 시스템 패키지 `libgl1` · `libx11-6`이 필요합니다.

임베딩 · 리랭커 · 받아쓰기 서버, ffmpeg, DWG 변환 프로그램은 들어 있지 않습니다.
