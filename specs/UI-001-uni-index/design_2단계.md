# 2단계 상세 설계 — 이미지 · 캐드 2D · 그림으로 찾기

[spec.md](spec.md) · [1단계 설계](design_1단계.md) · 2026-12-24

## 1. 정한 것

| 항목 | 결정 | 이유 |
|---|---|---|
| 그림 · 도면 풀기 | 별도 프로세스 `worker/uni_media_worker.py` (파일마다 하나, 시간 상한을 넘으면 프로세스 묶음째 끝냄) | 깨진 파일이 부른 프로그램을 죽이지 못하게 (FR-007) |
| 도면 그리기 | ezdxf(MIT) + matplotlib, 흰 바탕 검은 선, 0단계 · T202와 같은 크기 | 잰 조건과 실제를 맞춤 |
| DWG | 바깥 변환 프로그램(`dwg2dxf`)을 설정했을 때만. 없으면 그 파일만 이유와 함께 실패 | LibreDWG는 GPL이라 묶음에 넣지 않음 (FR-012) |
| 이미지 속 글자 | 지금 문서 파서의 OCR | 새 모델이 필요 없음 |
| 매체 벡터 | EmbeddingGemma 2 를 돌리는 서버 `server/media_embed_server.py`. 이미지는 요청 본문에 담아 보냄(주소를 받아 내려받지 않음) | 글 임베딩과 같은 방식. DLL에 GPU 의존을 넣지 않음 |
| 저장 | `media_vectors` 에 이름(label) · 미리보기 그림을 더함. DB 판 1 → 2, 열 때 저절로 바뀜 | FR-008 |
| 글로 찾기 | `hits`(글)와 `media_hits`(매체)를 **따로** 돌려줌. `media_top_k` 를 준 때만 | T203: 0.500 → 0.833 |
| 그림으로 찾기 | `search_by_file` → 유사도 순서. "없음"이라고 단정하지 않음 | T202: 여섯 짝 모두 합격, 문턱은 기준 미달 |

## 2. 동작

**색인**: 처리기 → 글(도면 글자 또는 OCR) + 그림 → 글은 500자 조각으로 잘라 `bge-m3-ko`, 그림은 매체 모델 → 문서 하나를 한 번에 저장. 글이 없어도 파일 이름으로 찾을 수 있게 제목만 든 조각을 하나 둔다.

**그림으로 찾기**: 질문 파일을 임시 폴더에서 풀어 벡터만 만들고, 어떻게 끝나든 임시 폴더를 지운다(FR-014). 볼 수 있는 문서의 벡터만 견준다. 모델 이름이 다른 벡터는 견주지 않고 `stale_vectors` 로 알린다(FR-015).

**처리기 약속**: `<명령> --input 파일 --out-dir 폴더` → `result.json` `{kind, format, texts, images:[{file, preview, label, page}], warnings, error}`. `--version` 은 처리기 판을 찍는다(판이 바뀌면 다시 색인).

## 3. 함수

| 이름 | 바뀐 것 |
|---|---|
| `search` | `media_top_k`(기본 0) → 결과에 `media_hits` |
| `search_by_file` | `{path, groups, top_k, kinds?}` → `{status, degraded, hits, timings_ms}`. 볼 수 있는 매체 벡터가 없으면 `no_media` |
| `get_preview` | `{media_id, groups}` → `{state, format, data}` (base64) |

설정 `media` 절이 없으면 1단계와 똑같이 동작한다.

## 4. deepagent
도구 블록 `media` (기본 꺼짐): `find_media`(말로 도면 · 사진 찾기), `find_similar`(파일로 비슷한 것 찾기). `search_docs` 는 바꾸지 않는다 → 문서 질문의 정답률에 영향이 없다.
