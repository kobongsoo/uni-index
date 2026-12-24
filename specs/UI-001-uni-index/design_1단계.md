# 1단계 상세 설계 — 문서 전용 DLL (T101)

[spec.md](spec.md) · [plan.md](plan.md) · 2026-12-24

## 1. 정한 것

| 항목 | 결정 | 이유 |
|---|---|---|
| 전문 검색 | SQLite FTS5 + **두 글자 조각**(경조금 → 경조 · 조금). 본문과 제목을 함께 찾음 | 같은 청크 2,827개 · 90문항에서 지금의 nori 0.682, 이 방식 0.713 (구간 [−0.002, +0.072]). 형태소 사전이 필요 없음. `eval/stage1/` |
| 벡터 검색 | 모두 견주는 정확한 검색. 벡터는 메모리에 두고 바뀐 문서만 다시 읽음 | 근사 색인이 필요 없는 크기. 10만 청크면 메모리 약 400MB |
| 임베딩 · 리랭커 | **서버를 부름** (주소는 설정) | 지금 deepagent와 같은 모델 · 서버를 써야 비교가 됨. DLL 안에서 돌리는 것은 뒤로 |
| 문서 파서 | Struct-DocParse DLL을 실행할 때 불러옴 | 이미 세 운영체제 묶음이 있음 |
| 저장 | 핸들마다 SQLite 파일 하나 (WAL). 문서 하나를 한 번에 바꿈 | 중간에 실패해도 앞 색인이 남음 |
| 권한 | 문서마다 볼 수 있는 값 목록. 전문 · 벡터 검색 안에서 거름 | 값은 그냥 글자라 그룹이든 폴더 ID든 넣을 수 있음 → FR-003의 "칸 이름 정하기"는 필요 없어짐 |
| crate | 하나 (`rust/`, 모듈로 나눔) | uni-core · uni-ffi로 나눌 만큼 크지 않음. 워커는 3단계에서 따로 |

## 2. C 함수

`uni_open(설정 JSON)` → 핸들, `uni_call(핸들, 이름, JSON, 진행 함수)` → JSON, `uni_free`, `uni_close`, `uni_last_error`, `uni_version`, `uni_abi_version`.

| 이름 | 하는 일 |
|---|---|
| `scan` · `index` | 대상 찾기 · 색인 (안 바뀐 것 건너뛰기, `prune`) |
| `search` | 벡터 + 전문 → 순위 합치기 → 리랭크 → 같은 본문 하나만 |
| `expand` · `get_document` · `check_file` | 같은 절로 넓히기 · 원문 열기 · 색인 여부와 권한 |
| `list_documents` · `remove_document` · `status` | 관리 |
| `search_by_file` | 자리만 둠 → "지원 안 함" (2단계, US5) |

- 안에서 난 panic은 잡아서 오류로 돌려준다. 닫은 핸들을 다시 써도 오류만 난다.
- 진행 함수가 0이 아닌 값을 주면 다음 파일 앞에서 멈춘다.

## 3. deepagent 연결

`[store] backend = "mongo" | "uni"` (기본 `mongo`, 지금과 같음). `uni`면 `UniIndexer`(DocIndexer) · `UniSearch`(DocSearch)를 끼운다. 문서중앙화 색인은 MongoDB 그대로다.

## 4. 2단계를 위해 비워 둔 자리
`media_vectors` 표(모델 이름 · 판 · 쪽 · 시작/끝 시간 · 벡터), 문서의 `kind`, 청크의 `start_ms` · `end_ms`.
