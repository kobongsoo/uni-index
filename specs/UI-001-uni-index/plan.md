# Plan: UNI-INDEX

[spec.md](spec.md) · [tasks.md](tasks.md) · 2026-12-24

## 1. 구조

```
deepagent (Python) ─ UniIndexAdapter (DocIndexer · DocSearch 규격)
        │  C 함수 + JSON
UNI-INDEX (Rust)
  ├ rust/       색인 관리 · 권한 · 검색 · C 함수 (1단계에서 하나로 만듦, design_1단계.md)
  ├ uni-worker  별도 프로세스: ffmpeg · 받아쓰기 · 캐드
  ├ 문서        struct_docparse 를 부름
  └ 저장        SQLite 파일 (핸들마다 하나)
```

## 2. 다시 쓰는 것

| 자산 | 어떻게 | 확인한 것 (2026-12-24) |
|---|---|---|
| Struct-DocParse 0.7.0 | DLL 그대로 | 맥 · 윈도우 · 리눅스 묶음 있음 |
| SimpleRAG `rust/simplerag` 의 store · bm25 · retrieve | 필요한 부분만 옮김 | 맥에서 `cargo check` 오류 19개(윈도우 전용 호출), 전역 설정 `cfg()` 에 묶임, 권한 거르기 없음 |
| deepagent `da_index` · `da_retrieve` | 동작의 기준 | 어댑터까지 약 1,800줄 |
| cli_decide 워커 | 처리 순서 참고 | 동영상 OpenCV + mlx-whisper, 캐드 ezdxf + LibreDWG + OpenCASCADE |

## 3. 단계와 넘어가는 기준

| 단계 | 할 일 | 넘어가는 기준 |
|---|---|---|
| **0 검증** | 모델 비교. 파이썬 시험 스크립트만 | spec 5절 판정이 나옴 |
| 1 | 문서 전용 DLL + deepagent 연동. 저장 구조와 검색 함수에 매체 벡터 · 파일 질문 자리를 미리 둠 | SC-001 · 002 · 005 |
| 2 | 이미지 + 캐드 2D, **그림으로 찾기(US5)**. 매체 벡터 저장 시작(EmbeddingGemma 2) | SC-002 · 003 · 007 |
| 3 | 음성 + 동영상 | SC-003 · 004 |
| 4 | 캐드 3D, 세 운영체제 묶음 | SC-006 · SC-008 |

0단계 코드는 `eval/` 에만 있고 제품에 들어가지 않는다. 1단계는 사용자가 0단계 결과를 보고 정한 뒤 시작한다.

## 4. 위험

| 위험 | 대책 |
|---|---|
| MongoDB 한국어 전문 검색을 자체 BM25로 바꾸며 품질이 떨어짐 | 1단계에서 같은 문항으로 비교, 나쁘면 형태소 분석기 교체 |
| 지금 리랭커는 글만 읽음 | 글 없는 매체 결과는 순위로 합침. 0단계에서 이 방식을 그대로 잼 |
| 사진과 선으로 그린 도면은 생김새가 달라 서로 못 찾을 수 있음 | 구현 전 T202 에서 사진→도면, 도면→도면을 나눠 잼. 안 되는 짝은 지원한다고 적지 않음 |
| GPL (LibreDWG, 지금 쓰는 ffmpeg 빌드) | LGPL ffmpeg, DWG는 acadrust(MPL-2.0) 시험 |
| 3D 캐드 파이썬 환경이 약 930MB | 쓰지 않는 VTK 조각을 빼고 매체 묶음으로 나눔 (맥 719MB, 압축 169MB) |
