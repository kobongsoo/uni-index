/*----------------------------------------------------------------------
 * UNI-INDEX — 문서 · 도면 · 이미지 색인과 검색 라이브러리
 *   · 글은 모두 널로 끝나는 UTF-8
 *   · uni_call 이 준 글은 uni_free 로 돌려준다 (uni_version · uni_last_error 는 빼고)
 *   · 여러 스레드가 한 핸들을 함께 써도 된다. 색인은 같은 DB 에서 한 번에 하나만 돈다
 *   · 안에서 난 panic 은 잡아서 UNI_EPANIC 으로 돌려준다
 *----------------------------------------------------------------------*/
#ifndef UNI_INDEX_H
#define UNI_INDEX_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define UNI_OK             0
#define UNI_EINVAL        -1   /* 잘못된 입력 · 닫힌 핸들 */
#define UNI_ESTORE        -2   /* 저장소(SQLite) */
#define UNI_EREMOTE       -3   /* 임베딩 · 리랭커 서버 */
#define UNI_EUNSUPPORTED  -4   /* 설정에서 켜지 않은 기능 */
#define UNI_EFILE         -5   /* 파일 하나의 문제 */
#define UNI_EPANIC       -99

/* 진행 상황 한 줄. 0 이 아닌 값을 주면 다음 파일 앞에서 멈춘다 */
typedef int32_t (*uni_progress_fn)(const char* message, void* user);

uint32_t    uni_abi_version(void);          /* 1 */
const char* uni_version(void);              /* "0.3.0" */
const char* uni_last_error(void);           /* 이 스레드의 마지막 오류 {"code","service","message"} */
int32_t     uni_open(const char* options_json, uint64_t* out_handle);
void        uni_close(uint64_t handle);     /* 두 번 닫아도 된다 */
/* method: scan index search expand get_document check_file list_documents remove_document status
           search_by_file get_preview (도면 · 이미지, 설정에 media 가 있을 때) */
int32_t     uni_call(uint64_t handle, const char* method, const char* params_json,
                     uni_progress_fn progress, void* user, char** out_json);
void        uni_free(char* text);

#ifdef __cplusplus
}
#endif
#endif
