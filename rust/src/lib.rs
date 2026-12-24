//----------------------------------------------------------------------
// UNI-INDEX — 문서 색인 · 검색 라이브러리의 C 함수
// - 쓰는 법과 약속은 include/uni_index.h 에 있다
// - 안에서 난 panic 은 모두 잡아 오류 번호로 돌려준다 => 부른 프로그램은 끝나지 않는다
// - 핸들은 주소가 아니라 번호다 => 닫은 핸들을 다시 써도 오류만 난다
//----------------------------------------------------------------------
pub mod analyzer;
pub mod config;
pub mod engine;
pub mod error;
pub mod indexer;
pub mod media;
pub mod parser;
pub mod paths;
pub mod remote;
pub mod search;
mod similar;
pub mod store;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use engine::Engine;
use error::{Result, UniError, E_PANIC, OK};

pub const ABI_VERSION: u32 = 1;
static VERSION: &CStr = match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
    Ok(text) => text,
    Err(_) => c"",
};
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
static ENGINES: LazyLock<Mutex<HashMap<u64, Arc<Engine>>>> = LazyLock::new(Default::default);

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

// 진행 상황 한 줄을 받는 함수. 0 이 아닌 값을 주면 다음 파일 앞에서 멈춘다
pub type ProgressFn = Option<extern "C" fn(message: *const c_char, user: *mut c_void) -> i32>;

fn engines() -> MutexGuard<'static, HashMap<u64, Arc<Engine>>> {
    ENGINES.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn to_c_text(text: &str) -> CString {
    CString::new(text.replace('\0', "")).unwrap_or_default()
}

// 일을 하고 오류 · panic 을 번호로 바꾼다
fn guard(work: impl FnOnce() -> Result<()>) -> i32 {
    let outcome = catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| {
        let reason = panic.downcast_ref::<String>().cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()))
            .unwrap_or_default();
        Err(UniError::new(E_PANIC, "panic", reason))
    });
    let (code, text) = match outcome {
        Ok(()) => (OK, String::new()),
        Err(error) => (error.code, error.to_json()),
    };
    LAST_ERROR.with(|last| *last.borrow_mut() = to_c_text(&text));
    code
}

unsafe fn read_text<'a>(pointer: *const c_char, name: &str) -> Result<&'a str> {
    if pointer.is_null() {
        return Err(UniError::invalid(format!("{name} 이 널")));
    }
    CStr::from_ptr(pointer).to_str().map_err(|_| UniError::invalid(format!("{name} 이 UTF-8 이 아님")))
}

#[no_mangle]
pub extern "C" fn uni_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn uni_version() -> *const c_char {
    VERSION.as_ptr()
}

// 이 스레드의 마지막 오류 {"code", "service", "message"} (없으면 ''). 해제하지 않는다. 다음 호출 전까지만 쓸 수 있다
#[no_mangle]
pub extern "C" fn uni_last_error() -> *const c_char {
    LAST_ERROR.with(|last| last.borrow().as_ptr())
}

/// # Safety
/// options_json 은 널로 끝나는 UTF-8 글, out_handle 은 쓸 수 있는 자리여야 한다
#[no_mangle]
pub unsafe extern "C" fn uni_open(options_json: *const c_char, out_handle: *mut u64) -> i32 {
    guard(|| {
        if out_handle.is_null() {
            return Err(UniError::invalid("out_handle 이 널"));
        }
        let engine = Engine::open(read_text(options_json, "options_json")?)?;
        let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
        engines().insert(handle, Arc::new(engine));
        *out_handle = handle;
        Ok(())
    })
}

// 닫기. 돌고 있는 호출이 있으면 그 호출이 끝난 뒤 정리된다. 두 번 닫아도 된다
#[no_mangle]
pub extern "C" fn uni_close(handle: u64) {
    guard(|| {
        let engine = engines().remove(&handle); // 목록 잠금을 푼 뒤에 정리되게 밖으로 꺼냄
        drop(engine);
        Ok(())
    });
}

/// # Safety
/// method · params_json 은 널로 끝나는 UTF-8 글, out_json 은 쓸 수 있는 자리여야 한다. 받은 글은 uni_free 로 돌려준다
#[no_mangle]
pub unsafe extern "C" fn uni_call(handle: u64, method: *const c_char, params_json: *const c_char, progress: ProgressFn,
                                  user: *mut c_void, out_json: *mut *mut c_char) -> i32 {
    guard(|| {
        if out_json.is_null() {
            return Err(UniError::invalid("out_json 이 널"));
        }
        *out_json = std::ptr::null_mut();
        let engine = engines().get(&handle).cloned().ok_or_else(|| UniError::invalid("닫혔거나 없는 핸들"))?;
        let params = serde_json::from_str(read_text(params_json, "params_json")?)
            .map_err(|e| UniError::invalid(format!("입력이 JSON 이 아님: {e}")))?;
        let mut report = |message: &str| match progress {
            Some(progress) => progress(to_c_text(message).as_ptr(), user) == 0,
            None => true,
        };
        let result = engine.call(read_text(method, "method")?, params, &mut report)?;
        *out_json = to_c_text(&result.to_string()).into_raw();
        Ok(())
    })
}

/// # Safety
/// text 는 uni_call 이 준 글이어야 하고 한 번만 돌려준다 (널은 괜찮음)
#[no_mangle]
pub unsafe extern "C" fn uni_free(text: *mut c_char) {
    if !text.is_null() {
        drop(CString::from_raw(text));
    }
}
