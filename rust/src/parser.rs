//----------------------------------------------------------------------
// 문서 파서(struct_docparse) 연결 — 실행할 때 라이브러리를 불러온다
// - 처음 쓸 때 연다 (검색만 할 때는 필요 없음)
// - 핸들 하나를 동시에 쓰지 않게 차례를 세운다
//----------------------------------------------------------------------
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use libloading::Library;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::ParserConfig;
use crate::error::{Result, UniError, E_FILE};
use crate::store::Chunk;

type LogFn = extern "C" fn(i32, *const c_char, *mut c_void);
type OpenFn = unsafe extern "C" fn(*const c_char, LogFn, *mut c_void, *mut *mut c_void) -> i32;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type ParseFn = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *mut *mut c_char) -> i32;
type TextFn = unsafe extern "C" fn() -> *const c_char;
type FreeFn = unsafe extern "C" fn(*mut c_char);

extern "C" fn ignore_log(_level: i32, _message: *const c_char, _user: *mut c_void) {}

#[derive(Debug, Deserialize)]
pub struct ParsedDoc {
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub markdown: Option<String>,
    #[serde(default)]
    pub chunks: Option<Vec<Chunk>>,
    #[serde(default)]
    pub warnings: Option<Vec<Value>>,
}

struct OpenedParser {
    handle: *mut c_void,
    version: String,
    library: Library, // 함수가 이 안에 있으므로 핸들보다 오래 살아야 함
}

// 핸들은 Mutex 안에서만 쓰므로 다른 스레드로 옮겨도 된다
unsafe impl Send for OpenedParser {}

impl Drop for OpenedParser {
    fn drop(&mut self) {
        unsafe {
            if let Ok(close) = self.library.get::<CloseFn>(b"sdp_close\0") {
                close(self.handle);
            }
        }
    }
}

pub struct DocParser {
    config: ParserConfig,
    opened: Mutex<Option<OpenedParser>>,
}

fn parser_error(message: impl Into<String>) -> UniError {
    UniError::new(E_FILE, "parser", message)
}

fn c_text(text: &str) -> Result<CString> {
    CString::new(text).map_err(|_| parser_error("글에 빈 문자(NUL)가 있음"))
}

unsafe fn read_text(pointer: *const c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
    CStr::from_ptr(pointer).to_string_lossy().into_owned()
}

// '0.7.0 blocks=11 …' → [0, 7, 0]
fn version_numbers(text: &str) -> Vec<u32> {
    let first = text.split_whitespace().next().unwrap_or("");
    first.split('.').map(|part| part.chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap_or(0)).collect()
}

impl OpenedParser {
    fn open(config: &ParserConfig) -> Result<Self> {
        // 1) 필요한 파일이 있는지
        let mut needed = vec![config.lib_path.as_str()];
        needed.extend(config.chunk["tokenizer"].as_str());
        for path in needed {
            if !Path::new(path).is_file() {
                return Err(parser_error(format!("파일 없음:{path}")));
            }
        }
        // 2) 라이브러리를 불러와 판을 확인하고 연다
        let options = json!({"ocr": {"enabled": true, "mode": "inline"}, "log": {"level": "warn"}, "chunk": config.chunk});
        let options_text = c_text(&options.to_string())?;
        unsafe {
            let library = Library::new(&config.lib_path).map_err(|e| parser_error(format!("파서 열기 실패: {e}")))?;
            let missing = |e: libloading::Error| parser_error(format!("파서 함수가 없음: {e}"));
            let version = read_text(library.get::<TextFn>(b"sdp_version\0").map_err(missing)?());
            if version_numbers(&version) < version_numbers(&config.min_version) {
                return Err(parser_error(format!("파서 판이 낮음: {version} (최소 {})", config.min_version)));
            }
            library.get::<ParseFn>(b"sdp_parse\0").map_err(missing)?;
            library.get::<FreeFn>(b"sdp_free\0").map_err(missing)?;
            let last_error = library.get::<TextFn>(b"sdp_last_error\0").map_err(missing)?;
            let mut handle: *mut c_void = std::ptr::null_mut();
            let code = library.get::<OpenFn>(b"sdp_open\0").map_err(missing)?(
                options_text.as_ptr(), ignore_log, std::ptr::null_mut(), &mut handle);
            if code != 0 || handle.is_null() {
                return Err(parser_error(format!("파서 열기 실패(코드 {code}): {}", read_text(last_error()))));
            }
            Ok(OpenedParser { handle, version, library })
        }
    }

    fn parse(&self, path: &str, title: &str) -> Result<ParsedDoc> {
        let options = c_text(&json!({"title": title, "chunk": true, "markdown": true}).to_string())?;
        let path_text = c_text(path)?;
        let text = unsafe {
            let lost = |e: libloading::Error| parser_error(e.to_string());
            let mut output: *mut c_char = std::ptr::null_mut();
            let code = self.library.get::<ParseFn>(b"sdp_parse\0").map_err(lost)?(
                self.handle, path_text.as_ptr(), options.as_ptr(), &mut output);
            if code != 0 {
                let reason = read_text(self.library.get::<TextFn>(b"sdp_last_error\0").map_err(lost)?());
                return Err(parser_error(format!("파싱 실패(코드 {code}): {reason}")));
            }
            let text = read_text(output);
            self.library.get::<FreeFn>(b"sdp_free\0").map_err(lost)?(output);
            text
        };
        serde_json::from_str(&text).map_err(|e| parser_error(format!("파서 결과를 읽지 못함: {e}")))
    }
}

impl DocParser {
    pub fn new(config: ParserConfig) -> Self {
        DocParser { config, opened: Mutex::new(None) }
    }

    fn with_opened<T>(&self, work: impl FnOnce(&OpenedParser) -> Result<T>) -> Result<T> {
        let mut opened = self.opened.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if opened.is_none() {
            *opened = Some(OpenedParser::open(&self.config)?);
        }
        work(opened.as_ref().expect("위에서 열었음"))
    }

    // [bong][2026-12-29] 파서와 같은 폴더에 있는 PDF 그리는 라이브러리 (글자가 없는 PDF 를 그림으로 만들 때)
    pub fn pdfium_path(&self) -> PathBuf {
        let name = if cfg!(windows) { "pdfium.dll".to_string() } else { format!("libpdfium{}", std::env::consts::DLL_SUFFIX) };
        Path::new(&self.config.lib_path).with_file_name(name)
    }

    pub fn version(&self) -> Result<String> {
        self.with_opened(|parser| Ok(parser.version.clone()))
    }

    // 파싱 결과를 바꾸는 값들 (파서 판 · 청킹 옵션). 토크나이저는 컴퓨터마다 경로가 다르므로 파일 이름만
    pub fn fingerprint(&self) -> Result<String> {
        let mut options = self.config.chunk.clone();
        if let Some(path) = options["tokenizer"].as_str() {
            let name = Path::new(path).file_name().map(|name| name.to_string_lossy().into_owned());
            options["tokenizer"] = json!(name);
        }
        Ok(format!("{}{options}", self.version()?))
    }

    pub fn parse(&self, path: &str, title: &str) -> Result<ParsedDoc> {
        self.with_opened(|parser| parser.parse(path, title))
    }
}

#[cfg(test)]
mod tests {
    use super::version_numbers;

    #[test]
    fn compares_versions_as_numbers() {
        assert!(version_numbers("0.10.0 blocks=1") > version_numbers("0.7.0"));
        assert!(version_numbers("0.6.9") < version_numbers("0.7.0"));
    }
}
