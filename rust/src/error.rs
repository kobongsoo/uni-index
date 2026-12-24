//----------------------------------------------------------------------
// 오류 — 어디서(service) 왜(message) 났는지와 C 함수가 돌려줄 번호
//----------------------------------------------------------------------
use serde_json::json;

pub const OK: i32 = 0;
pub const E_INVALID: i32 = -1; // 잘못된 입력 · 닫힌 핸들
pub const E_STORE: i32 = -2; // 저장소(SQLite)
pub const E_REMOTE: i32 = -3; // 임베딩 · 리랭커 서버
pub const E_UNSUPPORTED: i32 = -4; // 아직 없는 기능
pub const E_FILE: i32 = -5; // 파일 하나의 문제 (파싱 · 읽기 · 잘못된 글)
pub const E_PANIC: i32 = -99; // 안에서 난 panic 을 잡음

#[derive(Debug, Clone)]
pub struct UniError {
    pub code: i32,
    pub service: &'static str,
    pub message: String,
}

pub type Result<T> = std::result::Result<T, UniError>;

impl UniError {
    pub fn new(code: i32, service: &'static str, message: impl Into<String>) -> Self {
        UniError { code, service, message: message.into() }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(E_INVALID, "input", message)
    }

    // uni_last_error 가 돌려줄 JSON 글
    pub fn to_json(&self) -> String {
        json!({"code": self.code, "service": self.service, "message": self.message}).to_string()
    }
}

impl std::fmt::Display for UniError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.service, self.message)
    }
}

impl From<rusqlite::Error> for UniError {
    fn from(error: rusqlite::Error) -> Self {
        Self::new(E_STORE, "store", error.to_string())
    }
}
