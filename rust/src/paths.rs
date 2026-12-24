//----------------------------------------------------------------------
// 경로 규칙 — 같은 파일은 늘 같은 문서 id 가 되게 (deepagent 의 da_core/pathutil 과 같은 결과)
//----------------------------------------------------------------------
use std::fs::File;
use std::io::Read;
use std::path::{Path, MAIN_SEPARATOR};

use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

pub fn nfc(text: &str) -> String {
    text.nfc().collect()
}

// 바이트 → 16진수 글자
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn sha256_text(text: &str) -> String {
    hex(&Sha256::digest(text.as_bytes()))
}

// 파일 내용 지문 (1MB 씩 읽음)
pub fn file_hash(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut block = vec![0u8; 1024 * 1024];
    loop {
        let size = file.read(&mut block)?;
        if size == 0 {
            return Ok(hex(&digest.finalize()));
        }
        digest.update(&block[..size]);
    }
}

//------------------------------------------------------------------
// 실제 경로 (바로가기를 풀고, 한글은 합친 모양으로)
// -out: '/Volumes/데이터/문서/규정.hwp' (없는 파일이면 받은 경로를 절대경로로만)
//------------------------------------------------------------------
pub fn canonical_path(path: &str) -> String {
    let real = std::fs::canonicalize(path).or_else(|_| std::path::absolute(path));
    let text = match real {
        Ok(real) => real.to_string_lossy().into_owned(),
        Err(_) => path.to_string(),
    };
    nfc(&strip_windows_prefix(&text))
}

// 윈도우가 붙이는 '\\?\' 머리 떼기 ('\\?\C:\a' → 'C:\a', '\\?\UNC\서버\공유' → '\\서버\공유')
fn strip_windows_prefix(text: &str) -> String {
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{rest}");
    }
    text.strip_prefix(r"\\?\").unwrap_or(text).to_string()
}

// 문서 번호. source = 색인한 컴퓨터의 이름 (SQLite 는 '' => 예전과 같은 번호)
pub fn make_doc_id(source: &str, canonical: &str) -> String {
    let text = if source.is_empty() { canonical.to_string() } else { format!("{source}\n{canonical}") };
    format!("d_{}", &sha256_text(&text)[..16])
}

pub fn is_same_or_under(path: &str, parent: &str) -> bool {
    let folder = parent.trim_end_matches(MAIN_SEPARATOR);
    path == parent || path.starts_with(&format!("{folder}{MAIN_SEPARATOR}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_windows_prefix() {
        assert_eq!(strip_windows_prefix(r"\\?\C:\문서"), r"C:\문서");
        assert_eq!(strip_windows_prefix(r"\\?\UNC\srv\문서"), r"\\srv\문서");
        assert_eq!(strip_windows_prefix("/문서"), "/문서");
    }

    #[test]
    fn under_checks_whole_folder_name() {
        let join = |parts: &[&str]| parts.join(&MAIN_SEPARATOR.to_string());
        assert!(is_same_or_under(&join(&["a", "b", "c"]), &join(&["a", "b"])));
        assert!(!is_same_or_under(&join(&["a", "bc"]), &join(&["a", "b"])));
    }
}
