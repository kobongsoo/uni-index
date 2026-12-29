//----------------------------------------------------------------------
// 매체 처리기 부르기 — 이미지 · 도면 · 음성 · 동영상 파일 하나를 별도 프로세스에서 글 · 그림 · 소리로 푼다
// - 깨진 파일이 처리기를 죽여도 부른 프로그램은 계속 돈다
// - 시간 상한을 넘으면 처리기가 띄운 프로그램(DWG 변환 등)까지 함께 끝낸다
// - 만든 파일은 임시 폴더에만 두고, 어떻게 끝나든 지운다 (MediaFiles 의 Drop)
//----------------------------------------------------------------------
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::config::{AvConfig, MediaConfig, WorkerConfig};
use crate::error::{Result, UniError, E_FILE};
use crate::paths::sha256_text;
use crate::remote::{Embedder, SpeechSegment, Transcriber};
use crate::store::Chunk;

const CHUNK_CHARS: usize = 500; // 0단계에서 잰 크기
const CHUNK_OVERLAP: usize = 60;
const MAX_TEXT_CHARS: usize = 100_000; // 매체 하나의 글 상한 (조각 200여 개)
pub const TEXT_VERSION: &str = "1"; // 자르는 법이 바뀌면 올림 => 다시 색인
const SPEECH_CHARS: usize = 400; // 말한 글 조각 하나의 길이
const SPEECH_MS: i64 = 40_000; // 조각 하나의 시간 (찾은 곳을 바로 들어 볼 수 있게)
const SPEECH_GAP_MS: i64 = 10_000; // 이보다 오래 조용하면 새 조각
const MIN_LETTERS: usize = 8; // 이보다 짧은 글("감사합니다", "P")은 조각으로 두지 않음 => 관련 없는 질문에서 앞자리를 차지함
const NO_SPEECH_PROB: f64 = 0.6; // 말이 아닐 확률이 이보다 크고
const NO_SPEECH_LOGPROB: f64 = -1.0; // 확신이 이보다 작으면 지어낸 글로 봄 (cli_decide 와 같은 기준)
const MAX_SAME_SPEECH: usize = 3; // 같은 말이 이만큼 이어지면 하나만 남김
pub const SPEECH_VERSION: &str = "1"; // 위 값이 바뀌면 올림 => 음성 · 동영상만 다시 색인
const POLL: Duration = Duration::from_millis(20);
static FOLDER_NUMBER: AtomicU64 = AtomicU64::new(0);

fn worker_error(message: impl Into<String>) -> UniError {
    UniError::new(E_FILE, "worker", message)
}

// 처리기가 준 그림 한 장
#[derive(Debug, Deserialize)]
pub struct WorkerImage {
    pub file: String,
    pub preview: String,
    #[serde(default)]
    pub label: String,
    pub page: Option<i64>,
    pub start_ms: Option<i64>, // 동영상 장면이면 보이는 시간
    pub end_ms: Option<i64>,
}

// 소리 조각 하나 (긴 녹음은 여러 개)
#[derive(Debug, Deserialize)]
pub struct WorkerAudio {
    pub file: String,
    pub start_ms: i64,
}

#[derive(Debug, Default, Deserialize)]
struct WorkerResult {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    format: String,
    #[serde(default)]
    texts: Vec<String>,
    #[serde(default)]
    images: Vec<WorkerImage>,
    #[serde(default)]
    audio: Vec<WorkerAudio>,
    #[serde(default)]
    warnings: Vec<String>,
    #[serde(default)]
    error: String,
}

//------------------------------------------------------------------
// 임시 폴더 => 만든 사람만 볼 수 있고, 없어질 때 안의 파일까지 지운다
//------------------------------------------------------------------
struct TempFolder(PathBuf);

impl TempFolder {
    fn new() -> Result<Self> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|time| time.as_nanos()).unwrap_or(0);
        let number = FOLDER_NUMBER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("uni-index-{}-{nanos}-{number}", std::process::id()));
        #[allow(unused_mut)]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path).map_err(|e| worker_error(format!("임시 폴더를 만들 수 없음: {e}")))?;
        Ok(TempFolder(path))
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// 풀어 놓은 파일. 이 값이 없어지면 그림도 지워진다
pub struct MediaFiles {
    pub kind: String,
    pub format: String,
    pub texts: Vec<String>,
    pub images: Vec<WorkerImage>,
    pub audio: Vec<WorkerAudio>,
    pub warnings: Vec<String>,
    folder: TempFolder,
}

impl MediaFiles {
    pub fn image_paths(&self) -> Vec<PathBuf> {
        self.images.iter().map(|image| self.folder.0.join(&image.file)).collect()
    }

    pub fn audio_path(&self, audio: &WorkerAudio) -> PathBuf {
        self.folder.0.join(&audio.file)
    }

    pub fn preview(&self, image: &WorkerImage) -> Vec<u8> {
        std::fs::read(self.folder.0.join(&image.preview)).unwrap_or_default() // 미리보기가 없어도 찾기는 됨
    }
}

//------------------------------------------------------------------
// 프로세스 실행 · 끝내기
//------------------------------------------------------------------
fn spawn(config: &WorkerConfig, arguments: &[&std::ffi::OsStr], stdout: Stdio, stderr: Stdio) -> Result<Child> {
    let mut command = Command::new(&config.command[0]);
    command.args(&config.command[1..]).args(arguments).stdin(Stdio::null()).stdout(stdout).stderr(stderr);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0); // 처리기가 띄운 것까지 한 묶음으로
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // 검은 창을 띄우지 않음 (CREATE_NO_WINDOW)
    }
    command.spawn().map_err(|e| worker_error(format!("처리기를 실행할 수 없음: {}: {e}", config.command[0])))
}

fn kill_all(child: &mut Child) {
    #[cfg(unix)]
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGKILL); // 음수 = 묶음 전체
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill").args(["/T", "/F", "/PID", &child.id().to_string()])
            .stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

// 끝날 때까지 기다림. 시간 상한을 넘으면 끝내고 오류
fn wait(child: &mut Child, timeout_sec: f64) -> Result<ExitStatus> {
    let start_time = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) if start_time.elapsed().as_secs_f64() > timeout_sec => {
                kill_all(child);
                return Err(worker_error(format!("시간 상한 {timeout_sec:.0}초를 넘어 처리를 끝냄")));
            }
            Ok(None) => std::thread::sleep(POLL),
            Err(error) => {
                kill_all(child);
                return Err(worker_error(error.to_string()));
            }
        }
    }
}

// 처리기가 준 이름은 폴더 안의 파일 이름이어야 함
fn is_plain_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(parts.next(), Some(std::path::Component::Normal(_))) && parts.next().is_none()
}

// 처리기 하나 (도면 · 이미지용과 음성 · 동영상용이 따로)
struct Worker {
    config: WorkerConfig,
    version: Mutex<Option<String>>,
}

// 음성 · 동영상
pub struct Av {
    pub transcriber: Transcriber,
    extensions: Vec<String>,
    worker: Worker,
}

pub struct Media {
    pub embedder: Embedder,
    pub model: String,
    pub dim: usize,
    pub extensions: Vec<String>, // 이미지 · 도면 (질문 파일로도 쓸 수 있는 것)
    pub av: Option<Av>,
    worker: Worker,
}

fn lower(extensions: &[String]) -> Vec<String> {
    extensions.iter().map(|extension| extension.to_lowercase()).collect()
}

fn has_extension(path: &Path, extensions: &[String]) -> bool {
    let extension = path.extension().map(|extension| format!(".{}", extension.to_string_lossy().to_lowercase()));
    extension.is_some_and(|extension| extensions.contains(&extension))
}

impl Av {
    fn new(config: AvConfig) -> Self {
        Av { transcriber: Transcriber::new(config.transcribe), extensions: lower(&config.extensions), worker: Worker::new(config.worker) }
    }

    // 처리기 · 받아쓰기 모델 · 조각 만드는 법의 지문
    pub fn fingerprint(&self) -> Result<String> {
        Ok(format!("{}|{}|{SPEECH_VERSION}", self.worker.version()?, self.transcriber.fingerprint()))
    }
}

impl Media {
    pub fn new(config: MediaConfig) -> Self {
        Media {
            model: config.embed.model.clone(),
            dim: config.embed.dim,
            embedder: Embedder::new(config.embed),
            extensions: lower(&config.extensions),
            av: config.av.map(Av::new),
            worker: Worker::new(config.worker),
        }
    }

    pub fn all_extensions(&self) -> Vec<String> {
        let mut extensions = self.extensions.clone();
        extensions.extend(self.av.iter().flat_map(|av| av.extensions.iter().cloned()));
        extensions
    }

    // 이미지 · 도면인지
    pub fn is_picture(&self, path: &Path) -> bool {
        has_extension(path, &self.extensions)
    }

    // 음성 · 동영상이면 그 처리 (같은 확장자가 양쪽에 있으면 이미지 · 도면으로)
    pub fn av_for(&self, path: &Path) -> Option<&Av> {
        self.av.as_ref().filter(|av| !self.is_picture(path) && has_extension(path, &av.extensions))
    }

    pub fn handles(&self, path: &Path) -> bool {
        self.is_picture(path) || self.av_for(path).is_some()
    }

    pub fn worker_version(&self) -> Result<String> {
        self.worker.version()
    }

    pub fn open(&self, path: &Path) -> Result<MediaFiles> {
        match self.av_for(path) {
            Some(av) => av.worker.open(path, &[]),
            None => self.worker.open(path, &[]),
        }
    }

    // [bong][2026-12-29] 글자가 없는 PDF 를 쪽마다 그림으로 (FR-017)
    // -in: pdfium = 문서 파서와 함께 온 PDF 그리는 라이브러리의 경로
    pub fn open_pdf(&self, path: &Path, pdfium: &Path) -> Result<MediaFiles> {
        self.worker.open(path, &["--pdfium".as_ref(), pdfium.as_os_str()])
    }
}

impl Worker {
    fn new(config: WorkerConfig) -> Self {
        Worker { config, version: Mutex::new(None) }
    }

    // 처리기의 판 (한 번만 물음). 처리기가 없거나 못 도는 것도 여기서 드러난다
    fn version(&self) -> Result<String> {
        let mut version = self.version.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(version) = version.as_ref() {
            return Ok(version.clone());
        }
        let folder = TempFolder::new()?;
        let output_path = folder.0.join("version.txt");
        let output = std::fs::File::create(&output_path).map_err(|e| worker_error(e.to_string()))?;
        let mut child = spawn(&self.config, &["--version".as_ref()], output.into(), Stdio::null())?;
        let status = wait(&mut child, self.config.timeout_sec)?;
        let text = std::fs::read_to_string(&output_path).unwrap_or_default().trim().to_string();
        if !status.success() || text.is_empty() {
            return Err(worker_error(format!("처리기가 판을 알려 주지 않음 ({status})")));
        }
        *version = Some(text.clone());
        Ok(text)
    }

    //------------------------------------------------------------------
    // 파일 하나 풀기
    // -out: MediaFiles (그림이 없을 수도 있음), 풀지 못하면 그 파일만의 오류(E_FILE)
    //------------------------------------------------------------------
    fn open(&self, path: &Path, options: &[&std::ffi::OsStr]) -> Result<MediaFiles> {
        let folder = TempFolder::new()?;
        let error_path = folder.0.join("stderr.txt");
        let errors = std::fs::File::create(&error_path).map_err(|e| worker_error(e.to_string()))?;
        let mut arguments = vec!["--input".as_ref(), path.as_os_str(), "--out-dir".as_ref(), folder.0.as_os_str()];
        arguments.extend(options);
        let mut child = spawn(&self.config, &arguments, Stdio::null(), errors.into())?;
        let status = wait(&mut child, self.config.timeout_sec)?;

        // 결과 읽기 => 없으면 처리기가 도중에 죽은 것
        let Ok(text) = std::fs::read_to_string(folder.0.join("result.json")) else {
            let errors = String::from_utf8_lossy(&std::fs::read(&error_path).unwrap_or_default()).into_owned();
            let last_line = errors.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or("");
            return Err(worker_error(format!("처리기가 도중에 끝남 ({status}) {last_line}")));
        };
        let result: WorkerResult = serde_json::from_str(&text).map_err(|e| worker_error(format!("처리기 결과를 읽지 못함: {e}")))?;
        if !result.error.is_empty() {
            return Err(worker_error(result.error));
        }
        if result.images.iter().any(|image| !is_plain_name(&image.file) || !is_plain_name(&image.preview)) {
            return Err(worker_error("처리기가 준 그림 이름이 잘못됨"));
        }
        if result.audio.iter().any(|audio| !is_plain_name(&audio.file)) {
            return Err(worker_error("처리기가 준 소리 이름이 잘못됨"));
        }
        Ok(MediaFiles { kind: result.kind, format: result.format, texts: result.texts, images: result.images, audio: result.audio,
                        warnings: result.warnings, folder })
    }
}

//------------------------------------------------------------------
// 매체에서 뽑은 글 → 조각
// => 글이 없어도 제목만 든 조각을 하나 둔다 (파일 이름으로는 찾을 수 있게)
// -in : title = 'A3_배치도', pieces = [(쪽, 글)]
//------------------------------------------------------------------
pub fn make_chunks(title: &str, pieces: &[(Option<i64>, String)]) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut add = |page: Option<i64>, body: &str| {
        let text = format!("[{title}]\n{body}");
        chunks.push(Chunk {
            no: chunks.len() as i64, section_id: None, path: None, page_from: page, page_to: page, tokens: None,
            body_hash: Some(sha256_text(&text)), text: text.trim_end().to_string(), start_ms: None, end_ms: None,
        });
    };
    let mut left = MAX_TEXT_CHARS;
    for (page, text) in pieces {
        let letters: Vec<char> = text.trim().chars().take(left).collect();
        left -= letters.len();
        let mut start = 0;
        while start < letters.len() {
            let end = (start + CHUNK_CHARS).min(letters.len());
            add(*page, &letters[start..end].iter().collect::<String>());
            if end == letters.len() {
                break;
            }
            start = end - CHUNK_OVERLAP;
        }
    }
    if chunks.is_empty() {
        chunks.push(title_chunk(title));
    }
    chunks
}

fn title_chunk(title: &str) -> Chunk {
    let text = format!("[{title}]");
    Chunk { no: 0, section_id: None, path: None, page_from: None, page_to: None, tokens: None,
            body_hash: Some(sha256_text(&text)), text, start_ms: None, end_ms: None }
}

//==================================================================
// 말한 글 · 화면 글자 (시간이 붙은 글)
//==================================================================
#[derive(Debug, Clone, PartialEq)]
pub struct TimedText {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

//------------------------------------------------------------------
// 받아쓴 구간 거르기 => 소리가 없거나 음악뿐인 곳에서 지어낸 말을 뺌
// -in : offset_ms = 이 소리 조각이 시작하는 시간
//------------------------------------------------------------------
pub fn clean_speech(segments: &[SpeechSegment], offset_ms: i64) -> Vec<TimedText> {
    let mut kept: Vec<TimedText> = Vec::new();
    for segment in segments {
        let text = segment.text.split_whitespace().collect::<Vec<_>>().join(" ");
        let is_invented = segment.no_speech_prob > NO_SPEECH_PROB && segment.avg_logprob < NO_SPEECH_LOGPROB;
        if is_invented || !text.chars().any(char::is_alphanumeric) || !segment.start.is_finite() || !segment.end.is_finite() {
            continue;
        }
        let start_ms = offset_ms + (segment.start.max(0.0) * 1000.0) as i64;
        let end_ms = (offset_ms + (segment.end.max(0.0) * 1000.0) as i64).max(start_ms);
        kept.push(TimedText { start_ms, end_ms, text });
    }
    // 같은 말이 길게 이어지면 처음 것만
    let mut cleaned: Vec<TimedText> = Vec::new();
    let mut position = 0;
    while position < kept.len() {
        let same = kept[position..].iter().take_while(|speech| speech.text == kept[position].text).count();
        let count = if same >= MAX_SAME_SPEECH { 1 } else { same };
        cleaned.extend_from_slice(&kept[position..position + count]);
        position += same;
    }
    cleaned
}

// 이어지는 말을 시간 · 길이 상한 안에서 묶음
fn group_speech(speech: &[TimedText]) -> Vec<TimedText> {
    let mut groups: Vec<TimedText> = Vec::new();
    for piece in speech {
        if let Some(last) = groups.last_mut() {
            let fits = piece.end_ms - last.start_ms <= SPEECH_MS && piece.start_ms - last.end_ms <= SPEECH_GAP_MS
                && last.text.chars().count() + piece.text.chars().count() < SPEECH_CHARS;
            if fits {
                last.text = format!("{} {}", last.text, piece.text);
                last.end_ms = last.end_ms.max(piece.end_ms);
                continue;
            }
        }
        groups.push(piece.clone());
    }
    groups
}

//------------------------------------------------------------------
// 말한 글과 화면 글자 → 조각 (조각마다 시작 · 끝 시간)
//------------------------------------------------------------------
pub fn make_timed_chunks(title: &str, speech: &[TimedText], screens: &[TimedText]) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut left = MAX_TEXT_CHARS * 3; // 여러 시간짜리 녹음까지 (1시간에 약 2만 자)
    for piece in group_speech(speech).iter().chain(screens) {
        if piece.text.chars().filter(|letter| letter.is_alphanumeric()).count() < MIN_LETTERS {
            continue; // 원문(markdown)에는 남아 있음
        }
        for chunk in make_chunks(title, &[(None, piece.text.clone())]) {
            let length = chunk.text.chars().count();
            if length > left {
                return chunks;
            }
            left -= length;
            chunks.push(Chunk { no: chunks.len() as i64, start_ms: Some(piece.start_ms), end_ms: Some(piece.end_ms), ..chunk });
        }
    }
    if chunks.is_empty() {
        chunks.push(title_chunk(title));
    }
    chunks
}

// 200000 → '03:20', 한 시간이 넘으면 '1:03:20'
pub fn clock(ms: i64) -> String {
    let seconds = ms / 1000;
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if hours > 0 { format!("{hours}:{minutes:02}:{seconds:02}") } else { format!("{minutes:02}:{seconds:02}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_text_with_overlap_and_keeps_title() {
        let chunks = make_chunks("도면", &[(None, "가".repeat(900)), (Some(2), "나".into())]);
        assert_eq!(chunks.len(), 3); // 0~500, 440~900, 둘째 글
        assert_eq!(chunks[1].text.chars().filter(|letter| *letter == '가').count(), 460);
        assert_eq!((chunks[2].no, chunks[2].page_from), (2, Some(2)));
        assert_eq!(make_chunks("도면", &[(None, " ".into())])[0].text, "[도면]");
    }

    fn said(start: f64, end: f64, text: &str) -> SpeechSegment {
        SpeechSegment { start, end, text: text.into(), no_speech_prob: 0.0, avg_logprob: -0.2 }
    }

    #[test]
    fn drops_invented_and_repeated_speech() {
        let mut segments = vec![said(0.0, 2.0, " 회의를  시작합니다. "), said(2.0, 3.0, "네"), said(3.0, 4.0, "네"), said(5.0, 6.0, "…")];
        segments.extend((0..5).map(|number| said(10.0 + number as f64, 11.0 + number as f64, "감사합니다.")));
        segments.push(SpeechSegment { no_speech_prob: 0.9, avg_logprob: -1.5, ..said(20.0, 21.0, "구독과 좋아요") });
        let speech = clean_speech(&segments, 600_000);
        let texts: Vec<&str> = speech.iter().map(|piece| piece.text.as_str()).collect();
        assert_eq!(texts, ["회의를 시작합니다.", "네", "네", "감사합니다."]);
        assert_eq!((speech[0].start_ms, speech[0].end_ms), (600_000, 602_000));
    }

    #[test]
    fn groups_speech_by_time_and_silence() {
        let speech = clean_speech(&[said(0.0, 15.0, "배관을 고칩니다"), said(15.0, 30.0, "목요일에"), said(30.0, 45.0, "주차장 조명도 바꿉니다"), said(60.0, 65.0, "감사합니다.")], 0);
        let screen = TimedText { start_ms: 5_000, end_ms: 9_000, text: "주간 시설 점검 회의".into() };
        let chunks = make_timed_chunks("회의", &speech, &[screen]);
        let rows: Vec<(&str, i64, i64)> = chunks.iter().map(|chunk| (chunk.text.as_str(), chunk.start_ms.unwrap(), chunk.end_ms.unwrap())).collect();
        assert_eq!(rows, [("[회의]\n배관을 고칩니다 목요일에", 0, 30_000), ("[회의]\n주차장 조명도 바꿉니다", 30_000, 45_000), ("[회의]\n주간 시설 점검 회의", 5_000, 9_000)]);
        assert_eq!(chunks[2].no, 2);
        assert_eq!(make_timed_chunks("회의", &[], &[])[0].start_ms, None);
        assert_eq!((clock(200_000), clock(3_800_000)), ("03:20".into(), "1:03:20".into()));
    }

    #[test]
    fn worker_names_stay_inside_folder() {
        assert!(is_plain_name("1.png"));
        for name in ["../1.png", "/etc/passwd", "a/1.png", "", ".."] {
            assert!(!is_plain_name(name), "{name}");
        }
    }
}
