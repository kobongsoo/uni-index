//----------------------------------------------------------------------
// 색인 — 대상 찾기 → 글 뽑기 + 자르기 → 벡터 → 저장
// - 안 바뀐 문서는 건너뛰므로, 중간에 멈춰도 다시 시키면 나머지부터 이어서 한다
// - 파일 하나의 문제는 적고 넘어가고, 서버 · DB 문제면 전체를 멈춘다
//----------------------------------------------------------------------
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::analyzer;
use crate::config::known_media_extensions;
use crate::engine::Engine;
use crate::error::{Result, UniError, E_FILE};
use crate::paths::{canonical_path, file_hash, is_same_or_under, make_doc_id, nfc, sha256_text};
use crate::media::{clean_speech, clock, make_chunks, make_timed_chunks, Av, Media, MediaFiles, TimedText, TEXT_VERSION};
use crate::store::{now, Chunk, Document, MediaItem};

const LOCK_LEASE_SEC: f64 = 180.0; // 색인 잠금 기한. 도는 동안 계속 늘린다
const LOCK_RENEW: Duration = Duration::from_secs(60);
const MAX_TITLES: usize = 10; // 보고에 싣는 제목 수
const MAX_WARNINGS: usize = 20;
const MAX_REASON: usize = 1000;
static RUN_NUMBER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexRequest {
    pub path: String,           // 파일 또는 폴더 (폴더면 하위까지)
    pub groups: Vec<String>,    // 이 문서를 볼 수 있는 값들 ['all']
    #[serde(default)]
    pub force: bool,            // 안 바뀐 문서도 다시
    #[serde(default)]
    pub prune: bool,            // 폴더에서 사라진 문서를 색인에서 지움
    #[serde(default)]
    pub timeout_sec: f64,       // 넘으면 지금 문서까지만 (0 = 제한 없음)
    #[serde(default)]
    pub title: String,          // 파일 하나를 색인할 때 쓸 제목 (비면 파일 이름)
    #[serde(default)]
    pub skip_links: bool,       // 폴더 안의 바로가기(심볼릭 링크) 파일을 지나침 => 허락한 폴더 밖의 파일이 딸려 들어오지 않게
    #[serde(default)]
    pub show_steps: bool,       // 음성 · 동영상에서 지금 하는 일도 알림 ('1/3  회의.mp3  … 받아쓰기')
}

#[derive(Debug, Default, Serialize)]
pub struct Failure {
    pub path: String,
    pub reason: String,
}

#[derive(Debug, Default, Serialize)]
pub struct IndexReport {
    pub path: String,
    pub total: usize,
    pub added: usize,
    pub updated: usize,
    pub skipped: usize,
    pub removed: usize,
    pub failed: Vec<Failure>,
    pub unsupported: BTreeMap<String, usize>, // 처리기가 설정되지 않아 지나친 매체 {'.mp4': 2}
    pub titles: Vec<String>,
    pub chunks: usize,
    pub images: usize, // 벡터로 만든 그림 수
    pub stopped: String, // 중간에 멈췄으면 그 이유
    pub elapsed_sec: f64,
}

// 진행 상황 한 줄씩 받는 함수. false 를 주면 다음 파일 앞에서 멈춘다
pub type Progress<'a> = &'a mut dyn FnMut(&str) -> bool;

fn file_name(path: &Path) -> String {
    nfc(&path.file_name().unwrap_or_default().to_string_lossy())
}

fn title_of(path: &Path) -> String {
    nfc(&path.file_stem().unwrap_or_default().to_string_lossy())
}

fn is_supported(path: &Path, extensions: &[String]) -> bool {
    let name = file_name(path);
    let is_temporary = name.starts_with('.') || name.starts_with("~$"); // 숨김 · 오피스 임시 파일
    let extension = path.extension().map(|extension| format!(".{}", extension.to_string_lossy().to_lowercase()));
    !is_temporary && extension.is_some_and(|extension| extensions.contains(&extension))
}

//------------------------------------------------------------------
// 색인 대상 파일 찾기 (이름순, 숨김 폴더 · 바로가기 폴더는 들어가지 않음)
// -in : skip_links = 바로가기 파일도 지나칠지
//------------------------------------------------------------------
pub fn scan(path: &Path, extensions: &[String], skip_links: bool) -> Vec<PathBuf> {
    if path.is_file() {
        return if is_supported(path, extensions) { vec![path.to_path_buf()] } else { Vec::new() };
    }
    let mut files = Vec::new();
    let mut folders = Vec::new();
    let Ok(entries) = std::fs::read_dir(path) else {
        return files; // 읽을 수 없는 폴더
    };
    for entry in entries.flatten() {
        let entry_path = entry.path();
        let is_link = entry.file_type().map(|kind| kind.is_symlink()).unwrap_or(false);
        if entry_path.is_dir() {
            if !is_link && !file_name(&entry_path).starts_with('.') {
                folders.push(entry_path);
            }
        } else if is_supported(&entry_path, extensions) && !(is_link && skip_links) {
            files.push(entry_path);
        }
    }
    files.sort();
    folders.sort();
    for folder in folders {
        files.extend(scan(&folder, extensions, skip_links));
    }
    files
}

// 지금 설정으로는 다루지 못하는 매체를 확장자별로 셈 (모르는 확장자는 세지 않음)
fn count_unsupported(path: &Path, extensions: &[String]) -> BTreeMap<String, usize> {
    let missing: Vec<String> = known_media_extensions().into_iter().filter(|extension| !extensions.contains(extension)).collect();
    let mut counts = BTreeMap::new();
    for file in scan(path, &missing, false) {
        let extension = file.extension().unwrap_or_default().to_string_lossy().to_lowercase();
        *counts.entry(format!(".{extension}")).or_insert(0) += 1;
    }
    counts
}

type Tell<'a> = &'a mut dyn FnMut(&str); // 지금 하는 일을 알리는 함수

struct Run<'a> {
    engine: &'a Engine,
    request: &'a IndexRequest,
    index_hash: String,
    media_hash: String, // 그림 · 도면의 색인 방법 지문 (그런 파일이 없으면 '')
    av_hash: String,    // 음성 · 동영상의 지문
    existing: HashMap<String, Document>,
}

// 파일 하나를 푼 결과
struct Prepared {
    kind: String,
    format: String,
    chunks: Vec<Chunk>,
    markdown: String,
    warnings: Vec<serde_json::Value>,
    media: Vec<MediaItem>,
}

impl Engine {
    //------------------------------------------------------------------
    // 색인 실행
    // -out: IndexReport (서버 문제로 멈추면 stopped 에 이유)
    //------------------------------------------------------------------
    pub fn index(&self, request: &IndexRequest, progress: Progress) -> Result<IndexReport> {
        if request.path.is_empty() || request.groups.is_empty() {
            return Err(UniError::invalid("path 와 groups 가 있어야 함"));
        }
        let start_time = Instant::now();
        let root = Path::new(&request.path);
        if !request.title.is_empty() && !root.is_file() {
            return Err(UniError::invalid("title 은 파일 하나를 색인할 때만 쓸 수 있음"));
        }
        let files = scan(root, &self.extensions, request.skip_links);
        let mut report = IndexReport { path: canonical_path(&request.path), total: files.len(),
                                       unsupported: count_unsupported(root, &self.extensions), ..Default::default() };
        // 폴더가 없어졌는데 prune 이면 색인을 모두 지우게 되므로, 폴더가 실제로 읽힐 때만 지운다
        let can_prune = request.prune && std::fs::read_dir(root).is_ok();
        if files.is_empty() && !can_prune {
            report.stopped = format!("색인할 수 있는 파일이 없음 (지원 형식: {})", self.extensions.join(" "));
            return Ok(report);
        }

        // 잠금을 잡고 실행
        let owner = format!("{}-{}-{}", std::process::id(), now(), RUN_NUMBER.fetch_add(1, Ordering::Relaxed));
        if !self.store.acquire_lock(&owner, LOCK_LEASE_SEC)? {
            report.stopped = "다른 색인이 진행 중입니다. 끝난 뒤 다시 시도하세요".into();
            return Ok(report);
        }
        let _guard = LockGuard { engine: self, owner: &owner };
        let outcome = std::thread::scope(|scope| {
            // 도는 동안 잠금 기한 늘리기. 아래 stop 이 없어지면(끝 · 오류 · panic) 바로 끝난다
            let (stop, stopped) = channel::<()>();
            let renew_owner = &owner;
            scope.spawn(move || {
                while let Err(RecvTimeoutError::Timeout) = stopped.recv_timeout(LOCK_RENEW) {
                    let _ = self.store.acquire_lock(renew_owner, LOCK_LEASE_SEC); // 잠깐 막힌 것이면 다음에 다시
                }
            });
            let outcome = self.store.begin_index().and_then(|()| {
                // 중간에 멈춰도 다 쓴 문서는 보이게 한다. 둘 다 실패하면 먼저 난 오류를 알림
                let indexed = self.index_files(&files, request, &mut report, progress);
                let flushed = self.store.flush();
                indexed.and(flushed)
            }).and_then(|()| {
                if can_prune && report.stopped.is_empty() {
                    self.prune(&files, &mut report)?;
                }
                Ok(())
            });
            drop(stop);
            outcome
        });
        if let Err(error) = outcome {
            report.stopped = format!("색인을 멈춤 — {error}");
        }
        report.elapsed_sec = (start_time.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        Ok(report)
    }

    fn index_files(&self, files: &[PathBuf], request: &IndexRequest, report: &mut IndexReport, progress: Progress) -> Result<()> {
        if files.is_empty() {
            return Ok(());
        }
        let start_time = Instant::now();
        let run = Run {
            engine: self,
            request,
            index_hash: self.index_hash()?,
            media_hash: match &self.media {
                Some(media) if files.iter().any(|file| media.is_picture(file)) => self.media_hash(media)?,
                _ => String::new(),
            },
            av_hash: match &self.media {
                Some(media) => match files.iter().find_map(|file| media.av_for(file)) {
                    Some(av) => self.av_hash(media, av)?,
                    None => String::new(),
                },
                None => String::new(),
            },
            existing: self.store.list_documents()?.into_iter().map(|document| (document.doc_id.clone(), document)).collect(),
        };
        for (position, file) in files.iter().enumerate() {
            if request.timeout_sec > 0.0 && start_time.elapsed().as_secs_f64() > request.timeout_sec {
                report.stopped = format!("시간 상한 {:.0}초를 넘어 {position}/{}건에서 멈춤 (다시 시키면 이어서 함)", request.timeout_sec, files.len());
                break;
            }
            let file_start = Instant::now();
            let mut tell = |step: &str| {
                if request.show_steps {
                    progress(&format!("{}/{}  {}  … {step}", position + 1, files.len(), file_name(file))); // 멈추라는 답은 파일이 끝난 뒤에 봄
                }
            };
            let outcome = match run.index_one(file, report, &mut tell) {
                Ok(outcome) => outcome,
                Err(error) if error.code == E_FILE => {
                    let reason = error.to_string();
                    run.mark_failed(file, &reason)?;
                    report.failed.push(Failure { path: nfc(&file.to_string_lossy()), reason: reason.clone() });
                    format!("실패: {reason}")
                }
                Err(error) => return Err(error),
            };
            let line = format!("{}/{}  {}  {outcome} · {:.1}초", position + 1, files.len(), file_name(file), file_start.elapsed().as_secs_f64());
            if !progress(&line) && position + 1 < files.len() {
                report.stopped = format!("요청으로 {}/{}건에서 멈춤 (다시 시키면 이어서 함)", position + 1, files.len());
                break;
            }
        }
        Ok(())
    }

    // 색인 방법의 지문 => 파서 · 자르는 법 · 임베딩 모델 · 분석기가 바뀌면 내용이 같아도 다시 색인
    fn index_hash(&self) -> Result<String> {
        let parser = self.parser.as_ref().ok_or_else(|| UniError::invalid("설정에 parser 가 없어 색인할 수 없음"))?;
        let parts = [parser.fingerprint()?, self.embed_model.clone(), self.dim.to_string(), analyzer::VERSION.to_string()];
        Ok(sha256_text(&parts.join("|"))[..16].to_string())
    }

    // 그림 · 도면은 처리기 판 · 매체 모델이 바뀌어도 다시 색인 (문서는 그대로 둠)
    fn media_hash(&self, media: &Media) -> Result<String> {
        let parts = [self.index_hash()?, media.worker_version()?, TEXT_VERSION.to_string(), media.model.clone(), media.dim.to_string()];
        Ok(sha256_text(&parts.join("|"))[..16].to_string())
    }

    fn av_hash(&self, media: &Media, av: &Av) -> Result<String> {
        let parts = [self.index_hash()?, av.fingerprint()?, TEXT_VERSION.to_string(), media.model.clone(), media.dim.to_string()];
        Ok(sha256_text(&parts.join("|"))[..16].to_string())
    }

    // 폴더에서 사라진 문서 지우기 (이 폴더 아래 문서만)
    fn prune(&self, files: &[PathBuf], report: &mut IndexReport) -> Result<()> {
        let live: HashSet<String> = files.iter().map(|file| make_doc_id(self.store.source(), &canonical_path(&file.to_string_lossy()))).collect();
        for document in self.store.list_documents()? {
            let is_mine = document.source == self.store.source(); // 다른 컴퓨터가 같은 경로를 색인했을 수 있음
            if is_mine && is_same_or_under(&document.path, &report.path) && !live.contains(&document.doc_id) {
                self.store.remove_document(&document.doc_id)?;
                report.removed += 1;
            }
        }
        self.store.forget_removed_vectors()
    }
}

// 어떻게 끝나든 잠금을 푼다
struct LockGuard<'a> {
    engine: &'a Engine,
    owner: &'a str,
}

impl Drop for LockGuard<'_> {
    fn drop(&mut self) {
        self.engine.store.release_lock(self.owner);
    }
}

fn is_pdf(file: &Path) -> bool {
    file.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("pdf"))
}

impl Run<'_> {
    //------------------------------------------------------------------
    // 문서 하나 => 바뀌었는지 확인 → 글 뽑기 → 벡터 → 저장
    // -out: outcome:String = 진행 표시용 글
    //------------------------------------------------------------------
    fn index_one(&self, file: &Path, report: &mut IndexReport, tell: Tell) -> Result<String> {
        // 1) 안 바뀐 문서면 건너뜀
        let path = canonical_path(&file.to_string_lossy());
        let doc_id = make_doc_id(self.engine.store.source(), &path);
        let content_hash = file_hash(file).map_err(|e| UniError::new(E_FILE, "file", e.to_string()))?;
        let old = self.existing.get(&doc_id);
        let media = self.engine.media.as_ref().filter(|media| media.handles(file));
        // [bong][2026-12-29] 그림으로 색인했던 PDF 는 그림처럼 견줌 => 처리기 · 매체 모델이 바뀌면 다시 색인 (FR-017)
        let pdf_media = self.engine.media.as_ref().filter(|_| media.is_none() && is_pdf(file));
        let was_picture = old.is_some_and(|old| old.kind == "image");
        let picture_hash = match pdf_media {
            Some(pdf_media) if was_picture => self.engine.media_hash(pdf_media).unwrap_or_default(), // 처리기가 없으면 바뀐 것으로 봄
            _ => String::new(),
        };
        let old_hash = match media {
            None if !picture_hash.is_empty() => &picture_hash,
            _ => self.document_hash(media, file),
        };
        let mut groups = self.request.groups.clone();
        groups.sort();
        groups.dedup();
        let is_unchanged = old.is_some_and(|old| {
            let mut old_groups = old.groups.clone();
            old_groups.sort();
            let is_same_title = self.request.title.is_empty() || old.title == self.title(file);
            is_same_title && old.status == "ok" && old.content_hash.as_deref() == Some(&content_hash)
                && old.index_hash.as_deref() == Some(old_hash) && old_groups == groups
        });
        if is_unchanged && !self.request.force {
            report.skipped += 1;
            return Ok("바뀌지 않아 건너뜀".into());
        }

        // 2) 글 뽑기 + 자르기
        let title = self.title(file);
        let mut prepared = match media {
            Some(media) => match media.av_for(file) {
                Some(av) => self.prepare_av(media, av, file, &title, tell)?,
                None => self.prepare_media(media, media.open(file)?, &title)?,
            },
            None => match (self.prepare_document(file, &title), pdf_media) {
                (Err(error), Some(pdf_media)) if error.code == E_FILE => self.prepare_picture_pdf(pdf_media, file, &title)?,
                (Err(error), None) if error.code == E_FILE && is_pdf(file) && error.message.contains("pdf:empty") => {
                    return Err(UniError::new(E_FILE, "pdf", "글자가 없는 PDF (이미지 · 도면 색인을 켜면 그림으로 색인함)"));
                }
                (prepared, _) => prepared?,
            },
        };
        // [bong][2026-12-29] 이번에 그림으로 색인했으면 그 지문 · 매체 모델로 남김
        let (index_hash, media) = match pdf_media {
            Some(pdf_media) if prepared.kind == "image" => (self.engine.media_hash(pdf_media)?, Some(pdf_media)),
            _ => (self.document_hash(media, file).to_string(), media),
        };

        // 3) 벡터
        let texts: Vec<String> = prepared.chunks.iter().map(|chunk| chunk.text.clone()).collect();
        let vectors = self.engine.embedder.embed(&texts)?;

        // 4) 저장
        prepared.warnings.truncate(MAX_WARNINGS);
        let document = Document {
            doc_id, title: title.clone(), path, format: prepared.format, kind: prepared.kind,
            status: "ok".into(), error: None, content_hash: Some(content_hash), index_hash: Some(index_hash),
            chunks: prepared.chunks.len() as i64, warnings: json!(prepared.warnings), groups, indexed_at: None, source: self.engine.store.source().to_string(),
        };
        let media_model = media.map_or("", |media| media.model.as_str());
        self.engine.store.replace_document(&document, &prepared.chunks, &vectors, &prepared.markdown, media_model, &prepared.media)?;

        // 5) 보고에 더하기
        if old.is_some_and(|old| old.content_hash.is_some()) {
            report.updated += 1;
        } else {
            report.added += 1;
        }
        report.chunks += prepared.chunks.len();
        report.images += prepared.media.len();
        if report.titles.len() < MAX_TITLES {
            report.titles.push(title);
        }
        let images = if media.is_some() { format!(" · 그림 {}장", prepared.media.len()) } else { String::new() };
        Ok(format!("청크 {}개{images}", prepared.chunks.len()))
    }

    // 파일 종류에 맞는 색인 방법의 지문
    fn document_hash(&self, media: Option<&Media>, file: &Path) -> &str {
        match media {
            Some(media) if media.av_for(file).is_some() => &self.av_hash,
            Some(_) => &self.media_hash,
            None => &self.index_hash,
        }
    }

    fn title(&self, file: &Path) -> String {
        if self.request.title.is_empty() { title_of(file) } else { nfc(&self.request.title) }
    }

    fn prepare_document(&self, file: &Path, title: &str) -> Result<Prepared> {
        let parser = self.engine.parser.as_ref().ok_or_else(|| UniError::invalid("설정에 parser 가 없음"))?;
        let parsed = parser.parse(&file.to_string_lossy(), title)?;
        let chunks = parsed.chunks.unwrap_or_default();
        if chunks.is_empty() {
            return Err(UniError::new(E_FILE, "parser", "문서에서 글을 찾지 못함"));
        }
        Ok(Prepared {
            kind: "document".into(), format: parsed.format.unwrap_or_default(), chunks,
            markdown: parsed.markdown.unwrap_or_default(), warnings: parsed.warnings.unwrap_or_default(), media: Vec::new(),
        })
    }

    //------------------------------------------------------------------
    // [bong][2026-12-29] 글자가 없는 PDF => 쪽마다 그림으로 만들어 이미지처럼 색인 (FR-017)
    // => 임베딩 서버가 꺼져 있어도 이 파일만 실패로 둔다. 다른 문서의 색인까지 멈추지 않게
    //------------------------------------------------------------------
    fn prepare_picture_pdf(&self, media: &Media, file: &Path, title: &str) -> Result<Prepared> {
        let parser = self.engine.parser.as_ref().ok_or_else(|| UniError::invalid("설정에 parser 가 없음"))?;
        let opened = media.open_pdf(file, &parser.pdfium_path())?;
        self.prepare_media(media, opened, title).map_err(|error| UniError::new(E_FILE, "pdf", format!("글자가 없는 PDF 를 그림으로 색인하지 못함: {}", error.message)))
    }

    //------------------------------------------------------------------
    // 그림 · 도면 풀기 => 글(도면 글자 또는 그림 속 글자) + 그림 벡터 + 미리보기
    //------------------------------------------------------------------
    // -in: opened = 별도 프로세스에서 푼 것
    fn prepare_media(&self, media: &Media, opened: MediaFiles, title: &str) -> Result<Prepared> {
        // 1) 알릴 것과 그림 자리
        let mut warnings: Vec<serde_json::Value> = opened.warnings.iter().map(|warning| json!(warning)).collect();
        let image_paths = opened.image_paths();

        // 2) 글 => 도면은 처리기가 준 글자, 이미지는 문서 파서로 읽은 글자(OCR)
        let mut pieces: Vec<(Option<i64>, String)> = Vec::new();
        if opened.kind == "image" {
            let parser = self.engine.parser.as_ref().ok_or_else(|| UniError::invalid("설정에 parser 가 없음"))?;
            let has_pages = opened.images.len() > 1;
            for (image, path) in opened.images.iter().zip(&image_paths) {
                match parser.parse(&path.to_string_lossy(), title) {
                    Ok(parsed) => pieces.push((image.page.filter(|_| has_pages), parsed.markdown.unwrap_or_default())),
                    Err(error) => warnings.push(json!(format!("그림 속 글자를 읽지 못함: {}", error.message))),
                }
            }
        } else {
            pieces.push((None, opened.texts.join("\n")));
        }
        let texts: Vec<&str> = pieces.iter().map(|(_, text)| text.trim()).filter(|text| !text.is_empty()).collect();
        let markdown = texts.join("\n\n");

        // 3) 그림 벡터 + 미리보기
        let items = Self::embed_pictures(media, &opened, &image_paths)?;
        Ok(Prepared { kind: opened.kind.clone(), format: opened.format.clone(), chunks: make_chunks(title, &pieces), markdown, warnings, media: items })
    }

    fn embed_pictures(media: &Media, opened: &MediaFiles, image_paths: &[PathBuf]) -> Result<Vec<MediaItem>> {
        let vectors = media.embedder.embed_images(image_paths, false)?;
        Ok(opened.images.iter().zip(vectors).map(|(image, vector)| MediaItem {
            page: image.page, label: image.label.clone(), vector, preview: opened.preview(image),
            start_ms: image.start_ms, end_ms: image.end_ms,
        }).collect())
    }

    //------------------------------------------------------------------
    // 음성 · 동영상 풀기 => 말한 글 + 화면 글자(시간이 붙음) + 장면 벡터
    // => 받아쓰기 서버가 꺼져 있으면 색인을 멈춘다 (말이 빠진 채 '성공'으로 남지 않게)
    //------------------------------------------------------------------
    fn prepare_av(&self, media: &Media, av: &Av, file: &Path, title: &str, tell: Tell) -> Result<Prepared> {
        // 1) 별도 프로세스에서 소리와 장면으로
        tell("소리와 장면 나누기");
        let opened = media.open(file)?;
        let mut warnings: Vec<serde_json::Value> = opened.warnings.iter().map(|warning| json!(warning)).collect();

        // 2) 받아쓰기
        tell("받아쓰기");
        let mut speech: Vec<TimedText> = Vec::new();
        for audio in &opened.audio {
            speech.extend(clean_speech(&av.transcriber.transcribe(&opened.audio_path(audio))?, audio.start_ms));
        }
        if speech.is_empty() {
            warnings.push(json!("말소리를 찾지 못함"));
        }

        tell("화면 글자 읽기");
        // 3) 화면 글자 => 앞 장면과 같으면 그 시간만 늘림
        let image_paths = opened.image_paths();
        let mut screens: Vec<TimedText> = Vec::new();
        if let Some(parser) = self.engine.parser.as_ref() {
            for (image, path) in opened.images.iter().zip(&image_paths) {
                let text = match parser.parse(&path.to_string_lossy(), title) {
                    Ok(parsed) => parsed.markdown.unwrap_or_default().trim().to_string(),
                    Err(_) => String::new(), // 글자가 없는 장면이 대부분이라 경고로 남기지 않음
                };
                let (start_ms, end_ms) = (image.start_ms.unwrap_or(0), image.end_ms.unwrap_or(0));
                match screens.last_mut() {
                    Some(last) if last.text == text => last.end_ms = end_ms,
                    _ => screens.push(TimedText { start_ms, end_ms, text }),
                }
            }
        }
        screens.retain(|screen| screen.text.chars().any(char::is_alphanumeric));

        // 4) 원문 => '[03:20] 말한 내용'
        let mut lines: Vec<String> = speech.iter().map(|piece| format!("[{}] {}", clock(piece.start_ms), piece.text)).collect();
        if !screens.is_empty() {
            lines.push("\n## 화면 글자".into());
            lines.extend(screens.iter().map(|screen| format!("\n[{}]\n{}", clock(screen.start_ms), screen.text)));
        }

        // 5) 장면 벡터
        tell("장면 견줄 준비");
        let items = Self::embed_pictures(media, &opened, &image_paths)?;
        Ok(Prepared { kind: opened.kind.clone(), format: opened.format.clone(), chunks: make_timed_chunks(title, &speech, &screens),
                      markdown: lines.join("\n"), warnings, media: items })
    }

    fn mark_failed(&self, file: &Path, reason: &str) -> Result<()> {
        let path = canonical_path(&file.to_string_lossy());
        let short_reason: String = reason.chars().take(MAX_REASON).collect();
        self.engine.store.mark_failed(&make_doc_id(self.engine.store.source(), &path), &self.title(file), &path, &short_reason)
    }
}
