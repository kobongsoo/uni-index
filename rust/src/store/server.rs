//----------------------------------------------------------------------
// 서버 저장소의 공통 규칙 (MongoDB · Qdrant)
// - 여러 줄을 한 번에 바꿀 수 없으므로 '판' 으로 바꾼다 : 새 판을 다 넣고 → 문서 기록이 새 판을 가리키게 → 옛 판 지움
//   => 문서 기록이 가리키지 않는 줄은 결과에 나오지 않는다. 중간에 꺼지면 다음 색인이 '쓰는 중' 표시를 보고 치운다
// - 검색 색인은 문서 기록보다 늦게 따라올 수 있으므로, 찾은 뒤 문서 기록의 판과 권한을 다시 확인한다
//----------------------------------------------------------------------
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{lock, normalize, now, Chunk, Document, Hit, MediaFound, MediaHit, MediaItem, Scope, Store};
use crate::analyzer;
use crate::error::{Result, UniError, E_STORE};

const FLUSH_DOCUMENTS: usize = 50; // 이만큼 모이면 한꺼번에 보이게
const FLUSH_CHUNKS: usize = 5000;
const FLUSH_AFTER: Duration = Duration::from_secs(30);
const LEASE_SEC: f64 = 120.0;
pub const MAX_FETCH: usize = 10_000; // 한 번에 찾아올 수 있는 상한 (MongoDB 의 한계)
pub const MODEL_KIND: &str = "cad3d";

// 문서 기록. version 0 = 한 번도 성공하지 못함
#[derive(Debug, Clone, Default)]
pub struct Record {
    pub document: Document,
    pub version: i64,
    pub vector_model: String,
    pub media_model: String,
    pub images: i64,
}

pub struct ChunkRow {
    pub hit: Hit, // score 는 쓰지 않음
    pub no: i64,
    pub version: i64,
    pub groups: Vec<String>,
    pub model: String,
    pub terms: Vec<String>, // 제목 + 본문의 두 글자 조각
    pub vector: Vec<f32>,
}

pub struct MediaRow {
    pub media_id: i64,
    pub doc_id: String,
    pub version: i64,
    pub kind: String,
    pub groups: Vec<String>,
    pub model: String,
    pub has_preview: bool,
    pub item: MediaItem,
}

// 새로 넣은 문서 하나 (검색에 나오는지 셀 때)
pub struct Written {
    pub record: Record,
    pub vectors: usize, // 길이가 0 이 아닌 벡터 수 (0 인 것은 검색 색인에 들지 않음)
    pub media_vectors: usize,
}

// 검색 조건. 모두 DB 안에서 거른다
pub struct Filter<'a> {
    pub scope: Scope<'a>,
    pub model: &'a str,            // 이 모델로 만든 벡터만 ('' 이면 안 거름)
    pub is_model: Option<bool>,    // Some(true) = 3D 캐드만, Some(false) = 3D 캐드 빼고
}

// 찾은 줄 하나 (아직 문서 기록으로 확인하기 전)
pub struct Found<T> {
    pub doc_id: String,
    pub version: i64,
    pub score: f64,
    pub item: T,
}

pub struct FoundMedia {
    pub media_id: i64,
    pub page: Option<i64>,
    pub label: String,
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub has_preview: bool,
}

//------------------------------------------------------------------
// DB 마다 다른 일
//------------------------------------------------------------------
pub trait Backend: Send + Sync {
    fn describe(&self) -> Value;
    fn source(&self) -> &str;
    fn has_delay(&self) -> bool; // 쓴 것이 검색에 늦게 나오면 true => 모아서 확인함

    fn acquire_lock(&self, owner: &str, lease_sec: f64) -> Result<bool>;
    fn release_lock(&self, owner: &str);

    // 문서 기록.  doc_ids 가 없으면 모두
    fn records(&self, doc_ids: Option<&[String]>) -> Result<Vec<Record>>;
    fn put_record(&self, record: &Record) -> Result<()>;
    fn delete_record(&self, doc_id: &str) -> Result<bool>;

    // '쓰는 중' 표시
    fn mark_writing(&self, doc_id: &str) -> Result<()>;
    fn clear_writing(&self, doc_id: &str) -> Result<()>;
    fn list_writing(&self) -> Result<Vec<String>>;

    // 한 판의 줄들
    fn add_rows(&self, chunks: &[ChunkRow], media: &[MediaRow]) -> Result<()>;
    fn add_text(&self, doc_id: &str, version: i64, markdown: &str) -> Result<()>;
    fn delete_rows(&self, doc_id: &str, keep_version: Option<i64>) -> Result<()>;
    fn wait_visible(&self, written: &[Written]) -> Result<()>;

    // 읽기
    fn chunks_of(&self, doc_id: &str, version: i64, section_id: Option<i64>, page: Option<i64>) -> Result<Vec<Hit>>;
    fn chunks_by_id(&self, chunk_ids: &[String]) -> Result<Vec<Found<Hit>>>;
    fn text_of(&self, doc_id: &str, version: i64) -> Result<String>;
    fn preview_of(&self, media_id: i64) -> Result<Option<Found<Vec<u8>>>>;
    fn chunk_count(&self) -> Result<i64>;
    fn media_count(&self) -> Result<i64>;

    // 찾기
    fn find_text(&self, terms: &[String], filter: &Filter, limit: usize) -> Result<Vec<Found<Hit>>>;
    fn find_vector(&self, vector: &[f32], filter: &Filter, limit: usize) -> Result<Vec<Found<Hit>>>;
    fn find_media(&self, vector: &[f32], filter: &Filter, limit: usize) -> Result<Vec<Found<FoundMedia>>>;
    // 볼 수 있는 문서 가운데 (그림이 있는 것 또는 조각이 있는 것의 수, 그중 다른 모델로 만든 수)
    fn count_models(&self, filter: &Filter, is_media: bool) -> Result<(usize, usize)>;
}

struct Pending {
    items: Vec<Written>,
    since: Instant,
}

pub struct ServerStore<B: Backend> {
    pub(super) backend: B,
    dim: usize,
    vector_model: String,
    pending: Mutex<Pending>,
    owner: Mutex<String>, // 지금 쥐고 있는 색인 잠금
    last_version: AtomicI64,
}

pub fn store_error(message: impl Into<String>) -> UniError {
    UniError::new(E_STORE, "store", message)
}

// 글 → 정해진 번호 (앞 bits 비트)
pub fn number_of(text: &str, bits: u32) -> u64 {
    let digest = Sha256::digest(text.as_bytes());
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(first) >> (64 - bits)
}

// 원문을 정해진 크기 안에서 나누기 (글자 중간은 자르지 않음)
pub fn split_text(text: &str, max_bytes: usize) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut end = rest.len().min(max_bytes);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        let (part, next) = rest.split_at(end);
        parts.push(part);
        rest = next;
    }
    parts
}

fn can_see(record: &Record, groups: &[String]) -> bool {
    record.document.groups.iter().any(|group| groups.contains(group))
}

impl<B: Backend> ServerStore<B> {
    pub fn new(backend: B, dim: usize, vector_model: &str) -> Self {
        ServerStore {
            backend, dim, vector_model: vector_model.to_string(),
            pending: Mutex::new(Pending { items: Vec::new(), since: Instant::now() }),
            owner: Mutex::new(String::new()),
            last_version: AtomicI64::new(0),
        }
    }

    // 새 판 번호 = 지금 시각(백만분의 1초). 시계가 뒤로 가도 같은 번호를 두 번 쓰지 않음
    fn next_version(&self) -> i64 {
        let time = (now() * 1e6) as i64;
        let last = self.last_version.fetch_max(time, Ordering::Relaxed);
        if time > last { time } else { self.last_version.fetch_add(1, Ordering::Relaxed) + 1 }
    }

    pub(super) fn record_of(&self, doc_id: &str) -> Result<Option<Record>> {
        Ok(self.backend.records(Some(&[doc_id.to_string()]))?.pop())
    }

    //------------------------------------------------------------------
    // 찾은 것을 문서 기록으로 확인 => 판이 같고 지금 볼 수 있는 것만. 버린 것 때문에 모자라면 더 가져옴
    // -option : per_doc = 문서마다 앞에서부터 이만큼만
    //------------------------------------------------------------------
    fn collect<T>(&self, groups: &[String], limit: usize, per_doc: Option<usize>,
                  find: impl Fn(usize) -> Result<Vec<Found<T>>>) -> Result<Vec<(Found<T>, Record)>> {
        let mut fetch = if per_doc.is_some_and(|per_doc| per_doc < limit) { limit.saturating_mul(4).max(20) } else { limit }.min(MAX_FETCH);
        loop {
            let rows = find(fetch)?;
            let is_all = rows.len() < fetch || fetch >= MAX_FETCH;
            let mut doc_ids: Vec<String> = rows.iter().map(|row| row.doc_id.clone()).collect();
            doc_ids.sort();
            doc_ids.dedup();
            let records: HashMap<String, Record> = if doc_ids.is_empty() { HashMap::new() } else {
                self.backend.records(Some(&doc_ids))?.into_iter().map(|record| (record.document.doc_id.clone(), record)).collect()
            };
            let mut used: HashMap<String, usize> = HashMap::new(); // 문서마다 남긴 수
            let mut kept = Vec::new();
            for row in rows {
                let Some(record) = records.get(&row.doc_id) else { continue };
                let is_current = record.version == row.version && can_see(record, groups);
                let count = used.entry(row.doc_id.clone()).or_insert(0);
                if is_current && per_doc.is_none_or(|per_doc| *count < per_doc) {
                    *count += 1;
                    kept.push((row, record.clone()));
                }
            }
            if kept.len() >= limit || is_all {
                kept.truncate(limit);
                return Ok(kept);
            }
            fetch = fetch.saturating_mul(4).min(MAX_FETCH);
        }
    }

    fn collect_hits(&self, groups: &[String], limit: usize, find: impl Fn(usize) -> Result<Vec<Found<Hit>>>) -> Result<Vec<Hit>> {
        let found = self.collect(groups, limit, None, find)?;
        Ok(found.into_iter().map(|(row, _)| Hit { score: row.score, ..row.item }).collect())
    }
}

impl<B: Backend> Store for ServerStore<B> {
    fn describe(&self) -> Value {
        self.backend.describe()
    }

    fn source(&self) -> &str {
        self.backend.source()
    }

    fn acquire_lock(&self, owner: &str, lease_sec: f64) -> Result<bool> {
        let is_mine = self.backend.acquire_lock(owner, lease_sec)?;
        if is_mine {
            *lock(&self.owner) = owner.to_string();
        }
        Ok(is_mine)
    }

    fn release_lock(&self, owner: &str) {
        lock(&self.owner).clear();
        self.backend.release_lock(owner);
    }

    // 앞 색인이 중간에 꺼져 남긴 줄 치우기 (잠금을 쥔 뒤에만 부름)
    fn begin_index(&self) -> Result<()> {
        lock(&self.pending).items.clear();
        for doc_id in self.backend.list_writing()? {
            let version = self.record_of(&doc_id)?.map(|record| record.version);
            self.backend.delete_rows(&doc_id, version)?;
            self.backend.clear_writing(&doc_id)?;
        }
        Ok(())
    }

    fn replace_document(&self, document: &Document, chunks: &[Chunk], vectors: &[Vec<f32>], markdown: &str,
                        media_model: &str, media: &[MediaItem]) -> Result<()> {
        if chunks.len() != vectors.len() || vectors.iter().any(|vector| vector.len() != self.dim) {
            return Err(store_error("조각과 벡터의 개수 또는 차원이 다름"));
        }
        // 1) 한 판의 줄 만들기
        let version = self.next_version();
        let doc_id = &document.doc_id;
        let title_terms = analyzer::terms(&document.title);
        let chunk_rows: Vec<ChunkRow> = chunks.iter().zip(vectors).map(|(chunk, vector)| ChunkRow {
            hit: Hit {
                chunk_id: format!("{doc_id}:{}", chunk.no), doc_id: doc_id.clone(), title: document.title.clone(),
                path: chunk.path.clone().unwrap_or_default(), section_id: chunk.section_id, page_from: chunk.page_from,
                page_to: chunk.page_to, text: chunk.text.clone(), body_hash: chunk.body_hash.clone().unwrap_or_default(),
                tokens: chunk.tokens.unwrap_or(0), kind: document.kind.clone(), start_ms: chunk.start_ms, end_ms: chunk.end_ms,
                score: 0.0,
            },
            no: chunk.no, version, groups: document.groups.clone(), model: self.vector_model.clone(),
            terms: [title_terms.clone(), analyzer::terms(&chunk.text)].concat(),
            vector: normalize(vector),
        }).collect();
        let media_rows: Vec<MediaRow> = media.iter().enumerate().map(|(no, item)| MediaRow {
            media_id: number_of(&format!("{doc_id}\n{version}\n{no}"), 53) as i64, doc_id: doc_id.clone(), version,
            kind: document.kind.clone(), groups: document.groups.clone(), model: media_model.to_string(), has_preview: !item.preview.is_empty(),
            item: MediaItem { vector: normalize(&item.vector), ..item.clone() },
        }).collect();

        // 2) 넣기. 문서 기록이 아직 옛 판을 가리키므로 결과에는 나오지 않음
        self.backend.mark_writing(doc_id)?;
        self.backend.add_rows(&chunk_rows, &media_rows)?;
        if !markdown.is_empty() {
            self.backend.add_text(doc_id, version, markdown)?;
        }
        let has_length = |vector: &Vec<f32>| vector.iter().any(|value| *value != 0.0);
        let written = Written {
            vectors: chunk_rows.iter().filter(|row| has_length(&row.vector)).count(),
            media_vectors: media_rows.iter().filter(|row| has_length(&row.item.vector)).count(),
            record: Record {
                document: Document { status: "ok".into(), error: None, chunks: chunks.len() as i64, indexed_at: Some(now()), ..document.clone() },
                version, vector_model: self.vector_model.clone(), media_model: media_model.to_string(), images: media.len() as i64,
            },
        };

        // 3) 모였으면 보이게
        let is_full = {
            let mut pending = lock(&self.pending);
            if pending.items.is_empty() {
                pending.since = Instant::now();
            }
            pending.items.push(written);
            let chunk_total: i64 = pending.items.iter().map(|item| item.record.document.chunks).sum();
            pending.items.len() >= FLUSH_DOCUMENTS || chunk_total as usize >= FLUSH_CHUNKS || pending.since.elapsed() >= FLUSH_AFTER
        };
        if is_full || !self.backend.has_delay() {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&self) -> Result<()> {
        let written = std::mem::take(&mut lock(&self.pending).items);
        if written.is_empty() {
            return Ok(());
        }
        // 못 끝내면 문서 기록이 그대로라 앞 색인이 계속 나오고, 다음 색인이 남은 줄을 치운다
        let undone = |error: UniError| UniError { message: format!("{} (문서 {}건은 다음 색인에서 다시 함)", error.message, written.len()), ..error };
        self.backend.wait_visible(&written).map_err(undone)?;
        let owner = lock(&self.owner).clone();
        if !owner.is_empty() && !self.backend.acquire_lock(&owner, LEASE_SEC).map_err(undone)? {
            return Err(undone(store_error("색인 잠금을 잃음. 다른 색인이 시작됨")));
        }
        for item in &written {
            let doc_id = &item.record.document.doc_id;
            self.backend.put_record(&item.record)?;
            self.backend.delete_rows(doc_id, Some(item.record.version))?;
            self.backend.clear_writing(doc_id)?;
        }
        Ok(())
    }

    fn mark_failed(&self, doc_id: &str, title: &str, path: &str, reason: &str) -> Result<()> {
        let mut record = self.record_of(doc_id)?.unwrap_or_else(|| Record {
            document: Document { doc_id: doc_id.into(), title: title.into(), path: path.into(), kind: "document".into(),
                                 warnings: serde_json::json!([]), source: self.source().into(), ..Default::default() },
            ..Default::default()
        });
        record.document.status = "failed".into();
        record.document.error = Some(reason.into());
        self.backend.put_record(&record)
    }

    fn remove_document(&self, doc_id: &str) -> Result<bool> {
        self.backend.mark_writing(doc_id)?;
        let is_removed = self.backend.delete_record(doc_id)?; // 기록부터 => 이때부터 결과에 나오지 않음
        self.backend.delete_rows(doc_id, None)?;
        self.backend.clear_writing(doc_id)?;
        Ok(is_removed)
    }

    fn list_documents(&self) -> Result<Vec<Document>> {
        let mut documents: Vec<Document> = self.backend.records(None)?.into_iter().map(|record| record.document).collect();
        documents.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(documents)
    }

    fn get_document(&self, doc_id: &str) -> Result<Option<Document>> {
        Ok(self.record_of(doc_id)?.map(|record| record.document))
    }

    fn get_markdown(&self, doc_id: &str) -> Result<String> {
        match self.record_of(doc_id)? {
            Some(record) if record.version > 0 => self.backend.text_of(doc_id, record.version),
            _ => Ok(String::new()),
        }
    }

    fn chunk_count(&self) -> Result<i64> {
        self.backend.chunk_count()
    }

    fn media_count(&self) -> Result<i64> {
        self.backend.media_count()
    }

    fn get_chunks(&self, doc_id: &str, section_id: Option<i64>, page: Option<i64>) -> Result<Vec<Hit>> {
        // 읽는 사이 판이 바뀌면 옛 줄이 지워져 비어 보이므로 한 번 더
        let mut last_version = 0;
        loop {
            let version = self.record_of(doc_id)?.map_or(0, |record| record.version);
            if version == last_version || version == 0 {
                return Ok(Vec::new());
            }
            let hits = self.backend.chunks_of(doc_id, version, section_id, page)?;
            if !hits.is_empty() {
                return Ok(hits);
            }
            last_version = version;
        }
    }

    fn get_hits(&self, chunk_ids: &[String]) -> Result<Vec<Hit>> {
        let found = self.backend.chunks_by_id(chunk_ids)?;
        let doc_ids: Vec<String> = found.iter().map(|row| row.doc_id.clone()).collect();
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        let versions: HashMap<String, i64> = self.backend.records(Some(&doc_ids))?.into_iter()
            .map(|record| (record.document.doc_id, record.version)).collect();
        let mut by_id: HashMap<String, Hit> = found.into_iter().filter(|row| versions.get(&row.doc_id) == Some(&row.version))
            .map(|row| (row.item.chunk_id.clone(), row.item)).collect();
        Ok(chunk_ids.iter().filter_map(|chunk_id| by_id.remove(chunk_id)).collect()) // 물은 순서대로
    }

    fn search(&self, question: &str, vector: Option<&[f32]>, scope: &Scope, limit: usize) -> Result<(Vec<Hit>, Vec<Hit>, bool)> {
        if scope.is_empty() {
            return Ok((Vec::new(), Vec::new(), false));
        }
        let mut filter = Filter { scope: *scope, model: "", is_model: None };
        let terms = analyzer::query_terms(question);
        let text_hits = if terms.is_empty() { Vec::new() } else {
            self.collect_hits(scope.groups, limit, |fetch| self.backend.find_text(&terms, &filter, fetch))?
        };
        let Some(vector) = vector else { return Ok((Vec::new(), text_hits, false)) };
        filter.model = &self.vector_model;
        let question = normalize(vector);
        let vector_hits = self.collect_hits(scope.groups, limit, |fetch| self.backend.find_vector(&question, &filter, fetch))?;
        let (_, others) = self.backend.count_models(&filter, false)?;
        Ok((vector_hits, text_hits, others > 0))
    }

    fn search_media(&self, questions: &[Vec<f32>], model: &str, scope: &Scope, limit: usize, per_doc: usize) -> Result<MediaFound> {
        let mut found = MediaFound::default();
        if scope.is_empty() {
            return Ok(found);
        }
        let (documents, others) = self.backend.count_models(&Filter { scope: *scope, model, is_model: None }, true)?;
        found.documents = documents;
        found.is_stale = others > 0;
        if documents == others {
            return Ok(found); // 견줄 것이 없음
        }
        for (is_model, hits) in [(false, &mut found.hits), (true, &mut found.model_hits)] {
            let is_wanted = scope.kinds.is_none_or(|kinds| kinds.iter().any(|kind| (kind == MODEL_KIND) == is_model));
            if !is_wanted {
                continue;
            }
            let filter = Filter { scope: *scope, model, is_model: Some(is_model) };
            let mut best: HashMap<i64, MediaHit> = HashMap::new(); // 그림마다 가장 비슷한 질문과의 점수
            for question in questions {
                let question = normalize(question);
                for (row, record) in self.collect(scope.groups, limit, Some(per_doc), |fetch| self.backend.find_media(&question, &filter, fetch))? {
                    if best.get(&row.item.media_id).is_some_and(|old| old.score >= row.score) {
                        continue;
                    }
                    let document = record.document;
                    best.insert(row.item.media_id, MediaHit {
                        media_id: row.item.media_id, doc_id: row.doc_id, title: document.title, path: document.path, kind: document.kind,
                        format: document.format, page: row.item.page, label: row.item.label, start_ms: row.item.start_ms,
                        end_ms: row.item.end_ms, has_preview: row.item.has_preview, score: row.score,
                    });
                }
            }
            hits.extend(best.into_values());
            hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.media_id.cmp(&b.media_id)));
            let mut used: HashMap<String, usize> = HashMap::new();
            hits.retain(|hit| {
                let count = used.entry(hit.doc_id.clone()).or_insert(0);
                *count += 1;
                *count <= per_doc
            });
            hits.truncate(limit);
        }
        Ok(found)
    }

    fn get_preview(&self, media_id: i64, groups: &[String]) -> Result<Option<Vec<u8>>> {
        let Some(found) = self.backend.preview_of(media_id)? else { return Ok(None) };
        let record = self.record_of(&found.doc_id)?;
        let is_allowed = record.is_some_and(|record| record.version == found.version && can_see(&record, groups));
        Ok(Some(found.item).filter(|preview| is_allowed && !preview.is_empty()))
    }
}
