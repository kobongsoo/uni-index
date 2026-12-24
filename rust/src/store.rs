//----------------------------------------------------------------------
// 저장소 — SQLite 파일 하나
// - documents : 문서마다 한 줄 (지문 · 상태)      - doc_groups : 문서를 볼 수 있는 값들
// - chunks    : 조각 글 + 벡터                    - fts        : 전문 검색 (두 글자 조각)
// - texts     : 문서 전체 Markdown                - locks      : 색인을 한 번에 하나만
// - media_vectors : 그림 · 도면의 벡터와 미리보기 (매체 모델이 만든 것. 글 벡터와 견줄 수 없음)
// - 권한은 검색 안에서 거른다. 볼 수 없는 문서는 순위 계산 뒤에 빼는 것이 아니라 처음부터 후보에 들지 않는다
//----------------------------------------------------------------------
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension, Row, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::analyzer;
use crate::error::{Result, UniError, E_STORE};

const SCHEMA_VERSION: i64 = 2;
const HIT_COLUMNS: &str = "c.id, c.chunk_id, c.doc_id, d.title, c.path, c.section_id, c.page_from, c.page_to, \
                           c.text, c.body_hash, c.tokens, d.kind, c.start_ms, c.end_ms";
const SCHEMA: &str = "
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, path TEXT NOT NULL, format TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'document', status TEXT NOT NULL, error TEXT,
    content_hash TEXT, index_hash TEXT, vector_model TEXT NOT NULL DEFAULT '',
    chunks INTEGER NOT NULL DEFAULT 0, warnings TEXT NOT NULL DEFAULT '[]',
    version INTEGER NOT NULL DEFAULT 0, indexed_at REAL, failed_at REAL);
CREATE TABLE doc_groups (doc_id TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (value, doc_id)) WITHOUT ROWID;
CREATE INDEX doc_groups_doc ON doc_groups(doc_id);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, chunk_id TEXT NOT NULL UNIQUE, doc_id TEXT NOT NULL, no INTEGER NOT NULL,
    section_id INTEGER, path TEXT NOT NULL, page_from INTEGER, page_to INTEGER, start_ms INTEGER, end_ms INTEGER,
    tokens INTEGER NOT NULL, text TEXT NOT NULL, body_hash TEXT NOT NULL, vector BLOB NOT NULL);
CREATE INDEX chunks_doc ON chunks(doc_id, no);
CREATE VIRTUAL TABLE fts USING fts5(title, body, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 0');
CREATE TABLE texts (doc_id TEXT PRIMARY KEY, markdown TEXT NOT NULL);
CREATE TABLE locks (id TEXT PRIMARY KEY, owner TEXT NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE media_vectors (
    id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL, model TEXT NOT NULL, model_revision TEXT NOT NULL,
    page INTEGER, start_ms INTEGER, end_ms INTEGER, vector BLOB NOT NULL,
    label TEXT NOT NULL DEFAULT '', preview BLOB NOT NULL DEFAULT x'');
CREATE INDEX media_vectors_doc ON media_vectors(doc_id);
";
// 1단계에서 만든 DB 파일 바꾸기 (문서는 다시 색인하지 않아도 됨)
const UPGRADE_1_TO_2: &str = "
ALTER TABLE media_vectors ADD COLUMN label TEXT NOT NULL DEFAULT '';
ALTER TABLE media_vectors ADD COLUMN preview BLOB NOT NULL DEFAULT x'';
";

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_secs_f64()).unwrap_or(0.0)
}

// 파서가 준 조각 하나
#[derive(Debug, Clone, Deserialize)]
pub struct Chunk {
    pub no: i64,
    pub section_id: Option<i64>,
    #[serde(default)]
    pub path: Option<Vec<String>>,
    pub page_from: Option<i64>,
    pub page_to: Option<i64>,
    #[serde(default)]
    pub tokens: Option<i64>,
    pub text: String,
    #[serde(default)]
    pub body_hash: Option<String>,
    #[serde(default)]
    pub start_ms: Option<i64>, // 음성 · 동영상이면 말한 시간
    #[serde(default)]
    pub end_ms: Option<i64>,
}

// 찾은 조각 하나
#[derive(Debug, Clone, Default, Serialize)]
pub struct Hit {
    #[serde(skip)]
    pub row_id: i64,
    pub chunk_id: String,
    pub doc_id: String,
    pub title: String,
    pub path: Vec<String>,
    pub section_id: Option<i64>,
    pub page_from: Option<i64>,
    pub page_to: Option<i64>,
    pub text: String,
    pub body_hash: String,
    pub tokens: i64,
    pub kind: String, // 'document' | 'image' | 'cad' | 'cad3d' | 'audio' | 'video'
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Document {
    pub doc_id: String,
    pub title: String,
    pub path: String,
    pub format: String,
    pub kind: String,
    pub status: String,
    pub error: Option<String>,
    pub content_hash: Option<String>, // 한 번도 성공하지 못했으면 None
    pub index_hash: Option<String>,
    pub chunks: i64,
    pub warnings: Value,
    pub groups: Vec<String>,
    pub indexed_at: Option<f64>,
}

// 저장할 그림 하나
pub struct MediaItem {
    pub page: Option<i64>,
    pub label: String,
    pub vector: Vec<f32>,
    pub preview: Vec<u8>, // JPEG
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
}

// 찾은 매체 하나 (문서마다 가장 비슷한 그림 하나)
#[derive(Debug, Clone, Serialize)]
pub struct MediaHit {
    pub media_id: i64, // 미리보기를 부를 번호 (다시 색인하면 바뀜)
    pub doc_id: String,
    pub title: String,
    pub path: String,
    pub kind: String,
    pub format: String,
    pub page: Option<i64>,
    pub label: String, // 도면이면 배치 이름 'Model'
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub has_preview: bool,
    pub score: f64, // 코사인 유사도 (-1 ~ 1). 정답일 확률이 아님
}

#[derive(Debug, Default)]
pub struct MediaFound {
    pub hits: Vec<MediaHit>,       // 도면 · 사진 · 장면
    pub model_hits: Vec<MediaHit>, // 3D 캐드
    pub documents: usize, // 볼 수 있는 매체 문서 수 (못 견준 것 포함)
    pub is_stale: bool,   // 다른 모델 · 판의 벡터라 견주지 못한 것이 있음
}

// 문서 하나의 벡터들 (길이 1 로 맞춘 값을 이어 붙임)
struct DocVectors {
    version: i64,
    row_ids: Vec<i64>,
    values: Vec<f32>,
}

pub struct Store {
    writer: Mutex<Connection>,
    reader: Mutex<Connection>, // 색인하는 동안에도 찾을 수 있게 따로 둠
    vectors: Mutex<HashMap<String, Arc<DocVectors>>>,
    media_vectors: Mutex<HashMap<String, Arc<DocVectors>>>,
    dim: usize,
    vector_model: String,
}

// 'embeddinggemma-2@f9972ac2' → ('embeddinggemma-2', 'f9972ac2')
fn split_model(model: &str) -> (&str, &str) {
    model.split_once('@').unwrap_or((model, ""))
}

// 앞 작업이 panic 으로 끝났어도 계속 쓸 수 있게 (트랜잭션은 되돌려져 있음)
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn to_bytes(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn append_floats(bytes: &[u8], values: &mut Vec<f32>) {
    for part in bytes.chunks_exact(4) {
        values.push(f32::from_le_bytes([part[0], part[1], part[2], part[3]]));
    }
}

// 길이 1 로 => 내적이 곧 코사인 유사도
fn normalize(vector: &[f32]) -> Vec<f32> {
    let length = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if length == 0.0 || !length.is_finite() {
        return vec![0.0; vector.len()];
    }
    vector.iter().map(|value| value / length).collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    // 8개씩 묶어 더하면 컴파일러가 한꺼번에 계산하게 만든다
    let mut sums = [0.0f32; 8];
    let left_parts = left.chunks_exact(8);
    let right_parts = right.chunks_exact(8);
    let rest: f32 = left_parts.remainder().iter().zip(right_parts.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in left_parts.zip(right_parts) {
        for index in 0..8 {
            sums[index] += a[index] * b[index];
        }
    }
    sums.iter().sum::<f32>() + rest
}

fn row_to_hit(row: &Row) -> rusqlite::Result<Hit> {
    let path_text: String = row.get(4)?;
    Ok(Hit {
        row_id: row.get(0)?,
        chunk_id: row.get(1)?,
        doc_id: row.get(2)?,
        title: row.get(3)?,
        path: serde_json::from_str(&path_text).unwrap_or_default(),
        section_id: row.get(5)?,
        page_from: row.get(6)?,
        page_to: row.get(7)?,
        text: row.get(8)?,
        body_hash: row.get(9)?,
        tokens: row.get(10)?,
        kind: row.get(11)?,
        start_ms: row.get(12)?,
        end_ms: row.get(13)?,
        score: 0.0,
    })
}

// 여러 값을 SQL 에 넘기는 JSON 목록 (값은 늘 ? 로 넘김)
fn json_list(values: &[String]) -> String {
    json!(values).to_string()
}

fn connect(path: &str) -> Result<Connection> {
    let connection = Connection::open(path)?;
    connection.busy_timeout(Duration::from_secs(15))?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "synchronous", "NORMAL")?;
    Ok(connection)
}

// 문서 글이 들어 있으므로 만든 사람만 읽게 (윈도우는 폴더 권한을 따름)
fn create_private(path: &str) -> std::io::Result<()> {
    if let Some(folder) = Path::new(path).parent() {
        if !folder.as_os_str().is_empty() {
            std::fs::create_dir_all(folder)?;
        }
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).map(|_| ())
}

impl Store {
    //------------------------------------------------------------------
    // 열기 (없으면 만듦)
    // -in : path = '/…/내프로젝트.db', dim = 1024, vector_model = 'bge-m3-ko'
    //------------------------------------------------------------------
    pub fn open(path: &str, dim: usize, vector_model: &str) -> Result<Store> {
        create_private(path).map_err(|e| UniError::new(E_STORE, "store", format!("DB 파일을 열 수 없음: {path}: {e}")))?;
        let mut writer = connect(path)?;
        // 두 프로그램이 동시에 처음 열어도 한쪽만 표를 만들게 쓰기 잠금부터 잡음
        let transaction = writer.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let version: i64 = transaction.pragma_query_value(None, "user_version", |row| row.get(0))?;
        if version == 0 {
            transaction.execute_batch(SCHEMA)?;
            transaction.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        } else if version == 1 {
            transaction.execute_batch(UPGRADE_1_TO_2)?;
            transaction.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        } else if version != SCHEMA_VERSION {
            return Err(UniError::new(E_STORE, "store", format!("DB 모양의 판이 다름: 파일 {version}, 라이브러리 {SCHEMA_VERSION}")));
        }
        transaction.commit()?;
        let reader = connect(path)?;
        Ok(Store {
            writer: Mutex::new(writer),
            reader: Mutex::new(reader),
            vectors: Mutex::new(HashMap::new()),
            media_vectors: Mutex::new(HashMap::new()),
            dim,
            vector_model: vector_model.to_string(),
        })
    }

    //==================================================================
    // 1부. 색인 잠금 => 같은 DB 의 색인은 한 번에 하나만 (다른 프로그램까지)
    //==================================================================
    // 얻기 · 늘리기. 프로그램이 죽어도 기한이 지나면 풀린다
    pub fn acquire_lock(&self, owner: &str, lease_sec: f64) -> Result<bool> {
        let time = now();
        let count = lock(&self.writer).execute(
            "INSERT INTO locks(id, owner, expires_at) VALUES ('index', ?1, ?2)
             ON CONFLICT(id) DO UPDATE SET owner = ?1, expires_at = ?2 WHERE owner = ?1 OR expires_at < ?3",
            params![owner, time + lease_sec, time],
        )?;
        Ok(count > 0)
    }

    pub fn release_lock(&self, owner: &str) {
        // 못 지워도 기한이 지나면 풀리므로 오류는 넘어감
        let _ = lock(&self.writer).execute("DELETE FROM locks WHERE id = 'index' AND owner = ?1", [owner]);
    }

    //==================================================================
    // 2부. 쓰기
    //==================================================================
    fn delete_chunks(transaction: &Transaction, doc_id: &str) -> Result<()> {
        transaction.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?1)", [doc_id])?;
        transaction.execute("DELETE FROM chunks WHERE doc_id = ?1", [doc_id])?;
        transaction.execute("DELETE FROM texts WHERE doc_id = ?1", [doc_id])?;
        transaction.execute("DELETE FROM media_vectors WHERE doc_id = ?1", [doc_id])?;
        Ok(())
    }

    //------------------------------------------------------------------
    // 문서 하나 통째로 바꾸기 => 중간에 실패하면 앞 색인이 그대로 남는다
    // -in : document = 문서 줄, chunks · vectors = 같은 순서, markdown = 문서 전체 글
    // -in : media_model = 'embeddinggemma-2@f9972ac2', media = 그림들 (문서면 빈 목록)
    //------------------------------------------------------------------
    pub fn replace_document(&self, document: &Document, chunks: &[Chunk], vectors: &[Vec<f32>], markdown: &str,
                            media_model: &str, media: &[MediaItem]) -> Result<()> {
        if chunks.len() != vectors.len() || vectors.iter().any(|vector| vector.len() != self.dim) {
            return Err(UniError::new(E_STORE, "store", "조각과 벡터의 개수 또는 차원이 다름"));
        }
        let mut connection = lock(&self.writer);
        let transaction = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let doc_id = &document.doc_id;
        Self::delete_chunks(&transaction, doc_id)?;
        let title_terms = analyzer::index_text(&document.title);
        for (chunk, vector) in chunks.iter().zip(vectors) {
            transaction.prepare_cached(
                "INSERT INTO chunks(chunk_id, doc_id, no, section_id, path, page_from, page_to, tokens, text, body_hash, vector, start_ms, end_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)")?
                .execute(params![
                    format!("{doc_id}:{}", chunk.no), doc_id, chunk.no, chunk.section_id,
                    json!(chunk.path.clone().unwrap_or_default()).to_string(), chunk.page_from, chunk.page_to,
                    chunk.tokens.unwrap_or(0), chunk.text, chunk.body_hash.clone().unwrap_or_default(),
                    to_bytes(&normalize(vector)), chunk.start_ms, chunk.end_ms])?;
            let row_id = transaction.last_insert_rowid();
            transaction.prepare_cached("INSERT INTO fts(rowid, title, body) VALUES (?1, ?2, ?3)")?
                .execute(params![row_id, title_terms, analyzer::index_text(&chunk.text)])?;
        }
        let (model, revision) = split_model(media_model);
        for item in media {
            transaction.execute(
                "INSERT INTO media_vectors(doc_id, model, model_revision, page, vector, label, preview, start_ms, end_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![doc_id, model, revision, item.page, to_bytes(&normalize(&item.vector)), item.label, item.preview,
                        item.start_ms, item.end_ms])?;
        }
        if !markdown.is_empty() {
            transaction.execute("INSERT INTO texts(doc_id, markdown) VALUES (?1, ?2)", params![doc_id, markdown])?;
        }
        transaction.execute("DELETE FROM doc_groups WHERE doc_id = ?1", [doc_id])?;
        for group in &document.groups {
            transaction.execute("INSERT OR IGNORE INTO doc_groups(doc_id, value) VALUES (?1, ?2)", params![doc_id, group])?;
        }
        transaction.execute(
            "INSERT OR REPLACE INTO documents(doc_id, title, path, format, kind, status, error, content_hash, index_hash,
                                              vector_model, chunks, warnings, version, indexed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 'ok', NULL, ?6, ?7, ?8, ?9, ?10,
                     (SELECT COALESCE(MAX(id), 0) FROM chunks), ?11)",
            params![doc_id, document.title, document.path, document.format, document.kind, document.content_hash,
                    document.index_hash, self.vector_model, chunks.len() as i64, document.warnings.to_string(), now()])?;
        transaction.commit()?;
        Ok(())
    }

    // 실패한 문서 적기 => 앞서 잘 들어간 조각과 권한이 있으면 그대로 두고 상태 · 이유만 바꾼다
    pub fn mark_failed(&self, doc_id: &str, title: &str, path: &str, reason: &str) -> Result<()> {
        lock(&self.writer).execute(
            "INSERT INTO documents(doc_id, title, path, status, error, failed_at) VALUES (?1, ?2, ?3, 'failed', ?4, ?5)
             ON CONFLICT(doc_id) DO UPDATE SET status = 'failed', error = ?4, failed_at = ?5",
            params![doc_id, title, path, reason, now()])?;
        Ok(())
    }

    // -out: 지웠으면 true
    pub fn remove_document(&self, doc_id: &str) -> Result<bool> {
        let mut connection = lock(&self.writer);
        let transaction = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        Self::delete_chunks(&transaction, doc_id)?;
        transaction.execute("DELETE FROM doc_groups WHERE doc_id = ?1", [doc_id])?;
        let count = transaction.execute("DELETE FROM documents WHERE doc_id = ?1", [doc_id])?;
        transaction.commit()?;
        Ok(count > 0)
    }

    //==================================================================
    // 3부. 읽기
    //==================================================================
    fn read_documents(connection: &Connection, doc_id: Option<&str>) -> Result<Vec<Document>> {
        let mut statement = connection.prepare_cached(
            "SELECT doc_id, title, path, format, kind, status, error, content_hash, index_hash, chunks, warnings, indexed_at,
                    (SELECT json_group_array(value) FROM doc_groups g WHERE g.doc_id = d.doc_id)
             FROM documents d WHERE ?1 IS NULL OR doc_id = ?1 ORDER BY path")?;
        let rows = statement.query_map([doc_id], |row| {
            let warnings: String = row.get(10)?;
            let groups: String = row.get(12)?;
            Ok(Document {
                doc_id: row.get(0)?, title: row.get(1)?, path: row.get(2)?, format: row.get(3)?, kind: row.get(4)?,
                status: row.get(5)?, error: row.get(6)?, content_hash: row.get(7)?, index_hash: row.get(8)?,
                chunks: row.get(9)?, warnings: serde_json::from_str(&warnings).unwrap_or(json!([])), indexed_at: row.get(11)?,
                groups: serde_json::from_str(&groups).unwrap_or_default(),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn list_documents(&self) -> Result<Vec<Document>> {
        Self::read_documents(&lock(&self.reader), None)
    }

    pub fn get_document(&self, doc_id: &str) -> Result<Option<Document>> {
        Ok(Self::read_documents(&lock(&self.reader), Some(doc_id))?.pop())
    }

    pub fn get_markdown(&self, doc_id: &str) -> Result<String> {
        let found: Option<String> = lock(&self.reader)
            .query_row("SELECT markdown FROM texts WHERE doc_id = ?1", [doc_id], |row| row.get(0))
            .optional()?;
        Ok(found.unwrap_or_default())
    }

    pub fn chunk_count(&self) -> Result<i64> {
        Ok(lock(&self.reader).query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?)
    }

    //------------------------------------------------------------------
    // 문서의 조각을 번호순으로
    // -option : section_id = 그 절만, page = 그 쪽에 걸친 것만
    //------------------------------------------------------------------
    pub fn get_chunks(&self, doc_id: &str, section_id: Option<i64>, page: Option<i64>) -> Result<Vec<Hit>> {
        let connection = lock(&self.reader);
        let mut statement = connection.prepare_cached(&format!(
            "SELECT {HIT_COLUMNS} FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
             WHERE c.doc_id = ?1 AND (?2 IS NULL OR c.section_id = ?2)
               AND (?3 IS NULL OR (c.page_from <= ?3 AND c.page_to >= ?3)) ORDER BY c.no"))?;
        let rows = statement.query_map(params![doc_id, section_id, page], row_to_hit)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn get_hits(&self, chunk_ids: &[String]) -> Result<Vec<Hit>> {
        let connection = lock(&self.reader);
        let mut statement = connection.prepare_cached(&format!(
            "SELECT {HIT_COLUMNS} FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.chunk_id = ?1"))?;
        let mut hits = Vec::new();
        for chunk_id in chunk_ids {
            hits.extend(statement.query_row([chunk_id], row_to_hit).optional()?);
        }
        Ok(hits)
    }

    //------------------------------------------------------------------
    // 전문 검색 + 벡터 검색 (한 시점의 색인에서)
    // -in : vector = 질문 벡터 (없으면 전문 검색만), groups = 볼 수 있는 값들, limit = 갈래마다 30
    // -option : kinds = ['cad', 'image'] 이면 그 종류에서만
    // -out: (벡터 결과, 전문 결과, stale) — stale = 다른 모델로 만든 벡터라 견주지 못한 문서가 있음
    //------------------------------------------------------------------
    pub fn search(&self, question: &str, vector: Option<&[f32]>, groups: &[String], kinds: Option<&[String]>,
                  limit: usize) -> Result<(Vec<Hit>, Vec<Hit>, bool)> {
        let mut connection = lock(&self.reader);
        let transaction = connection.transaction()?;
        let allowed = json_list(groups);
        let kinds = kinds.map(json_list);
        let text_hits = Self::text_search(&transaction, question, &allowed, kinds.as_deref(), limit)?;
        let mut vector_hits = Vec::new();
        let mut is_stale = false;
        if let Some(vector) = vector {
            (vector_hits, is_stale) = self.vector_search(&transaction, vector, &allowed, kinds.as_deref(), limit)?;
        }
        transaction.commit()?;
        Ok((vector_hits, text_hits, is_stale))
    }

    fn text_search(transaction: &Transaction, question: &str, allowed: &str, kinds: Option<&str>, limit: usize) -> Result<Vec<Hit>> {
        let match_query = analyzer::match_query(question);
        if match_query.is_empty() {
            return Ok(Vec::new());
        }
        let mut statement = transaction.prepare_cached(
            "SELECT c.id, bm25(fts, 1.0, 1.0) AS score FROM fts JOIN chunks c ON c.id = fts.rowid
             WHERE fts MATCH ?1
               AND c.doc_id IN (SELECT doc_id FROM doc_groups WHERE value IN (SELECT value FROM json_each(?2)))
               AND (?4 IS NULL OR c.doc_id IN (SELECT doc_id FROM documents WHERE kind IN (SELECT value FROM json_each(?4))))
             ORDER BY score, c.id LIMIT ?3")?;
        let rows = statement.query_map(params![match_query, allowed, limit as i64, kinds], |row| Ok((row.get(0)?, row.get(1)?)))?;
        let mut found: Vec<(i64, f64)> = Vec::new();
        for row in rows {
            let (row_id, score): (i64, f64) = row?;
            found.push((row_id, -score)); // SQLite 의 bm25 는 작을수록 좋음 => 부호를 바꿈
        }
        Self::load_hits(transaction, &found)
    }

    fn load_hits(transaction: &Transaction, found: &[(i64, f64)]) -> Result<Vec<Hit>> {
        let mut statement = transaction.prepare_cached(&format!(
            "SELECT {HIT_COLUMNS} FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.id = ?1"))?;
        let mut hits = Vec::new();
        for (row_id, score) in found {
            let mut hit = statement.query_row([row_id], row_to_hit)?;
            hit.score = *score;
            hits.push(hit);
        }
        Ok(hits)
    }

    fn vector_search(&self, transaction: &Transaction, vector: &[f32], allowed: &str, kinds: Option<&str>,
                     limit: usize) -> Result<(Vec<Hit>, bool)> {
        // 1) 볼 수 있는 문서
        let mut statement = transaction.prepare_cached(
            "SELECT doc_id, version, vector_model FROM documents WHERE chunks > 0
               AND doc_id IN (SELECT doc_id FROM doc_groups WHERE value IN (SELECT value FROM json_each(?1)))
               AND (?2 IS NULL OR kind IN (SELECT value FROM json_each(?2)))")?;
        let rows = statement.query_map(params![allowed, kinds], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        let mut visible: Vec<(String, i64)> = Vec::new();
        let mut is_stale = false;
        for row in rows {
            let (doc_id, version, model): (String, i64, String) = row?;
            if model == self.vector_model {
                visible.push((doc_id, version));
            } else {
                is_stale = true; // 다른 모델의 벡터와는 견줄 수 없음
            }
        }

        // 2) 바뀐 문서의 벡터만 다시 읽으며 점수 내기
        let question = normalize(vector);
        let mut scored: Vec<(i64, f64)> = Vec::new();
        for (doc_id, version) in &visible {
            let vectors = self.doc_vectors(transaction, doc_id, *version)?;
            for (row_id, values) in vectors.row_ids.iter().zip(vectors.values.chunks_exact(self.dim)) {
                scored.push((*row_id, dot(&question, values) as f64));
            }
        }

        // 3) 앞 limit 개
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(limit);
        Ok((Self::load_hits(transaction, &scored)?, is_stale))
    }

    fn doc_vectors(&self, transaction: &Transaction, doc_id: &str, version: i64) -> Result<Arc<DocVectors>> {
        if let Some(cached) = lock(&self.vectors).get(doc_id) {
            if cached.version == version {
                return Ok(cached.clone());
            }
        }
        let sql = "SELECT id, vector FROM chunks WHERE doc_id = ?1 ORDER BY no";
        let loaded = Arc::new(Self::load_vectors(transaction, sql, doc_id, version, self.dim)?);
        lock(&self.vectors).insert(doc_id.to_string(), loaded.clone());
        Ok(loaded)
    }

    fn load_vectors(transaction: &Transaction, sql: &str, doc_id: &str, version: i64, dim: usize) -> Result<DocVectors> {
        let mut statement = transaction.prepare_cached(sql)?;
        let mut rows = statement.query([doc_id])?;
        let mut loaded = DocVectors { version, row_ids: Vec::new(), values: Vec::new() };
        while let Some(row) = rows.next()? {
            let bytes = row.get_ref(1)?.as_blob().map_err(|e| UniError::new(E_STORE, "store", e.to_string()))?;
            if bytes.len() != dim * 4 {
                return Err(UniError::new(E_STORE, "store", format!("벡터 차원이 설정과 다름 (문서 {doc_id}). 다시 색인해야 함")));
            }
            loaded.row_ids.push(row.get(0)?);
            append_floats(bytes, &mut loaded.values);
        }
        Ok(loaded)
    }

    //------------------------------------------------------------------
    // 매체 찾기 => 볼 수 있는 문서의 그림 벡터만 견주고, 문서마다 가장 비슷한 그림 하나를 남긴다
    // => 3D 캐드(model_hits)는 따로 앞 limit 개. 한 줄로 세우면 음영 그림끼리 가까워 도면을 밀어냄 (4단계 측정)
    // -in : questions = 질문 벡터들 (여러 장이면 가장 비슷한 것으로), model = 질문 벡터를 만든 모델과 판
    // -option : kinds = ['cad'] 이면 도면만
    //------------------------------------------------------------------
    pub fn search_media(&self, questions: &[Vec<f32>], model: &str, groups: &[String], kinds: Option<&[String]>,
                        limit: usize) -> Result<MediaFound> {
        let mut connection = lock(&self.reader);
        let transaction = connection.transaction()?;
        let mut found = MediaFound::default();
        let mut flat: Vec<(i64, f64)> = Vec::new(); // 도면 · 사진 · 장면
        let mut models: Vec<(i64, f64)> = Vec::new(); // 3D 캐드
        {
            // 1) 볼 수 있는 매체 문서 (문서 하나의 그림은 늘 같은 모델로 함께 저장됨)
            let mut statement = transaction.prepare_cached(
                "SELECT d.doc_id, d.version, m.model, m.model_revision, d.kind = 'cad3d' FROM documents d
                 JOIN media_vectors m ON m.id = (SELECT MIN(id) FROM media_vectors WHERE doc_id = d.doc_id)
                 WHERE d.doc_id IN (SELECT doc_id FROM doc_groups WHERE value IN (SELECT value FROM json_each(?1)))
                   AND (?2 IS NULL OR d.kind IN (SELECT value FROM json_each(?2)))")?;
            let mut rows = statement.query(params![json_list(groups), kinds.map(json_list)])?;
            let questions: Vec<Vec<f32>> = questions.iter().map(|question| normalize(question)).collect();
            while let Some(row) = rows.next()? {
                let (doc_id, version): (String, i64) = (row.get(0)?, row.get(1)?);
                let (stored_model, revision): (String, String) = (row.get(2)?, row.get(3)?);
                found.documents += 1;
                if (stored_model.as_str(), revision.as_str()) != split_model(model) {
                    found.is_stale = true; // 다른 모델 · 판의 벡터와는 견줄 수 없음
                    continue;
                }
                // 2) 이 문서에서 가장 비슷한 그림
                let vectors = self.doc_media_vectors(&transaction, &doc_id, version, questions.first().map_or(0, Vec::len))?;
                let mut best: Option<(i64, f64)> = None;
                for question in &questions {
                    for (row_id, values) in vectors.row_ids.iter().zip(vectors.values.chunks_exact(question.len())) {
                        let score = dot(question, values) as f64;
                        if best.is_none_or(|(_, best_score)| score > best_score) {
                            best = Some((*row_id, score));
                        }
                    }
                }
                let is_model: bool = row.get(4)?;
                if is_model { models.extend(best) } else { flat.extend(best) }
            }

            // 3) 각각 앞 limit 개
            let mut statement = transaction.prepare_cached(
                "SELECT m.id, m.doc_id, d.title, d.path, d.kind, d.format, m.page, m.label, m.start_ms, m.end_ms, length(m.preview) > 0
                 FROM media_vectors m JOIN documents d ON d.doc_id = m.doc_id WHERE m.id = ?1")?;
            for (scored, hits) in [(&mut flat, &mut found.hits), (&mut models, &mut found.model_hits)] {
                scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                scored.truncate(limit);
                for (row_id, score) in scored.iter() {
                    hits.push(statement.query_row([row_id], |row| Ok(MediaHit {
                        media_id: row.get(0)?, doc_id: row.get(1)?, title: row.get(2)?, path: row.get(3)?, kind: row.get(4)?,
                        format: row.get(5)?, page: row.get(6)?, label: row.get(7)?, start_ms: row.get(8)?, end_ms: row.get(9)?,
                        has_preview: row.get(10)?, score: *score,
                    }))?);
                }
            }
        }
        transaction.commit()?;
        Ok(found)
    }

    fn doc_media_vectors(&self, transaction: &Transaction, doc_id: &str, version: i64, dim: usize) -> Result<Arc<DocVectors>> {
        if let Some(cached) = lock(&self.media_vectors).get(doc_id) {
            if cached.version == version {
                return Ok(cached.clone());
            }
        }
        let sql = "SELECT id, vector FROM media_vectors WHERE doc_id = ?1 ORDER BY id";
        let loaded = Arc::new(Self::load_vectors(transaction, sql, doc_id, version, dim)?);
        lock(&self.media_vectors).insert(doc_id.to_string(), loaded.clone());
        Ok(loaded)
    }

    // 볼 수 있는 그림의 미리보기 (없는 번호 · 볼 수 없는 문서면 None)
    pub fn get_preview(&self, media_id: i64, groups: &[String]) -> Result<Option<Vec<u8>>> {
        Ok(lock(&self.reader).query_row(
            "SELECT preview FROM media_vectors WHERE id = ?1 AND length(preview) > 0
               AND doc_id IN (SELECT doc_id FROM doc_groups WHERE value IN (SELECT value FROM json_each(?2)))",
            params![media_id, json_list(groups)], |row| row.get(0)).optional()?)
    }

    pub fn media_count(&self) -> Result<i64> {
        Ok(lock(&self.reader).query_row("SELECT COUNT(*) FROM media_vectors", [], |row| row.get(0))?)
    }

    // 지운 문서의 벡터를 메모리에서도 치움
    pub fn forget_removed_vectors(&self) -> Result<()> {
        let live: HashSet<String> = self.list_documents()?.into_iter().map(|document| document.doc_id).collect();
        lock(&self.vectors).retain(|doc_id, _| live.contains(doc_id));
        lock(&self.media_vectors).retain(|doc_id, _| live.contains(doc_id));
        Ok(())
    }
}
