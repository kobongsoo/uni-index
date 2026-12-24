//----------------------------------------------------------------------
// 저장소 규격 — 색인 · 검색 코드는 아래 trait Store 만 부른다. 어느 DB 인지는 open_store 만 안다
// - sqlite : 파일 하나 (기본)
// - server : 서버 저장소의 공통 규칙 (판 바꾸기 · 권한 재확인).  mongo · qdrant 가 DB 마다 다른 일을 맡음
// - local  : 검색 기능이 없는 MongoDB (저장은 server, 찾기는 메모리 안의 sqlite)
// - 권한은 검색 안에서 거른다. 볼 수 없는 문서는 순위 계산 뒤에 빼는 것이 아니라 처음부터 후보에 들지 않는다
//----------------------------------------------------------------------
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{Config, StoreConfig};
use crate::error::{Result, UniError};

mod local;
mod mongo;
mod qdrant;
mod server;
mod sqlite;

use local::LocalStore;
use mongo::MongoBackend;
use qdrant::QdrantBackend;
use server::ServerStore;
use sqlite::SqliteStore;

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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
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
    #[serde(skip_serializing_if = "String::is_empty")]
    pub source: String, // 색인한 컴퓨터의 이름 (서버 저장소만)
}

// 저장할 그림 하나
#[derive(Debug, Clone)]
pub struct MediaItem {
    pub page: Option<i64>,
    pub label: String,
    pub vector: Vec<f32>,
    pub preview: Vec<u8>, // JPEG
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
}

// 찾은 매체 하나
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

// 찾을 범위. 모두 저장소 안에서 거르므로, 거른 뒤에도 달라는 개수를 채운다
#[derive(Debug, Clone, Copy)]
pub struct Scope<'a> {
    pub groups: &'a [String],          // 볼 수 있는 값들. 비면 아무것도 나오지 않음
    pub kinds: Option<&'a [String]>,   // ['cad', 'image'] 이면 그 종류에서만
    pub doc_ids: Option<&'a [String]>, // 이 문서들 안에서만 (권한 거르기는 그대로 함께 함)
}

impl Scope<'_> {
    // 아무것도 나올 수 없는 범위
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty() || self.kinds.is_some_and(|kinds| kinds.is_empty()) || self.doc_ids.is_some_and(|doc_ids| doc_ids.is_empty())
    }
}

#[derive(Debug, Default)]
pub struct MediaFound {
    pub hits: Vec<MediaHit>,       // 도면 · 사진 · 장면
    pub model_hits: Vec<MediaHit>, // 3D 캐드
    pub documents: usize, // 볼 수 있는 매체 문서 수 (못 견준 것 포함)
    pub is_stale: bool,   // 다른 모델 · 판의 벡터라 견주지 못한 것이 있음
}

// 'embeddinggemma-2@f9972ac2' → ('embeddinggemma-2', 'f9972ac2')
pub(crate) fn split_model(model: &str) -> (&str, &str) {
    model.split_once('@').unwrap_or((model, ""))
}

// 앞 작업이 panic 으로 끝났어도 계속 쓸 수 있게 (트랜잭션은 되돌려져 있음)
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn to_bytes(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|value| value.to_le_bytes()).collect()
}

pub(crate) fn append_floats(bytes: &[u8], values: &mut Vec<f32>) {
    for part in bytes.chunks_exact(4) {
        values.push(f32::from_le_bytes([part[0], part[1], part[2], part[3]]));
    }
}

// 길이 1 로 => 내적이 곧 코사인 유사도
pub(crate) fn normalize(vector: &[f32]) -> Vec<f32> {
    let length = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if length == 0.0 || !length.is_finite() {
        return vec![0.0; vector.len()];
    }
    vector.iter().map(|value| value / length).collect()
}

//------------------------------------------------------------------
// 저장소가 할 일
//------------------------------------------------------------------
pub trait Store: Send + Sync {
    // status 에 보일 것 {"type": "sqlite"}. 비밀번호 · 키는 넣지 않는다
    fn describe(&self) -> Value;

    // 이 컴퓨터의 이름 => 같은 경로라도 컴퓨터가 다르면 다른 문서 (SQLite 는 '')
    fn source(&self) -> &str {
        ""
    }

    // 색인 잠금 => 같은 저장소의 색인은 한 번에 하나만 (다른 프로그램까지). 얻기 · 늘리기에 함께 씀
    fn acquire_lock(&self, owner: &str, lease_sec: f64) -> Result<bool>;
    fn release_lock(&self, owner: &str);

    // 색인을 시작할 때 (앞 색인이 중간에 꺼져 남긴 것 치우기)
    fn begin_index(&self) -> Result<()> {
        Ok(())
    }

    //------------------------------------------------------------------
    // 문서 하나 통째로 바꾸기 => 중간에 실패하면 앞 색인이 그대로 남는다
    // => 서버 저장소는 모아 두었다가 flush 할 때 한꺼번에 보이게 한다
    // -in : document = 문서 줄, chunks · vectors = 같은 순서, markdown = 문서 전체 글
    // -in : media_model = 'embeddinggemma-2@f9972ac2', media = 그림들 (문서면 빈 목록)
    //------------------------------------------------------------------
    fn replace_document(&self, document: &Document, chunks: &[Chunk], vectors: &[Vec<f32>], markdown: &str,
                        media_model: &str, media: &[MediaItem]) -> Result<()>;

    // 모아 둔 문서를 모두 보이게. 끝나면 바로 검색에 나와야 한다
    fn flush(&self) -> Result<()> {
        Ok(())
    }

    // 실패한 문서 적기 => 앞서 잘 들어간 조각과 권한이 있으면 그대로 두고 상태 · 이유만 바꾼다
    fn mark_failed(&self, doc_id: &str, title: &str, path: &str, reason: &str) -> Result<()>;
    fn remove_document(&self, doc_id: &str) -> Result<bool>; // -out: 지웠으면 true

    fn list_documents(&self) -> Result<Vec<Document>>;
    fn get_document(&self, doc_id: &str) -> Result<Option<Document>>;
    fn get_markdown(&self, doc_id: &str) -> Result<String>;
    fn chunk_count(&self) -> Result<i64>;
    fn media_count(&self) -> Result<i64>;

    // 문서의 조각을 번호순으로.  section_id = 그 절만, page = 그 쪽에 걸친 것만
    fn get_chunks(&self, doc_id: &str, section_id: Option<i64>, page: Option<i64>) -> Result<Vec<Hit>>;
    fn get_hits(&self, chunk_ids: &[String]) -> Result<Vec<Hit>>;

    //------------------------------------------------------------------
    // 전문 검색 + 벡터 검색
    // -in : vector = 질문 벡터 (없으면 전문 검색만), scope = 찾을 범위, limit = 갈래마다 30
    // -out: (벡터 결과, 전문 결과, stale) — stale = 다른 모델로 만든 벡터라 견주지 못한 문서가 있음
    //------------------------------------------------------------------
    fn search(&self, question: &str, vector: Option<&[f32]>, scope: &Scope, limit: usize) -> Result<(Vec<Hit>, Vec<Hit>, bool)>;

    //------------------------------------------------------------------
    // 매체 찾기 => 볼 수 있는 문서의 그림 벡터만 견주고, 문서마다 가장 비슷한 그림 per_doc 개를 남긴다
    // => 3D 캐드(model_hits)는 따로 앞 limit 개. 한 줄로 세우면 음영 그림끼리 가까워 도면을 밀어냄 (4단계 측정)
    // -in : questions = 질문 벡터들 (여러 장이면 가장 비슷한 것으로), model = 질문 벡터를 만든 모델과 판
    // -in : per_doc = 1 이면 문서마다 하나 (한 동영상의 여러 장면을 보려면 늘림)
    //------------------------------------------------------------------
    fn search_media(&self, questions: &[Vec<f32>], model: &str, scope: &Scope, limit: usize, per_doc: usize) -> Result<MediaFound>;

    // 볼 수 있는 그림의 미리보기 (없는 번호 · 볼 수 없는 문서면 None)
    fn get_preview(&self, media_id: i64, groups: &[String]) -> Result<Option<Vec<u8>>>;

    // 지운 문서의 벡터를 메모리에서도 치움
    fn forget_removed_vectors(&self) -> Result<()> {
        Ok(())
    }
}

//------------------------------------------------------------------
// 설정대로 저장소 열기 (어느 DB 인지는 여기서만 갈라짐)
//------------------------------------------------------------------
pub fn open_store(config: &Config) -> Result<Box<dyn Store>> {
    let (dim, model) = (config.embed.dim, config.embed.model.as_str());
    let media_dim = config.media.as_ref().map(|media| media.embed.dim);
    if let Some(path) = &config.db {
        return Ok(Box::new(SqliteStore::open(path, dim, model)?));
    }
    match &config.store {
        Some(StoreConfig::Sqlite(sqlite)) => Ok(Box::new(SqliteStore::open(&sqlite.path, dim, model)?)),
        Some(StoreConfig::Mongo(mongo)) => {
            let backend = MongoBackend::open(mongo, dim, media_dim)?;
            let is_local = backend.is_local;
            let server = ServerStore::new(backend, dim, model);
            if is_local {
                return Ok(Box::new(LocalStore::new(server, mongo.local_max_chunks, dim, model)?));
            }
            Ok(Box::new(server))
        }
        Some(StoreConfig::Qdrant(qdrant)) => {
            let backend = QdrantBackend::open(qdrant, dim, media_dim)?;
            Ok(Box::new(ServerStore::new(backend, dim, model)))
        }
        None => Err(UniError::invalid("db 나 store 가 있어야 함")),
    }
}
