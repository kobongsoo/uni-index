//----------------------------------------------------------------------
// 설정 — uni_open 이 받는 JSON 의 모양. 모르는 이름이 있으면 거절한다 (오타를 그냥 넘기지 않게)
//----------------------------------------------------------------------
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub db: Option<String>,     // DB 파일 경로 (없으면 만듦). store 의 {"type": "sqlite", "path": …} 와 같은 뜻
    #[serde(default)]
    pub store: Option<StoreConfig>, // db 와 store 가운데 하나만
    pub embed: EmbedConfig,
    #[serde(default)]
    pub rerank: Option<RerankConfig>, // 없으면 합친 순서 그대로
    #[serde(default)]
    pub parser: Option<ParserConfig>, // 없으면 색인은 못 하고 검색만
    #[serde(default = "default_extensions")]
    pub extensions: Vec<String>,
    #[serde(default)]
    pub search: SearchConfig,
    #[serde(default)]
    pub media: Option<MediaConfig>, // 없으면 문서만 (1단계와 같음)
}

// 색인을 저장할 곳
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum StoreConfig {
    Sqlite(SqliteConfig),
    Mongo(MongoConfig),
    Qdrant(QdrantConfig),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqliteConfig {
    pub path: String,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MongoConfig {
    pub url: String,            // 'mongodb://db.회사:27017/?replicaSet=rs0&tls=true'
    pub database: String,       // UNI-INDEX 만 쓸 DB
    pub source: String,         // 색인하는 컴퓨터의 이름
    #[serde(default)]
    pub username: String,
    #[serde(default)]
    pub password_env: String,   // 비밀번호가 든 환경 변수 이름
    #[serde(default)]
    pub allow_insecure: bool,   // 다른 컴퓨터에 암호화 없이 붙어도 되는지
    #[serde(default)]
    pub exact: bool,            // 벡터를 모두 견줌 (기본은 근사)
    #[serde(default = "default_wait")]
    pub wait_sec: f64,          // 새 문서가 검색에 나올 때까지 기다리는 상한
    #[serde(default)]
    pub search_mode: SearchMode,
    #[serde(default = "default_local_max_chunks")]
    pub local_max_chunks: i64,  // local 방식에서 메모리에 올릴 조각 수의 상한
}

// 값(주소의 비밀번호)이 오류 글 · 기록에 새지 않게 이름만
impl std::fmt::Debug for MongoConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MongoConfig({})", self.database)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    #[default]
    Auto,   // 처음 만들 때 서버를 보고 고름
    Server, // 서버의 검색 기능
    Local,  // 저장만 서버에, 찾기는 이 컴퓨터의 메모리에서
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QdrantConfig {
    pub url: String,            // 'https://qdrant.회사:6333'
    pub collection: String,     // 컬렉션 이름의 앞부분 => '이름_docs' · '이름_chunks' · '이름_media'
    pub source: String,
    #[serde(default)]
    pub api_key_env: String,    // API 키가 든 환경 변수 이름
    #[serde(default)]
    pub allow_insecure: bool,
    #[serde(default)]
    pub exact: bool,
    #[serde(default = "default_wait")]
    pub wait_sec: f64,          // 요청 하나의 시간 상한
}

// 이 컴퓨터 자신인지 (밖으로 나가지 않으므로 암호화가 없어도 됨)
pub fn is_loopback(host: &str) -> bool {
    let host = host.trim_matches(['[', ']']);
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|address| address.is_loopback())
}

// 환경 변수에 든 비밀번호 · 키. 값은 오류 글에 쓰지 않음
pub fn read_secret(name: &str) -> crate::error::Result<String> {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => Ok(value),
        _ => Err(crate::error::UniError::invalid(format!("환경 변수가 비어 있음: '{name}'"))),
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaConfig {
    pub embed: EmbedConfig,     // 그림 벡터 서버. model 에는 판까지 적음 'embeddinggemma-2@f9972ac2'
    pub worker: WorkerConfig,
    #[serde(default = "default_media_extensions")]
    pub extensions: Vec<String>,
    #[serde(default)]
    pub av: Option<AvConfig>,   // 없으면 음성 · 동영상은 색인하지 않음
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AvConfig {
    pub worker: WorkerConfig,   // ['…/python', '…/uni_av_worker.py', '--ffmpeg', '…/ffmpeg']
    pub transcribe: TranscribeConfig,
    #[serde(default = "default_av_extensions")]
    pub extensions: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscribeConfig {
    pub url: String,            // 'http://127.0.0.1:8092/v1/audio/transcriptions'
    pub model: String,
    #[serde(default)]
    pub language: String,       // 'ko'. 비우면 서버가 소리 조각마다 알아냄
    #[serde(default = "default_transcribe_timeout")]
    pub timeout_sec: f64,       // 소리 조각 하나(30초 안쪽)를 받아쓰는 시간 상한
    #[serde(default = "default_rerank_retries")]
    pub retries: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerConfig {
    pub command: Vec<String>,   // ['…/python', '…/uni_media_worker.py']
    #[serde(default = "default_worker_timeout")]
    pub timeout_sec: f64,       // 파일 하나의 시간 상한
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbedConfig {
    pub url: String,            // 'http://127.0.0.1:18002/v1/embeddings'
    pub model: String,
    pub dim: usize,
    #[serde(default = "default_batch")]
    pub batch: usize,
    #[serde(default = "default_embed_timeout")]
    pub timeout_sec: f64,
    #[serde(default = "default_embed_retries")]
    pub retries: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankConfig {
    pub url: String,            // 'http://127.0.0.1:18003/v1/rerank'
    pub model: String,
    #[serde(default = "default_rerank_timeout")]
    pub timeout_sec: f64,
    #[serde(default = "default_rerank_retries")]
    pub retries: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParserConfig {
    pub lib_path: String,       // struct_docparse 라이브러리 파일
    pub min_version: String,    // '0.7.0'
    pub chunk: Value,           // 청킹 옵션 (파서에 그대로 넘김)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SearchConfig {
    pub branch_limit: usize,    // 벡터 · 전문 갈래마다 가져올 수
    pub rrf_k: f64,             // 순위 합치기 상수 (클수록 1등과 2등의 차이가 작아짐)
    pub candidates: usize,      // 리랭커에 넣을 수
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig { branch_limit: 30, rrf_k: 60.0, candidates: 30 }
    }
}

fn default_extensions() -> Vec<String> {
    [".pdf", ".doc", ".docx", ".hwp", ".hwpx", ".ppt", ".pptx", ".xls", ".xlsx", ".txt", ".md", ".html"]
        .map(String::from).to_vec()
}
fn default_media_extensions() -> Vec<String> {
    [".dxf", ".dwg", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
     ".step", ".stp", ".iges", ".igs", ".stl"].map(String::from).to_vec()
}
fn default_av_extensions() -> Vec<String> {
    [".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".wmv", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".amr"]
        .map(String::from).to_vec()
}
// 처리기만 있으면 다룰 수 있는 매체 전부
pub fn known_media_extensions() -> Vec<String> {
    [default_media_extensions(), default_av_extensions()].concat()
}
fn default_transcribe_timeout() -> f64 { 120.0 }
fn default_wait() -> f64 { 120.0 }
fn default_local_max_chunks() -> i64 { 100_000 }
fn default_worker_timeout() -> f64 { 120.0 }
fn default_batch() -> usize { 32 }
fn default_embed_timeout() -> f64 { 120.0 }
fn default_embed_retries() -> u32 { 3 }
fn default_rerank_timeout() -> f64 { 30.0 }
fn default_rerank_retries() -> u32 { 2 }

impl Config {
    fn check_store(&self) -> Result<(), String> {
        let (names, wait_sec): (Vec<&String>, f64) = match (&self.db, &self.store) {
            (Some(_), Some(_)) => return Err("db 와 store 는 하나만 적을 것".into()),
            (None, None) => return Err("db 나 store 가 있어야 함".into()),
            (Some(path), None) => (vec![path], 1.0),
            (None, Some(StoreConfig::Sqlite(config))) => (vec![&config.path], 1.0),
            (None, Some(StoreConfig::Mongo(config))) => {
                if !config.username.is_empty() && config.password_env.is_empty() {
                    return Err("store.username 을 적으면 password_env 도 있어야 함".into());
                }
                (vec![&config.url, &config.database, &config.source], config.wait_sec)
            }
            (None, Some(StoreConfig::Qdrant(config))) => (vec![&config.url, &config.collection, &config.source], config.wait_sec),
        };
        if names.iter().any(|name| name.trim().is_empty()) {
            return Err("저장소의 path · url · database · collection · source 가 비어 있음".into());
        }
        if !(1.0..=3600.0).contains(&wait_sec) {
            return Err("store.wait_sec 는 1 이상 3600 이하".into());
        }
        Ok(())
    }

    // 값이 쓸 수 있는지 확인 (틀렸으면 이유)
    pub fn check(&self) -> Result<(), String> {
        self.check_store()?;
        if self.embed.dim == 0 || self.embed.batch == 0 {
            return Err("embed.dim · embed.batch 는 1 이상".into());
        }
        let mut timeouts = vec![self.embed.timeout_sec];
        if let Some(media) = &self.media {
            if media.embed.dim == 0 || media.embed.batch == 0 {
                return Err("media.embed.dim · batch 는 1 이상".into());
            }
            if media.worker.command.is_empty() {
                return Err("media.worker.command 가 비어 있음".into());
            }
            timeouts.extend([media.embed.timeout_sec, media.worker.timeout_sec]);
            if let Some(av) = &media.av {
                if av.worker.command.is_empty() || av.transcribe.url.trim().is_empty() || av.transcribe.model.trim().is_empty() {
                    return Err("media.av 의 worker.command · transcribe.url · model 이 있어야 함".into());
                }
                timeouts.extend([av.worker.timeout_sec, av.transcribe.timeout_sec]);
            }
        }
        timeouts.extend(self.rerank.as_ref().map(|rerank| rerank.timeout_sec));
        if timeouts.iter().any(|seconds| !(0.001..=86400.0).contains(seconds)) {
            return Err("timeout_sec 는 0보다 크고 86400 이하".into());
        }
        if self.search.branch_limit == 0 || self.search.candidates == 0 || self.search.rrf_k < 0.0 {
            return Err("search 값은 1 이상 (rrf_k 는 0 이상)".into());
        }
        Ok(())
    }
}
