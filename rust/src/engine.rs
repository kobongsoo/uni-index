//----------------------------------------------------------------------
// 엔진 — 핸들 하나. 설정 · 저장소 · 서버 연결을 들고 있고, 이름으로 부른 일을 나눠 준다
//----------------------------------------------------------------------
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::{Config, SearchConfig, StoreConfig};
use crate::error::{Result, UniError};
use crate::indexer::{scan, Progress};
use crate::media::Media;
use crate::parser::DocParser;
use crate::remote::{Embedder, Reranker};
use crate::store::{open_store, Store};

pub struct Engine {
    pub(crate) db_path: Option<String>, // SQLite 파일 (서버 저장소면 None)
    pub(crate) store: Box<dyn Store>,
    pub(crate) embedder: Embedder,
    pub(crate) reranker: Option<Reranker>,
    pub(crate) parser: Option<DocParser>,
    pub(crate) embed_model: String,
    pub(crate) dim: usize,
    pub(crate) media: Option<Media>, // None 이면 문서만
    pub(crate) extensions: Vec<String>, // 문서 + 매체
    pub(crate) search_config: SearchConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PathRequest {
    path: String,
    #[serde(default)]
    skip_links: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DocRequest {
    doc_id: String,
}

fn read_request<T: DeserializeOwned>(params: Value) -> Result<T> {
    serde_json::from_value(params).map_err(|e| UniError::invalid(format!("입력이 잘못됨: {e}")))
}

pub(crate) fn to_value(result: impl serde::Serialize) -> Result<Value> {
    serde_json::to_value(result).map_err(|e| UniError::invalid(e.to_string()))
}

impl Engine {
    pub fn open(options: &str) -> Result<Engine> {
        let config: Config = serde_json::from_str(options).map_err(|e| UniError::invalid(format!("설정이 잘못됨: {e}")))?;
        config.check().map_err(UniError::invalid)?;
        let store = open_store(&config)?;
        let media = config.media.clone().map(Media::new);
        let mut extensions: Vec<String> = config.extensions.iter().map(|extension| extension.to_lowercase()).collect();
        if let Some(media) = &media {
            extensions.extend(media.all_extensions());
        }
        Ok(Engine {
            store,
            db_path: config.db.clone().or(match &config.store {
                Some(StoreConfig::Sqlite(sqlite)) => Some(sqlite.path.clone()),
                _ => None,
            }),
            embed_model: config.embed.model.clone(),
            dim: config.embed.dim,
            embedder: Embedder::new(config.embed),
            reranker: config.rerank.map(Reranker::new),
            parser: config.parser.map(DocParser::new),
            media,
            extensions,
            search_config: config.search,
        })
    }

    //------------------------------------------------------------------
    // 이름으로 부르기
    // -in : method = 'search', params = {"query": "숙박비 한도", "top_k": 5, "groups": ["all"]}
    // -out: 결과 JSON
    //------------------------------------------------------------------
    pub fn call(&self, method: &str, params: Value, progress: Progress) -> Result<Value> {
        match method {
            "scan" => {
                let request: PathRequest = read_request(params)?;
                let files = scan(std::path::Path::new(&request.path), &self.extensions, request.skip_links);
                let names: Vec<String> = files.iter().map(|file| file.to_string_lossy().into_owned()).collect();
                Ok(json!({"files": names}))
            }
            "index" => to_value(self.index(&read_request(params)?, progress)?),
            "search" => to_value(self.search(&read_request(params)?)?),
            "expand" => self.expand(&read_request(params)?),
            "get_document" => to_value(self.get_document(&read_request(params)?)?),
            "check_file" => self.check_file(&read_request(params)?),
            "list_documents" => Ok(json!({"documents": self.store.list_documents()?})),
            "remove_document" => {
                let request: DocRequest = read_request(params)?;
                let is_removed = self.store.remove_document(&request.doc_id)?;
                self.store.forget_removed_vectors()?;
                Ok(json!({"removed": is_removed}))
            }
            "status" => Ok(json!({"version": env!("CARGO_PKG_VERSION"), "db": self.db_path, "store": self.store.describe(), "embed_model": self.embed_model,
                                  "documents": self.store.list_documents()?.len(), "chunks": self.store.chunk_count()?,
                                  "media_model": self.media.as_ref().map(|media| &media.model), "images": self.store.media_count()?})),
            "search_by_file" => self.search_by_file(&read_request(params)?),
            "get_preview" => self.get_preview(&read_request(params)?),
            _ => Err(UniError::invalid(format!("모르는 이름:{method}"))),
        }
    }
}
