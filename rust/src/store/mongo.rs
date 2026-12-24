//----------------------------------------------------------------------
// MongoDB — UNI-INDEX 전용 DB 하나를 씀
// - documents : 문서 기록   - chunks : 조각 + 글 벡터 (검색 색인 text · vector)   - media : 그림 벡터 · 미리보기 (검색 색인 vector)
// - texts : 원문 (나눠 담음) - meta : 만든 표시 · 색인 잠금 · 쓰는 중 표시
// - 검색 색인은 몇 초 늦게 따라온다 => wait_visible 로 확인한 뒤 문서 기록을 바꾼다 (server.rs)
// - 표시가 없는 DB 에 무언가 있으면 열지 않는다 (고객이 원래 넣어 둔 것을 건드리지 않게)
//----------------------------------------------------------------------
use std::time::{Duration, Instant};

use mongodb::bson::{doc, spec::BinarySubtype, Binary, Bson, Document as Doc};
use mongodb::error::{Error, ErrorKind, WriteFailure};
use mongodb::options::{ClientOptions, Credential, ServerAddress, Tls, WriteConcern};
use mongodb::sync::{Client, Collection, Database};
use mongodb::{IndexModel, SearchIndexModel, SearchIndexType};
use serde_json::{json, Value};

use super::server::{store_error, Backend, ChunkRow, Filter, Found, FoundMedia, MediaRow, Record, Written, MAX_FETCH, MODEL_KIND};
use super::{append_floats, to_bytes, Document, Hit, MediaItem};
use crate::config::{MongoConfig, SearchMode};
use crate::error::{Result, UniError};

const MADE_BY: &str = "uni_index";
const SCHEMA_VERSION: i64 = 1;
const TEXT_PART_BYTES: usize = 4_000_000; // 문서 하나의 상한(16MB)보다 넉넉히 작게
const INSERT_ROWS: usize = 500;
const SELECT_TIMEOUT: Duration = Duration::from_secs(10);
// 검색 기능이 없는 서버가 $listSearchIndexes 에 돌려주는 번호 (모르는 단계 · 명령 없음 · 지원 안 함 · 검색이 꺼짐)
const NO_SEARCH_CODES: [i32; 4] = [40324, 59, 115, 31082];
const DUPLICATE_KEY: i32 = 11000;

impl From<Error> for UniError {
    fn from(error: Error) -> Self {
        store_error(format!("MongoDB: {}", error.kind))
    }
}

pub struct MongoBackend {
    config: MongoConfig,
    documents: Collection<Doc>,
    chunks: Collection<Doc>,
    media: Collection<Doc>,
    texts: Collection<Doc>,
    meta: Collection<Doc>,
    dim: usize,
    pub is_local: bool, // 검색 기능 없이 저장만
}

fn vector_binary(vector: &[f32]) -> Binary {
    let mut bytes = vec![0x27u8, 0]; // BSON 벡터 : float32, 남는 비트 0
    bytes.extend(to_bytes(vector));
    Binary { subtype: BinarySubtype::Vector, bytes }
}

fn read_vector(row: &Doc) -> Vec<f32> {
    let mut values = Vec::new();
    // get_binary_generic 은 보통 바이트만 읽고 벡터 종류는 오류로 봄 => 직접 꺼냄
    if let Some(Bson::Binary(binary)) = row.get("vector") {
        append_floats(binary.bytes.get(2..).unwrap_or_default(), &mut values);
    }
    values
}

// 빈 값 · 다른 모양이면 기본값
fn text(row: &Doc, name: &str) -> String {
    row.get_str(name).unwrap_or_default().to_string()
}
fn number(row: &Doc, name: &str) -> Option<i64> {
    match row.get(name) {
        Some(Bson::Int64(value)) => Some(*value),
        Some(Bson::Int32(value)) => Some(*value as i64),
        Some(Bson::Double(value)) => Some(*value as i64),
        _ => None,
    }
}
fn texts(row: &Doc, name: &str) -> Vec<String> {
    let values = row.get_array(name).map(Vec::as_slice).unwrap_or_default();
    values.iter().filter_map(|value| value.as_str().map(String::from)).collect()
}
fn optional(row: &Doc, name: &str) -> Option<String> {
    row.get_str(name).ok().map(String::from)
}

fn to_hit(row: &Doc) -> Hit {
    Hit {
        chunk_id: text(row, "chunk_id"), doc_id: text(row, "doc_id"), title: text(row, "title"), path: texts(row, "path"),
        section_id: number(row, "section_id"), page_from: number(row, "page_from"), page_to: number(row, "page_to"),
        text: text(row, "text"), body_hash: text(row, "body_hash"), tokens: number(row, "tokens").unwrap_or(0),
        kind: text(row, "kind"), start_ms: number(row, "start_ms"), end_ms: number(row, "end_ms"), score: 0.0,
    }
}

fn found<T>(row: &Doc, item: T) -> Found<T> {
    Found { doc_id: text(row, "doc_id"), version: number(row, "version").unwrap_or(0), score: row.get_f64("score").unwrap_or(0.0), item }
}

fn to_record(row: &Doc) -> Record {
    Record {
        document: Document {
            doc_id: text(row, "_id"), title: text(row, "title"), path: text(row, "path"), format: text(row, "format"),
            kind: text(row, "kind"), status: text(row, "status"), error: optional(row, "error"),
            content_hash: optional(row, "content_hash"), index_hash: optional(row, "index_hash"),
            chunks: number(row, "chunks").unwrap_or(0), warnings: serde_json::from_str(&text(row, "warnings")).unwrap_or(json!([])),
            groups: texts(row, "groups"), indexed_at: row.get_f64("indexed_at").ok(), source: text(row, "source"),
        },
        version: number(row, "version").unwrap_or(0), vector_model: text(row, "vector_model"),
        media_model: text(row, "media_model"), images: number(row, "images").unwrap_or(0),
    }
}

fn is_duplicate(error: &Error) -> bool {
    matches!(error.kind.as_ref(), ErrorKind::Write(WriteFailure::WriteError(write)) if write.code == DUPLICATE_KEY)
}

fn is_this_computer(address: &ServerAddress) -> bool {
    match address {
        ServerAddress::Tcp { host, .. } => crate::config::is_loopback(host),
        _ => true, // 유닉스 소켓
    }
}

//------------------------------------------------------------------
// 연결 => 다른 컴퓨터인데 암호화가 없으면 거절 (allow_insecure 를 직접 적은 때만 허락)
//------------------------------------------------------------------
fn connect(config: &MongoConfig) -> Result<Database> {
    // 주소가 틀렸을 때의 오류 글에는 비밀번호가 든 주소가 섞일 수 있어 그대로 보이지 않음
    let mut options = ClientOptions::parse(config.url.as_str()).run()
        .map_err(|_| UniError::invalid("store.url 을 MongoDB 주소로 읽을 수 없음 (mongodb:// 또는 mongodb+srv://)"))?;
    let is_encrypted = matches!(options.tls, Some(Tls::Enabled(_)));
    if !is_encrypted && !config.allow_insecure && !options.hosts.iter().all(is_this_computer) {
        return Err(UniError::invalid("다른 컴퓨터의 MongoDB 에 암호화(tls=true) 없이 붙으려면 store.allow_insecure 를 true 로 적어야 함"));
    }
    if !config.username.is_empty() {
        let password = crate::config::read_secret(&config.password_env)?;
        let mut credential = options.credential.take().unwrap_or_else(|| Credential::builder().build());
        credential.username = Some(config.username.clone());
        credential.password = Some(password);
        options.credential = Some(credential);
    }
    options.app_name = Some(MADE_BY.into());
    options.server_selection_timeout = Some(SELECT_TIMEOUT);
    options.connect_timeout = Some(SELECT_TIMEOUT);
    options.write_concern = Some(WriteConcern::majority());
    Ok(Client::with_options(options)?.database(&config.database))
}

impl MongoBackend {
    //------------------------------------------------------------------
    // 열기
    // -in : dim = 글 벡터 차원,  media_dim = 매체 벡터 차원 (매체를 안 쓰면 None => 매체 검색 색인을 만들지 않음)
    //------------------------------------------------------------------
    pub fn open(config: &MongoConfig, dim: usize, media_dim: Option<usize>) -> Result<MongoBackend> {
        let database = connect(config)?;
        let mut backend = MongoBackend {
            documents: database.collection("documents"), chunks: database.collection("chunks"), media: database.collection("media"),
            texts: database.collection("texts"), meta: database.collection("meta"), config: config.clone(), dim, is_local: false,
        };

        // 1) 우리가 만든 DB 인지. 비어 있으면 표시를 남김
        let names = database.list_collection_names().run()?;
        let mut mark = backend.meta.find_one(doc! {"_id": "meta"}).run()?;
        if mark.is_none() {
            if !names.is_empty() {
                return Err(store_error(format!("DB '{}' 에 UNI-INDEX 가 만들지 않은 것이 있어 열지 않음. 다른 이름을 적을 것", config.database)));
            }
            let first = doc! {"_id": "meta", "made_by": MADE_BY, "schema": SCHEMA_VERSION, "dim": dim as i64, "media_dim": 0i64, "search_mode": ""};
            match backend.meta.insert_one(first).run() {
                Err(error) if !is_duplicate(&error) => return Err(error.into()),
                _ => mark = backend.meta.find_one(doc! {"_id": "meta"}).run()?, // 동시에 연 다른 프로그램이 먼저 만들었을 수 있음
            }
        }
        let mark = mark.unwrap_or_default();
        if text(&mark, "made_by") != MADE_BY {
            return Err(store_error(format!("DB '{}' 는 UNI-INDEX 가 만든 것이 아니라 열지 않음", config.database)));
        }
        if number(&mark, "schema") != Some(SCHEMA_VERSION) {
            return Err(store_error("저장 모양의 판이 이 라이브러리와 다름"));
        }
        if number(&mark, "dim") != Some(dim as i64) {
            return Err(store_error(format!("임베딩 차원이 저장된 것({})과 다름. 새 이름으로 다시 색인할 것", number(&mark, "dim").unwrap_or(0))));
        }
        let stored_media_dim = number(&mark, "media_dim").unwrap_or(0);
        if let Some(media_dim) = media_dim.map(|media_dim| media_dim as i64) {
            if stored_media_dim == 0 {
                backend.meta.update_one(doc! {"_id": "meta"}, doc! {"$set": {"media_dim": media_dim}}).run()?;
            } else if stored_media_dim != media_dim {
                return Err(store_error(format!("매체 임베딩 차원이 저장된 것({stored_media_dim})과 다름. 새 이름으로 다시 색인할 것")));
            }
        }

        // 2) 컬렉션과 보통 색인 (이미 있으면 그대로)
        for name in ["documents", "chunks", "media", "texts"] {
            if !names.iter().any(|old| old == name) {
                match database.create_collection(name).run() {
                    Err(error) if !matches!(error.kind.as_ref(), ErrorKind::Command(command) if command.code == 48) => return Err(error.into()),
                    _ => {} // 48 = 이미 있음
                }
            }
        }
        for (collection, keys) in [(&backend.chunks, doc! {"doc_id": 1, "version": 1, "no": 1}), (&backend.chunks, doc! {"chunk_id": 1}),
                                   (&backend.media, doc! {"doc_id": 1, "version": 1}), (&backend.texts, doc! {"doc_id": 1, "version": 1, "no": 1})] {
            collection.create_index(IndexModel::builder().keys(keys).build()).run()?;
        }
        if let Err(error) = backend.meta.insert_one(doc! {"_id": "lock", "owner": "", "expires_at": mongodb::bson::DateTime::from_millis(0)}).run() {
            if !is_duplicate(&error) {
                return Err(error.into());
            }
        }

        // 3) 검색 방식 => 처음 한 번 고른 것을 DB 에 적어 모든 컴퓨터가 같게
        let stored_mode = text(&mark, "search_mode");
        backend.is_local = match config.search_mode {
            SearchMode::Server => false,
            SearchMode::Local => true,
            SearchMode::Auto if !stored_mode.is_empty() => stored_mode == "local",
            SearchMode::Auto => !backend.has_search()?,
        };
        if config.search_mode == SearchMode::Server && !backend.has_search()? {
            return Err(store_error("이 MongoDB 에는 검색 기능(mongot)이 없음. store.search_mode 를 auto 나 local 로 적을 것"));
        }
        if !backend.is_local {
            backend.prepare_search_indexes(media_dim)?;
        }
        if stored_mode.is_empty() {
            backend.meta.update_one(doc! {"_id": "meta"}, doc! {"$set": {"search_mode": backend.mode_name()}}).run()?;
        }
        Ok(backend)
    }

    fn mode_name(&self) -> &'static str {
        if self.is_local { "local" } else { "server" }
    }

    // 서버에 검색 기능이 있는지. 확인하지 못했으면(권한 · 연결) 오류
    fn has_search(&self) -> Result<bool> {
        match self.search_indexes(&self.chunks) {
            Ok(_) => Ok(true),
            Err(error) => match error.kind.as_ref() {
                ErrorKind::Command(command) if NO_SEARCH_CODES.contains(&command.code) => Ok(false),
                _ => Err(error.into()),
            },
        }
    }

    fn search_indexes(&self, collection: &Collection<Doc>) -> std::result::Result<Vec<Doc>, Error> {
        collection.list_search_indexes().run()?.collect()
    }

    // 없는 검색 색인을 만들고, 모두 쓸 수 있을 때까지 기다림 (준비가 안 된 색인은 빈 결과를 주므로)
    fn prepare_search_indexes(&self, media_dim: Option<usize>) -> Result<()> {
        let text_index = doc! {"mappings": {"dynamic": false, "fields": {
            "terms": {"type": "string", "analyzer": "lucene.whitespace"},
            "groups": {"type": "token"}, "doc_id": {"type": "token"}, "kind": {"type": "token"}, "version": {"type": "number", "representation": "int64"}}}};
        let filters = ["groups", "kind", "model", "version", "is_model", "doc_id"].map(|path| Bson::Document(doc! {"type": "filter", "path": path}));
        let vector_index = |dim: usize| {
            let mut fields = vec![Bson::Document(doc! {"type": "vector", "path": "vector", "numDimensions": dim as i64, "similarity": "cosine"})];
            fields.extend(filters.clone());
            doc! {"fields": fields}
        };
        let mut wanted = vec![(&self.chunks, "text", SearchIndexType::Search, text_index),
                              (&self.chunks, "vector", SearchIndexType::VectorSearch, vector_index(self.dim))];
        if let Some(media_dim) = media_dim {
            wanted.push((&self.media, "vector", SearchIndexType::VectorSearch, vector_index(media_dim)));
        }
        let start_time = Instant::now();
        for (collection, name, kind, definition) in &wanted {
            let indexes = self.search_indexes(collection)?;
            if let Some(index) = indexes.iter().find(|index| text(index, "name") == *name) {
                // 0.5.0 이 만든 색인에는 문서 번호로 거르는 칸이 없음 => 정의만 고침 (문서는 다시 색인하지 않아도 됨)
                if !has_doc_filter(index.get_document("latestDefinition").ok()) {
                    collection.update_search_index(name.to_string(), definition.clone()).run()?;
                }
            } else {
                let model = SearchIndexModel::builder().name(name.to_string()).definition(definition.clone()).index_type(kind.clone()).build();
                if let Err(error) = collection.create_search_index(model).run() {
                    // 동시에 연 다른 프로그램이 먼저 만들었으면 그대로 씀
                    if !self.search_indexes(collection)?.iter().any(|index| text(index, "name") == *name) {
                        return Err(error.into());
                    }
                }
            }
        }
        for (collection, name, _, _) in &wanted {
            loop {
                let indexes = self.search_indexes(collection)?;
                let index = indexes.iter().find(|index| text(index, "name") == *name);
                if index.is_some_and(is_ready) {
                    break;
                }
                if index.is_some_and(|index| text(index, "status") == "FAILED") {
                    return Err(store_error(format!("MongoDB 검색 색인 '{name}' 을 만들지 못함")));
                }
                if start_time.elapsed().as_secs_f64() > self.config.wait_sec {
                    return Err(store_error(format!("MongoDB 검색 색인 '{name}' 이 {:.0}초 안에 준비되지 않음", self.config.wait_sec)));
                }
                std::thread::sleep(Duration::from_millis(300));
            }
        }
        Ok(())
    }

    fn rows(&self, collection: &Collection<Doc>, pipeline: Vec<Doc>) -> Result<Vec<Doc>> {
        Ok(collection.aggregate(pipeline).run()?.collect::<std::result::Result<Vec<Doc>, Error>>()?)
    }

    fn count(&self, collection: &Collection<Doc>, pipeline: Vec<Doc>, name: &str) -> Result<i64> {
        Ok(self.rows(collection, pipeline)?.first().and_then(|row| number(row, name)).unwrap_or(0))
    }

    fn vector_stage(&self, vector: &[f32], filter: Doc, limit: usize, is_exact: bool) -> Doc {
        let mut stage = doc! {"index": "vector", "path": "vector", "queryVector": vector_binary(vector), "limit": limit as i64, "filter": filter};
        if is_exact {
            stage.insert("exact", true);
        } else {
            stage.insert("numCandidates", (limit * 20).clamp(200, MAX_FETCH) as i64);
        }
        doc! {"$vectorSearch": stage}
    }

    fn vector_rows(&self, collection: &Collection<Doc>, vector: &[f32], filter: &Filter, limit: usize) -> Result<Vec<Doc>> {
        let mut wanted = doc! {"groups": {"$in": filter.scope.groups.to_vec()}, "model": filter.model};
        if let Some(kinds) = filter.scope.kinds {
            wanted.insert("kind", doc! {"$in": kinds.to_vec()});
        }
        if let Some(doc_ids) = filter.scope.doc_ids {
            wanted.insert("doc_id", doc! {"$in": doc_ids.to_vec()});
        }
        if let Some(is_model) = filter.is_model {
            wanted.insert("is_model", is_model);
        }
        let is_exact = self.config.exact || filter.scope.doc_ids.is_some(); // 문서를 정했으면 견줄 것이 적으므로 모두 견줌
        let mut rows = self.rows(collection, vec![
            self.vector_stage(vector, wanted, limit, is_exact),
            doc! {"$set": {"score": {"$meta": "vectorSearchScore"}}},
            doc! {"$unset": ["vector", "terms", "preview"]}])?;
        for row in &mut rows {
            let score = row.get_f64("score").unwrap_or(0.0) * 2.0 - 1.0; // (1 + 코사인) / 2 로 오므로 되돌림
            row.insert("score", score);
        }
        Ok(rows)
    }

    // 문서 기록이 바뀔 때마다 하나씩 커지는 번호 (local 방식이 다시 읽을지 정하는 데 씀). 바꾼 뒤에 올려야 함
    pub fn bump_revision(&self) -> Result<()> {
        self.meta.update_one(doc! {"_id": "revision"}, doc! {"$inc": {"value": 1i64}}).upsert(true).run()?;
        Ok(())
    }

    pub fn revision(&self) -> Result<i64> {
        Ok(self.meta.find_one(doc! {"_id": "revision"}).run()?.and_then(|row| number(&row, "value")).unwrap_or(0))
    }

    // local 방식에서 메모리에 올릴 것 (미리보기는 빼고)
    pub fn load_rows(&self, record: &Record) -> Result<(Vec<ChunkRow>, Vec<MediaRow>)> {
        let one_version = doc! {"doc_id": &record.document.doc_id, "version": record.version};
        let mut chunks = Vec::new();
        for row in self.chunks.find(one_version.clone()).sort(doc! {"no": 1}).run()? {
            let row = row?;
            chunks.push(ChunkRow {
                hit: to_hit(&row), no: number(&row, "no").unwrap_or(0), version: record.version, groups: Vec::new(),
                model: text(&row, "model"), terms: Vec::new(), vector: read_vector(&row),
            });
        }
        let mut media = Vec::new();
        for row in self.media.find(one_version).sort(doc! {"no": 1}).projection(doc! {"preview": 0}).run()? {
            let row = row?;
            media.push(MediaRow {
                media_id: number(&row, "_id").unwrap_or(0), doc_id: text(&row, "doc_id"), version: record.version,
                kind: text(&row, "kind"), groups: Vec::new(), model: text(&row, "model"), has_preview: row.get_bool("has_preview").unwrap_or(false),
                item: MediaItem {
                    page: number(&row, "page"), label: text(&row, "label"), vector: read_vector(&row),
                    preview: Vec::new(),
                    start_ms: number(&row, "start_ms"), end_ms: number(&row, "end_ms"),
                },
            });
        }
        Ok((chunks, media))
    }
}

fn insert_all(collection: &Collection<Doc>, rows: Vec<Doc>) -> Result<()> {
    for part in rows.chunks(INSERT_ROWS) {
        collection.insert_many(part).run()?;
    }
    Ok(())
}

impl Backend for MongoBackend {
    fn describe(&self) -> Value {
        json!({"type": "mongo", "search_mode": self.mode_name(), "database": self.config.database, "source": self.config.source})
    }

    fn source(&self) -> &str {
        &self.config.source
    }

    fn has_delay(&self) -> bool {
        !self.is_local
    }

    // 기한은 서버의 시계로 잰다 => 컴퓨터마다 시계가 달라도 됨
    fn acquire_lock(&self, owner: &str, lease_sec: f64) -> Result<bool> {
        let can_take = doc! {"_id": "lock", "$or": [{"owner": owner}, {"$expr": {"$lt": ["$expires_at", "$$NOW"]}}]};
        let take = vec![doc! {"$set": {"owner": {"$literal": owner}, "expires_at": {"$add": ["$$NOW", (lease_sec * 1000.0) as i64]}}}];
        Ok(self.meta.update_one(can_take, take).run()?.matched_count > 0)
    }

    fn release_lock(&self, owner: &str) {
        let free = doc! {"$set": {"owner": "", "expires_at": mongodb::bson::DateTime::from_millis(0)}};
        let _ = self.meta.update_one(doc! {"_id": "lock", "owner": owner}, free).run(); // 못 풀어도 기한이 지나면 풀림
    }

    fn records(&self, doc_ids: Option<&[String]>) -> Result<Vec<Record>> {
        let wanted = doc_ids.map_or(doc! {}, |doc_ids| doc! {"_id": {"$in": doc_ids.to_vec()}});
        let mut records = Vec::new();
        for row in self.documents.find(wanted).run()? {
            records.push(to_record(&row?));
        }
        Ok(records)
    }

    fn put_record(&self, record: &Record) -> Result<()> {
        let document = &record.document;
        let row = doc! {
            "_id": &document.doc_id, "title": &document.title, "path": &document.path, "format": &document.format, "kind": &document.kind,
            "status": &document.status, "error": document.error.clone(), "content_hash": document.content_hash.clone(),
            "index_hash": document.index_hash.clone(), "chunks": document.chunks, "warnings": document.warnings.to_string(),
            "groups": document.groups.clone(), "indexed_at": document.indexed_at, "source": &document.source, "version": record.version,
            "vector_model": &record.vector_model, "media_model": &record.media_model, "images": record.images};
        self.documents.replace_one(doc! {"_id": &document.doc_id}, row).upsert(true).run()?;
        self.bump_revision()
    }

    fn delete_record(&self, doc_id: &str) -> Result<bool> {
        let is_removed = self.documents.delete_one(doc! {"_id": doc_id}).run()?.deleted_count > 0;
        self.bump_revision()?;
        Ok(is_removed)
    }

    fn mark_writing(&self, doc_id: &str) -> Result<()> {
        let row = doc! {"_id": format!("writing:{doc_id}"), "writing": doc_id};
        self.meta.replace_one(doc! {"_id": format!("writing:{doc_id}")}, row).upsert(true).run()?;
        Ok(())
    }

    fn clear_writing(&self, doc_id: &str) -> Result<()> {
        self.meta.delete_one(doc! {"_id": format!("writing:{doc_id}")}).run()?;
        Ok(())
    }

    fn list_writing(&self) -> Result<Vec<String>> {
        let mut found = Vec::new();
        for row in self.meta.find(doc! {"writing": {"$exists": true}}).run()? {
            found.push(text(&row?, "writing"));
        }
        Ok(found)
    }

    fn add_rows(&self, chunks: &[ChunkRow], media: &[MediaRow]) -> Result<()> {
        insert_all(&self.chunks, chunks.iter().map(|row| {
            let hit = &row.hit;
            doc! {
                "_id": format!("{}:{}", hit.chunk_id, row.version), "chunk_id": &hit.chunk_id, "doc_id": &hit.doc_id, "no": row.no,
                "version": row.version, "title": &hit.title, "path": hit.path.clone(), "section_id": hit.section_id,
                "page_from": hit.page_from, "page_to": hit.page_to, "text": &hit.text, "body_hash": &hit.body_hash, "tokens": hit.tokens,
                "kind": &hit.kind, "start_ms": hit.start_ms, "end_ms": hit.end_ms, "groups": row.groups.clone(), "model": &row.model,
                "terms": row.terms.join(" "), "vector": vector_binary(&row.vector)}
        }).collect())?;
        insert_all(&self.media, media.iter().enumerate().map(|(no, row)| {
            let item = &row.item;
            doc! {
                "_id": row.media_id, "doc_id": &row.doc_id, "no": no as i64, "version": row.version, "kind": &row.kind,
                "is_model": row.kind == MODEL_KIND, "groups": row.groups.clone(), "model": &row.model, "page": item.page, "label": &item.label,
                "start_ms": item.start_ms, "end_ms": item.end_ms, "has_preview": row.has_preview,
                "preview": Binary { subtype: BinarySubtype::Generic, bytes: item.preview.clone() }, "vector": vector_binary(&item.vector)}
        }).collect())
    }

    fn add_text(&self, doc_id: &str, version: i64, markdown: &str) -> Result<()> {
        let parts = super::server::split_text(markdown, TEXT_PART_BYTES);
        insert_all(&self.texts, parts.iter().enumerate().map(|(no, part)| {
            doc! {"_id": format!("{doc_id}:{version}:{no}"), "doc_id": doc_id, "version": version, "no": no as i64, "markdown": *part}
        }).collect())
    }

    fn delete_rows(&self, doc_id: &str, keep_version: Option<i64>) -> Result<()> {
        let mut wanted = doc! {"doc_id": doc_id};
        if let Some(version) = keep_version {
            wanted.insert("version", doc! {"$ne": version});
        }
        for collection in [&self.chunks, &self.media, &self.texts] {
            collection.delete_many(wanted.clone()).run()?;
        }
        Ok(())
    }

    //------------------------------------------------------------------
    // 새로 넣은 줄이 세 검색 색인에 모두 나올 때까지 기다림 (보통 3 ~ 4초)
    //------------------------------------------------------------------
    fn wait_visible(&self, written: &[Written]) -> Result<()> {
        if self.is_local {
            return Ok(());
        }
        let versions: Vec<i64> = written.iter().map(|item| item.record.version).collect();
        let chunks: usize = written.iter().map(|item| item.record.document.chunks as usize).sum();
        let vectors: usize = written.iter().map(|item| item.vectors).sum();
        let media_vectors: usize = written.iter().map(|item| item.media_vectors).sum();
        let count_vectors = |collection: &Collection<Doc>, dim: usize, wanted: usize| -> Result<bool> {
            let limit = wanted.min(MAX_FETCH);
            let any_vector = vec![1.0; dim];
            let found = self.count(collection, vec![self.vector_stage(&any_vector, doc! {"version": {"$in": versions.clone()}}, limit, true),
                                                    doc! {"$count": "count"}], "count")?;
            Ok(found as usize >= limit)
        };
        let has_text = || -> Result<bool> {
            let rows = self.rows(&self.chunks, vec![doc! {"$searchMeta": {
                "index": "text", "count": {"type": "total"}, "in": {"path": "version", "value": versions.clone()}}}])?;
            let total = rows.first().and_then(|row| row.get_document("count").ok()).and_then(|count| number(count, "total")).unwrap_or(0);
            Ok(total as usize >= chunks)
        };
        let media_dim = written.iter().find(|item| item.media_vectors > 0).map(|_| self.media_dim()).transpose()?.unwrap_or(0);
        let start_time = Instant::now();
        let (mut is_text_done, mut is_vector_done, mut is_media_done) = (chunks == 0, vectors == 0, media_vectors == 0);
        loop {
            is_text_done = is_text_done || has_text()?;
            is_vector_done = is_vector_done || count_vectors(&self.chunks, self.dim, vectors)?;
            is_media_done = is_media_done || count_vectors(&self.media, media_dim, media_vectors)?;
            if is_text_done && is_vector_done && is_media_done {
                return Ok(());
            }
            if start_time.elapsed().as_secs_f64() > self.config.wait_sec {
                return Err(store_error(format!("새로 넣은 문서가 {:.0}초 안에 MongoDB 검색에 나오지 않음", self.config.wait_sec)));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    fn chunks_of(&self, doc_id: &str, version: i64, section_id: Option<i64>, page: Option<i64>) -> Result<Vec<Hit>> {
        let mut wanted = doc! {"doc_id": doc_id, "version": version};
        if let Some(section_id) = section_id {
            wanted.insert("section_id", section_id);
        }
        if let Some(page) = page {
            wanted.insert("page_from", doc! {"$lte": page});
            wanted.insert("page_to", doc! {"$gte": page});
        }
        let mut hits = Vec::new();
        for row in self.chunks.find(wanted).sort(doc! {"no": 1}).projection(doc! {"vector": 0, "terms": 0}).run()? {
            hits.push(to_hit(&row?));
        }
        Ok(hits)
    }

    fn chunks_by_id(&self, chunk_ids: &[String]) -> Result<Vec<Found<Hit>>> {
        let mut hits = Vec::new();
        for row in self.chunks.find(doc! {"chunk_id": {"$in": chunk_ids.to_vec()}}).projection(doc! {"vector": 0, "terms": 0}).run()? {
            let row = row?;
            hits.push(found(&row, to_hit(&row)));
        }
        Ok(hits)
    }

    fn text_of(&self, doc_id: &str, version: i64) -> Result<String> {
        let mut whole = String::new();
        for row in self.texts.find(doc! {"doc_id": doc_id, "version": version}).sort(doc! {"no": 1}).run()? {
            whole.push_str(row?.get_str("markdown").unwrap_or_default());
        }
        Ok(whole)
    }

    fn preview_of(&self, media_id: i64) -> Result<Option<Found<Vec<u8>>>> {
        let row = self.media.find_one(doc! {"_id": media_id}).projection(doc! {"vector": 0}).run()?;
        Ok(row.map(|row| found(&row, row.get_binary_generic("preview").cloned().unwrap_or_default())))
    }

    fn chunk_count(&self) -> Result<i64> {
        self.count(&self.documents, vec![doc! {"$group": {"_id": null, "total": {"$sum": "$chunks"}}}], "total")
    }

    fn media_count(&self) -> Result<i64> {
        self.count(&self.documents, vec![doc! {"$group": {"_id": null, "total": {"$sum": "$images"}}}], "total")
    }

    fn find_text(&self, terms: &[String], filter: &Filter, limit: usize) -> Result<Vec<Found<Hit>>> {
        let mut filters = vec![doc! {"in": {"path": "groups", "value": filter.scope.groups.to_vec()}}];
        if let Some(kinds) = filter.scope.kinds {
            filters.push(doc! {"in": {"path": "kind", "value": kinds.to_vec()}});
        }
        if let Some(doc_ids) = filter.scope.doc_ids {
            filters.push(doc! {"in": {"path": "doc_id", "value": doc_ids.to_vec()}});
        }
        let rows = self.rows(&self.chunks, vec![
            doc! {"$search": {"index": "text", "compound": {
                "should": [{"text": {"query": terms.join(" "), "path": "terms"}}], "minimumShouldMatch": 1, "filter": filters}}},
            doc! {"$limit": limit as i64},
            doc! {"$set": {"score": {"$meta": "searchScore"}}},
            doc! {"$unset": ["vector", "terms"]}])?;
        Ok(rows.iter().map(|row| found(row, to_hit(row))).collect())
    }

    fn find_vector(&self, vector: &[f32], filter: &Filter, limit: usize) -> Result<Vec<Found<Hit>>> {
        Ok(self.vector_rows(&self.chunks, vector, filter, limit)?.iter().map(|row| found(row, to_hit(row))).collect())
    }

    fn find_media(&self, vector: &[f32], filter: &Filter, limit: usize) -> Result<Vec<Found<FoundMedia>>> {
        let rows = self.vector_rows(&self.media, vector, filter, limit)?;
        Ok(rows.iter().map(|row| found(row, FoundMedia {
            media_id: number(row, "_id").unwrap_or(0), page: number(row, "page"), label: text(row, "label"),
            start_ms: number(row, "start_ms"), end_ms: number(row, "end_ms"), has_preview: row.get_bool("has_preview").unwrap_or(false),
        })).collect())
    }

    fn count_models(&self, filter: &Filter, is_media: bool) -> Result<(usize, usize)> {
        let (count_name, model_name) = if is_media { ("images", "media_model") } else { ("chunks", "vector_model") };
        let mut wanted = doc! {"groups": {"$in": filter.scope.groups.to_vec()}, count_name: {"$gt": 0}};
        if let Some(kinds) = filter.scope.kinds {
            wanted.insert("kind", doc! {"$in": kinds.to_vec()});
        }
        if let Some(doc_ids) = filter.scope.doc_ids {
            wanted.insert("_id", doc! {"$in": doc_ids.to_vec()});
        }
        let total = self.documents.count_documents(wanted.clone()).run()?;
        wanted.insert(model_name, doc! {"$ne": filter.model});
        let others = self.documents.count_documents(wanted).run()?;
        Ok((total as usize, others as usize))
    }
}

// 검색 색인 정의에 문서 번호로 거르는 칸이 있는지 (전문 색인은 mappings.fields, 벡터 색인은 fields 목록)
fn has_doc_filter(definition: Option<&Doc>) -> bool {
    let Some(definition) = definition else { return false };
    if let Ok(mappings) = definition.get_document("mappings") {
        return mappings.get_document("fields").is_ok_and(|fields| fields.contains_key("doc_id"));
    }
    definition.get_array("fields").is_ok_and(|fields| {
        fields.iter().filter_map(Bson::as_document).any(|field| text(field, "path") == "doc_id")
    })
}

// 지금 정의로 찾을 수 있는지 => 정의를 고친 뒤에는 새로 만드는 동안 옛 정의로 답하므로 queryable 만 보면 안 됨
fn is_ready(index: &Doc) -> bool {
    let is_queryable = index.get_bool("queryable").unwrap_or(false);
    is_queryable && text(index, "status") == "READY" && has_doc_filter(index.get_document("latestDefinition").ok())
}

impl MongoBackend {
    fn media_dim(&self) -> Result<usize> {
        let mark = self.meta.find_one(doc! {"_id": "meta"}).run()?.unwrap_or_default();
        Ok(number(&mark, "media_dim").unwrap_or(0) as usize)
    }
}
