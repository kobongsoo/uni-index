//----------------------------------------------------------------------
// 검색 기능이 없는 MongoDB — 저장은 MongoDB 에, 찾기는 이 컴퓨터의 메모리에서
// - 메모리 안에 SQLite 를 열어 조각 · 벡터를 올리고 SQLite 저장소와 똑같은 코드로 찾는다 (디스크에는 남지 않음)
// - 찾기 전에 바뀐 번호(revision)를 보고, 달라졌으면 바뀐 문서만 다시 읽는다 => 다른 컴퓨터가 색인한 것도 바로 보임
// - 프로그램마다 색인 전체를 메모리에 올리므로 작은 규모에만. 상한은 store.local_max_chunks
//----------------------------------------------------------------------
use std::collections::HashMap;
use std::sync::{PoisonError, RwLock, RwLockReadGuard};

use serde_json::Value;

use super::mongo::MongoBackend;
use super::server::{store_error, Backend, Record, ServerStore};
use super::{Chunk, Document, Hit, MediaFound, MediaItem, SqliteStore, Store};
use crate::error::Result;

struct Loaded {
    memory: SqliteStore,
    revision: i64, // 이 번호까지 반영함 (-1 = 아직 안 읽음)
    versions: HashMap<String, i64>,
}

pub struct LocalStore {
    server: ServerStore<MongoBackend>,
    max_chunks: i64,
    loaded: RwLock<Loaded>,
}

impl LocalStore {
    pub fn new(server: ServerStore<MongoBackend>, max_chunks: i64, dim: usize, vector_model: &str) -> Result<LocalStore> {
        let memory = SqliteStore::open_memory(dim, vector_model)?;
        Ok(LocalStore { server, max_chunks, loaded: RwLock::new(Loaded { memory, revision: -1, versions: HashMap::new() }) })
    }

    // 메모리를 MongoDB 와 맞춘 뒤 돌려줌
    fn synced(&self) -> Result<RwLockReadGuard<'_, Loaded>> {
        let revision = self.server.backend.revision()?; // 문서 기록보다 먼저 읽어야 그 사이 바뀐 것을 놓치지 않음
        {
            let loaded = self.loaded.read().unwrap_or_else(PoisonError::into_inner);
            if loaded.revision == revision {
                return Ok(loaded);
            }
        }
        {
            let mut loaded = self.loaded.write().unwrap_or_else(PoisonError::into_inner);
            if loaded.revision != revision && self.load_changes(&mut loaded)? {
                loaded.revision = revision;
            }
        }
        Ok(self.loaded.read().unwrap_or_else(PoisonError::into_inner))
    }

    // -out: 모두 맞췄으면 true. 읽는 사이 판이 바뀐 문서가 있으면 false (다음에 다시)
    fn load_changes(&self, loaded: &mut Loaded) -> Result<bool> {
        let mut records = self.server.backend.records(None)?;
        let total: i64 = records.iter().map(|record| record.document.chunks).sum();
        if total > self.max_chunks {
            return Err(store_error(format!("조각이 {total}개라 메모리에서 찾는 상한({})을 넘음. 검색 기능이 있는 서버를 쓰거나 store.local_max_chunks 를 늘릴 것", self.max_chunks)));
        }
        records.sort_by_key(|record| record.version); // 색인한 순서 => 점수가 같을 때의 순서가 SQLite 와 같음
        let live: HashMap<&str, i64> = records.iter().map(|record| (record.document.doc_id.as_str(), record.version)).collect();
        let removed: Vec<String> = loaded.versions.keys().filter(|doc_id| !live.contains_key(doc_id.as_str())).cloned().collect();
        for doc_id in removed {
            loaded.memory.remove_document(&doc_id)?;
            loaded.versions.remove(&doc_id);
        }
        let mut is_complete = true;
        for record in &records {
            let doc_id = &record.document.doc_id;
            if record.version == 0 || loaded.versions.get(doc_id) == Some(&record.version) {
                continue;
            }
            if self.load_document(&loaded.memory, record)? {
                loaded.versions.insert(doc_id.clone(), record.version);
            } else {
                is_complete = false;
            }
        }
        loaded.memory.forget_removed_vectors()?;
        Ok(is_complete)
    }

    fn load_document(&self, memory: &SqliteStore, record: &Record) -> Result<bool> {
        let (rows, media) = self.server.backend.load_rows(record)?;
        if rows.len() as i64 != record.document.chunks || media.len() as i64 != record.images {
            return Ok(false);
        }
        let mut chunks = Vec::with_capacity(rows.len());
        let mut vectors = Vec::with_capacity(rows.len());
        for row in rows {
            let hit = row.hit;
            chunks.push(Chunk {
                no: row.no, text: hit.text, path: Some(hit.path), section_id: hit.section_id, page_from: hit.page_from, page_to: hit.page_to,
                tokens: Some(hit.tokens), body_hash: Some(hit.body_hash), start_ms: hit.start_ms, end_ms: hit.end_ms,
            });
            vectors.push(row.vector);
        }
        // 미리보기는 메모리에 올리지 않음 => 그 자리에 MongoDB 의 그림 번호를 넣어 두고 찾은 뒤 바꿔 줌
        let items: Vec<MediaItem> = media.into_iter().map(|row| MediaItem { preview: marker(row.media_id, row.has_preview), ..row.item }).collect();
        memory.write_document(&record.document, &chunks, &vectors, "", &record.vector_model, &record.media_model, &items)?;
        Ok(true)
    }
}

// 그림 번호 8바이트 + 미리보기가 있는지
fn marker(media_id: i64, has_preview: bool) -> Vec<u8> {
    let mut bytes = media_id.to_le_bytes().to_vec();
    bytes.push(has_preview as u8);
    bytes
}

impl Store for LocalStore {
    fn describe(&self) -> Value {
        self.server.describe()
    }
    fn source(&self) -> &str {
        self.server.source()
    }
    fn acquire_lock(&self, owner: &str, lease_sec: f64) -> Result<bool> {
        self.server.acquire_lock(owner, lease_sec)
    }
    fn release_lock(&self, owner: &str) {
        self.server.release_lock(owner)
    }
    fn begin_index(&self) -> Result<()> {
        self.server.begin_index()?;
        self.server.backend.bump_revision() // 앞 색인이 번호를 올리기 직전에 꺼졌을 수 있음
    }
    fn replace_document(&self, document: &Document, chunks: &[Chunk], vectors: &[Vec<f32>], markdown: &str,
                        media_model: &str, media: &[MediaItem]) -> Result<()> {
        self.server.replace_document(document, chunks, vectors, markdown, media_model, media)
    }
    fn flush(&self) -> Result<()> {
        self.server.flush()
    }
    fn mark_failed(&self, doc_id: &str, title: &str, path: &str, reason: &str) -> Result<()> {
        self.server.mark_failed(doc_id, title, path, reason)
    }
    fn remove_document(&self, doc_id: &str) -> Result<bool> {
        self.server.remove_document(doc_id)
    }
    fn list_documents(&self) -> Result<Vec<Document>> {
        self.server.list_documents()
    }
    fn get_document(&self, doc_id: &str) -> Result<Option<Document>> {
        self.server.get_document(doc_id)
    }
    fn get_markdown(&self, doc_id: &str) -> Result<String> {
        self.server.get_markdown(doc_id)
    }
    fn chunk_count(&self) -> Result<i64> {
        self.server.chunk_count()
    }
    fn media_count(&self) -> Result<i64> {
        self.server.media_count()
    }
    fn get_chunks(&self, doc_id: &str, section_id: Option<i64>, page: Option<i64>) -> Result<Vec<Hit>> {
        self.server.get_chunks(doc_id, section_id, page)
    }
    fn get_hits(&self, chunk_ids: &[String]) -> Result<Vec<Hit>> {
        self.server.get_hits(chunk_ids)
    }
    fn get_preview(&self, media_id: i64, groups: &[String]) -> Result<Option<Vec<u8>>> {
        self.server.get_preview(media_id, groups)
    }

    fn search(&self, question: &str, vector: Option<&[f32]>, groups: &[String], kinds: Option<&[String]>,
              limit: usize) -> Result<(Vec<Hit>, Vec<Hit>, bool)> {
        self.synced()?.memory.search(question, vector, groups, kinds, limit)
    }

    fn search_media(&self, questions: &[Vec<f32>], model: &str, groups: &[String], kinds: Option<&[String]>,
                    limit: usize) -> Result<MediaFound> {
        let loaded = self.synced()?;
        let mut found = loaded.memory.search_media(questions, model, groups, kinds, limit)?;
        for hit in found.hits.iter_mut().chain(&mut found.model_hits) {
            let bytes = loaded.memory.get_preview(hit.media_id, groups)?.unwrap_or_default();
            let number: [u8; 8] = bytes.get(..8).and_then(|part| part.try_into().ok()).ok_or_else(|| store_error("메모리의 그림 번호가 없음"))?;
            hit.media_id = i64::from_le_bytes(number);
            hit.has_preview = bytes.get(8) == Some(&1);
        }
        Ok(found)
    }
}
