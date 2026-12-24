//----------------------------------------------------------------------
// Qdrant — '이름_docs' · '이름_chunks' · '이름_media' 컬렉션 셋을 씀 (HTTP API)
// - docs   : 문서 기록 · 원문 · 색인 잠금 · 쓰는 중 표시 (벡터 없이. 무엇인지는 payload 의 t)
// - chunks : 조각 + 글 벡터(dense) + 두 글자 조각의 희소 벡터(terms)      - media : 그림 벡터 + 미리보기
// - 전문 검색 : 희소 벡터의 값 = BM25 의 낱말 빈도 부분, 드문 정도(IDF)는 서버가 곱함
// - 컬렉션마다 '우리가 만듦' 표시가 있다. 같은 이름인데 표시가 없으면 열지 않는다
//----------------------------------------------------------------------
use std::collections::BTreeMap;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Map, Value};

use super::server::{number_of, split_text, store_error, Backend, ChunkRow, Filter, Found, FoundMedia, MediaRow, Record, Written, MODEL_KIND};
use super::{now, Document, Hit};
use crate::config::QdrantConfig;
use crate::error::{Result, UniError};

const MADE_BY: &str = "uni_index";
const SCHEMA_VERSION: i64 = 1;
const BATCH_BYTES: usize = 8_000_000; // 요청 하나의 크기 (서버의 기본 상한은 32MB)
const TEXT_PART_BYTES: usize = 4_000_000;
const PAGE_ROWS: usize = 1000;
const SEARCH_WIDTH: usize = 256; // 근사 검색이 살펴보는 폭 (기본 128 보다 넓게)
// BM25 => 평균 길이는 색인할 때 알 수 없어 정해 둠 (1단계 문서 54개의 조각은 평균 119 ~ 162)
const K1: f64 = 1.2;
const B: f64 = 0.75;
const AVERAGE_TERMS: f64 = 140.0;

pub struct QdrantBackend {
    config: QdrantConfig,
    agent: ureq::Agent,
    url: String,
    api_key: String,
    media_dim: Option<usize>,
}

enum Answer {
    Found(Value, f64), // 결과, 서버의 시각 (초)
    Missing,
    Conflict, // 이미 있음
}

fn point_id(text: &str) -> u64 {
    number_of(text, 64)
}

fn text(row: &Value, name: &str) -> String {
    row[name].as_str().unwrap_or_default().to_string()
}
fn texts(row: &Value, name: &str) -> Vec<String> {
    row[name].as_array().map(Vec::as_slice).unwrap_or_default().iter().filter_map(|value| value.as_str().map(String::from)).collect()
}
fn equals(key: &str, value: impl Into<Value>) -> Value {
    json!({"key": key, "match": {"value": value.into()}})
}
fn any_of(key: &str, values: &[String]) -> Value {
    json!({"key": key, "match": {"any": values}})
}

fn to_hit(row: &Value) -> Hit {
    Hit {
        chunk_id: text(row, "chunk_id"), doc_id: text(row, "doc_id"), title: text(row, "title"), path: texts(row, "path"),
        section_id: row["section_id"].as_i64(), page_from: row["page_from"].as_i64(), page_to: row["page_to"].as_i64(),
        text: text(row, "text"), body_hash: text(row, "body_hash"), tokens: row["tokens"].as_i64().unwrap_or(0),
        kind: text(row, "kind"), start_ms: row["start_ms"].as_i64(), end_ms: row["end_ms"].as_i64(), score: 0.0,
    }
}

fn found<T>(point: &Value, item: T) -> Found<T> {
    let row = &point["payload"];
    Found { doc_id: text(row, "doc_id"), version: row["version"].as_i64().unwrap_or(0), score: point["score"].as_f64().unwrap_or(0.0), item }
}

fn to_record(row: &Value) -> Record {
    Record {
        document: serde_json::from_value::<Document>(row["document"].clone()).unwrap_or_default(),
        version: row["version"].as_i64().unwrap_or(0), vector_model: text(row, "vector_model"),
        media_model: text(row, "media_model"), images: row["images"].as_i64().unwrap_or(0),
    }
}

// 두 글자 조각들 → 희소 벡터. 값은 많이 나올수록 크지만 갈수록 덜 커지고, 긴 조각일수록 작아짐
fn sparse_vector(terms: &[String]) -> Value {
    let mut counts: BTreeMap<u32, f64> = BTreeMap::new();
    for term in terms {
        *counts.entry(number_of(term, 32) as u32).or_default() += 1.0;
    }
    let length_part = K1 * (1.0 - B + B * terms.len() as f64 / AVERAGE_TERMS);
    let indices: Vec<u32> = counts.keys().copied().collect();
    let values: Vec<f64> = counts.values().map(|count| count * (K1 + 1.0) / (count + length_part)).collect();
    json!({"indices": indices, "values": values})
}

// 'Thu, 24 Dec 2026 05:21:00 GMT' → 1970년부터의 초
fn read_http_date(date: &str) -> Option<f64> {
    let parts: Vec<&str> = date.split([' ', ':']).filter(|part| !part.is_empty()).collect();
    let [_, day, month, year, hour, minute, second, "GMT"] = parts[..] else { return None };
    let month = 1 + ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"].iter().position(|name| *name == month)? as i64;
    let (year, day): (i64, i64) = (year.parse().ok()?, day.parse().ok()?);
    // 3월을 한 해의 시작으로 보면 2월 29일이 맨 끝에 와 셈이 쉬움
    let (year, month) = if month <= 2 { (year - 1, month + 9) } else { (year, month - 3) };
    let days = 365 * year + year / 4 - year / 100 + year / 400 + (153 * month + 2) / 5 + day - 1 - 719_468;
    let (hour, minute, second): (i64, i64, i64) = (hour.parse().ok()?, minute.parse().ok()?, second.parse().ok()?);
    Some((days * 86_400 + hour * 3600 + minute * 60 + second) as f64)
}

impl QdrantBackend {
    //------------------------------------------------------------------
    // 열기 => 다른 컴퓨터인데 암호화가 없으면 거절 (allow_insecure 를 직접 적은 때만 허락)
    // -in : dim = 글 벡터 차원,  media_dim = 매체 벡터 차원 (매체를 안 쓰면 None => 매체 컬렉션을 만들지 않음)
    //------------------------------------------------------------------
    pub fn open(config: &QdrantConfig, dim: usize, media_dim: Option<usize>) -> Result<QdrantBackend> {
        let (scheme, rest) = config.url.split_once("://").unwrap_or_default();
        let address = rest.split('/').next().unwrap_or_default();
        if !["http", "https"].contains(&scheme) || address.is_empty() || address.contains('@') {
            return Err(UniError::invalid("store.url 은 'https://서버:6333' 모양이어야 함 (키는 api_key_env 로)"));
        }
        let host = if address.starts_with('[') { address.split(']').next() } else { address.split(':').next() }.unwrap_or_default();
        if scheme == "http" && !config.allow_insecure && !crate::config::is_loopback(host) {
            return Err(UniError::invalid("다른 컴퓨터의 Qdrant 에 암호화(https) 없이 붙으려면 store.allow_insecure 를 true 로 적어야 함"));
        }
        let api_key = if config.api_key_env.is_empty() { String::new() } else { crate::config::read_secret(&config.api_key_env)? };
        let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs_f64(config.wait_sec)).timeout_connect(Duration::from_secs(10)).redirects(0).build();
        let backend = QdrantBackend { config: config.clone(), agent, url: config.url.trim_end_matches('/').to_string(), api_key, media_dim };

        // 1) 컬렉션 (있으면 우리 것인지 확인, 없으면 만듦)
        let dense = |size: usize| json!({"dense": {"size": size, "distance": "Cosine"}});
        backend.prepare("docs", json!({"vectors": {}}), None, &[("t", "keyword"), ("doc_id", "keyword"), ("groups", "keyword"), ("kind", "keyword"),
            ("vector_model", "keyword"), ("media_model", "keyword"), ("version", "integer"), ("chunks", "integer"), ("images", "integer")])?;
        backend.prepare("chunks", json!({"vectors": dense(dim), "sparse_vectors": {"terms": {"modifier": "idf"}}}), Some(dim),
            &[("doc_id", "keyword"), ("chunk_id", "keyword"), ("groups", "keyword"), ("kind", "keyword"), ("model", "keyword"), ("version", "integer"),
              ("section_id", "integer"), ("page_from", "integer"), ("page_to", "integer")])?;
        if let Some(media_dim) = media_dim {
            backend.prepare("media", json!({"vectors": dense(media_dim)}), Some(media_dim),
                &[("doc_id", "keyword"), ("groups", "keyword"), ("kind", "keyword"), ("model", "keyword"), ("version", "integer"), ("is_model", "bool")])?;
        }

        // 2) 잠금 자리와, 조건부 쓰기가 되는 서버인지 (안 되는 판은 조건을 모른 척하고 써 버려 잠금이 깨짐)
        for name in ["lock", "check"] {
            backend.put_points("docs", vec![json!({"id": point_id(name), "vector": {}, "payload": {"t": name, "owner": "", "expires_at": 0.0}})],
                               json!({"update_mode": "insert_only"}))?;
        }
        backend.put_points("docs", vec![json!({"id": point_id("check"), "vector": {}, "payload": {"t": "check", "owner": "잘못", "expires_at": 0.0}})],
                           json!({"update_mode": "update_only", "update_filter": {"must": [equals("owner", "없는 값")]}}))?;
        if backend.point("docs", point_id("check"))?.0.is_none_or(|row| row["owner"] != "") {
            return Err(store_error("이 Qdrant 는 조건부 쓰기를 지원하지 않아 쓸 수 없음. 새 판으로 올릴 것 (확인한 판 1.21.0)"));
        }
        Ok(backend)
    }

    fn name(&self, kind: &str) -> String {
        format!("{}_{kind}", self.config.collection)
    }

    //------------------------------------------------------------------
    // 요청 하나. 오류 글에는 서버가 준 이유만 (주소 · 키는 넣지 않음)
    // -in : path = '/collections/이름_docs/points?wait=true'
    //------------------------------------------------------------------
    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Answer> {
        let mut request = self.agent.request(method, &format!("{}{path}", self.url));
        if !self.api_key.is_empty() {
            request = request.set("api-key", &self.api_key);
        }
        let answer = match body {
            Some(body) => request.send_json(body),
            None => request.call(),
        };
        match answer {
            Ok(response) if response.status() == 200 => {
                let time = response.header("date").and_then(read_http_date).unwrap_or_else(now);
                let mut value: Value = response.into_json().map_err(|e| store_error(format!("Qdrant 응답을 읽지 못함: {e}")))?;
                Ok(Answer::Found(value["result"].take(), time))
            }
            Ok(response) => Err(store_error(format!("Qdrant 응답 {}", response.status()))),
            Err(ureq::Error::Status(404, _)) => Ok(Answer::Missing),
            Err(ureq::Error::Status(409, _)) => Ok(Answer::Conflict),
            Err(ureq::Error::Status(code, response)) => {
                let reason: String = response.into_string().unwrap_or_default().chars().take(300).collect();
                Err(store_error(format!("Qdrant 응답 {code}: {reason}")))
            }
            Err(ureq::Error::Transport(error)) => {
                Err(store_error(format!("Qdrant 에 연결할 수 없음: {} {}", error.kind(), error.message().unwrap_or_default())))
            }
        }
    }

    fn post(&self, kind: &str, action: &str, body: &Value) -> Result<Value> {
        match self.call("POST", &format!("/collections/{}/points{action}", self.name(kind)), Some(body))? {
            Answer::Found(value, _) => Ok(value),
            _ => Err(store_error(format!("Qdrant 컬렉션이 없음: '{}'", self.name(kind)))),
        }
    }

    fn put_points(&self, kind: &str, points: Vec<Value>, options: Value) -> Result<()> {
        let mut body = options;
        body["points"] = json!(points);
        match self.call("PUT", &format!("/collections/{}/points?wait=true&ordering=strong", self.name(kind)), Some(&body))? {
            Answer::Found(..) => Ok(()),
            _ => Err(store_error(format!("Qdrant 컬렉션이 없음: '{}'", self.name(kind)))),
        }
    }

    // 점 하나의 payload 와 서버의 시각 (여러 대로 된 서버에서도 방금 쓴 것이 보이게 다수에게 물음)
    fn point(&self, kind: &str, id: u64) -> Result<(Option<Value>, f64)> {
        match self.call("GET", &format!("/collections/{}/points/{id}?consistency=majority", self.name(kind)), None)? {
            Answer::Found(mut value, time) => Ok((Some(value["payload"].take()), time)),
            _ => Ok((None, now())),
        }
    }

    // 컬렉션 하나 준비.  fields = 거를 때 쓰는 칸들의 색인
    fn prepare(&self, kind: &str, mut settings: Value, dim: Option<usize>, fields: &[(&str, &str)]) -> Result<()> {
        let name = self.name(kind);
        let path = format!("/collections/{name}");
        let mut info = self.call("GET", &path, None)?;
        if !matches!(info, Answer::Found(..)) {
            settings["metadata"] = json!({"made_by": MADE_BY, "schema": SCHEMA_VERSION});
            self.call("PUT", &path, Some(&settings))?; // Conflict = 동시에 연 다른 프로그램이 먼저 만듦
            info = self.call("GET", &path, None)?;
        }
        let Answer::Found(info, _) = info else { return Err(store_error(format!("Qdrant 컬렉션을 만들지 못함: '{name}'"))) };
        let config = &info["config"];
        if config["metadata"]["made_by"] != MADE_BY {
            return Err(store_error(format!("Qdrant 컬렉션 '{name}' 은 UNI-INDEX 가 만든 것이 아니라 열지 않음. 다른 이름을 적을 것")));
        }
        if config["metadata"]["schema"] != SCHEMA_VERSION {
            return Err(store_error("저장 모양의 판이 이 라이브러리와 다름"));
        }
        let stored_dim = config["params"]["vectors"]["dense"]["size"].as_u64();
        if dim.is_some_and(|dim| stored_dim != Some(dim as u64)) {
            return Err(store_error(format!("임베딩 차원이 저장된 것({})과 다름. 새 이름으로 다시 색인할 것", stored_dim.unwrap_or(0))));
        }
        for (field, schema) in fields {
            if info["payload_schema"][field].is_null() {
                self.call("PUT", &format!("{path}/index?wait=true"), Some(&json!({"field_name": field, "field_schema": schema})))?;
            }
        }
        Ok(())
    }

    // 크기를 보며 나누어 넣기
    fn put_many(&self, kind: &str, points: impl Iterator<Item = Value>) -> Result<()> {
        let (mut batch, mut size) = (Vec::new(), 0);
        for point in points {
            let point_size = point.to_string().len();
            if size + point_size > BATCH_BYTES && !batch.is_empty() {
                self.put_points(kind, std::mem::take(&mut batch), json!({}))?;
                size = 0;
            }
            size += point_size;
            batch.push(point);
        }
        if batch.is_empty() { Ok(()) } else { self.put_points(kind, batch, json!({})) }
    }

    // 조건에 맞는 모든 점의 payload
    fn scroll(&self, kind: &str, filter: Value) -> Result<Vec<Value>> {
        let mut rows = Vec::new();
        let mut offset = Value::Null;
        loop {
            let body = json!({"filter": filter, "limit": PAGE_ROWS, "with_payload": true, "with_vector": false, "offset": offset});
            let mut page = self.post(kind, "/scroll?consistency=majority", &body)?;
            for point in page["points"].as_array_mut().into_iter().flatten() {
                rows.push(point["payload"].take());
            }
            offset = page["next_page_offset"].take();
            if offset.is_null() {
                return Ok(rows);
            }
        }
    }

    fn delete(&self, kind: &str, filter: Value) -> Result<()> {
        self.post(kind, "/delete?wait=true&ordering=strong", &json!({"filter": filter})).map(|_| ())
    }

    fn count(&self, filter: &Value) -> Result<usize> {
        Ok(self.post("docs", "/count", &json!({"filter": filter, "exact": true}))?["count"].as_u64().unwrap_or(0) as usize)
    }

    fn query(&self, kind: &str, using: &str, query: Value, filter: &Filter, limit: usize) -> Result<Vec<Value>> {
        let mut must = vec![any_of("groups", filter.scope.groups)];
        if let Some(kinds) = filter.scope.kinds {
            must.push(any_of("kind", kinds));
        }
        if let Some(doc_ids) = filter.scope.doc_ids {
            must.push(any_of("doc_id", doc_ids));
        }
        if !filter.model.is_empty() {
            must.push(equals("model", filter.model));
        }
        if let Some(is_model) = filter.is_model {
            must.push(equals("is_model", is_model));
        }
        let mut body = json!({"query": query, "using": using, "filter": {"must": must}, "limit": limit, "with_payload": {"exclude": ["preview"]}});
        if using == "dense" {
            body["params"] = json!({"exact": self.config.exact || filter.scope.doc_ids.is_some(), "hnsw_ef": SEARCH_WIDTH.max(limit)});
        }
        match self.post(kind, "/query", &body)?["points"].take() {
            Value::Array(points) => Ok(points),
            _ => Err(store_error("Qdrant 응답 모양이 다름")),
        }
    }
}

impl Backend for QdrantBackend {
    fn describe(&self) -> Value {
        json!({"type": "qdrant", "search_mode": "server", "collection": self.config.collection, "source": self.config.source})
    }

    fn source(&self) -> &str {
        &self.config.source
    }

    fn has_delay(&self) -> bool {
        false // wait=true 로 쓰면 바로 찾을 수 있음
    }

    // 기한은 서버의 시계로 잰다. 응답이 조건에 맞았는지 알려 주지 않으므로 다시 읽어 확인함
    fn acquire_lock(&self, owner: &str, lease_sec: f64) -> Result<bool> {
        let id = point_id("lock");
        let (_, time) = self.point("docs", id)?;
        let is_free = json!({"should": [equals("owner", owner), {"key": "expires_at", "range": {"lt": time}}]});
        self.put_points("docs", vec![json!({"id": id, "vector": {}, "payload": {"t": "lock", "owner": owner, "expires_at": time + lease_sec}})],
                        json!({"update_mode": "update_only", "update_filter": is_free}))?;
        Ok(self.point("docs", id)?.0.is_some_and(|row| row["owner"] == owner))
    }

    fn release_lock(&self, owner: &str) {
        let free = json!({"id": point_id("lock"), "vector": {}, "payload": {"t": "lock", "owner": "", "expires_at": 0.0}});
        let options = json!({"update_mode": "update_only", "update_filter": {"must": [equals("owner", owner)]}});
        let _ = self.put_points("docs", vec![free], options); // 못 풀어도 기한이 지나면 풀림
    }

    fn records(&self, doc_ids: Option<&[String]>) -> Result<Vec<Record>> {
        let Some(doc_ids) = doc_ids else {
            return Ok(self.scroll("docs", json!({"must": [equals("t", "document")]}))?.iter().map(to_record).collect());
        };
        let ids: Vec<u64> = doc_ids.iter().map(|doc_id| point_id(&format!("document:{doc_id}"))).collect();
        let found = self.post("docs", "?consistency=majority", &json!({"ids": ids, "with_payload": true}))?;
        Ok(found.as_array().map(Vec::as_slice).unwrap_or_default().iter().map(|point| to_record(&point["payload"])).collect())
    }

    fn put_record(&self, record: &Record) -> Result<()> {
        let document = &record.document;
        let payload = json!({
            "t": "document", "doc_id": document.doc_id, "document": document, "groups": document.groups, "kind": document.kind,
            "chunks": document.chunks, "version": record.version, "vector_model": record.vector_model, "media_model": record.media_model,
            "images": record.images});
        self.put_points("docs", vec![json!({"id": point_id(&format!("document:{}", document.doc_id)), "vector": {}, "payload": payload})], json!({}))
    }

    fn delete_record(&self, doc_id: &str) -> Result<bool> {
        let id = point_id(&format!("document:{doc_id}"));
        let has_it = self.point("docs", id)?.0.is_some();
        self.post("docs", "/delete?wait=true&ordering=strong", &json!({"points": [id]}))?;
        Ok(has_it)
    }

    fn mark_writing(&self, doc_id: &str) -> Result<()> {
        let payload = json!({"t": "writing", "doc_id": doc_id});
        self.put_points("docs", vec![json!({"id": point_id(&format!("writing:{doc_id}")), "vector": {}, "payload": payload})], json!({}))
    }

    fn clear_writing(&self, doc_id: &str) -> Result<()> {
        let id = point_id(&format!("writing:{doc_id}"));
        self.post("docs", "/delete?wait=true&ordering=strong", &json!({"points": [id]})).map(|_| ())
    }

    fn list_writing(&self) -> Result<Vec<String>> {
        Ok(self.scroll("docs", json!({"must": [equals("t", "writing")]}))?.iter().map(|row| text(row, "doc_id")).collect())
    }

    fn add_rows(&self, chunks: &[ChunkRow], media: &[MediaRow]) -> Result<()> {
        self.put_many("chunks", chunks.iter().map(|row| {
            let hit = &row.hit;
            let mut vector = json!({"dense": row.vector});
            if !row.terms.is_empty() {
                vector["terms"] = sparse_vector(&row.terms);
            }
            json!({"id": point_id(&format!("{}:{}", hit.chunk_id, row.version)), "vector": vector, "payload": {
                "chunk_id": hit.chunk_id, "doc_id": hit.doc_id, "no": row.no, "version": row.version, "title": hit.title, "path": hit.path,
                "section_id": hit.section_id, "page_from": hit.page_from, "page_to": hit.page_to, "text": hit.text, "body_hash": hit.body_hash,
                "tokens": hit.tokens, "kind": hit.kind, "start_ms": hit.start_ms, "end_ms": hit.end_ms, "groups": row.groups, "model": row.model}})
        }))?;
        self.put_many("media", media.iter().map(|row| {
            let item = &row.item;
            json!({"id": row.media_id, "vector": {"dense": item.vector}, "payload": {
                "media_id": row.media_id, "doc_id": row.doc_id, "version": row.version, "kind": row.kind, "is_model": row.kind == MODEL_KIND,
                "groups": row.groups, "model": row.model, "page": item.page, "label": item.label, "start_ms": item.start_ms, "end_ms": item.end_ms,
                "has_preview": row.has_preview, "preview": STANDARD.encode(&item.preview)}})
        }))
    }

    fn add_text(&self, doc_id: &str, version: i64, markdown: &str) -> Result<()> {
        self.put_many("docs", split_text(markdown, TEXT_PART_BYTES).into_iter().enumerate().map(|(no, part)| {
            json!({"id": point_id(&format!("text:{doc_id}:{version}:{no}")), "vector": {}, "payload": {
                "t": "text", "doc_id": doc_id, "version": version, "no": no, "markdown": part}})
        }))
    }

    fn delete_rows(&self, doc_id: &str, keep_version: Option<i64>) -> Result<()> {
        let kept: Vec<Value> = keep_version.iter().map(|version| equals("version", *version)).collect();
        self.delete("chunks", json!({"must": [equals("doc_id", doc_id)], "must_not": kept}))?;
        self.delete("docs", json!({"must": [equals("doc_id", doc_id), equals("t", "text")], "must_not": kept}))?;
        // 매체를 안 쓰는 설정으로 열어도 앞서 넣은 그림은 지워야 함
        let has_media = self.media_dim.is_some() || matches!(self.call("GET", &format!("/collections/{}", self.name("media")), None)?, Answer::Found(..));
        if has_media {
            self.delete("media", json!({"must": [equals("doc_id", doc_id)], "must_not": kept}))?;
        }
        Ok(())
    }

    fn wait_visible(&self, _written: &[Written]) -> Result<()> {
        Ok(())
    }

    fn chunks_of(&self, doc_id: &str, version: i64, section_id: Option<i64>, page: Option<i64>) -> Result<Vec<Hit>> {
        let mut must = vec![equals("doc_id", doc_id), equals("version", version)];
        if let Some(section_id) = section_id {
            must.push(equals("section_id", section_id));
        }
        if let Some(page) = page {
            must.push(json!({"key": "page_from", "range": {"lte": page}}));
            must.push(json!({"key": "page_to", "range": {"gte": page}}));
        }
        let mut rows = self.scroll("chunks", json!({"must": must}))?;
        rows.sort_by_key(|row| row["no"].as_i64());
        Ok(rows.iter().map(to_hit).collect())
    }

    fn chunks_by_id(&self, chunk_ids: &[String]) -> Result<Vec<Found<Hit>>> {
        let rows = self.scroll("chunks", json!({"must": [any_of("chunk_id", chunk_ids)]}))?;
        Ok(rows.into_iter().map(|row| { let hit = to_hit(&row); found(&json!({"payload": row}), hit) }).collect())
    }

    fn text_of(&self, doc_id: &str, version: i64) -> Result<String> {
        let mut rows = self.scroll("docs", json!({"must": [equals("t", "text"), equals("doc_id", doc_id), equals("version", version)]}))?;
        rows.sort_by_key(|row| row["no"].as_i64());
        Ok(rows.iter().map(|row| row["markdown"].as_str().unwrap_or_default()).collect())
    }

    fn preview_of(&self, media_id: i64) -> Result<Option<Found<Vec<u8>>>> {
        if self.media_dim.is_none() || media_id < 0 {
            return Ok(None);
        }
        let Some(row) = self.point("media", media_id as u64)?.0 else { return Ok(None) };
        let preview = STANDARD.decode(text(&row, "preview")).map_err(|_| store_error("미리보기가 깨짐"))?;
        Ok(Some(found(&json!({"payload": row}), preview)))
    }

    fn chunk_count(&self) -> Result<i64> {
        Ok(self.records(None)?.iter().map(|record| record.document.chunks).sum())
    }

    fn media_count(&self) -> Result<i64> {
        Ok(self.records(None)?.iter().map(|record| record.images).sum())
    }

    fn find_text(&self, terms: &[String], filter: &Filter, limit: usize) -> Result<Vec<Found<Hit>>> {
        let mut numbers: Vec<u32> = terms.iter().map(|term| number_of(term, 32) as u32).collect();
        numbers.sort_unstable();
        numbers.dedup();
        let query = json!({"indices": numbers, "values": vec![1.0; numbers.len()]});
        Ok(self.query("chunks", "terms", query, filter, limit)?.iter().map(|point| found(point, to_hit(&point["payload"]))).collect())
    }

    fn find_vector(&self, vector: &[f32], filter: &Filter, limit: usize) -> Result<Vec<Found<Hit>>> {
        Ok(self.query("chunks", "dense", json!(vector), filter, limit)?.iter().map(|point| found(point, to_hit(&point["payload"]))).collect())
    }

    fn find_media(&self, vector: &[f32], filter: &Filter, limit: usize) -> Result<Vec<Found<FoundMedia>>> {
        Ok(self.query("media", "dense", json!(vector), filter, limit)?.iter().map(|point| {
            let row = &point["payload"];
            found(point, FoundMedia {
                media_id: row["media_id"].as_i64().unwrap_or(0), page: row["page"].as_i64(), label: text(row, "label"),
                start_ms: row["start_ms"].as_i64(), end_ms: row["end_ms"].as_i64(), has_preview: row["has_preview"] == true,
            })
        }).collect())
    }

    fn count_models(&self, filter: &Filter, is_media: bool) -> Result<(usize, usize)> {
        let (count_name, model_name) = if is_media { ("images", "media_model") } else { ("chunks", "vector_model") };
        let mut must = vec![equals("t", "document"), any_of("groups", filter.scope.groups), json!({"key": count_name, "range": {"gt": 0}})];
        if let Some(kinds) = filter.scope.kinds {
            must.push(any_of("kind", kinds));
        }
        if let Some(doc_ids) = filter.scope.doc_ids {
            must.push(any_of("doc_id", doc_ids));
        }
        let mut wanted = Map::from_iter([("must".to_string(), json!(must))]);
        let total = self.count(&Value::Object(wanted.clone()))?;
        wanted.insert("must_not".into(), json!([equals(model_name, filter.model)]));
        Ok((total, self.count(&Value::Object(wanted))?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_server_date() {
        assert_eq!(read_http_date("Thu, 01 Jan 1970 00:00:10 GMT"), Some(10.0));
        assert_eq!(read_http_date("Thu, 24 Dec 2026 05:21:00 GMT"), Some(1_798_089_660.0));
        assert_eq!(read_http_date("Tue, 29 Feb 2028 23:59:59 GMT"), Some(1_835_481_599.0));
        assert_eq!(read_http_date("어제"), None);
    }

    #[test]
    fn repeated_terms_grow_slowly() {
        let one = sparse_vector(&["경조".into()]);
        let three = sparse_vector(&["경조".into(), "경조".into(), "경조".into()]);
        assert_eq!(one["indices"], three["indices"]);
        let (one, three) = (one["values"][0].as_f64().unwrap(), three["values"][0].as_f64().unwrap());
        assert!(one < three && three < one * 3.0 && three < K1 + 1.0);
    }
}
