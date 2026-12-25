//----------------------------------------------------------------------
// 검색 — 질문 벡터 → 벡터 + 전문 → 순위로 합치기 → 리랭크 → 같은 본문 하나만
// - 한쪽 서버가 안 되면 남은 것으로 계속하고 degraded 에 적는다
// - 원문 열기 · 같은 절로 넓히기 · 파일이 색인돼 있는지도 여기 있다
//----------------------------------------------------------------------
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Value};

use crate::engine::{to_value, Engine};
use crate::error::{Result, UniError, E_FILE, E_UNSUPPORTED};
use crate::paths::make_doc_id;
use crate::store::{Hit, MediaHit, Scope};

const NEIGHBOR_WINDOW: usize = 2; // 절이 없는 문서(평문)는 앞뒤 이만큼의 조각까지만 넓힘

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    pub groups: Vec<String>, // 볼 수 있는 값들. 비면 아무것도 나오지 않음
    #[serde(default)]
    pub media_top_k: usize,  // 모습이 질문과 비슷한 그림 · 도면과 3D 를 각각 따로 몇 개 (0 = 안 찾음)
    #[serde(default)]
    pub kinds: Option<Vec<String>>, // ['cad', 'cad3d'] 이면 도면 · 3D 캐드에서만 (없으면 모두)
    #[serde(default)]
    pub doc_ids: Option<Vec<String>>, // 이 문서들 안에서만 (없으면 모두)
    #[serde(default = "default_per_doc")]
    pub media_per_doc: usize, // 문서 하나에서 그림 · 장면을 몇 개까지 (기본 1)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileSearchRequest {
    pub path: String, // 질문으로 쓸 이미지 · 도면 · 동영상 · 녹음 파일
    pub groups: Vec<String>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub kinds: Option<Vec<String>>, // ['cad'] 이면 도면만
}

#[derive(Debug, Serialize)]
pub struct FileSearchResult {
    pub status: &'static str, // ok | degraded | no_media(볼 수 있는 그림 · 도면이 없음)
    pub degraded: Vec<&'static str>,
    pub model_hits: Vec<MediaHit>, // 3D 캐드 (hits 와 따로 top_k 개)
    pub hits: Vec<MediaHit>, // 도면 · 사진 · 장면. 비슷한 순. 비슷한 것이 없어도 가장 가까운 것이 나오므로 '찾았다'는 뜻이 아님
    pub timings_ms: HashMap<&'static str, f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreviewRequest {
    pub media_id: i64,
    pub groups: Vec<String>,
}

fn default_top_k() -> usize { 5 }
fn default_per_doc() -> usize { 1 }

#[derive(Debug, Default, Serialize)]
pub struct SearchResult {
    pub status: &'static str,        // ok | degraded | empty_index
    pub degraded: Vec<&'static str>, // 빠진 기능 embed · rerank · stale_vectors(다시 색인해야 하는 문서 있음) · media
    pub hits: Vec<Hit>,
    pub media_hits: Vec<MediaHit>,   // 글 결과와 섞지 않는다 (섞으면 글 순위가 나빠짐)
    pub model_hits: Vec<MediaHit>,   // 3D 캐드도 따로 (도면 · 사진을 밀어내지 않게)
    pub timings_ms: HashMap<&'static str, f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpandRequest {
    pub chunk_ids: Vec<String>,  // 순위순
    pub groups: Option<Vec<String>>, // null 이면 권한을 보지 않음 (이미 거른 검색 결과를 그대로 넘길 때만)
    pub max_tokens: i64,         // 근거 하나의 상한
    pub total_max_tokens: i64,   // 모두 합친 상한
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocumentRequest {
    pub doc_id: String,
    pub groups: Vec<String>,
    pub section_id: Option<i64>,
    pub page: Option<i64>,
    #[serde(default)]
    pub offset: i64,
    #[serde(default = "default_max_chars")]
    pub max_chars: usize,
}

fn default_max_chars() -> usize { 8000 }

#[derive(Debug, Default, Serialize)]
pub struct DocumentText {
    pub state: &'static str, // ok | not_found | forbidden
    pub error: Option<&'static str>,
    pub doc_id: String,
    pub title: String,
    pub section_path: String,
    pub page: Option<i64>,
    pub text: String,
    pub total_chars: usize,
    pub next_offset: Option<usize>, // 더 있으면 다음 시작 위치
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckRequest {
    pub path: String, // canonical_path 결과
    pub content_hash: String,
    pub groups: Vec<String>,
}

fn shares_any(left: &[String], right: &[String]) -> bool {
    left.iter().any(|value| right.contains(value))
}

//------------------------------------------------------------------
// 순위로 합치기 (RRF) => 점수 단위가 다른 두 검색을 순위만으로 합친다
//------------------------------------------------------------------
fn fuse_by_rank(rankings: Vec<Vec<Hit>>, rrf_k: f64) -> Vec<Hit> {
    let mut fused: Vec<Hit> = Vec::new();
    let mut position_by_id: HashMap<String, usize> = HashMap::new();
    for ranking in rankings {
        for (position, mut hit) in ranking.into_iter().enumerate() {
            let score = 1.0 / (rrf_k + (position + 1) as f64);
            match position_by_id.get(&hit.chunk_id) {
                Some(&found) => fused[found].score += score,
                None => {
                    hit.score = score;
                    position_by_id.insert(hit.chunk_id.clone(), fused.len());
                    fused.push(hit);
                }
            }
        }
    }
    fused.sort_by(|a, b| b.score.total_cmp(&a.score)); // 점수가 같으면 앞 순서 그대로
    fused
}

//------------------------------------------------------------------
// 음성 · 동영상 조각끼리의 순서를 리랭커 순위 + 벡터 순위로 다시 정하기
// => 받아쓴 말은 틀린 글자가 많고 한 조각에 여러 이야기가 섞여, 리랭커만 믿으면 맞는 조각이 뒤로 밀림
//    (조정용 질문 85개에서 앞 3개 : 리랭커만 0.800, 벡터만 0.918, 둘을 합침 0.929)
// => 음성 · 동영상이 있던 자리 안에서만 바꾸므로 문서 · 도면의 순위는 그대로. score 는 리랭커 점수 그대로라 자리 순서와 다를 수 있음
// -in : hits = 리랭커 순으로 놓인 것,  vector_order = 벡터 검색 순서의 chunk_id
//------------------------------------------------------------------
fn reorder_speech(hits: &mut [Hit], vector_order: &[String], rrf_k: f64) {
    let slots: Vec<usize> = (0..hits.len()).filter(|&slot| hits[slot].start_ms.is_some()).collect();
    if vector_order.is_empty() {
        return; // 임베딩 서버가 안 되면 리랭커 순서 그대로
    }
    let mut speech: Vec<(f64, Hit)> = Vec::new();
    for (position, &slot) in slots.iter().enumerate() {
        let hit = hits[slot].clone();
        let mut score = 1.0 / (rrf_k + (position + 1) as f64);
        if let Some(found) = vector_order.iter().position(|chunk_id| *chunk_id == hit.chunk_id) {
            score += 1.0 / (rrf_k + (found + 1) as f64); // 문서까지 센 벡터 순위
        }
        speech.push((score, hit));
    }
    speech.sort_by(|a, b| b.0.total_cmp(&a.0)); // 점수가 같으면 리랭커 순
    for (slot, (_, hit)) in slots.into_iter().zip(speech) {
        hits[slot] = hit;
    }
}

// 본문이 같은 조각은 순위가 높은 것 하나만
fn drop_same_body(hits: Vec<Hit>) -> Vec<Hit> {
    let mut seen: HashSet<String> = HashSet::new();
    hits.into_iter().filter(|hit| hit.body_hash.is_empty() || seen.insert(hit.body_hash.clone())).collect()
}

// 조각 글에서 '[문서 > 절]' 머리 줄 빼기 (이어 붙일 때만)
fn strip_prefix_lines(text: &str, title: &str) -> String {
    if title.is_empty() {
        return text.to_string();
    }
    let prefix: String = std::iter::once('[').chain(title.chars().take(20)).collect();
    let kept: Vec<&str> = text.split('\n').filter(|line| !(line.starts_with(&prefix) && line.ends_with(']'))).collect();
    kept.join("\n")
}

fn join_chunks(chunks: &[Hit]) -> String {
    let pieces: Vec<String> = chunks.iter().map(|chunk| strip_prefix_lines(&chunk.text, &chunk.title)).collect();
    pieces.join("\n\n")
}

// 토큰 수. 저장된 값이 없으면 글자 수로 어림 (한국어는 대략 두 글자에 한 토큰)
fn token_count(hit: &Hit) -> i64 {
    if hit.tokens > 0 { hit.tokens } else { hit.text.chars().count() as i64 / 2 + 1 }
}

//------------------------------------------------------------------
// 가운데 조각에서 앞뒤로 번갈아 붙일 범위 고르기
// => 상한을 넘거나 이미 보인 조각을 만나면 그 방향은 멈춤 (글 중간이 비지 않게)
// -out: (첫 위치, 끝 위치) 둘 다 포함
//------------------------------------------------------------------
fn pick_window(siblings: &[Hit], center: usize, max_tokens: i64, used: &HashSet<String>) -> (usize, usize) {
    let (mut first, mut last) = (center, center);
    let mut total = token_count(&siblings[center]);
    let (mut can_go_front, mut can_go_back) = (true, true);
    let fits = |candidate: &Hit, total: i64| total + token_count(candidate) <= max_tokens && !used.contains(&candidate.chunk_id);
    while can_go_front || can_go_back {
        can_go_front = can_go_front && first > 0 && fits(&siblings[first - 1], total);
        if can_go_front {
            first -= 1;
            total += token_count(&siblings[first]);
        }
        can_go_back = can_go_back && last + 1 < siblings.len() && fits(&siblings[last + 1], total);
        if can_go_back {
            last += 1;
            total += token_count(&siblings[last]);
        }
    }
    (first, last)
}

pub(crate) fn elapsed_ms(start_time: Instant) -> f64 {
    (start_time.elapsed().as_secs_f64() * 10000.0).round() / 10.0
}

impl Engine {
    pub fn search(&self, request: &SearchRequest) -> Result<SearchResult> {
        if request.query.trim().is_empty() || request.top_k == 0 {
            return Err(UniError::invalid("query 가 비었거나 top_k 가 0"));
        }
        let mut result = SearchResult { status: "ok", ..Default::default() };

        // 1) 색인된 것이 없으면 알림
        if self.store.chunk_count()? == 0 {
            result.status = "empty_index";
            return Ok(result);
        }

        // 2) 벡터 + 전문 검색 → 합치기
        let start_time = Instant::now();
        let vector = self.embedder.embed_question(std::slice::from_ref(&request.query)).ok().and_then(|mut vectors| vectors.pop());
        if vector.is_none() {
            result.degraded.push("embed"); // 임베딩이 안 되면 전문 검색만
        }
        let limit = self.search_config.branch_limit;
        let scope = Scope { groups: &request.groups, kinds: request.kinds.as_deref(), doc_ids: request.doc_ids.as_deref() };
        let (vector_hits, text_hits, is_stale) = self.store.search(&request.query, vector.as_deref(), &scope, limit)?;
        let vector_order: Vec<String> = vector_hits.iter().map(|hit| hit.chunk_id.clone()).collect();
        if is_stale {
            result.degraded.push("stale_vectors");
        }
        let mut hits = fuse_by_rank(vec![vector_hits, text_hits], self.search_config.rrf_k);
        hits.truncate(self.search_config.candidates);
        result.timings_ms.insert("search", elapsed_ms(start_time));

        // 3) 리랭크
        if let Some(reranker) = &self.reranker {
            let start_time = Instant::now();
            let texts: Vec<&str> = hits.iter().map(|hit| hit.text.as_str()).collect();
            match reranker.rerank(&request.query, &texts) {
                Ok(scores) => {
                    for (hit, score) in hits.iter_mut().zip(scores) {
                        hit.score = score;
                    }
                    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
                    reorder_speech(&mut hits, &vector_order, self.search_config.rrf_k);
                }
                Err(_) => result.degraded.push("rerank"), // 안 되면 합친 순서 그대로
            }
            result.timings_ms.insert("rerank", elapsed_ms(start_time));
        }

        // 4) 같은 본문 하나만 → 앞 top_k
        result.hits = drop_same_body(hits);
        result.hits.truncate(request.top_k);

        // 5) 모습이 비슷한 그림 · 도면은 따로
        if let Some(media) = self.media.as_ref().filter(|_| request.media_top_k > 0) {
            let start_time = Instant::now();
            match media.embedder.embed_media_query(&request.query) {
                Ok(vector) => {
                    let found = self.store.search_media(&[vector], &media.model, &scope, request.media_top_k, request.media_per_doc.max(1))?;
                    if found.is_stale {
                        result.degraded.push("stale_media");
                    }
                    result.media_hits = found.hits;
                    result.model_hits = found.model_hits;
                }
                Err(_) => result.degraded.push("media"), // 안 되면 글 결과만
            }
            result.timings_ms.insert("media", elapsed_ms(start_time));
        }
        if !result.degraded.is_empty() {
            result.status = "degraded";
        }
        Ok(result)
    }

    //------------------------------------------------------------------
    // 그림 · 도면 파일로 비슷한 것 찾기
    // => 질문 파일은 저장하지 않는다. 풀어 놓은 임시 파일은 opened 가 없어질 때 지워진다
    // => '비슷한 것이 없다'는 판단은 하지 않는다 (유사도만으로는 가릴 수 없었음, 스펙 5-2절)
    //------------------------------------------------------------------
    pub fn search_by_file(&self, request: &FileSearchRequest) -> Result<Value> {
        let media = self.media.as_ref()
            .ok_or_else(|| UniError::new(E_UNSUPPORTED, "search", "설정에 media 가 없어 그림으로 찾을 수 없음"))?;
        let path = std::path::Path::new(&request.path);
        let av = media.av_for(path);
        if request.top_k == 0 || (av.is_none() && !media.is_picture(path)) {
            return Err(UniError::invalid(format!("top_k 가 0 이거나 지원하지 않는 형식 (지원: {})", media.all_extensions().join(" "))));
        }
        if !path.is_file() {
            return Err(UniError::new(E_FILE, "file", format!("파일 없음: {}", request.path)));
        }
        if let Some(av) = av {
            return to_value(self.search_by_av(media, av, request)?); // 동영상 · 녹음은 답의 모양이 다름 (similar.rs)
        }
        let mut result = FileSearchResult { status: "ok", degraded: Vec::new(), hits: Vec::new(), model_hits: Vec::new(), timings_ms: HashMap::new() };

        // 1) 풀어서 벡터로
        let start_time = Instant::now();
        let opened = media.open(path)?;
        let image_paths = opened.image_paths();
        if image_paths.is_empty() {
            return Err(UniError::new(E_FILE, "worker", format!("그림을 얻지 못함: {}", opened.warnings.join("; "))));
        }
        result.timings_ms.insert("open", elapsed_ms(start_time));
        let start_time = Instant::now();
        let vectors = media.embedder.embed_images(&image_paths, true)?;
        drop(opened); // 임시 파일 지움
        result.timings_ms.insert("embed", elapsed_ms(start_time));

        // 2) 볼 수 있는 것끼리만 견줌
        let start_time = Instant::now();
        let scope = Scope { groups: &request.groups, kinds: request.kinds.as_deref(), doc_ids: None };
        let found = self.store.search_media(&vectors, &media.model, &scope, request.top_k, 1)?;
        result.timings_ms.insert("search", elapsed_ms(start_time));
        result.hits = found.hits;
        result.model_hits = found.model_hits;
        if found.documents == 0 {
            result.status = "no_media";
        } else if found.is_stale {
            result.status = "degraded";
            result.degraded.push("stale_media");
        }
        to_value(result)
    }

    // 미리보기 그림. 없는 번호와 볼 수 없는 것을 가리지 않는다
    pub fn get_preview(&self, request: &PreviewRequest) -> Result<Value> {
        Ok(match self.store.get_preview(request.media_id, &request.groups)? {
            Some(data) => json!({"state": "ok", "format": "jpeg", "data": STANDARD.encode(data)}),
            None => json!({"state": "not_found"}),
        })
    }

    //------------------------------------------------------------------
    // 같은 절로 넓히기
    // => 모든 조각의 자기 몫을 먼저 떼어 두고, 남은 토큰으로 순위가 높은 조각부터 넓힌다
    // => 앞 근거에 이미 들어간 조각은 다시 싣지 않는다
    // -out: {"hits": […]} (없는 조각 · 볼 수 없는 조각은 빠짐)
    //------------------------------------------------------------------
    pub fn expand(&self, request: &ExpandRequest) -> Result<Value> {
        let mut hits = self.store.get_hits(&request.chunk_ids)?;
        if let Some(groups) = &request.groups {
            let mut can_see: HashMap<String, bool> = HashMap::new();
            for hit in &hits {
                if !can_see.contains_key(&hit.doc_id) {
                    let document = self.store.get_document(&hit.doc_id)?;
                    can_see.insert(hit.doc_id.clone(), document.is_some_and(|document| shares_any(&document.groups, groups)));
                }
            }
            hits.retain(|hit| can_see[&hit.doc_id]);
        }

        let mut spare_tokens = request.total_max_tokens - hits.iter().map(token_count).sum::<i64>();
        let mut used: HashSet<String> = HashSet::new();
        let mut siblings_by_place: HashMap<(String, Option<i64>), Vec<Hit>> = HashMap::new();
        let mut expanded: Vec<Hit> = Vec::new();
        for mut hit in hits {
            // 1) 앞 근거에 이미 들어갔으면 건너뛰고, 떼어 둔 몫을 돌려줌
            if used.contains(&hit.chunk_id) {
                spare_tokens += token_count(&hit);
                continue;
            }
            // 2) 같은 절의 조각 (절이 없으면 앞뒤 몇 개)
            let place = (hit.doc_id.clone(), hit.section_id);
            if !siblings_by_place.contains_key(&place) {
                siblings_by_place.insert(place.clone(), self.store.get_chunks(&hit.doc_id, hit.section_id, None)?);
            }
            let siblings = &siblings_by_place[&place];
            let Some(mut center) = siblings.iter().position(|chunk| chunk.chunk_id == hit.chunk_id) else {
                used.insert(hit.chunk_id.clone()); // 그 사이 다시 색인됨 => 찾은 글 그대로
                expanded.push(hit);
                continue;
            };
            let mut nearby = &siblings[..];
            if hit.section_id.is_none() {
                let start = center.saturating_sub(NEIGHBOR_WINDOW);
                nearby = &siblings[start..(center + NEIGHBOR_WINDOW + 1).min(siblings.len())];
                center -= start;
            }
            // 3) 상한 안에서 앞뒤로 넓힘
            let limit = request.max_tokens.min(token_count(&hit) + spare_tokens);
            let (first, last) = pick_window(nearby, center, limit, &used);
            let window = &nearby[first..=last];
            for chunk in window {
                used.insert(chunk.chunk_id.clone());
                if chunk.chunk_id != hit.chunk_id {
                    spare_tokens -= token_count(chunk);
                }
            }
            // 4) 글 이어 붙이기 ([문서 > 절] 머리 줄은 맨 앞 것만)
            let mut pieces = vec![window[0].text.clone()];
            pieces.extend(window[1..].iter().map(|chunk| strip_prefix_lines(&chunk.text, &chunk.title)));
            hit.text = pieces.join("\n\n");
            // 음성 · 동영상은 붙인 만큼 시간도 넓힘
            hit.start_ms = window.iter().filter_map(|chunk| chunk.start_ms).min();
            hit.end_ms = window.iter().filter_map(|chunk| chunk.end_ms).max();
            expanded.push(hit);
        }
        Ok(json!({"hits": expanded}))
    }

    //------------------------------------------------------------------
    // 원문 열기 (정해진 글자 수씩). 권한이 없으면 제목도 알리지 않는다
    //------------------------------------------------------------------
    pub fn get_document(&self, request: &DocumentRequest) -> Result<DocumentText> {
        let empty = |state, error| DocumentText { state, error: Some(error), doc_id: request.doc_id.clone(), ..Default::default() };
        let document = self.store.get_document(&request.doc_id)?;
        let Some(document) = document.filter(|document| document.content_hash.is_some()) else {
            return Ok(empty("not_found", "문서 없음"));
        };
        if !shares_any(&document.groups, &request.groups) {
            return Ok(empty("forbidden", "권한 없음"));
        }

        // 글 모으기
        let is_whole = request.section_id.is_none() && request.page.is_none();
        let mut found = DocumentText { state: "ok", doc_id: document.doc_id, title: document.title, page: request.page, ..Default::default() };
        let mut full_text = if is_whole { self.store.get_markdown(&request.doc_id)? } else { String::new() };
        if full_text.is_empty() {
            let chunks = self.store.get_chunks(&request.doc_id, request.section_id, request.page)?;
            if chunks.is_empty() {
                found.state = "not_found";
                found.error = Some("그 절 · 쪽의 글이 없음 (쪽 정보는 PDF 만 있음)");
                found.page = None;
                return Ok(found);
            }
            full_text = join_chunks(&chunks);
            if !is_whole {
                found.section_path = chunks[0].path.join(" > ");
                found.page = request.page.or(chunks[0].page_from);
            }
        }

        // 정해진 길이만 자르기 (글자 단위)
        let start = request.offset.max(0) as usize;
        found.total_chars = full_text.chars().count();
        found.text = full_text.chars().skip(start).take(request.max_chars).collect();
        let end = start.saturating_add(request.max_chars);
        found.next_offset = (end < found.total_chars).then_some(end);
        Ok(found)
    }

    //------------------------------------------------------------------
    // 파일이 색인돼 있는지 · 볼 수 있는지
    // -out: {"state": "none" | "same" | "changed" | "forbidden", "doc_id": "d_…"}
    //------------------------------------------------------------------
    pub fn check_file(&self, request: &CheckRequest) -> Result<Value> {
        let doc_id = make_doc_id(self.store.source(), &request.path);
        let Some(document) = self.store.get_document(&doc_id)? else {
            return Ok(json!({"state": "none", "doc_id": ""}));
        };
        // 권한 먼저 => 다시 색인하다 실패한 문서도 앞서 저장한 권한이 남아 있음
        if !document.groups.is_empty() && !shares_any(&document.groups, &request.groups) {
            return Ok(json!({"state": "forbidden", "doc_id": ""}));
        }
        Ok(match document.content_hash {
            None => json!({"state": "none", "doc_id": ""}),
            Some(hash) if hash == request.content_hash => json!({"state": "same", "doc_id": doc_id}),
            Some(_) => json!({"state": "changed", "doc_id": doc_id}),
        })
    }
}

#[cfg(test)]
mod speech_tests {
    use super::*;

    fn hit(number: i64, start_ms: Option<i64>) -> Hit {
        Hit { chunk_id: number.to_string(), start_ms, ..Default::default() }
    }

    #[test]
    fn only_speech_moves() {
        // 리랭커 순서 : 문서 1, 말 2, 문서 3, 말 4, 말 5.  벡터 순서 : 5, 4, 3, 1, 2
        let mut hits = vec![hit(1, None), hit(2, Some(0)), hit(3, None), hit(4, Some(0)), hit(5, Some(0))];
        reorder_speech(&mut hits, &[5, 4, 3, 1, 2].map(|number| number.to_string()), 60.0);
        let ids: Vec<i64> = hits.iter().map(|hit| hit.chunk_id.parse().unwrap()).collect();
        assert_eq!((ids[0], ids[2]), (1, 3)); // 문서 자리는 그대로
        assert_eq!([ids[1], ids[3], ids[4]], [5, 4, 2]);
        // 벡터가 없으면 그대로
        let mut hits = vec![hit(2, Some(0)), hit(4, Some(0))];
        reorder_speech(&mut hits, &[], 60.0);
        assert_eq!(hits[0].chunk_id, "2");
    }
}
