//----------------------------------------------------------------------
// 비슷한 동영상 · 녹음 찾기 (DA-024 3단계) — 질문도 색인할 때와 같은 법으로 풀어, 자리마다 이웃을 찾고 문서별로 모은다
// - 장면(그림 벡터)과 말(받아쓴 글의 벡터)은 점수의 뜻이 달라 따로 돌려준다
// - 받아쓰기나 임베딩이 안 되면 남은 쪽만 찾고 degraded 에 적는다
// - 순위 셈법은 시험 자료로 골랐다 (eval/da024/compare.py · 보고서)
//----------------------------------------------------------------------
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use serde::Serialize;

use crate::engine::Engine;
use crate::error::{Result, UniError, E_FILE};
use crate::media::{clean_speech, make_timed_chunks, Av, Media, MediaFiles, TimedText};
use crate::paths::file_hash;
use crate::search::{elapsed_ms, FileSearchRequest};
use crate::store::{Document, Scope};

const NEAR_DOCS: usize = 20; // 자리마다 모을 문서 수
const NEAR_CHUNKS: usize = 60; // 말은 문서별로 묶어 찾을 수 없어 조각을 넉넉히
const NEAR_SCENES: usize = 3; // 문서마다 모을 장면 수 (같은 화면이 여러 번 나오는 영상)
const SAME_OFFSET_MS: i64 = 5000; // 두 자리의 시간 간격이 이만큼 안에서 같으면 이어진 구간으로 봄
const MAX_SPANS: usize = 3; // 문서마다 보일 자리 수

// 맞는 자리 한 쌍
#[derive(Debug, Clone, Serialize)]
pub struct Span {
    pub asked_start_ms: i64, // 질문 파일의 자리
    pub asked_end_ms: i64,
    pub start_ms: i64, // 찾은 파일의 자리
    pub end_ms: i64,
    pub score: f64,
}

#[derive(Debug, Serialize)]
pub struct SimilarHit {
    pub doc_id: String,
    pub title: String,
    pub path: String,
    pub kind: String,
    pub format: String,
    pub score: f64, // 순위를 매긴 값. 비슷할 확률이 아님
    pub matched: usize, // 질문의 자리 가운데 이 문서가 가장 비슷했던 자리 수
    pub asked: usize, // 질문의 자리 수
    pub spans: Vec<Span>, // 믿을 만한 순 (비슷한 정도 + 시간 간격이 맞는 정도)
}

#[derive(Debug, Default, Serialize)]
pub struct Question {
    pub kind: String,
    pub scenes: usize,
    pub speech: usize, // 말 조각 수. 0 이면 말이 없는 파일
    pub same_file: Vec<String>, // 내용이 똑같아 결과에서 뺀 문서의 제목
}

#[derive(Debug, Default, Serialize)]
pub struct SimilarResult {
    pub status: &'static str, // ok | degraded
    pub degraded: Vec<&'static str>,
    pub question: Question,
    pub scene_hits: Vec<SimilarHit>,
    pub speech_hits: Vec<SimilarHit>,
    pub timings_ms: HashMap<&'static str, f64>,
}

// 질문의 자리 하나와 그 이웃들
struct Asked {
    start_ms: i64,
    end_ms: i64,
    near: Vec<Near>,
}

struct Near {
    doc_id: String,
    start_ms: i64,
    end_ms: i64,
    score: f64,
}

//------------------------------------------------------------------
// 이웃을 문서별로 모아 순위 매기기
// => 자리마다 그 문서의 가장 비슷한 값을 평균. 이웃에 들지 못한 자리는 그 자리에서 모은 것 가운데 가장 낮은 값으로 봄
// => 한 자리만 보면 까만 화면 · 제목 화면 하나로 엉뚱한 영상이 올라올 수 있어 모든 자리를 함께 봄
//    (고르기용 긴 동영상 구간 12개에서 맨 앞 : 한 자리만 0.667, 평균 1.000)
//------------------------------------------------------------------
fn rank_documents(asked: &[Asked], documents: &HashMap<String, Document>, top_k: usize) -> Vec<SimilarHit> {
    // 1) 문서마다 (질문의 자리 번호, 이웃) 모으기
    let mut pairs: HashMap<&str, Vec<(usize, &Near)>> = HashMap::new();
    for (number, place) in asked.iter().enumerate() {
        for near in &place.near {
            pairs.entry(near.doc_id.as_str()).or_default().push((number, near));
        }
    }
    let floors: Vec<f64> = asked.iter().map(|place| place.near.iter().map(|near| near.score).reduce(f64::min).unwrap_or(0.0)).collect();
    let tops: Vec<f64> = asked.iter().map(|place| place.near.iter().map(|near| near.score).reduce(f64::max).unwrap_or(0.0)).collect();

    // 2) 문서마다 점수
    let mut hits: Vec<SimilarHit> = Vec::new();
    for (doc_id, pairs) in pairs {
        let Some(document) = documents.get(doc_id) else { continue }; // 찾는 사이에 빠진 문서
        let mut best: Vec<Option<f64>> = vec![None; asked.len()];
        for (number, near) in &pairs {
            best[*number] = Some(best[*number].map_or(near.score, |score: f64| score.max(near.score)));
        }
        let total: f64 = best.iter().zip(&floors).map(|(score, floor)| score.unwrap_or(*floor)).sum();
        let matched = best.iter().zip(&tops).filter(|(score, top)| score.is_some_and(|score| score >= **top)).count();
        hits.push(SimilarHit {
            doc_id: doc_id.to_string(), title: document.title.clone(), path: document.path.clone(), kind: document.kind.clone(), format: document.format.clone(),
            score: total / asked.len() as f64, matched, asked: asked.len(), spans: choose_spans(asked, &pairs),
        });
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.doc_id.cmp(&b.doc_id)));
    hits.truncate(top_k);
    hits
}

//------------------------------------------------------------------
// 맞는 자리 고르기 => 비슷한 정도에, 다른 자리들이 같은 시간 간격으로 맞는 정도를 더해 높은 것부터
// => 같은 화면이 여러 번 나오는 영상에서 엉뚱한 때를 고르지 않게 (자리 10초 안 : 가장 비슷한 것만 0.750, 간격까지 1.000)
// -in : pairs = 한 문서의 (질문의 자리 번호, 이웃)
//------------------------------------------------------------------
fn choose_spans(asked: &[Asked], pairs: &[(usize, &Near)]) -> Vec<Span> {
    let offset = |pair: &(usize, &Near)| pair.1.start_ms - asked[pair.0].start_ms;
    let mut valued: Vec<(f64, usize, &Near)> = Vec::new();
    for pair in pairs {
        let mut supports: HashMap<usize, f64> = HashMap::new(); // 다른 자리마다 하나씩만
        for other in pairs.iter().filter(|other| other.0 != pair.0 && (offset(other) - offset(pair)).abs() <= SAME_OFFSET_MS) {
            let support = supports.entry(other.0).or_insert(0.0);
            *support = support.max(other.1.score);
        }
        let mut support: Vec<f64> = supports.into_values().collect();
        support.sort_by(f64::total_cmp); // 더하는 순서가 달라 끝자리가 흔들리지 않게
        valued.push((pair.1.score + support.iter().sum::<f64>(), pair.0, pair.1));
    }
    valued.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.start_ms.cmp(&b.2.start_ms)));
    let mut seen: HashSet<usize> = HashSet::new(); // 질문의 자리마다 하나
    valued.retain(|(_, number, _)| seen.insert(*number));
    valued.truncate(MAX_SPANS);
    valued.into_iter().map(|(_, number, near)| Span {
        asked_start_ms: asked[number].start_ms, asked_end_ms: asked[number].end_ms, start_ms: near.start_ms, end_ms: near.end_ms, score: near.score,
    }).collect()
}

impl Engine {
    //------------------------------------------------------------------
    // 동영상 · 녹음 파일로 비슷한 것 찾기
    // => 질문 파일은 저장하지 않는다. 내용이 똑같은 문서는 결과에서 빼고 question.same_file 에 알린다
    //------------------------------------------------------------------
    pub(crate) fn search_by_av(&self, media: &Media, av: &Av, request: &FileSearchRequest) -> Result<SimilarResult> {
        let path = Path::new(&request.path);
        let mut result = SimilarResult { status: "ok", ..Default::default() };

        // 1) 볼 수 있는 동영상 · 녹음 (똑같은 파일은 뺌)
        let content_hash = file_hash(path).map_err(|e| UniError::new(E_FILE, "file", e.to_string()))?;
        let mut documents: HashMap<String, Document> = HashMap::new();
        for document in self.store.list_documents()? {
            let is_wanted = document.kind == "audio" || document.kind == "video";
            let is_asked_kind = request.kinds.as_ref().is_none_or(|kinds| kinds.contains(&document.kind));
            if !is_wanted || !is_asked_kind || document.chunks < 0 || !document.groups.iter().any(|group| request.groups.contains(group)) {
                continue;
            }
            if document.content_hash.as_deref() == Some(content_hash.as_str()) {
                result.question.same_file.push(document.title);
            } else {
                documents.insert(document.doc_id.clone(), document);
            }
        }
        let doc_ids: Vec<String> = documents.keys().cloned().collect();
        let scope = Scope { groups: &request.groups, kinds: None, doc_ids: Some(&doc_ids) };

        // 2) 색인할 때와 같은 처리기로 풀기
        let start_time = Instant::now();
        let opened = media.open(path)?;
        result.question.kind = opened.kind.clone();
        result.timings_ms.insert("open", elapsed_ms(start_time));

        // 3) 장면
        let start_time = Instant::now();
        let scenes = self.find_scenes(media, &opened, &scope, &mut result)?;
        result.scene_hits = rank_documents(&scenes, &documents, request.top_k);
        result.timings_ms.insert("scenes", elapsed_ms(start_time));

        // 4) 말
        let start_time = Instant::now();
        let speech = self.find_speech(av, &opened, &scope, &mut result)?;
        result.speech_hits = rank_documents(&speech, &documents, request.top_k);
        result.timings_ms.insert("speech", elapsed_ms(start_time));
        if !result.degraded.is_empty() {
            result.status = "degraded";
        }
        Ok(result)
    }

    // 장면마다 이웃 장면
    fn find_scenes(&self, media: &Media, opened: &MediaFiles, scope: &Scope, result: &mut SimilarResult) -> Result<Vec<Asked>> {
        result.question.scenes = opened.images.len();
        if opened.images.is_empty() || scope.is_empty() {
            return Ok(Vec::new());
        }
        let Ok(vectors) = media.embedder.embed_images(&opened.image_paths(), true) else {
            result.degraded.push("media");
            return Ok(Vec::new());
        };
        let mut asked: Vec<Asked> = Vec::new();
        for (image, vector) in opened.images.iter().zip(vectors) {
            let found = self.store.search_media(&[vector], &media.model, scope, NEAR_DOCS, NEAR_SCENES)?;
            if found.is_stale && !result.degraded.contains(&"stale_media") {
                result.degraded.push("stale_media");
            }
            let near = found.hits.into_iter().map(|hit| Near {
                doc_id: hit.doc_id, start_ms: hit.start_ms.unwrap_or(0), end_ms: hit.end_ms.unwrap_or(0), score: hit.score,
            }).collect();
            asked.push(Asked { start_ms: image.start_ms.unwrap_or(0), end_ms: image.end_ms.unwrap_or(0), near });
        }
        Ok(asked)
    }

    // 말한 조각마다 이웃 조각 (벡터만. 받아쓴 글은 낱말이 자주 틀려 낱말 찾기 · 리랭커는 쓰지 않음)
    fn find_speech(&self, av: &Av, opened: &MediaFiles, scope: &Scope, result: &mut SimilarResult) -> Result<Vec<Asked>> {
        let mut speech: Vec<TimedText> = Vec::new();
        for audio in &opened.audio {
            let Ok(segments) = av.transcriber.transcribe(&opened.audio_path(audio)) else {
                result.degraded.push("transcribe");
                return Ok(Vec::new());
            };
            speech.extend(clean_speech(&segments, audio.start_ms));
        }
        // 말이 없는 파일은 시간이 없는 제목 조각 하나로 색인됨 => 질문에서도 이웃에서도 뺌
        let chunks: Vec<_> = make_timed_chunks("", &speech, &[]).into_iter().filter(|chunk| chunk.start_ms.is_some()).collect();
        result.question.speech = chunks.len();
        if chunks.is_empty() || scope.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = chunks.iter().map(|chunk| chunk.text.clone()).collect();
        let Ok(vectors) = self.embedder.embed_question(&texts) else {
            result.degraded.push("embed");
            return Ok(Vec::new());
        };
        let mut asked: Vec<Asked> = Vec::new();
        for (chunk, vector) in chunks.iter().zip(&vectors) {
            let (hits, _, is_stale) = self.store.search("", Some(vector), scope, NEAR_CHUNKS)?;
            if is_stale && !result.degraded.contains(&"stale_vectors") {
                result.degraded.push("stale_vectors");
            }
            let near = hits.into_iter().filter(|hit| hit.start_ms.is_some()).map(|hit| Near {
                doc_id: hit.doc_id, start_ms: hit.start_ms.unwrap_or(0), end_ms: hit.end_ms.unwrap_or(0), score: hit.score,
            }).collect();
            asked.push(Asked { start_ms: chunk.start_ms.unwrap_or(0), end_ms: chunk.end_ms.unwrap_or(0), near });
        }
        Ok(asked)
    }
}
