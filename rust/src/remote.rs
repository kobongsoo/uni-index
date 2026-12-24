//----------------------------------------------------------------------
// 임베딩 · 리랭커 · 받아쓰기 서버 부르기 (/v1/embeddings · /v1/rerank · /v1/audio/transcriptions)
// - 설정에 적힌 주소로만 보낸다. 다른 곳으로 넘기는 응답(redirect)은 따라가지 않는다
//----------------------------------------------------------------------
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::{EmbedConfig, RerankConfig, TranscribeConfig};
use crate::error::{Result, UniError, E_FILE, E_REMOTE};

const INPUT_ERROR_CODES: [u16; 3] = [400, 413, 422]; // 서버는 멀쩡하고 보낸 글이 문제인 응답

enum CallError {
    Input(String), // 다시 해도 같음
    Server(String),
    BadJson(String), // 200 인데 JSON 으로 읽을 수 없는 답
}

fn make_agent(timeout_sec: f64) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(Duration::from_secs_f64(timeout_sec)).redirects(0).build()
}

fn post(agent: &ureq::Agent, url: &str, body: &Value) -> std::result::Result<Value, CallError> {
    read_answer(agent.post(url).send_json(body))
}

fn read_answer(answer: std::result::Result<ureq::Response, ureq::Error>) -> std::result::Result<Value, CallError> {
    match answer {
        Ok(response) if response.status() == 200 => {
            // into_json 은 크기 제한이 없음 => 벡터 묶음이 수 MB 라 필요함
            response.into_json().map_err(|e| {
                let message = format!("응답을 읽지 못함: {e}");
                match e.kind() {
                    std::io::ErrorKind::InvalidData => CallError::BadJson(message), // 답은 왔는데 JSON 이 아님
                    _ => CallError::Server(message),
                }
            })
        }
        Ok(response) => Err(CallError::Server(format!("응답 {}", response.status()))),
        Err(ureq::Error::Status(code, response)) => {
            let text: String = response.into_string().unwrap_or_default().chars().take(300).collect();
            let message = format!("{code}: {text}");
            if INPUT_ERROR_CODES.contains(&code) {
                return Err(CallError::Input(message));
            }
            Err(CallError::Server(message))
        }
        Err(error) => Err(CallError::Server(error.to_string())),
    }
}

pub struct Embedder {
    config: EmbedConfig,
    agent: ureq::Agent,
}

impl Embedder {
    pub fn new(config: EmbedConfig) -> Self {
        let agent = make_agent(config.timeout_sec);
        Embedder { config, agent }
    }

    //------------------------------------------------------------------
    // 글 목록 → 벡터 목록 (같은 순서)
    // -out: 실패하면 service = 'embed'(서버 문제) | 'embed_input'(글 문제 → 그 파일만 실패)
    //------------------------------------------------------------------
    pub fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.config.batch) {
            vectors.extend(self.embed_batch(&json!({"model": self.config.model, "input": batch}), batch.len())?);
        }
        Ok(vectors)
    }

    //------------------------------------------------------------------
    // 그림 파일들 → 벡터 (매체 모델). 그림은 요청 본문에 담아 보낸다
    //------------------------------------------------------------------
    pub fn embed_images(&self, paths: &[PathBuf]) -> Result<Vec<Vec<f32>>> {
        let mut vectors = Vec::with_capacity(paths.len());
        for batch in paths.chunks(self.config.batch) {
            let mut items = Vec::with_capacity(batch.len());
            for path in batch {
                let bytes = std::fs::read(path).map_err(|e| UniError::new(E_FILE, "worker", format!("그림을 읽지 못함: {e}")))?;
                items.push(json!({"image": STANDARD.encode(bytes)}));
            }
            vectors.extend(self.embed_batch(&json!({"model": self.config.model, "input": items, "task": "document"}), batch.len())?);
        }
        Ok(vectors)
    }

    // 글 질문 → 매체 벡터와 견줄 벡터
    pub fn embed_media_query(&self, question: &str) -> Result<Vec<f32>> {
        let body = json!({"model": self.config.model, "input": [{"text": question}], "task": "query"});
        self.embed_batch(&body, 1)?.pop().ok_or_else(|| UniError::new(E_REMOTE, "embed", "빈 응답"))
    }

    fn embed_batch(&self, body: &Value, count: usize) -> Result<Vec<Vec<f32>>> {
        let mut last_error = String::new();
        for attempt in 0..self.config.retries.max(1) {
            std::thread::sleep(Duration::from_secs(attempt as u64)); // 0초, 1초, 2초 … 기다렸다가 다시
            match post(&self.agent, &self.config.url, body) {
                Ok(answer) => return self.read_vectors(&answer, count),
                Err(CallError::Input(message)) => return Err(UniError::new(E_FILE, "embed_input", message)),
                Err(CallError::BadJson(message)) | Err(CallError::Server(message)) => last_error = message,
            }
        }
        Err(UniError::new(E_REMOTE, "embed", last_error))
    }

    // 개수 · 차원 확인 => 서버에 다른 모델이 떠 있으면 여기서 잡힌다
    fn read_vectors(&self, answer: &Value, count: usize) -> Result<Vec<Vec<f32>>> {
        let wrong = |message: String| UniError::new(E_REMOTE, "embed", message);
        let items = answer["data"].as_array().ok_or_else(|| wrong("응답에 data 가 없음".into()))?;
        let mut vectors: Vec<Vec<f32>> = vec![Vec::new(); count];
        for item in items {
            let index = item["index"].as_u64().unwrap_or(u64::MAX) as usize; // 응답 순서가 바뀔 수 있음
            let values = item["embedding"].as_array().ok_or_else(|| wrong("응답에 embedding 이 없음".into()))?;
            if index >= count {
                return Err(wrong(format!("개수가 다름: 보냄 {count}, 받은 번호 {index}")));
            }
            vectors[index] = values.iter().map(|value| value.as_f64().unwrap_or(f64::NAN) as f32).collect();
        }
        for vector in &vectors {
            if vector.len() != self.config.dim {
                return Err(wrong(format!("차원이 다름: 설정 {}, 받음 {}", self.config.dim, vector.len())));
            }
            if vector.iter().any(|value| !value.is_finite()) {
                return Err(wrong("벡터에 숫자가 아닌 값이 있음".into()));
            }
        }
        Ok(vectors)
    }
}

pub struct Reranker {
    config: RerankConfig,
    agent: ureq::Agent,
}

impl Reranker {
    pub fn new(config: RerankConfig) -> Self {
        let agent = make_agent(config.timeout_sec);
        Reranker { config, agent }
    }

    // (질문, 글들) → 관련 점수 (글과 같은 순서)
    pub fn rerank(&self, question: &str, texts: &[&str]) -> Result<Vec<f64>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let body = json!({"model": self.config.model, "query": question, "documents": texts});
        let mut last_error = String::new();
        for attempt in 0..self.config.retries.max(1) {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(500));
            }
            match post(&self.agent, &self.config.url, &body) {
                Ok(answer) => {
                    if let Some(scores) = read_scores(&answer, texts.len()) {
                        return Ok(scores);
                    }
                    last_error = "응답 모양이 다름".into();
                }
                Err(CallError::Input(message)) | Err(CallError::BadJson(message)) | Err(CallError::Server(message)) => last_error = message,
            }
        }
        Err(UniError::new(E_REMOTE, "rerank", last_error))
    }
}

// 응답은 점수 높은 순이라 index 로 원래 자리를 찾는다. 빠진 글이 있으면 None
fn read_scores(answer: &Value, count: usize) -> Option<Vec<f64>> {
    let mut scores: Vec<Option<f64>> = vec![None; count];
    for result in answer["results"].as_array()? {
        let index = result["index"].as_u64()? as usize;
        *scores.get_mut(index)? = Some(result["relevance_score"].as_f64()?);
    }
    scores.into_iter().collect()
}

// 받아쓴 구간 하나 (OpenAI verbose_json 의 segments 와 같은 이름)
#[derive(Debug, Clone, Deserialize)]
pub struct SpeechSegment {
    pub start: f64, // 초
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub no_speech_prob: f64,
    #[serde(default)]
    pub avg_logprob: f64,
}

pub struct Transcriber {
    config: TranscribeConfig,
    agent: ureq::Agent,
}

impl Transcriber {
    pub fn new(config: TranscribeConfig) -> Self {
        let agent = make_agent(config.timeout_sec);
        Transcriber { config, agent }
    }

    // 모델 · 언어가 바뀌면 다시 받아써야 하므로 지문에 넣는다
    pub fn fingerprint(&self) -> String {
        format!("{}/{}", self.config.model, self.config.language)
    }

    //------------------------------------------------------------------
    // 소리 파일(WAV) → 시간이 붙은 글
    // -out: 실패하면 service = 'transcribe'(서버 문제) | 'transcribe_input'(소리 문제 → 그 파일만 실패)
    //------------------------------------------------------------------
    pub fn transcribe(&self, path: &Path) -> Result<Vec<SpeechSegment>> {
        let audio = std::fs::read(path).map_err(|e| UniError::new(E_FILE, "worker", format!("소리를 읽지 못함: {e}")))?;
        let (content_type, body) = self.make_form(&audio);
        let mut last_error = String::new();
        for attempt in 0..self.config.retries.max(1) {
            std::thread::sleep(Duration::from_secs(attempt as u64));
            let answer = self.agent.post(&self.config.url).set("Content-Type", &content_type).send_bytes(&body);
            match read_answer(answer) {
                Ok(answer) => match Vec::<SpeechSegment>::deserialize(&answer["segments"]) {
                    Ok(segments) => return Ok(segments),
                    Err(error) => last_error = format!("응답에 시간이 붙은 구간(segments)이 없음: {error}"),
                },
                Err(CallError::Input(message)) => return Err(UniError::new(E_FILE, "transcribe_input", message)),
                // 이 소리에서만 이상한 답이 온 것 (말 없는 소리에서 확률이 NaN 으로 온 적이 있음) => 그 파일만 실패로
                Err(CallError::BadJson(message)) => return Err(UniError::new(E_FILE, "transcribe_input", message)),
                Err(CallError::Server(message)) => last_error = message,
            }
        }
        Err(UniError::new(E_REMOTE, "transcribe", last_error))
    }

    // multipart/form-data 본문 => 경계 글자는 소리 안에 없는 것으로 고른다
    fn make_form(&self, audio: &[u8]) -> (String, Vec<u8>) {
        let mut boundary = String::from("uni-index-form-7f3a9c");
        while audio.windows(boundary.len()).any(|part| part == boundary.as_bytes()) {
            boundary.push('x');
        }
        let mut body: Vec<u8> = Vec::with_capacity(audio.len() + 1000);
        let mut fields = vec![("model", self.config.model.as_str()), ("response_format", "verbose_json"), ("temperature", "0"),
                              ("timestamp_granularities[]", "segment")];
        if !self.config.language.is_empty() {
            fields.push(("language", &self.config.language));
        }
        for (name, value) in fields {
            body.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").bytes());
        }
        body.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n").bytes());
        body.extend_from_slice(audio);
        body.extend(format!("\r\n--{boundary}--\r\n").bytes());
        (format!("multipart/form-data; boundary={boundary}"), body)
    }
}
