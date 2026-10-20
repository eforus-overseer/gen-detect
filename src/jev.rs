//! Minimal client for OpenRouter's Decisions API (TypeSafe Jev).

use crate::boxes::Rect;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Duration;

pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/alpha";
pub const DEFAULT_MODEL: &str = "~typesafe/jev-latest";

#[derive(Debug, thiserror::Error)]
pub enum JevError {
    /// Auth, billing, or unknown model: nothing else will succeed, so abort the batch.
    #[error("fatal API error {status}: {body}")]
    Fatal { status: u16, body: String },
    /// This particular input was refused (400/413/422): skip the row.
    #[error("request rejected {status}: {body}")]
    Rejected { status: u16, body: String },
    #[error("transient failure after retries: {0}")]
    Transient(String),
    #[error("unexpected response shape: {0}")]
    Shape(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Choice {
        choice: String,
        #[serde(default)]
        confidence: f64,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
    },
    #[serde(rename = "box")]
    Locate {
        #[serde(rename = "box")]
        rect: Rect,
        #[serde(default)]
        confidence: f64,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub cost: f64,
}

#[derive(Debug, Clone)]
pub struct Decision {
    /// Dated snapshot that served the request (e.g. `typesafe/jev-1.14-20261001`).
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    pub usage: Usage,
    pub raw: Value,
}

pub struct JevClient {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    pub model: String,
    max_attempts: u32,
}

impl JevClient {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .user_agent(concat!("jev-gen-detect/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("reqwest client");
        Self {
            http,
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            max_attempts: 5,
        }
    }

    pub fn with_max_attempts(mut self, n: u32) -> Self {
        self.max_attempts = n.max(1);
        self
    }

    pub async fn decide(&self, state: Value, questions: Value) -> Result<Decision, JevError> {
        let body = json!({ "model": self.model, "state": state, "questions": questions });
        let url = format!("{}/decisions", self.base_url.trim_end_matches('/'));
        let mut attempt = 0;
        loop {
            attempt += 1;
            let retry_after = match self
                .http
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
            {
                Err(e) => {
                    if attempt >= self.max_attempts {
                        return Err(JevError::Transient(e.to_string()));
                    }
                    None
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok());
                    let text = resp.text().await.unwrap_or_default();
                    match status {
                        200..=299 => return parse_decision(&text),
                        401..=404 => return Err(JevError::Fatal { status, body: text }),
                        429 | 500..=599 => {
                            if attempt >= self.max_attempts {
                                return Err(JevError::Transient(format!("{status}: {text}")));
                            }
                            retry_after
                        }
                        _ => return Err(JevError::Rejected { status, body: text }),
                    }
                }
            };
            tokio::time::sleep(backoff(attempt, retry_after)).await;
        }
    }
}

fn backoff(attempt: u32, retry_after: Option<u64>) -> Duration {
    if let Some(secs) = retry_after {
        return Duration::from_secs(secs.min(60));
    }
    let base = 500u64
        .saturating_mul(2u64.saturating_pow(attempt - 1))
        .min(20_000);
    Duration::from_millis(base + rand::random::<u64>() % 250)
}

pub fn parse_decision(text: &str) -> Result<Decision, JevError> {
    let shape = |e: serde_json::Error| JevError::Shape(e.to_string());
    let raw: Value = serde_json::from_str(text).map_err(shape)?;
    let answers = raw
        .get("answers")
        .cloned()
        .ok_or_else(|| JevError::Shape(format!("missing `answers` in {text}")))?;
    let answers: BTreeMap<String, Answer> = serde_json::from_value(answers).map_err(shape)?;
    let usage: Usage = match raw.get("usage") {
        Some(u) => serde_json::from_value(u.clone()).map_err(shape)?,
        None => Usage::default(),
    };
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Ok(Decision {
        model,
        answers,
        usage,
        raw,
    })
}
