//! Minimal client for OpenRouter's Decisions API (TypeSafe Jev).

use crate::boxes::Rect;
use bytes::Bytes;
use regex::Regex;
use reqwest::header::CONTENT_TYPE;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/alpha";
pub const DEFAULT_MODEL: &str = "~typesafe/jev-latest";

/// OpenAI's own Decisions API (`POST /v1/decisions`), authenticated with `OPENAI_API_KEY`.
pub const OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
/// The only model OpenAI's Decisions API serves.
pub const OPENAI_MODEL: &str = "gpt-6-luna";

/// Max chars of an error body kept in a `JevError`.
const SNIPPET_CHARS: usize = 2000;

#[derive(Debug, thiserror::Error)]
pub enum JevError {
    /// Auth (401), billing (402), unknown model (404), or a non-moderation 403:
    /// nothing else will succeed, so abort the batch.
    #[error("fatal API error {status}: {body}")]
    Fatal { status: u16, body: String },
    /// This particular input was refused (400/413/422, a moderation 403, any other
    /// non-retryable 4xx): skip the row.
    #[error("request rejected {status}: {body}")]
    Rejected { status: u16, body: String },
    /// Retries exhausted (408/429/5xx/connect failure), or a failure after the
    /// request may already have been billed (timeout, body read). Not retried
    /// further; the row stays resumable.
    #[error("transient failure: {0}")]
    Transient(String),
    /// A 2xx body that wasn't JSON, or another shape problem.
    #[error("unexpected response shape: {0}")]
    Shape(String),
    /// A 2xx JSON body with the wrong shape. `raw` keeps the paid response.
    #[error("unparseable response: {msg}")]
    Unparsed { msg: String, raw: Value },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Choice {
        choice: String,
        #[serde(default)]
        confidence: Option<f64>,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
    },
    #[serde(rename = "box")]
    Locate {
        #[serde(rename = "box")]
        rect: Rect,
        #[serde(default)]
        confidence: Option<f64>,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input_tokens: Option<u64>,
    #[serde(default)]
    pub cost: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Decision {
    /// Dated snapshot that served the request (e.g. `typesafe/jev-1.14-20261001`),
    /// or `<unknown>` if the response didn't say.
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    pub usage: Usage,
    pub raw: Value,
}

/// Which Decisions API a client talks to. Both live at `<base_url>/decisions`, but the request
/// and response shapes differ (see `openai_request` / `normalize_openai_response`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    /// OpenRouter's Decisions API: `state` + `questions` map, answers keyed by question name.
    OpenRouter,
    /// OpenAI's direct Decisions API: `input` + `questions` array, answers as an array.
    OpenAi,
}

/// Model ids that route to OpenAI's direct Decisions API. `openai/gpt-6-luna-decisions` is
/// deliberately absent: that is OpenRouter's name for the model and keeps going to OpenRouter.
pub fn is_openai_direct_model(model: &str) -> bool {
    matches!(
        model.trim(),
        "gpt-6-luna" | "openai/gpt-6-luna" | "openai-direct/gpt-6-luna"
    )
}

#[derive(Clone)]
pub struct JevClient {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    pub model: String,
    max_attempts: u32,
    provider: Provider,
}

impl std::fmt::Debug for JevClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JevClient")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("max_attempts", &self.max_attempts)
            .finish()
    }
}

impl JevClient {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .connect_timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("gen-detect/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("reqwest client");
        Self {
            http,
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            max_attempts: 5,
            provider: Provider::OpenRouter,
        }
    }

    /// Client for OpenAI's direct Decisions API. Whatever alias was requested, the model sent is
    /// `gpt-6-luna`.
    pub fn new_openai(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            provider: Provider::OpenAi,
            ..Self::new(base_url, api_key, OPENAI_MODEL)
        }
    }

    pub fn provider(&self) -> Provider {
        self.provider
    }

    pub fn with_max_attempts(mut self, n: u32) -> Self {
        self.max_attempts = n.max(1);
        self
    }

    /// One Decisions request. Retries only when the request can't have been
    /// billed: connect failures, 408, 429 and 5xx.
    pub async fn decide(&self, state: Value, questions: Value) -> Result<Decision, JevError> {
        let request = match self.provider {
            Provider::OpenRouter => {
                json!({ "model": self.model, "state": state, "questions": questions })
            }
            Provider::OpenAi => openai_request(&self.model, &state, &questions),
        };
        let body = serde_json::to_vec(&request)
            .map_err(|e| JevError::Shape(format!("request serialization: {e}")))?;
        let body = Bytes::from(body);
        let url = format!("{}/decisions", self.base_url.trim_end_matches('/'));
        let mut attempt = 0;
        loop {
            attempt += 1;
            let sent = self
                .http
                .post(&url)
                .bearer_auth(&self.api_key)
                .header(CONTENT_TYPE, "application/json")
                .body(body.clone())
                .send()
                .await;
            let retry_after = match sent {
                Err(e) => {
                    // Only a failed connect is known not to have reached the API.
                    // Timeouts and mid-flight errors may already be billed.
                    if !e.is_connect() || attempt >= self.max_attempts {
                        return Err(JevError::Transient(self.snippet(&e.to_string())));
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
                    if (200..=299).contains(&status) {
                        let text = resp
                            .text()
                            .await
                            .map_err(|e| JevError::Transient(self.snippet(&e.to_string())))?;
                        return match self.provider {
                            Provider::OpenRouter => parse_decision_with(&text, &self.api_key),
                            Provider::OpenAi => parse_openai_decision_with(&text, &self.api_key),
                        };
                    }
                    let text = resp.text().await.unwrap_or_default();
                    match status {
                        408 | 429 | 500..=599 => {
                            if attempt >= self.max_attempts {
                                return Err(JevError::Transient(format!(
                                    "{status}: {}",
                                    self.snippet(&text)
                                )));
                            }
                            retry_after
                        }
                        401 | 402 | 404 => {
                            return Err(JevError::Fatal {
                                status,
                                body: self.snippet(&text),
                            })
                        }
                        403 if !is_moderation_flag(&text) => {
                            return Err(JevError::Fatal {
                                status,
                                body: self.snippet(&text),
                            })
                        }
                        403 => {
                            return Err(JevError::Rejected {
                                status,
                                body: self.moderation_snippet(&text),
                            })
                        }
                        _ => {
                            return Err(JevError::Rejected {
                                status,
                                body: self.snippet(&text),
                            })
                        }
                    }
                }
            };
            tokio::time::sleep(backoff(attempt, retry_after)).await;
        }
    }
}

impl JevClient {
    /// Bounded error text with API keys (`sk-…`) and this client's own key redacted.
    fn snippet(&self, body: &str) -> String {
        snippet(body, &self.api_key)
    }

    /// Moderation 403: `error.message` plus ` (reasons: …)` from
    /// `error.metadata.reasons`. `flagged_input` is never included.
    fn moderation_snippet(&self, body: &str) -> String {
        let reasons = serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|v| v.get("error")?.get("metadata")?.get("reasons").cloned())
            .map(|r| match r {
                Value::Array(items) => items
                    .iter()
                    .map(|i| i.as_str().map_or_else(|| i.to_string(), str::to_owned))
                    .collect::<Vec<_>>()
                    .join(", "),
                Value::String(s) => s,
                other => other.to_string(),
            });
        let text = match reasons {
            Some(r) => format!("{} (reasons: {r})", error_text(body)),
            None => error_text(body),
        };
        bound(&text, &self.api_key)
    }
}

/// A 403 carrying moderation metadata refuses one input, not the account.
fn is_moderation_flag(body: &str) -> bool {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("error")?.get("metadata").cloned())
        .is_some_and(|m| m.get("flagged_input").is_some() || m.get("reasons").is_some())
}

/// Shortest configured key that is redacted verbatim. Shorter strings (test
/// placeholders like `"k"`) would mangle ordinary text.
const MIN_REDACTED_KEY_CHARS: usize = 8;

/// Bounded, redacted error text: `error.message` if the body is such JSON,
/// otherwise the body, cut to 2000 chars with a `…(+N bytes)` marker.
pub(crate) fn snippet(body: &str, api_key: &str) -> String {
    bound(&error_text(body), api_key)
}

/// `error.message` if `body` is such JSON, otherwise `body` itself.
fn error_text(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("error")?.get("message")?.as_str().map(str::to_owned))
        .unwrap_or_else(|| body.to_owned())
}

/// Redact first (so a key straddling the cut can't leak a prefix), then truncate.
fn bound(text: &str, api_key: &str) -> String {
    static KEY_RE: OnceLock<Regex> = OnceLock::new();
    let key_re = KEY_RE
        .get_or_init(|| Regex::new(r"sk-(?:or-|proj-)?[A-Za-z0-9_-]{8,}").expect("static regex"));
    let mut text = text.to_owned();
    if api_key.chars().count() >= MIN_REDACTED_KEY_CHARS {
        text = text.replace(api_key, "<redacted>");
    }
    let text = key_re.replace_all(&text, |c: &regex::Captures| {
        // Keep the provider prefix so the marker still says which kind of key was removed.
        let k = &c[0];
        if k.starts_with("sk-or-") {
            "sk-or-<redacted>".to_string()
        } else {
            "<redacted>".to_string()
        }
    });
    match text.char_indices().nth(SNIPPET_CHARS) {
        Some((cut, _)) => format!("{}…(+{} bytes)", &text[..cut], text.len() - cut),
        None => text.into_owned(),
    }
}

/// Delay before the next attempt. A numeric `Retry-After` is honoured (capped at
/// 60 s, plus up to 500 ms jitter). An HTTP-date `Retry-After` isn't parsed and
/// falls back to exponential backoff: base 500 ms doubling to a 20 s cap, with
/// "equal jitter" in `[base/2, base]`.
pub(crate) fn backoff(attempt: u32, retry_after: Option<u64>) -> Duration {
    if let Some(secs) = retry_after {
        return Duration::from_secs(secs.min(60))
            + Duration::from_millis(rand::random::<u64>() % 500);
    }
    let base = 500u64
        .saturating_mul(2u64.saturating_pow(attempt.saturating_sub(1)))
        .min(20_000);
    Duration::from_millis(base / 2 + rand::random::<u64>() % (base / 2 + 1))
}

/// Parse a 2xx body. Each answer is decoded on its own, so one malformed answer
/// becomes `Answer::Other` instead of losing the verdict.
pub fn parse_decision(text: &str) -> Result<Decision, JevError> {
    parse_decision_with(text, "")
}

fn parse_decision_with(text: &str, api_key: &str) -> Result<Decision, JevError> {
    let raw: Value = serde_json::from_str(text)
        .map_err(|e| JevError::Shape(format!("{e}: {}", snippet(text, api_key))))?;
    let Some(answers_obj) = raw.get("answers").and_then(Value::as_object) else {
        return Err(JevError::Unparsed {
            msg: "missing or non-object `answers`".into(),
            raw,
        });
    };
    let answers: BTreeMap<String, Answer> = answers_obj
        .iter()
        .map(|(k, v)| (k.clone(), Answer::deserialize(v).unwrap_or(Answer::Other)))
        .collect();
    let usage = raw
        .get("usage")
        .and_then(|u| Usage::deserialize(u).ok())
        .unwrap_or_default();
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>")
        .to_string();
    Ok(Decision {
        model,
        answers,
        usage,
        raw,
    })
}

/// Translate an OpenRouter-shaped request (`state` list, `questions` map) into OpenAI's
/// `/v1/decisions` body.
///
/// - `state` items become one user message: strings become `input_text`, image parts
///   (`{"type": "image_url", "image_url": {"url": …}}`) become `input_image`.
/// - Each named question becomes an array entry with that `name`. A `choice` question's
///   `criteria` map (option -> description, insertion order kept) becomes `choices`
///   (`value` + `description`).
/// - `box` questions are Jev-only and have no OpenAI equivalent, so they are dropped.
pub fn openai_request(model: &str, state: &Value, questions: &Value) -> Value {
    let mut content = Vec::new();
    match state {
        Value::Array(items) => {
            for item in items {
                if let Some(text) = item.as_str() {
                    content.push(json!({ "type": "input_text", "text": text }));
                } else if let Some(url) = item.pointer("/image_url/url").and_then(Value::as_str) {
                    content.push(json!({ "type": "input_image", "image_url": url }));
                } else if let Some(url) = item.get("image_url").and_then(Value::as_str) {
                    content.push(json!({ "type": "input_image", "image_url": url }));
                }
            }
        }
        Value::String(text) => content.push(json!({ "type": "input_text", "text": text })),
        _ => {}
    }
    let mut qs = Vec::new();
    if let Some(map) = questions.as_object() {
        for (name, q) in map {
            if q.get("type").and_then(Value::as_str) != Some("choice") {
                continue;
            }
            let choices: Vec<Value> = q
                .get("criteria")
                .and_then(Value::as_object)
                .map(|c| {
                    c.iter()
                        .map(|(value, desc)| match desc.as_str() {
                            Some(d) if !d.trim().is_empty() => {
                                json!({ "value": value, "description": d })
                            }
                            _ => json!({ "value": value }),
                        })
                        .collect()
                })
                .unwrap_or_default();
            qs.push(json!({
                "type": "choice",
                "name": name,
                "instructions": q.get("instructions").cloned().unwrap_or(Value::Null),
                "choices": choices,
            }));
        }
    }
    json!({
        "model": model,
        "input": [{ "role": "user", "content": content }],
        "questions": qs,
    })
}

/// USD for one OpenAI Decisions call, from its `usage` token breakdown. `gpt-6-luna` bills input
/// only (output is free): per 1M tokens, uncached input $0.10, cached reads $0.01, 30-minute cache
/// writes $0.125, 12-hour cache writes $0.25; all doubled above 272K input tokens.
pub fn openai_cost(usage: &Value) -> Option<f64> {
    let input = usage.get("input_tokens")?.as_u64()?;
    let details = usage.get("input_tokens_details");
    let get = |v: Option<&Value>, k: &str| v.and_then(|d| d.get(k)).and_then(Value::as_u64);
    let cached = get(details, "cached_tokens").unwrap_or(0);
    let writes = get(details, "cache_write_tokens").unwrap_or(0);
    let ttl = details.and_then(|d| d.get("cache_write_tokens_details"));
    let (w30, w12) = match (get(ttl, "ttl_30m_tokens"), get(ttl, "ttl_12h_tokens")) {
        (None, None) => (writes, 0),
        (a, b) => (a.unwrap_or(0), b.unwrap_or(0)),
    };
    let plain = input
        .saturating_sub(cached)
        .saturating_sub(w30)
        .saturating_sub(w12);
    let mult = if input > 272_000 { 2.0 } else { 1.0 };
    let usd = plain as f64 * 0.10 + cached as f64 * 0.01 + w30 as f64 * 0.125 + w12 as f64 * 0.25;
    Some(usd * mult / 1_000_000.0)
}

/// Parse an OpenAI `/v1/decisions` 2xx body into the same `Decision` the OpenRouter parser
/// returns, so the detector, eval and reports don't care which provider answered.
pub fn parse_openai_decision(text: &str) -> Result<Decision, JevError> {
    parse_openai_decision_with(text, "")
}

fn parse_openai_decision_with(text: &str, api_key: &str) -> Result<Decision, JevError> {
    let raw: Value = serde_json::from_str(text)
        .map_err(|e| JevError::Shape(format!("{e}: {}", snippet(text, api_key))))?;
    let Some(list) = raw.get("answers").and_then(Value::as_array) else {
        return Err(JevError::Unparsed {
            msg: "missing or non-array `answers`".into(),
            raw,
        });
    };
    let mut answers = BTreeMap::new();
    for (i, a) in list.iter().enumerate() {
        // Unnamed answers (single-question requests may echo `name: null`) are the verdict.
        let name = a
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| {
                if i == 0 && list.len() == 1 {
                    crate::detector::VERDICT_Q.to_string()
                } else {
                    format!("answer_{i}")
                }
            });
        let answer = if a.get("type").and_then(Value::as_str) == Some("choice") {
            let choice = match a.get("choice") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Bool(b)) => b.to_string(),
                _ => String::new(),
            };
            let mut probabilities = BTreeMap::new();
            match a.get("probabilities") {
                Some(Value::Array(ps)) => {
                    for p in ps {
                        let value = match p.get("value") {
                            Some(Value::String(s)) => Some(s.clone()),
                            Some(Value::Bool(b)) => Some(b.to_string()),
                            _ => None,
                        };
                        if let (Some(v), Some(prob)) =
                            (value, p.get("probability").and_then(Value::as_f64))
                        {
                            probabilities.insert(v, prob);
                        }
                    }
                }
                Some(Value::Object(m)) => {
                    for (k, v) in m {
                        if let Some(prob) = v.as_f64() {
                            probabilities.insert(k.clone(), prob);
                        }
                    }
                }
                _ => {}
            }
            if choice.is_empty() {
                Answer::Other
            } else {
                Answer::Choice {
                    choice,
                    confidence: a.get("confidence").and_then(Value::as_f64),
                    probabilities,
                }
            }
        } else {
            Answer::Other
        };
        answers.insert(name, answer);
    }
    let usage_raw = raw.get("usage").cloned().unwrap_or(Value::Null);
    let usage = Usage {
        input_tokens: usage_raw.get("input_tokens").and_then(Value::as_u64),
        cost: openai_cost(&usage_raw),
    };
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>")
        .to_string();
    Ok(Decision {
        model,
        answers,
        usage,
        raw,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_backoff_caps_at_20s() {
        for attempt in [7, 10, 64, u32::MAX] {
            let d = backoff(attempt, None);
            assert!(d >= Duration::from_millis(10_000), "{attempt}: {d:?}");
            assert!(d <= Duration::from_millis(20_000), "{attempt}: {d:?}");
        }
    }

    #[test]
    fn retry_after_caps_at_60s() {
        let d = backoff(1, Some(3600));
        assert!(d >= Duration::from_secs(60) && d < Duration::from_millis(60_500));
        let d = backoff(1, Some(0));
        assert!(d < Duration::from_millis(500));
    }

    #[test]
    fn jitter_stays_within_bounds() {
        for _ in 0..1000 {
            let d = backoff(1, None).as_millis();
            assert!((250..=500).contains(&d), "{d}");
            let d = backoff(3, None).as_millis();
            assert!((1000..=2000).contains(&d), "{d}");
        }
    }

    #[test]
    fn snippet_prefers_error_message_and_redacts() {
        let s = snippet(r#"{"error":{"message":"bad key sk-or-v1-abc_DEF"}}"#, "");
        assert_eq!(s, "bad key sk-or-<redacted>");
    }

    #[test]
    fn snippet_truncates_on_char_boundary() {
        let body = "é".repeat(2500);
        let s = snippet(&body, "");
        assert!(s.starts_with(&"é".repeat(2000)));
        assert!(s.ends_with("…(+1000 bytes)"), "{}", &s[s.len() - 20..]);
    }
}
