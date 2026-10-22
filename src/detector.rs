use crate::boxes::Rect;
use crate::config::{Mode, ModeConfig, ModesFile};
use crate::image_prep::PreparedImage;
use crate::jev::{Answer, Decision, JevClient, JevError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::time::Instant;

pub const VERDICT_Q: &str = "verdict";
pub const BOX_Q: &str = "artifact";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    pub mode: Mode,
    pub verdict: String,
    pub is_negative: bool,
    /// Box is always returned by Jev; only show it when the verdict is not the negative class.
    pub show_box: bool,
    /// None when Jev omitted it (never faked as 0.0).
    pub confidence: Option<f64>,
    pub probabilities: BTreeMap<String, f64>,
    /// Artifact box in fractions of the ORIGINAL image (padding removed).
    pub artifact_box: Option<Rect>,
    pub box_confidence: Option<f64>,
    pub model: String,
    /// USD from `usage.cost`; None when the response didn't report it.
    pub cost: Option<f64>,
    pub latency_ms: u64,
}

pub fn build_state(caption: &str, img: &PreparedImage) -> Value {
    json!([caption, { "type": "image_url", "image_url": { "url": img.data_url() } }])
}

pub fn build_questions(
    m: &ModeConfig,
    box_instructions: &str,
    exclude: &[String],
    include_box: bool,
) -> Value {
    // Drop excluded options (e.g. "real" once Mode 1 has ruled the image generated), but never
    // fall below 2 options — a one-option choice would be meaningless, so ignore exclusions then.
    let kept: Vec<&crate::config::ModeOption> = m
        .options
        .iter()
        .filter(|o| !exclude.contains(&o.name))
        .collect();
    let options = if kept.len() >= 2 {
        kept
    } else {
        m.options.iter().collect()
    };
    let criteria: Map<String, Value> = options
        .iter()
        .map(|o| (o.name.clone(), Value::String(o.description.clone())))
        .collect();
    let mut questions = json!({
        VERDICT_Q: { "type": "choice", "instructions": m.instructions, "criteria": criteria },
    });
    // Box is Jev-only; non-Jev decision models (e.g. perplexity/pplx-decider) reject a box question.
    if include_box {
        questions[BOX_Q] = json!({ "type": "box", "instructions": box_instructions });
    }
    questions
}

pub fn interpret(
    d: &Decision,
    mode: Mode,
    m: &ModeConfig,
    content: &Rect,
    latency_ms: u64,
) -> Result<Detection, JevError> {
    let (verdict, confidence, probabilities) = match d.answers.get(VERDICT_Q) {
        Some(Answer::Choice {
            choice,
            confidence,
            probabilities,
        }) => (choice.clone(), *confidence, probabilities.clone()),
        other => {
            return Err(JevError::Shape(format!(
                "expected a choice answer for `{VERDICT_Q}`, got {other:?}"
            )))
        }
    };
    let (artifact_box, box_confidence) = match d.answers.get(BOX_Q) {
        Some(Answer::Locate { rect, confidence }) => (Some(rect.relative_to(content)), *confidence),
        _ => (None, None),
    };
    let is_negative = verdict == m.negative;
    Ok(Detection {
        mode,
        show_box: !is_negative && artifact_box.is_some(),
        is_negative,
        verdict,
        confidence,
        probabilities,
        artifact_box,
        box_confidence,
        model: d.model.clone(),
        cost: d.usage.cost,
        latency_ms,
    })
}

pub struct Detector {
    client: JevClient,
    modes: ModesFile,
}

impl Detector {
    pub fn new(client: JevClient, modes: ModesFile) -> Self {
        Self { client, modes }
    }

    pub fn modes(&self) -> &ModesFile {
        &self.modes
    }

    /// Model id as requested (may be an alias); `Detection::model` is what actually served.
    pub fn model(&self) -> &str {
        &self.client.model
    }

    /// One request: choice verdict + artifact box. Returns the detection and the raw response.
    pub async fn detect(
        &self,
        img: &PreparedImage,
        mode: Mode,
    ) -> Result<(Detection, Value), JevError> {
        self.detect_opts(img, mode, &[], true).await
    }

    /// Like `detect`, but drops the named options from the choice question. The UI uses this to
    /// remove `real` from Mode 2 once Mode 1 has judged the image generated.
    pub async fn detect_excluding(
        &self,
        img: &PreparedImage,
        mode: Mode,
        exclude: &[String],
    ) -> Result<(Detection, Value), JevError> {
        self.detect_opts(img, mode, exclude, true).await
    }

    /// Full control: drop choice options (`exclude`) and/or omit the Box question
    /// (`include_box = false`, required for non-Jev decision models that don't support box).
    /// On a `Rejected` 422 we retry once with a compact JPEG — Cloudflare Clef rejects resized
    /// PNGs above ~4 MB; the compact fallback keeps the same pixels at ~10× smaller.
    pub async fn detect_opts(
        &self,
        img: &PreparedImage,
        mode: Mode,
        exclude: &[String],
        include_box: bool,
    ) -> Result<(Detection, Value), JevError> {
        let m = self.modes.get(mode);
        let started = Instant::now();
        let questions = build_questions(m, &self.modes.box_instructions, exclude, include_box);
        let result = self
            .client
            .decide(
                build_state(&self.modes.state_caption, img),
                questions.clone(),
            )
            .await;
        let decision = match result {
            Err(JevError::Rejected { .. }) if !img.passthrough => {
                // Large resized PNG rejected (e.g. Cloudflare Clef size limit). Retry as JPEG.
                match img.compact() {
                    Ok(c) => {
                        self.client
                            .decide(build_state(&self.modes.state_caption, &c), questions)
                            .await?
                    }
                    Err(_) => return result.map(|_| unreachable!()),
                }
            }
            other => other?,
        };
        match interpret(
            &decision,
            mode,
            m,
            &img.content,
            started.elapsed().as_millis() as u64,
        ) {
            Ok(detection) => Ok((detection, decision.raw)),
            // a paid response we can't use: keep the raw body for chain of custody
            Err(e) => Err(JevError::Unparsed {
                msg: e.to_string(),
                raw: decision.raw,
            }),
        }
    }
}
