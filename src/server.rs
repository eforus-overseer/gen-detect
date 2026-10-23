//! Local-only web UI. Binds to 127.0.0.1; never expose this publicly.

use crate::boxes::Rect;
use crate::config::Mode;
use crate::detector::{Detection, Detector, EXTRA_BOX_QS};
use crate::image_prep;
use crate::jev::JevError;
use anyhow::Result;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::Arc;

pub const INDEX_HTML: &str = include_str!("../static/index.html");
const FAVICON_SVG: &str = include_str!("../static/favicon.svg");
const MAX_UPLOAD: usize = 40 * 1024 * 1024;

#[derive(Serialize)]
pub struct DetectResponse {
    #[serde(flatten)]
    pub detection: Detection,
    pub sent_width: u32,
    pub sent_height: u32,
    pub passthrough: bool,
    /// Up to 5 red artifact boxes for the overlay, ranked by confidence (index 0 = primary).
    /// Empty for authentic verdicts and non-Jev models. UI-only; never part of the eval path.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub boxes: Vec<BoxHit>,
}

/// One overlay box. `kind` is the artifact family it was found by (for a hover tooltip).
#[derive(Serialize)]
pub struct BoxHit {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
    pub confidence: Option<f64>,
    pub kind: String,
}

const BOX_THRESHOLD: f64 = 0.30;
const MAX_BOXES: usize = 5;

/// Rank the candidate boxes, drop near-duplicates, and gate on confidence — but always keep the
/// single best one so a "generated" verdict never shows zero boxes. (Rules R3–R6.)
fn combine_boxes(mut hits: Vec<(String, Rect, Option<f64>)>) -> Vec<BoxHit> {
    hits.sort_by(|a, b| {
        b.2.unwrap_or(0.0)
            .partial_cmp(&a.2.unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // de-dup: skip a box that overlaps an already-kept (higher-confidence) one
    let mut kept: Vec<(String, Rect, Option<f64>)> = Vec::new();
    for (k, r, c) in hits {
        if kept.iter().any(|(_, kr, _)| kr.iou(&r) > 0.5) {
            continue;
        }
        kept.push((k, r, c));
    }
    kept.into_iter()
        .enumerate()
        .filter(|(i, (_, _, c))| *i == 0 || c.unwrap_or(0.0) >= BOX_THRESHOLD)
        .take(MAX_BOXES)
        .map(|(_, (kind, r, confidence))| BoxHit {
            left: r.left,
            top: r.top,
            right: r.right,
            bottom: r.bottom,
            confidence,
            kind,
        })
        .collect()
}

pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

fn bad(e: impl std::fmt::Display) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, e.to_string())
}

/// One selectable model in the UI dropdown.
pub struct ModelChoice {
    pub label: String,
    /// Jev Box is Jev-only; other decision models get choice questions only.
    pub supports_box: bool,
    pub detector: Arc<Detector>,
}

/// Server state: the selectable models. The first one is the default.
pub struct AppState {
    pub models: Vec<ModelChoice>,
}

impl AppState {
    fn pick(&self, id: Option<&str>) -> Result<&ModelChoice, ApiError> {
        match id {
            None | Some("") => Ok(&self.models[0]),
            Some(id) => self
                .models
                .iter()
                .find(|m| m.detector.model() == id)
                .ok_or_else(|| bad(format!("unknown model `{id}`"))),
        }
    }
}

/// Single-model router (kept for tests and simple use).
pub fn router(detector: Arc<Detector>) -> Router {
    router_with(AppState {
        models: vec![ModelChoice {
            label: "TypeSafe Jev".into(),
            supports_box: true,
            detector,
        }],
    })
}

pub fn router_with(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/favicon.svg", get(favicon))
        .route("/api/health", get(health))
        .route("/api/detect", post(detect))
        .route("/api/shutdown", post(shutdown))
        .route("/logos/{file}", get(logo))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(Arc::new(state))
}

/// The Exit button posts here. Replies, then exits the process a beat later so the
/// response reaches the browser first. This is a single-user local tool, so a hard exit is fine.
async fn shutdown() -> impl IntoResponse {
    eprintln!("shutdown requested from the UI — stopping");
    tokio::spawn(async {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        std::process::exit(0);
    });
    Json(json!({ "ok": true, "message": "server stopping" }))
}

/// Model / generator-family logos from Wikimedia Commons (see static/logos/ATTRIBUTION.md),
/// embedded in the binary so the UI stays self-contained.
async fn logo(axum::extract::Path(file): axum::extract::Path<String>) -> Response {
    let (bytes, mime): (&'static [u8], &str) = match file.as_str() {
        "midjourney.svg" => (
            include_bytes!("../static/logos/midjourney.svg"),
            "image/svg+xml",
        ),
        "openai.svg" => (
            include_bytes!("../static/logos/openai.svg"),
            "image/svg+xml",
        ),
        "google.svg" => (
            include_bytes!("../static/logos/google.svg"),
            "image/svg+xml",
        ),
        "qwen.svg" => (include_bytes!("../static/logos/qwen.svg"), "image/svg+xml"),
        "bytedance.svg" => (
            include_bytes!("../static/logos/bytedance.svg"),
            "image/svg+xml",
        ),
        "grok.svg" => (include_bytes!("../static/logos/grok.svg"), "image/svg+xml"),
        "firefly.svg" => (
            include_bytes!("../static/logos/firefly.svg"),
            "image/svg+xml",
        ),
        "hunyuan.png" => (include_bytes!("../static/logos/hunyuan.png"), "image/png"),
        "kuaishou.png" => (include_bytes!("../static/logos/kuaishou.png"), "image/png"),
        "cloudflare.svg" => (
            include_bytes!("../static/logos/cloudflare.svg"),
            "image/svg+xml",
        ),
        "perplexity.svg" => (
            include_bytes!("../static/logos/perplexity.svg"),
            "image/svg+xml",
        ),
        "stability.png" => (include_bytes!("../static/logos/stability.png"), "image/png"),
        "jev.png" => (include_bytes!("../static/logos/jev.png"), "image/png"),
        "bfl.png" => (include_bytes!("../static/logos/bfl.png"), "image/png"),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    (
        [
            (axum::http::header::CONTENT_TYPE, mime),
            (axum::http::header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        bytes,
    )
        .into_response()
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn favicon() -> Response {
    (
        [(axum::http::header::CONTENT_TYPE, "image/svg+xml")],
        FAVICON_SVG,
    )
        .into_response()
}

async fn health(State(st): State<Arc<AppState>>) -> Json<Value> {
    let models: Vec<Value> = st
        .models
        .iter()
        .map(|m| json!({ "id": m.detector.model(), "label": m.label, "box": m.supports_box }))
        .collect();
    Json(json!({ "ok": true, "model": st.models[0].detector.model(), "models": models }))
}

async fn detect(
    State(st): State<Arc<AppState>>,
    mut mp: Multipart,
) -> Result<Json<DetectResponse>, ApiError> {
    let mut mode = Mode::Binary;
    let mut image = None;
    // Comma-separated option names to drop from the choice question (e.g. "real").
    let mut exclude: Vec<String> = Vec::new();
    let mut model_id: Option<String> = None;
    while let Some(field) = mp.next_field().await.map_err(bad)? {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "mode" => {
                let t = field.text().await.map_err(bad)?;
                mode = Mode::parse(t.trim()).ok_or_else(|| bad(format!("unknown mode `{t}`")))?;
            }
            "image" => image = Some(field.bytes().await.map_err(bad)?),
            "model" => model_id = Some(field.text().await.map_err(bad)?.trim().to_string()),
            "exclude" => {
                let t = field.text().await.map_err(bad)?;
                exclude = t
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
            }
            _ => {}
        }
    }
    let bytes = image.ok_or_else(|| bad("missing `image` field"))?;
    let prepared = tokio::task::spawn_blocking(move || image_prep::prepare(&bytes))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    let (sw, sh, pass) = (prepared.width, prepared.height, prepared.passthrough);
    let choice = st.pick(model_id.as_deref())?;
    let (detection, _raw) = choice
        .detector
        .detect_opts(&prepared, mode, &exclude, choice.supports_box)
        .await
        .map_err(|e| {
            eprintln!(
                "  detect error ({}, mode {}): {e}",
                choice.label,
                mode.number()
            );
            match e {
                JevError::Rejected { .. } => {
                    ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string())
                }
                _ => ApiError(StatusCode::BAD_GATEWAY, e.to_string()),
            }
        })?;
    // Multi-box overlay (UI only): a SEPARATE boxes-only call, so it can never affect the verdict
    // above (that came from the eval-identical request). Only when the verdict is "generated" and
    // the model supports Box. Primary box from the verdict call is included as a candidate.
    let mut boxes = Vec::new();
    if choice.supports_box && !detection.is_negative {
        let mut cand: Vec<(String, Rect, Option<f64>)> = Vec::new();
        if let Some(b) = detection.artifact_box {
            cand.push(("overall".into(), b, detection.box_confidence));
        }
        match choice.detector.detect_boxes(&prepared, EXTRA_BOX_QS).await {
            Ok(mut extra) => cand.append(&mut extra),
            Err(e) => eprintln!("  extra-box request failed (showing primary box only): {e}"),
        }
        boxes = combine_boxes(cand);
    }

    // Verbose per-request log so `serve` shows what's happening in the terminal.
    let conf = detection
        .confidence
        .map(|c| format!("{:.0}%", c * 100.0))
        .unwrap_or_else(|| "n/a".into());
    eprintln!(
        "  [{}] mode {} -> {} ({}) in {} ms, ${:.6}, sent {sw}x{sh}{}",
        choice.label,
        mode.number(),
        detection.verdict,
        conf,
        detection.latency_ms,
        detection.cost.unwrap_or(0.0),
        if pass {
            " (original bytes)"
        } else {
            " (resized)"
        },
    );
    Ok(Json(DetectResponse {
        detection,
        sent_width: sw,
        sent_height: sh,
        passthrough: pass,
        boxes,
    }))
}

pub async fn serve(state: AppState, port: u16, open: bool) -> Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let url = format!("http://{addr}");
    // Verbose startup banner so it's clear what's running.
    eprintln!("─────────────────────────────────────────────");
    eprintln!(" jev-gen-detect UI");
    eprintln!("   url:    {url}");
    for (i, m) in state.models.iter().enumerate() {
        let tag = if i == 0 { "default" } else { "option " };
        eprintln!(
            "   model:  [{tag}] {} — {}{}",
            m.label,
            m.detector.model(),
            if m.supports_box { "" } else { " (no box)" }
        );
    }
    eprintln!("   routes: GET /  ·  POST /api/detect  ·  GET /api/health  ·  POST /api/shutdown");
    eprintln!("   bound to 127.0.0.1 only · Exit button in the UI (or Ctrl-C) stops the server");
    eprintln!("─────────────────────────────────────────────");
    if open {
        open_browser(&url);
    }
    eprintln!("ready — waiting for requests (each detection logs a line below)");
    axum::serve(listener, router_with(state)).await?;
    Ok(())
}

/// Best-effort open the UI in the default browser. macOS `open`, Linux `xdg-open`, Windows `start`.
fn open_browser(url: &str) {
    let (cmd, args): (&str, &[&str]) = if cfg!(target_os = "macos") {
        ("open", &[])
    } else if cfg!(target_os = "windows") {
        ("cmd", &["/C", "start"])
    } else {
        ("xdg-open", &[])
    };
    match std::process::Command::new(cmd).args(args).arg(url).spawn() {
        Ok(_) => eprintln!("opening {url} in your browser ..."),
        Err(e) => eprintln!("couldn't auto-open the browser ({e}); open {url} manually"),
    }
}
