//! Local-only web UI. Binds to 127.0.0.1; never expose this publicly.

use crate::config::Mode;
use crate::detector::{Detection, Detector};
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
const MAX_UPLOAD: usize = 40 * 1024 * 1024;

#[derive(Serialize)]
pub struct DetectResponse {
    #[serde(flatten)]
    pub detection: Detection,
    pub sent_width: u32,
    pub sent_height: u32,
    pub passthrough: bool,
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

pub fn router(detector: Arc<Detector>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/health", get(health))
        .route("/api/detect", post(detect))
        .route("/api/shutdown", post(shutdown))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(detector)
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

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn health(State(d): State<Arc<Detector>>) -> Json<Value> {
    Json(json!({ "ok": true, "model": d.model() }))
}

async fn detect(
    State(d): State<Arc<Detector>>,
    mut mp: Multipart,
) -> Result<Json<DetectResponse>, ApiError> {
    let mut mode = Mode::Binary;
    let mut image = None;
    // Comma-separated option names to drop from the choice question (e.g. "real").
    let mut exclude: Vec<String> = Vec::new();
    while let Some(field) = mp.next_field().await.map_err(bad)? {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "mode" => {
                let t = field.text().await.map_err(bad)?;
                mode = Mode::parse(t.trim()).ok_or_else(|| bad(format!("unknown mode `{t}`")))?;
            }
            "image" => image = Some(field.bytes().await.map_err(bad)?),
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
    let (detection, _raw) = d
        .detect_excluding(&prepared, mode, &exclude)
        .await
        .map_err(|e| {
            eprintln!("  detect error (mode {}): {e}", mode.number());
            match e {
                JevError::Rejected { .. } => {
                    ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string())
                }
                _ => ApiError(StatusCode::BAD_GATEWAY, e.to_string()),
            }
        })?;
    // Verbose per-request log so `serve` shows what's happening in the terminal.
    let conf = detection
        .confidence
        .map(|c| format!("{:.0}%", c * 100.0))
        .unwrap_or_else(|| "n/a".into());
    eprintln!(
        "  mode {} -> {} ({}) in {} ms, ${:.6}, sent {sw}x{sh}{}",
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
    }))
}

pub async fn serve(detector: Arc<Detector>, port: u16, open: bool) -> Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let url = format!("http://{addr}");
    // Verbose startup banner so it's clear what's running.
    eprintln!("─────────────────────────────────────────────");
    eprintln!(" jev-gen-detect UI");
    eprintln!("   url:    {url}");
    eprintln!("   model:  {} (resolved per request)", detector.model());
    eprintln!("   routes: GET /  ·  POST /api/detect  ·  GET /api/health  ·  POST /api/shutdown");
    eprintln!("   bound to 127.0.0.1 only · Exit button in the UI (or Ctrl-C) stops the server");
    eprintln!("─────────────────────────────────────────────");
    if open {
        open_browser(&url);
    }
    eprintln!("ready — waiting for requests (each detection logs a line below)");
    axum::serve(listener, router(detector)).await?;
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
