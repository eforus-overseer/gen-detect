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
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(detector)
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
    let (detection, _raw) = d
        .detect_excluding(&prepared, mode, &exclude)
        .await
        .map_err(|e| match e {
            JevError::Rejected { .. } => ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
            _ => ApiError(StatusCode::BAD_GATEWAY, e.to_string()),
        })?;
    Ok(Json(DetectResponse {
        detection,
        sent_width: prepared.width,
        sent_height: prepared.height,
        passthrough: prepared.passthrough,
    }))
}

pub async fn serve(detector: Arc<Detector>, port: u16) -> Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!(
        "jev-gen-detect UI on http://{addr} (model {})",
        detector.model()
    );
    axum::serve(listener, router(detector)).await?;
    Ok(())
}
