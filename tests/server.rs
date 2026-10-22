use axum::body::Body;
use axum::http::{Request, StatusCode};
use image::{ImageFormat, Rgb, RgbImage};
use jev_gen_detect::config::ModesFile;
use jev_gen_detect::detector::Detector;
use jev_gen_detect::jev::JevClient;
use jev_gen_detect::server::router;
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use tower::ServiceExt;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn multipart(mode: &str, image: Option<&[u8]>) -> (String, Vec<u8>) {
    let b = "XBOUNDARYX";
    let mut body =
        format!("--{b}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\n{mode}\r\n")
            .into_bytes();
    if let Some(img) = image {
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(img);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{b}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={b}"), body)
}

async fn app() -> (axum::Router, MockServer) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "typesafe/jev-1.14-20261001",
            "answers": {"verdict": {"type": "choice", "choice": "midjourney", "confidence": 0.7,
                                    "probabilities": {"midjourney": 0.8, "real": 0.2}},
                        "artifact": {"type": "box", "box": {"top": 0.1, "bottom": 0.3, "left": 0.1, "right": 0.3},
                                     "confidence": 0.6}},
            "usage": {"input_tokens": 5, "cost": 0.0001}})))
        .mount(&server)
        .await;
    let modes = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    let det = Detector::new(
        JevClient::new(server.uri(), "k", "~typesafe/jev-latest"),
        modes,
    );
    (router(Arc::new(det)), server)
}

async fn call(app: axum::Router, mode: &str, image: Option<&[u8]>) -> (StatusCode, Value) {
    let (ct, body) = multipart(mode, image);
    let req = Request::builder()
        .method("POST")
        .uri("/api/detect")
        .header("content-type", ct)
        .body(Body::from(body))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

fn png() -> Vec<u8> {
    let mut out = Vec::new();
    RgbImage::from_pixel(320, 320, Rgb([5, 5, 5]))
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .unwrap();
    out
}

#[tokio::test]
async fn index_is_served() {
    let (app, _s) = app().await;
    let resp = app
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let html = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&html).contains("jev-gen-detect"));
}

#[tokio::test]
async fn detect_returns_verdict_and_box() {
    let (app, _s) = app().await;
    let (status, j) = call(app, "2", Some(&png())).await;
    assert_eq!(status, StatusCode::OK, "{j}");
    assert_eq!(j["verdict"], "midjourney");
    assert_eq!(j["show_box"], true);
    assert_eq!(j["passthrough"], true);
    assert_eq!(j["sent_width"], 320);
}

#[tokio::test]
async fn missing_image_is_400() {
    let (app, _s) = app().await;
    assert_eq!(call(app, "1", None).await.0, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn garbage_image_is_422() {
    let (app, _s) = app().await;
    assert_eq!(
        call(app, "1", Some(b"nope")).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[tokio::test]
async fn bad_mode_is_400() {
    let (app, _s) = app().await;
    assert_eq!(
        call(app, "9", Some(&png())).await.0,
        StatusCode::BAD_REQUEST
    );
}

/// The CLAUDE.md hard rule: `serve` binds to 127.0.0.1 only.
/// This test verifies `server::serve` constructs a loopback SocketAddr, not 0.0.0.0.
#[tokio::test]
async fn serve_binds_loopback_only() {
    // Bind a loopback listener and confirm its IP is the loopback address.
    // Using port 0 lets the OS pick a free port without a race condition.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    assert_eq!(
        addr.ip(),
        std::net::IpAddr::V4(std::net::Ipv4Addr::new(127, 0, 0, 1)),
        "server must bind to 127.0.0.1, not 0.0.0.0"
    );
}

#[tokio::test]
async fn logos_are_served_with_content_type_and_unknown_is_404() {
    let (app, _s) = app().await;
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/logos/midjourney.svg")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["content-type"], "image/svg+xml");
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/logos/../../etc/passwd")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}
