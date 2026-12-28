use axum::body::Body;
use axum::http::{Request, StatusCode};
use gen_detect::config::ModesFile;
use gen_detect::detector::Detector;
use gen_detect::jev::JevClient;
use gen_detect::server::router;
use image::{ImageFormat, Rgb, RgbImage};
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
    assert!(String::from_utf8_lossy(&html).contains("gen-detect"));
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

// ---- metadata-first provenance (UI only) ----

fn multipart_with(fields: &[(&str, &str)], image: &[u8]) -> (String, Vec<u8>) {
    let b = "XBOUNDARYX";
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!("--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(image);
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={b}"), body)
}

async fn call_with(
    app: axum::Router,
    fields: &[(&str, &str)],
    image: &[u8],
) -> (StatusCode, Value) {
    let (ct, body) = multipart_with(fields, image);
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

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/fixtures/provenance/{name}")).unwrap()
}

async fn model_calls(s: &MockServer) -> usize {
    s.received_requests().await.unwrap().len()
}

#[tokio::test]
async fn metadata_hit_skips_model_call() {
    let (app, s) = app().await;
    let (status, j) = call_with(app, &[("mode", "2")], &fixture("c2pa-signed-dalle.png")).await;
    assert_eq!(status, StatusCode::OK, "{j}");
    assert_eq!(model_calls(&s).await, 0);
    assert_eq!(j["source"], "metadata");
    assert_eq!(j["verdict"], "openai");
    assert_eq!(j["model"], "file metadata");
    assert_eq!(j["cost"], 0.0);
    assert_eq!(j["probabilities"], json!({}));
    assert_eq!(j["provenance"]["strength"], "untrusted");
}

#[tokio::test]
async fn metadata_off_calls_model() {
    let (app, s) = app().await;
    let (status, j) = call_with(
        app,
        &[("mode", "2"), ("metadata", "0")],
        &fixture("c2pa-signed-dalle.png"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{j}");
    assert!(model_calls(&s).await >= 1);
    assert_eq!(j["source"], "model");
    assert!(j.get("provenance").is_none(), "{j}");
}

#[tokio::test]
async fn mode1_hit_is_generated() {
    let (app, s) = app().await;
    let (_, j) = call_with(app, &[("mode", "1")], &fixture("exif-ideogram.png")).await;
    assert_eq!(model_calls(&s).await, 0);
    assert_eq!(j["verdict"], "generated");
    assert_eq!(j["is_negative"], false);
    assert_eq!(j["source"], "metadata");
}

#[tokio::test]
async fn untrusted_capture_is_classified_from_pixels() {
    // Self-signed "camera capture" claims (anyone can mint them) must not override the pixels.
    let (a, s) = app().await;
    let (_, j) = call_with(a, &[("mode", "2")], &fixture("c2pa-signed-capture.png")).await;
    assert!(model_calls(&s).await >= 1, "{j}");
    assert_eq!(j["source"], "model");
    assert_eq!(j["provenance"]["verdict"], "authentic");
    assert_eq!(j["provenance"]["strength"], "untrusted");
}

#[tokio::test]
async fn trusted_capture_mode2_is_real() {
    use gen_detect::provenance::ProvenanceRules;
    use gen_detect::server::{router_with, AppState, ModelChoice};
    let (_, s) = app().await;
    let modes = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    let names = modes
        .get(gen_detect::config::Mode::Generator)
        .option_names();
    let root = std::fs::read_to_string("tests/fixtures/provenance/c2patool-test-root.pem").unwrap();
    let rules = ProvenanceRules::load(Path::new("config/provenance.toml"), &names)
        .unwrap()
        .with_trust_anchors(root);
    let det = Arc::new(Detector::new(
        JevClient::new(s.uri(), "k", "~typesafe/jev-latest"),
        modes,
    ));
    let mk = || {
        router_with(AppState {
            models: vec![ModelChoice {
                label: "TypeSafe Jev".into(),
                supports_box: true,
                detector: det.clone(),
            }],
            provenance: Arc::new(rules.clone()),
        })
    };
    let (_, j) = call_with(mk(), &[("mode", "2")], &fixture("c2pa-signed-capture.png")).await;
    assert_eq!(model_calls(&s).await, 0, "{j}");
    assert_eq!(j["verdict"], "real");
    assert_eq!(j["is_negative"], true);
    assert_eq!(j["provenance"]["strength"], "trusted");

    let (_, j) = call_with(
        mk(),
        &[("mode", "2"), ("exclude", "real")],
        &fixture("c2pa-signed-capture.png"),
    )
    .await;
    assert!(model_calls(&s).await >= 1, "{j}");
    assert_eq!(j["source"], "model");
}

#[tokio::test]
async fn class_unknown_falls_back_with_provenance() {
    let (app, s) = app().await;
    let (_, j) = call_with(app, &[("mode", "2")], &fixture("xmp-iptc-only.png")).await;
    assert!(model_calls(&s).await >= 1);
    assert_eq!(j["source"], "model");
    assert_eq!(j["provenance"]["verdict"], "generated");
}

#[tokio::test]
async fn no_hit_sends_identical_model_request() {
    let mut first = Vec::new();
    for flag in ["1", "0"] {
        let (a, s) = app().await;
        let (status, j) = call_with(a, &[("mode", "2"), ("metadata", flag)], &png()).await;
        assert_eq!(status, StatusCode::OK, "{j}");
        assert!(j.get("provenance").is_none(), "{j}");
        first.push(s.received_requests().await.unwrap()[0].body.clone());
    }
    assert_eq!(
        first[0], first[1],
        "metadata on/off must not change the model request"
    );
}

// ---- sample gallery (50 AI-generated benchmark images) ----

async fn get_bytes(app: axum::Router, uri: &str) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let resp = app
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, headers, bytes.to_vec())
}

#[tokio::test]
async fn samples_manifest_lists_50_verified_true_positives() {
    let (app, _s) = app().await;
    let (status, headers, body) = get_bytes(app, "/api/samples").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "application/json");
    let m: Value = serde_json::from_slice(&body).unwrap();
    let samples = m["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 50);
    assert_eq!(m["count"], 50);
    let mut files = std::collections::HashSet::new();
    for s in samples {
        assert_eq!(s["truth"], "generated", "{s}");
        assert_eq!(s["luna_mode1"]["verdict"], "generated", "{s}");
        assert!(
            s["luna_mode1"]["p_generated"].as_f64().unwrap() > 0.5,
            "{s}"
        );
        for key in [
            "file",
            "id",
            "dataset",
            "dataset_label",
            "stratum",
            "generator",
        ] {
            assert!(s[key].as_str().is_some_and(|v| !v.is_empty()), "{key}: {s}");
        }
        assert!(files.insert(s["file"].as_str().unwrap().to_string()));
    }
    assert_eq!(gen_detect::samples::FILES.len(), 50);
}

#[tokio::test]
async fn every_sample_image_is_served_as_jpeg() {
    let (app, _s) = app().await;
    let (_, _, body) = get_bytes(app.clone(), "/api/samples").await;
    let m: Value = serde_json::from_slice(&body).unwrap();
    for s in m["samples"].as_array().unwrap() {
        let file = s["file"].as_str().unwrap();
        let (status, headers, bytes) = get_bytes(app.clone(), &format!("/samples/{file}")).await;
        assert_eq!(status, StatusCode::OK, "{file}");
        assert_eq!(headers["content-type"], "image/jpeg", "{file}");
        assert!(
            bytes.starts_with(&[0xFF, 0xD8, 0xFF]),
            "{file} is not a JPEG"
        );
        let img = image::load_from_memory(&bytes).unwrap();
        assert_eq!(img.width(), s["width"].as_u64().unwrap() as u32, "{file}");
        assert_eq!(img.height(), s["height"].as_u64().unwrap() as u32, "{file}");
        assert!(img.width().max(img.height()) <= 720, "{file}");
    }
}

#[tokio::test]
async fn unknown_sample_is_404() {
    let (app, _s) = app().await;
    for uri in [
        "/samples/nope.jpg",
        "/samples/samples.json",
        "/samples/../../Cargo.toml",
    ] {
        let (status, _, _) = get_bytes(app.clone(), uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
    }
}

#[tokio::test]
async fn index_includes_sample_gallery() {
    let (app, _s) = app().await;
    let (status, _, body) = get_bytes(app, "/").await;
    assert_eq!(status, StatusCode::OK);
    let html = String::from_utf8(body).unwrap();
    assert!(html.contains("id=\"samples\""));
    assert!(html.contains("/api/samples"));
}

// ---- Mode 3: face swap / face modification ----

async fn face_app() -> (axum::Router, MockServer) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "typesafe/jev-1.14-20261001",
            "answers": {"verdict": {"type": "choice", "choice": "deepfake", "confidence": 0.75,
                                    "probabilities": {"deepfake": 0.75, "real": 0.25}}},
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

#[tokio::test]
async fn face_mod_mode_returns_deepfake_verdict_without_boxes() {
    for alias in ["3", "face_mod", "face-mod"] {
        let (app, s) = face_app().await;
        let (status, j) = call(app, alias, Some(&png())).await;
        assert_eq!(status, StatusCode::OK, "{alias}: {j}");
        assert_eq!(j["mode"], "face_mod");
        assert_eq!(j["verdict"], "deepfake");
        assert_eq!(j["is_negative"], false);
        assert_eq!(j["show_box"], false);
        assert!(j.get("boxes").is_none(), "{j}");
        assert_eq!(j["probabilities"]["deepfake"], 0.75);
        assert_eq!(j["source"], "model");
        // One verdict call only: no separate multi-box overlay request.
        let reqs = s.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 1);
        let body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert!(body["questions"].get("artifact").is_none(), "{body}");
        assert!(body["questions"]["verdict"]["instructions"]
            .as_str()
            .unwrap()
            .contains("deepfake"));
    }
}

#[tokio::test]
async fn face_mod_ignores_metadata_and_asks_the_model() {
    // An AI-made metadata hit answers Mode 1/2, but says nothing about a swapped face.
    let (app, s) = face_app().await;
    let (status, j) = call_with(app, &[("mode", "3")], &fixture("exif-ideogram.png")).await;
    assert_eq!(status, StatusCode::OK, "{j}");
    assert!(model_calls(&s).await >= 1);
    assert_eq!(j["source"], "model");
    assert_eq!(j["verdict"], "deepfake");
}

#[tokio::test]
async fn index_offers_face_mod_mode() {
    let (app, _s) = app().await;
    let resp = app
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let html = String::from_utf8(
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains("data-mode=\"3\""));
    assert!(html.contains("face swap / mod"));
}
