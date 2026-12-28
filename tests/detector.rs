use gen_detect::boxes::Rect;
use gen_detect::config::{Mode, ModesFile};
use gen_detect::detector::{
    build_questions, build_questions_ordered, build_state, interpret, Detector,
};
use gen_detect::image_prep::prepare;
use gen_detect::jev::{parse_decision, Decision, JevClient, JevError};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::json;
use std::io::Cursor;
use std::path::Path;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn modes() -> ModesFile {
    ModesFile::load(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/config/modes.toml"
    )))
    .unwrap()
}

fn png(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    RgbImage::from_pixel(w, h, Rgb([10, 20, 30]))
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .unwrap();
    out
}

fn decision(verdict: &str) -> Decision {
    parse_decision(
        &json!({
            "model": "typesafe/jev-1.14-20261001",
            "answers": {
                "verdict": {"type": "choice", "choice": verdict, "confidence": 0.6,
                            "probabilities": {"generated": 0.8, "authentic": 0.2}},
                "artifact": {"type": "box", "box": {"top": 0.0, "bottom": 1.0, "left": 0.25, "right": 0.5},
                             "confidence": 0.9}
            },
            "usage": {"input_tokens": 1, "cost": 0.0002}
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn questions_contain_choice_and_box_with_ordered_criteria() {
    let m = modes();
    let q = build_questions(m.get(Mode::Generator), &m.box_instructions, &[], true);
    assert_eq!(q["verdict"]["type"], "choice");
    let keys: Vec<_> = q["verdict"]["criteria"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        keys,
        [
            "real",
            "midjourney",
            "stable_diffusion",
            "flux",
            "openai",
            "google",
            "qwen",
            "seedream",
            "hunyuan",
            "kling",
            "grok",
            "firefly",
            "ideogram",
            "gan",
            "other_diffusion"
        ]
    );
    assert_eq!(q["artifact"]["type"], "box");
    assert!(q["artifact"].get("criteria").is_none());
}

#[test]
fn build_questions_drops_excluded_options_but_keeps_at_least_two() {
    let m = modes();
    // Mode 1 said generated → Mode 2 excludes `real`.
    let q = build_questions(
        m.get(Mode::Generator),
        &m.box_instructions,
        &["real".into()],
        true,
    );
    let keys: Vec<_> = q["verdict"]["criteria"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        keys,
        [
            "midjourney",
            "stable_diffusion",
            "flux",
            "openai",
            "google",
            "qwen",
            "seedream",
            "hunyuan",
            "kling",
            "grok",
            "firefly",
            "ideogram",
            "gan",
            "other_diffusion"
        ]
    );

    // Excluding down to one option is ignored: Mode 1 keeps both of its options.
    let q1 = build_questions(
        m.get(Mode::Binary),
        &m.box_instructions,
        &["generated".into(), "authentic".into()],
        true,
    );
    assert_eq!(q1["verdict"]["criteria"].as_object().unwrap().len(), 2);
}

#[test]
fn no_box_omits_the_box_question() {
    // Non-Jev decision models (e.g. perplexity/pplx-decider) don't support box.
    let m = modes();
    let q = build_questions(m.get(Mode::Binary), &m.box_instructions, &[], false);
    assert_eq!(q["verdict"]["type"], "choice");
    assert!(q.get("artifact").is_none());
}

#[test]
fn state_is_caption_then_image_part() {
    let img = prepare(&png(300, 300)).unwrap();
    let s = build_state("Image under review:", &img);
    assert_eq!(s[0], "Image under review:");
    assert_eq!(s[1]["type"], "image_url");
    assert!(s[1]["image_url"]["url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));
}

#[test]
fn generated_verdict_shows_box_mapped_out_of_padding() {
    let m = modes();
    let content = Rect {
        left: 0.25,
        right: 0.75,
        top: 0.0,
        bottom: 1.0,
    };
    let d = interpret(
        &decision("generated"),
        Mode::Binary,
        m.get(Mode::Binary),
        &content,
        42,
    )
    .unwrap();
    assert_eq!(d.verdict, "generated");
    assert!(!d.is_negative && d.show_box);
    let b = d.artifact_box.unwrap();
    assert!((b.left - 0.0).abs() < 1e-12 && (b.right - 0.5).abs() < 1e-12);
    assert_eq!(d.box_confidence, Some(0.9));
    assert_eq!(d.model, "typesafe/jev-1.14-20261001");
    assert_eq!(d.latency_ms, 42);
    assert!((d.cost.unwrap() - 0.0002).abs() < 1e-12);
    assert_eq!(d.confidence, Some(0.6));
}

#[test]
fn authentic_verdict_hides_box_but_keeps_it() {
    let m = modes();
    let d = interpret(
        &decision("authentic"),
        Mode::Binary,
        m.get(Mode::Binary),
        &Rect::full(),
        1,
    )
    .unwrap();
    assert!(d.is_negative);
    assert!(!d.show_box);
    assert!(d.artifact_box.is_some());
}

#[test]
fn missing_verdict_is_a_shape_error() {
    let m = modes();
    let d = parse_decision(r#"{"model":"x","answers":{}}"#).unwrap();
    assert!(matches!(
        interpret(&d, Mode::Binary, m.get(Mode::Binary), &Rect::full(), 0),
        Err(JevError::Shape(_))
    ));
}

#[tokio::test]
async fn detect_end_to_end_against_mock() {
    let server = MockServer::start().await;
    // Box sits inside the content band so un-padding produces non-trivial coordinates.
    let mock_body = json!({
        "model": "typesafe/jev-1.14-20261001",
        "answers": {
            "verdict": {"type": "choice", "choice": "generated", "confidence": 0.6,
                        "probabilities": {"generated": 0.8, "authentic": 0.2}},
            "artifact": {"type": "box",
                         "box": {"top": 0.5, "bottom": 0.7, "left": 0.2, "right": 0.8},
                         "confidence": 0.9}
        },
        "usage": {"input_tokens": 1, "cost": 0.0002}
    });
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(mock_body))
        .mount(&server)
        .await;
    let det = Detector::new(
        JevClient::new(server.uri(), "k", "~typesafe/jev-latest"),
        modes(),
    );
    // 4000×100 → target (1568, 39) → canvas (1568, 256); content is centred in the padding.
    let img = prepare(&png(4000, 100)).unwrap();
    assert!(
        !img.passthrough,
        "image should be padded, not passed through"
    );
    let (d, raw) = det.detect(&img, Mode::Binary).await.unwrap();
    assert_eq!(d.verdict, "generated");
    assert_eq!(raw["model"], "typesafe/jev-1.14-20261001");
    // Verify box un-padding: left/right are unchanged (no horizontal padding); top is lifted
    // out of the gray band and is therefore > 0; bottom clamps to 1.0.
    let b = d.artifact_box.unwrap();
    assert!((b.left - 0.2).abs() < 1e-9, "left = {}", b.left);
    assert!((b.right - 0.8).abs() < 1e-9, "right = {}", b.right);
    assert!(
        b.top > 0.0,
        "top should be un-padded above zero, got {}",
        b.top
    );
    assert!((b.bottom - 1.0).abs() < 1e-9, "bottom = {}", b.bottom);
}

#[test]
fn build_questions_ordered_sends_options_in_the_given_order() {
    let m = modes();
    let order: Vec<String> = ["real", "gan", "flux", "openai"].map(String::from).to_vec();
    // Order lists only kept options; excluded ones stay out even if listed elsewhere.
    let exclude: Vec<String> = m
        .get(Mode::Generator)
        .option_names()
        .into_iter()
        .filter(|o| !order.contains(o))
        .collect();
    let q = build_questions_ordered(
        m.get(Mode::Generator),
        &m.box_instructions,
        &exclude,
        false,
        Some(&order),
    );
    let keys: Vec<_> = q["verdict"]["criteria"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(keys, order);
    assert!(q.get("artifact").is_none());
}

#[test]
fn face_mod_questions_use_direct_prompt_and_real_deepfake_states() {
    let m = modes();
    let q = build_questions(m.get(Mode::FaceMod), &m.box_instructions, &[], false);
    assert_eq!(q["verdict"]["type"], "choice");
    assert!(q["verdict"]["instructions"]
        .as_str()
        .unwrap()
        .starts_with("Is this a deepfake image, meaning at least one person's face was swapped"));
    let crit = q["verdict"]["criteria"].as_object().unwrap();
    let names: Vec<_> = crit.keys().map(String::as_str).collect();
    assert_eq!(names, ["real", "deepfake"]);
    assert!(q.get("artifact").is_none());
}

#[test]
fn face_mod_real_is_negative_and_deepfake_is_not() {
    let m = modes();
    let real = interpret(
        &decision("real"),
        Mode::FaceMod,
        m.get(Mode::FaceMod),
        &Rect::full(),
        0,
    )
    .unwrap();
    assert!(real.is_negative);
    assert!(!real.show_box);
    assert_eq!(real.mode, Mode::FaceMod);
    let fake = interpret(
        &decision("deepfake"),
        Mode::FaceMod,
        m.get(Mode::FaceMod),
        &Rect::full(),
        0,
    )
    .unwrap();
    assert!(!fake.is_negative);
    assert_eq!(serde_json::to_value(&fake).unwrap()["mode"], "face_mod");
}

#[tokio::test]
async fn face_mod_detect_sends_face_mod_prompt_without_box() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "google/gemini-decision-2",
            "answers": {"verdict": {"type": "choice", "choice": "deepfake", "confidence": 0.8,
                                    "probabilities": {"deepfake": 0.8, "real": 0.2}}},
            "usage": {"input_tokens": 5, "cost": 0.0001}})))
        .mount(&server)
        .await;
    let det = Detector::new(
        JevClient::new(server.uri(), "k", "google/gemini-decision-2"),
        modes(),
    );
    let img = prepare(&png(320, 320)).unwrap();
    let (d, _) = det
        .detect_opts(&img, Mode::FaceMod, &[], false)
        .await
        .unwrap();
    assert_eq!(d.verdict, "deepfake");
    assert!(!d.is_negative);
    let reqs = server.received_requests().await.unwrap();
    assert_eq!(reqs.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&reqs[0].body).unwrap();
    let qs = &body["questions"];
    assert!(qs.get("artifact").is_none(), "{qs}");
    assert!(qs["verdict"]["criteria"].get("deepfake").is_some(), "{qs}");
    assert!(qs["verdict"]["criteria"].get("generated").is_none(), "{qs}");
    assert_eq!(body["state"][0], "Image under review:");
}
