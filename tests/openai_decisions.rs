use gen_detect::detector::{build_questions, build_state, VERDICT_Q};
use gen_detect::jev::{
    is_openai_direct_model, openai_cost, openai_request, parse_openai_decision, Answer, JevClient,
    JevError, Provider,
};
use serde_json::json;
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn openai_body() -> serde_json::Value {
    json!({
        "model": "gpt-6-luna",
        "answers": [{
            "type": "choice",
            "name": null,
            "choice": "authentic",
            "probabilities": [
                {"value": "generated", "probability": 0.39},
                {"value": "authentic", "probability": 0.61}
            ],
            "confidence": 0.22
        }],
        "usage": {
            "input_tokens": 3189,
            "input_tokens_details": {
                "cached_tokens": 0,
                "cache_write_tokens": 3081,
                "cache_write_tokens_details": {"ttl_30m_tokens": 3081, "ttl_12h_tokens": 0}
            },
            "output_tokens": 0,
            "total_tokens": 3189
        }
    })
}

#[test]
fn direct_model_ids_are_recognised() {
    for m in [
        "gpt-6-luna",
        "openai/gpt-6-luna",
        "openai-direct/gpt-6-luna",
    ] {
        assert!(is_openai_direct_model(m), "{m}");
    }
    // OpenRouter's name for the model stays on OpenRouter.
    for m in [
        "openai/gpt-6-luna-decisions",
        "~typesafe/jev-latest",
        "google/gemini-decision-1",
    ] {
        assert!(!is_openai_direct_model(m), "{m}");
    }
}

#[test]
fn request_maps_state_and_choice_questions_and_drops_box() {
    let state = json!([
        "Image under review:",
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    ]);
    let questions = json!({
        "verdict": {"type": "choice", "instructions": "Generated?", "criteria": {
            "generated": "AI made.", "authentic": "Camera."}},
        "artifact": {"type": "box", "instructions": "where"}
    });
    let req = openai_request("gpt-6-luna", &state, &questions);
    assert_eq!(req["model"], "gpt-6-luna");
    assert_eq!(
        req["input"],
        json!([{"role": "user", "content": [
            {"type": "input_text", "text": "Image under review:"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64,AAAA"}
        ]}])
    );
    let qs = req["questions"].as_array().unwrap();
    assert_eq!(qs.len(), 1, "box question must be dropped");
    assert_eq!(qs[0]["type"], "choice");
    assert_eq!(qs[0]["name"], "verdict");
    assert_eq!(qs[0]["instructions"], "Generated?");
    assert_eq!(
        qs[0]["choices"],
        json!([
            {"value": "generated", "description": "AI made."},
            {"value": "authentic", "description": "Camera."}
        ])
    );
    assert!(req.get("state").is_none());
}

#[test]
fn request_keeps_option_order_and_descriptions_from_modes() {
    let modes =
        gen_detect::config::ModesFile::load(std::path::Path::new("config/modes.toml")).unwrap();
    let m = modes.get(gen_detect::config::Mode::Generator);
    let q = build_questions(m, &modes.box_instructions, &[], false);
    let state = build_state(&modes.state_caption, &dummy_image());
    let req = openai_request("gpt-6-luna", &state, &q);
    let choices = req["questions"][0]["choices"].as_array().unwrap();
    let names: Vec<&str> = choices
        .iter()
        .map(|c| c["value"].as_str().unwrap())
        .collect();
    assert_eq!(names, m.option_names());
    assert_eq!(choices.len(), 15);
    for (c, o) in choices.iter().zip(&m.options) {
        assert_eq!(c["description"], o.description);
    }
}

fn dummy_image() -> gen_detect::image_prep::PreparedImage {
    // 300x300 white PNG, within the passthrough limits.
    let mut buf = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_pixel(300, 300, image::Rgb([255, 255, 255]))
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    gen_detect::image_prep::prepare(buf.get_ref()).unwrap()
}

#[test]
fn parses_array_answers_and_probability_list() {
    let d = parse_openai_decision(&openai_body().to_string()).unwrap();
    assert_eq!(d.model, "gpt-6-luna");
    match &d.answers[VERDICT_Q] {
        Answer::Choice {
            choice,
            confidence,
            probabilities,
        } => {
            assert_eq!(choice, "authentic");
            assert_eq!(*confidence, Some(0.22));
            assert_eq!(probabilities["generated"], 0.39);
            assert_eq!(probabilities["authentic"], 0.61);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(d.usage.input_tokens, Some(3189));
    // 108 plain tokens at $0.10/1M + 3081 cache-write tokens at $0.125/1M
    let want = (108.0 * 0.10 + 3081.0 * 0.125) / 1e6;
    assert!(
        (d.usage.cost.unwrap() - want).abs() < 1e-12,
        "{:?}",
        d.usage.cost
    );
    assert_eq!(d.raw["usage"]["total_tokens"], 3189);
}

#[test]
fn named_answers_keep_their_names() {
    let mut body = openai_body();
    body["answers"][0]["name"] = json!("which");
    let d = parse_openai_decision(&body.to_string()).unwrap();
    assert!(d.answers.contains_key("which"));
}

#[test]
fn openrouter_shaped_answers_are_rejected_for_openai() {
    let err = parse_openai_decision(r#"{"answers": {"verdict": {}} }"#).unwrap_err();
    assert!(matches!(err, JevError::Unparsed { .. }));
}

#[test]
fn cost_uses_each_token_class() {
    // plain 100, cached 1000, 30m write 200, 12h write 50
    let u = json!({"input_tokens": 1350, "input_tokens_details": {
        "cached_tokens": 1000, "cache_write_tokens": 250,
        "cache_write_tokens_details": {"ttl_30m_tokens": 200, "ttl_12h_tokens": 50}}});
    let want = (100.0 * 0.10 + 1000.0 * 0.01 + 200.0 * 0.125 + 50.0 * 0.25) / 1e6;
    assert!((openai_cost(&u).unwrap() - want).abs() < 1e-15);

    // no details: everything is plain input
    let u = json!({"input_tokens": 2000});
    assert!((openai_cost(&u).unwrap() - 2000.0 * 0.10 / 1e6).abs() < 1e-15);

    // writes without a TTL breakdown count as 30-minute writes
    let u = json!({"input_tokens": 1000, "input_tokens_details": {"cache_write_tokens": 1000}});
    assert!((openai_cost(&u).unwrap() - 1000.0 * 0.125 / 1e6).abs() < 1e-15);

    // long context (>272K input tokens) doubles every rate
    let u = json!({"input_tokens": 300_000});
    assert!((openai_cost(&u).unwrap() - 300_000.0 * 0.20 / 1e6).abs() < 1e-15);

    assert_eq!(openai_cost(&json!({})), None);
}

#[tokio::test]
async fn client_posts_openai_shape_and_parses_reply() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/decisions"))
        .and(header("authorization", "Bearer k"))
        .and(body_partial_json(json!({
            "model": "gpt-6-luna",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "s"}]}],
            "questions": [{"type": "choice", "name": "verdict"}]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_body()))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new_openai(server.uri(), "k");
    assert_eq!(c.provider(), Provider::OpenAi);
    let d = c
        .decide(
            json!(["s"]),
            json!({"verdict": {"type": "choice", "instructions": "?", "criteria": {"a": "", "b": ""}}}),
        )
        .await
        .unwrap();
    assert!(matches!(d.answers[VERDICT_Q], Answer::Choice { .. }));
    let sent: serde_json::Value =
        serde_json::from_slice(&server.received_requests().await.unwrap()[0].body).unwrap();
    assert!(sent.get("state").is_none(), "{sent}");
}

#[tokio::test]
async fn openrouter_client_still_sends_state() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/decisions"))
        .and(body_partial_json(json!({"model": "m", "state": ["s"]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "m", "answers": {"verdict": {"type": "choice", "choice": "a",
            "probabilities": {"a": 1.0}}}, "usage": {"cost": 0.1}})))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    assert_eq!(c.provider(), Provider::OpenRouter);
    assert!(c.decide(json!(["s"]), json!({})).await.is_ok());
}
