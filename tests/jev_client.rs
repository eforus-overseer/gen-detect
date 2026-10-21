use jev_gen_detect::jev::{Answer, JevClient, JevError};
use serde_json::json;
use std::time::Duration;
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn ok_body() -> serde_json::Value {
    json!({
        "id": "gen-dec-1", "model": "typesafe/jev-1.14-20261001", "provider": "TypeSafe",
        "answers": {
            "verdict": {"type": "choice", "choice": "generated", "confidence": 0.8,
                        "probabilities": {"generated": 0.9, "authentic": 0.1}},
            "artifact": {"type": "box", "box": {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.6},
                         "confidence": 0.7}
        },
        "usage": {"input_tokens": 900, "output_tokens": 20, "cost": 0.00012}
    })
}

async fn respond_once(tmpl: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(tmpl)
        .expect(1)
        .mount(&server)
        .await;
    server
}

async fn decide_with(server: &MockServer) -> Result<jev_gen_detect::jev::Decision, JevError> {
    JevClient::new(server.uri(), "k", "m")
        .decide(json!([]), json!({}))
        .await
}

#[tokio::test]
async fn parses_choice_and_box_answers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/decisions"))
        .and(header("authorization", "Bearer k"))
        .and(header("content-type", "application/json"))
        .and(body_partial_json(json!({"model": "m", "state": ["s"]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    let d = c.decide(json!(["s"]), json!({})).await.unwrap();
    assert_eq!(d.model, "typesafe/jev-1.14-20261001");
    assert!((d.usage.cost.unwrap() - 0.00012).abs() < 1e-12);
    assert_eq!(d.usage.input_tokens, Some(900));
    match &d.answers["verdict"] {
        Answer::Choice {
            choice,
            probabilities,
            confidence,
        } => {
            assert_eq!(choice, "generated");
            assert_eq!(probabilities["authentic"], 0.1);
            assert_eq!(*confidence, Some(0.8));
        }
        other => panic!("unexpected {other:?}"),
    }
    match &d.answers["artifact"] {
        Answer::Locate { rect, confidence } => {
            assert_eq!(rect.left, 0.2);
            assert_eq!(*confidence, Some(0.7));
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn raw_keeps_provider() {
    let server = respond_once(ResponseTemplate::new(200).set_body_json(ok_body())).await;
    let d = decide_with(&server).await.unwrap();
    assert_eq!(d.raw["provider"], "TypeSafe");
}

#[tokio::test]
async fn trailing_slash_base_url_works() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/decisions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(format!("{}/", server.uri()), "k", "m");
    assert!(c.decide(json!([]), json!({})).await.is_ok());
}

#[tokio::test]
async fn retries_429_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "0"))
        .up_to_n_times(1)
        .with_priority(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .with_priority(2)
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m").with_max_attempts(3);
    assert!(c.decide(json!([]), json!({})).await.is_ok());
}

#[tokio::test]
async fn retries_408_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(408).insert_header("retry-after", "0"))
        .up_to_n_times(1)
        .with_priority(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .with_priority(2)
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m").with_max_attempts(3);
    assert!(c.decide(json!([]), json!({})).await.is_ok());
}

#[tokio::test]
async fn gives_up_after_max_attempts_on_5xx() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503).insert_header("retry-after", "0"))
        .expect(2)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m").with_max_attempts(2);
    assert!(matches!(
        c.decide(json!([]), json!({})).await,
        Err(JevError::Transient(_))
    ));
}

#[tokio::test]
async fn auth_failure_is_fatal_and_not_retried() {
    let server = respond_once(ResponseTemplate::new(401).set_body_string("bad key")).await;
    assert!(matches!(
        decide_with(&server).await,
        Err(JevError::Fatal { status: 401, .. })
    ));
}

#[tokio::test]
async fn billing_and_unknown_model_are_fatal() {
    for status in [402u16, 404] {
        let server = respond_once(ResponseTemplate::new(status)).await;
        match decide_with(&server).await {
            Err(JevError::Fatal { status: s, .. }) => assert_eq!(s, status),
            other => panic!("{status}: unexpected {other:?}"),
        }
    }
}

#[tokio::test]
async fn plain_403_is_fatal() {
    let server = respond_once(
        ResponseTemplate::new(403).set_body_json(json!({"error": {"message": "forbidden"}})),
    )
    .await;
    assert!(matches!(
        decide_with(&server).await,
        Err(JevError::Fatal { status: 403, .. })
    ));
}

#[tokio::test]
async fn moderation_403_is_rejected() {
    let server = respond_once(ResponseTemplate::new(403).set_body_json(json!({
        "error": {"message": "flagged", "metadata": {"flagged_input": "SECRET_PROMPT_TEXT", "reasons": ["violence", "hate"]}}
    })))
    .await;
    match decide_with(&server).await {
        Err(JevError::Rejected { status: 403, body }) => {
            assert_eq!(body, "flagged (reasons: violence, hate)");
            assert!(!body.contains("SECRET_PROMPT_TEXT"));
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn oversized_input_is_rejected_not_retried() {
    let server = respond_once(ResponseTemplate::new(413)).await;
    assert!(matches!(
        decide_with(&server).await,
        Err(JevError::Rejected { status: 413, .. })
    ));
}

#[tokio::test]
async fn bad_request_and_unprocessable_are_rejected() {
    for status in [400u16, 422] {
        let server = respond_once(ResponseTemplate::new(status)).await;
        match decide_with(&server).await {
            Err(JevError::Rejected { status: s, .. }) => assert_eq!(s, status),
            other => panic!("{status}: unexpected {other:?}"),
        }
    }
}

#[tokio::test]
async fn error_bodies_are_bounded_and_redacted() {
    let body = format!("{} key sk-or-abc123 leaked", "x".repeat(10_000));
    let server = respond_once(ResponseTemplate::new(400).set_body_string(body)).await;
    let err = decide_with(&server).await.unwrap_err();
    let msg = err.to_string();
    assert!(msg.len() <= 2100, "len {}", msg.len());
    assert!(!msg.contains("sk-or-abc123"));
    let server =
        respond_once(ResponseTemplate::new(400).set_body_string("bad key sk-or-abc123")).await;
    let msg = decide_with(&server).await.unwrap_err().to_string();
    assert!(!msg.contains("sk-or-abc123"));
    assert!(msg.contains("sk-or-<redacted>"));
}

#[tokio::test]
async fn key_straddling_the_cut_is_fully_redacted() {
    for start in 1985..=2000 {
        let body = format!("{}sk-or-abc123def{}", "x".repeat(start), "y".repeat(100));
        let server = respond_once(ResponseTemplate::new(400).set_body_string(body)).await;
        let msg = decide_with(&server).await.unwrap_err().to_string();
        let tail: String = msg.chars().skip(1960).collect();
        for frag in ["sk-or-a", "abc", "123", "def"] {
            assert!(!msg.contains(frag), "start {start}: {frag} leaked: {tail}");
        }
    }
}

#[tokio::test]
async fn configured_key_echoed_in_body_is_redacted() {
    let server = respond_once(
        ResponseTemplate::new(401).set_body_string("invalid key k-custom-999 for this account"),
    )
    .await;
    let err = JevClient::new(server.uri(), "k-custom-999", "m")
        .decide(json!([]), json!({}))
        .await
        .unwrap_err();
    match &err {
        JevError::Fatal { status: 401, body } => {
            assert!(!body.contains("k-custom-999"), "{body}");
            assert!(body.contains("<redacted>"), "{body}");
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn malformed_body_is_unparsed_and_keeps_raw() {
    let server =
        respond_once(ResponseTemplate::new(200).set_body_json(json!({"model": "m"}))).await;
    match decide_with(&server).await {
        Err(JevError::Unparsed { raw, .. }) => assert_eq!(raw["model"], "m"),
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn non_json_2xx_is_a_shape_error() {
    let server = respond_once(ResponseTemplate::new(200).set_body_string("<html>oops")).await;
    assert!(matches!(
        decide_with(&server).await,
        Err(JevError::Shape(_))
    ));
}

#[tokio::test]
async fn lenient_answers_and_missing_fields() {
    let server = respond_once(ResponseTemplate::new(200).set_body_json(json!({
        "answers": {
            "verdict": {"type": "choice", "choice": "authentic"},
            "nullconf": {"type": "choice", "choice": "x", "confidence": null},
            "score": {"type": "score", "value": 3},
            "artifact": {"type": "box", "box": "nope"}
        }
    })))
    .await;
    let d = decide_with(&server).await.unwrap();
    assert_eq!(d.model, "<unknown>");
    assert_eq!(d.usage.cost, None);
    assert_eq!(d.usage.input_tokens, None);
    match &d.answers["verdict"] {
        Answer::Choice {
            choice, confidence, ..
        } => {
            assert_eq!(choice, "authentic");
            assert_eq!(*confidence, None);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(matches!(
        &d.answers["nullconf"],
        Answer::Choice {
            confidence: None,
            ..
        }
    ));
    assert!(matches!(d.answers["score"], Answer::Other));
    assert!(matches!(d.answers["artifact"], Answer::Other));
}

#[tokio::test]
async fn connect_refused_is_retried_then_transient() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let c = JevClient::new(format!("http://127.0.0.1:{port}"), "k", "m").with_max_attempts(2);
    let res = tokio::time::timeout(Duration::from_secs(15), c.decide(json!([]), json!({})))
        .await
        .expect("no hang");
    assert!(matches!(res, Err(JevError::Transient(_))));
}

#[test]
fn client_debug_redacts_api_key() {
    let c = JevClient::new("http://x", "sk-or-secret", "m");
    let s = format!("{:?}", c.clone());
    assert!(!s.contains("sk-or-secret"));
    assert!(s.contains("<redacted>"));
}
