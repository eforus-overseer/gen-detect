use jev_gen_detect::jev::{Answer, JevClient, JevError};
use serde_json::json;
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

#[tokio::test]
async fn parses_choice_and_box_answers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/decisions"))
        .and(header("authorization", "Bearer k"))
        .and(body_partial_json(json!({"model": "m", "state": ["s"]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    let d = c.decide(json!(["s"]), json!({})).await.unwrap();
    assert_eq!(d.model, "typesafe/jev-1.14-20261001");
    assert!((d.usage.cost - 0.00012).abs() < 1e-12);
    match &d.answers["verdict"] {
        Answer::Choice {
            choice,
            probabilities,
            ..
        } => {
            assert_eq!(choice, "generated");
            assert_eq!(probabilities["authentic"], 0.1);
        }
        other => panic!("unexpected {other:?}"),
    }
    match &d.answers["artifact"] {
        Answer::Locate { rect, confidence } => {
            assert_eq!(rect.left, 0.2);
            assert_eq!(*confidence, 0.7);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn retries_429_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "0"))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .with_priority(2)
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
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_string("bad key"))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    assert!(matches!(
        c.decide(json!([]), json!({})).await,
        Err(JevError::Fatal { status: 401, .. })
    ));
}

#[tokio::test]
async fn oversized_input_is_rejected_not_retried() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(413))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    assert!(matches!(
        c.decide(json!([]), json!({})).await,
        Err(JevError::Rejected { status: 413, .. })
    ));
}

#[tokio::test]
async fn malformed_body_is_a_shape_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"model": "m"})))
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    assert!(matches!(
        c.decide(json!([]), json!({})).await,
        Err(JevError::Shape(_))
    ));
}
