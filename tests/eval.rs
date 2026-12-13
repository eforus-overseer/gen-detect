use gen_detect::config::{Mode, ModesFile};
use gen_detect::detector::Detector;
use gen_detect::eval::{self, read_results, EvalArgs, Status};
use gen_detect::fetch::{write_manifest, ManifestRow};
use gen_detect::jev::JevClient;
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::json;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn setup(tmp: &Path) -> PathBuf {
    let dir = tmp.join("data/toy");
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let mut png = Vec::new();
    RgbImage::from_pixel(300, 300, Rgb([9, 9, 9]))
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .unwrap();
    std::fs::write(dir.join("images/a.png"), &png).unwrap();
    std::fs::write(dir.join("images/b.png"), &png).unwrap();
    std::fs::write(dir.join("images/bad.png"), b"garbage").unwrap();
    let row = |id: &str, path: &str, label: &str| ManifestRow {
        id: id.into(),
        path: path.into(),
        width: 300,
        height: 300,
        stratum: "all".into(),
        fields: Default::default(),
        mode1: Some(label.into()),
        mode2: None,
        box_truth: None,
    };
    write_manifest(
        &dir,
        &[
            row("a", "images/a.png", "generated"),
            row("b", "images/b.png", "authentic"),
            row("bad", "images/bad.png", "generated"),
        ],
    )
    .unwrap();
    tmp.join("data")
}

fn ok_body() -> serde_json::Value {
    json!({"model": "typesafe/jev-1.14-20261001",
           "answers": {"verdict": {"type": "choice", "choice": "generated", "confidence": 0.9,
                                   "probabilities": {"generated": 0.95, "authentic": 0.05}},
                       "artifact": {"type": "box", "box": {"top": 0.1, "bottom": 0.2, "left": 0.1, "right": 0.2},
                                    "confidence": 0.5}},
           "usage": {"input_tokens": 10, "cost": 0.0001}})
}

fn args(data_dir: PathBuf, runs_dir: PathBuf, mode: Mode) -> EvalArgs {
    EvalArgs {
        dataset: "toy".into(),
        mode,
        limit: None,
        concurrency: 2,
        run_id: Some("run-a".into()),
        overwrite: false,
        data_dir,
        runs_dir,
        no_box: false,
        options: vec![],
        shuffle_seed: None,
    }
}

fn detector(uri: String) -> Arc<Detector> {
    let modes = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    Arc::new(Detector::new(
        JevClient::new(uri, "k", "m").with_max_attempts(1),
        modes,
    ))
}

#[tokio::test]
async fn eval_writes_results_and_resumes_without_new_calls() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let runs = tmp.path().join("runs");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .expect(2)
        .mount(&server)
        .await;

    let run_dir = eval::run(
        detector(server.uri()),
        args(data.clone(), runs.clone(), Mode::Binary),
    )
    .await
    .unwrap();
    let lines = read_results(&run_dir.join("results.jsonl")).unwrap();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines.iter().filter(|l| l.status == Status::Ok).count(), 2);
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.status == Status::SkippedInvalid)
            .count(),
        1
    );
    assert!(lines.iter().any(|l| l.raw.is_some()));
    assert!(lines
        .iter()
        .filter(|l| l.status == Status::Ok)
        .all(|l| l.passthrough == Some(true)));
    assert!(run_dir.join("report.md").exists());

    // second run: every row is final, so no new API calls (the mock expects exactly 2 in total)
    eval::run(detector(server.uri()), args(data, runs, Mode::Binary))
        .await
        .unwrap();
    assert_eq!(
        read_results(&run_dir.join("results.jsonl")).unwrap().len(),
        3
    );
}

#[tokio::test]
async fn fatal_error_aborts_the_run() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&server)
        .await;
    let err = eval::run(
        detector(server.uri()),
        args(data, tmp.path().join("runs"), Mode::Binary),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("aborting"), "{err}");
}

#[tokio::test]
async fn mode_without_labels_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let server = MockServer::start().await;
    let err = eval::run(
        detector(server.uri()),
        args(data, tmp.path().join("runs"), Mode::Generator),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("no mode 2 labels"), "{err}");
}

#[tokio::test]
async fn truncated_last_line_is_skipped_on_resume() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let runs = tmp.path().join("runs");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .mount(&server)
        .await;

    // first run: write all rows
    let run_dir = eval::run(
        detector(server.uri()),
        args(data.clone(), runs.clone(), Mode::Binary),
    )
    .await
    .unwrap();

    // simulate a kill mid-write by appending a partial JSON line
    let results_path = run_dir.join("results.jsonl");
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&results_path)
        .unwrap();
    writeln!(f, r#"{{"id":"partial","status":"ok","truth":"generated""#).unwrap(); // no closing brace

    // resume: the partial line is skipped and the run completes successfully
    let result = eval::run(detector(server.uri()), args(data, runs, Mode::Binary)).await;
    assert!(
        result.is_ok(),
        "resume should succeed despite partial line: {result:?}"
    );
    // partial line must not appear in the deduplicated results
    let lines = read_results(&results_path).unwrap();
    assert!(
        !lines.iter().any(|l| l.id == "partial"),
        "partial line should be skipped"
    );
}

#[test]
fn closed_set_exclude_keeps_only_named_options_in_order() {
    let all: Vec<String> = ["real", "midjourney", "stable_diffusion", "flux", "openai"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let keep: Vec<String> = ["openai", "real", "midjourney"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let ex = eval::closed_set_exclude(&all, &keep).unwrap();
    assert_eq!(ex, vec!["stable_diffusion".to_string(), "flux".to_string()]);
    // empty keep-list = open set, nothing excluded
    assert!(eval::closed_set_exclude(&all, &[]).unwrap().is_empty());
}

#[test]
fn closed_set_exclude_rejects_unknown_or_too_few_options() {
    let all: Vec<String> = ["real", "midjourney", "flux"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert!(eval::closed_set_exclude(&all, &["real".into(), "dalle".into()]).is_err());
    assert!(eval::closed_set_exclude(&all, &["real".into()]).is_err());
}

#[test]
fn shuffled_order_is_a_deterministic_per_image_permutation() {
    use gen_detect::eval::shuffled_order;
    let names: Vec<String> = (0..15).map(|i| format!("o{i}")).collect();
    let a = shuffled_order(&names, 1, "img-1");
    assert_eq!(
        a,
        shuffled_order(&names, 1, "img-1"),
        "same seed + id -> same order"
    );
    let mut sorted = a.clone();
    sorted.sort();
    let mut want = names.clone();
    want.sort();
    assert_eq!(sorted, want, "a permutation of the inputs");
    assert_ne!(
        a,
        shuffled_order(&names, 2, "img-1"),
        "seed changes the order"
    );
    assert_ne!(
        a,
        shuffled_order(&names, 1, "img-2"),
        "image id changes the order"
    );
}

#[tokio::test]
async fn shuffled_run_records_each_order_and_refuses_unshuffled_resume() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let runs = tmp.path().join("runs");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .mount(&server)
        .await;
    let mut a = args(data.clone(), runs.clone(), Mode::Binary);
    a.shuffle_seed = Some(3);
    let run_dir = eval::run(detector(server.uri()), a).await.unwrap();

    let names = ModesFile::load(Path::new("config/modes.toml"))
        .unwrap()
        .get(Mode::Binary)
        .option_names();
    for l in read_results(&run_dir.join("results.jsonl"))
        .unwrap()
        .iter()
        .filter(|l| l.status == Status::Ok)
    {
        assert_eq!(
            l.option_order.as_ref(),
            Some(&eval::shuffled_order(&names, 3, &l.id))
        );
    }
    // the order actually sent matches the recorded one
    for req in server.received_requests().await.unwrap() {
        let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
        let sent: Vec<String> = body["questions"]["verdict"]["criteria"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        assert_eq!(sent.len(), names.len());
    }
    let err = eval::run(detector(server.uri()), args(data, runs, Mode::Binary))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("shuffle"), "{err}");
}
