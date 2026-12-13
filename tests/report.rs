use chrono::Utc;
use gen_detect::config::{Mode, ModesFile};
use gen_detect::eval::{ResultLine, RunMeta, Status};
use gen_detect::report;
use std::io::Write;
use std::path::Path;

fn line(
    id: &str,
    status: Status,
    truth: &str,
    pred: Option<&str>,
    lat: u64,
    cost: f64,
    iou: Option<f64>,
) -> ResultLine {
    ResultLine {
        id: id.into(),
        status,
        truth: truth.into(),
        predicted: pred.map(Into::into),
        confidence: Some(0.5),
        probabilities: Default::default(),
        artifact_box: None,
        box_confidence: None,
        box_truth: None,
        iou,
        passthrough: Some(true),
        latency_ms: Some(lat),
        cost: Some(cost),
        model: Some("typesafe/jev-1.14-20261001".into()),
        error: None,
        raw: None,
        option_order: None,
        ts: Utc::now(),
    }
}

#[test]
fn report_uses_latest_line_per_id() {
    let tmp = tempfile::tempdir().unwrap();
    let meta = RunMeta {
        run_id: "r1".into(),
        dataset: "toy".into(),
        mode: Mode::Binary,
        requested_model: "~typesafe/jev-latest".into(),
        created_at: Utc::now(),
        options: vec![],
        shuffle_seed: None,
    };
    std::fs::write(
        tmp.path().join("run.json"),
        serde_json::to_vec(&meta).unwrap(),
    )
    .unwrap();
    let mut f = std::fs::File::create(tmp.path().join("results.jsonl")).unwrap();
    for l in [
        line(
            "1",
            Status::Ok,
            "generated",
            Some("generated"),
            100,
            0.001,
            Some(0.6),
        ),
        line("2", Status::Error, "authentic", None, 0, 0.0, None),
        line(
            "2",
            Status::Ok,
            "authentic",
            Some("generated"),
            300,
            0.002,
            None,
        ),
        line(
            "3",
            Status::Ok,
            "authentic",
            Some("authentic"),
            200,
            0.001,
            None,
        ),
        line("4", Status::SkippedInvalid, "generated", None, 0, 0.0, None),
    ] {
        writeln!(f, "{}", serde_json::to_string(&l).unwrap()).unwrap();
    }
    drop(f);

    let modes = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    let r = report::write(tmp.path(), &modes).unwrap();
    assert_eq!((r.total, r.ok, r.errors, r.skipped_invalid), (4, 3, 0, 1));
    assert!((r.classification.accuracy - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(r.classification.classes, ["generated", "authentic"]);
    assert_eq!(r.latency_p50_ms, Some(200));
    assert!((r.accuracy_passthrough.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(r.accuracy_reencoded, None);
    assert!((r.total_cost_usd - 0.004).abs() < 1e-12);
    assert!((r.cost_per_1k_usd.unwrap() - 0.004 / 3.0 * 1000.0).abs() < 1e-9);
    let iou = r.iou.unwrap();
    assert_eq!(iou.n, 1);
    assert!((iou.mean - 0.6).abs() < 1e-12 && (iou.at_50 - 1.0).abs() < 1e-12);
    let md = std::fs::read_to_string(tmp.path().join("report.md")).unwrap();
    assert!(md.contains("Accuracy: 0.667"), "{md}");
    assert!(md.contains("| generated |"), "{md}");
    assert!(tmp.path().join("report.json").exists());
}
