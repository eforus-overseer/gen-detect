use crate::config::ModesFile;
use crate::eval::{latest_by_id, read_results, RunMeta, Status};
use crate::metrics::{classification, mean, percentile, ClassMetrics};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IouStats {
    pub n: usize,
    pub mean: f64,
    /// Share of boxes with IoU >= 0.5.
    pub at_50: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub run: RunMeta,
    pub total: usize,
    pub ok: usize,
    pub errors: usize,
    pub skipped_invalid: usize,
    pub classification: ClassMetrics,
    /// Accuracy split by whether the image was sent untouched. A large gap means
    /// preprocessing (not the image content) may be driving the verdict.
    pub accuracy_passthrough: Option<f64>,
    pub accuracy_reencoded: Option<f64>,
    pub iou: Option<IouStats>,
    pub latency_p50_ms: Option<u64>,
    pub latency_p95_ms: Option<u64>,
    pub total_cost_usd: f64,
    pub cost_per_1k_usd: Option<f64>,
    pub models: Vec<String>,
}

pub fn build(run_dir: &Path, modes: &ModesFile) -> Result<Report> {
    let meta_path = run_dir.join("run.json");
    let meta_bytes =
        std::fs::read(&meta_path).with_context(|| format!("read {}", meta_path.display()))?;
    let run: RunMeta = serde_json::from_slice(&meta_bytes)?;
    let lines: Vec<_> = latest_by_id(read_results(&run_dir.join("results.jsonl"))?)
        .into_values()
        .collect();
    let count = |s: Status| lines.iter().filter(|l| l.status == s).count();
    let ok_lines: Vec<_> = lines.iter().filter(|l| l.status == Status::Ok).collect();

    let pairs: Vec<(String, String)> = ok_lines
        .iter()
        .filter_map(|l| l.predicted.clone().map(|p| (l.truth.clone(), p)))
        .collect();
    let classification = classification(&pairs, &modes.get(run.mode).option_names());
    let acc_where = |want: bool| {
        let sel: Vec<_> = ok_lines
            .iter()
            .filter(|l| l.passthrough == Some(want))
            .collect();
        (!sel.is_empty()).then(|| {
            sel.iter()
                .filter(|l| l.predicted.as_deref() == Some(l.truth.as_str()))
                .count() as f64
                / sel.len() as f64
        })
    };

    let ious: Vec<f64> = ok_lines.iter().filter_map(|l| l.iou).collect();
    let iou = mean(&ious).map(|m| IouStats {
        n: ious.len(),
        mean: m,
        at_50: ious.iter().filter(|v| **v >= 0.5).count() as f64 / ious.len() as f64,
    });
    let latencies: Vec<u64> = ok_lines.iter().filter_map(|l| l.latency_ms).collect();
    // `lines` is already deduplicated by latest_by_id, so no double-counting of retried rows.
    let total_cost_usd: f64 = lines.iter().filter_map(|l| l.cost).sum();
    let models: BTreeSet<String> = ok_lines.iter().filter_map(|l| l.model.clone()).collect();

    Ok(Report {
        total: lines.len(),
        ok: ok_lines.len(),
        errors: count(Status::Error),
        skipped_invalid: count(Status::SkippedInvalid),
        classification,
        accuracy_passthrough: acc_where(true),
        accuracy_reencoded: acc_where(false),
        iou,
        latency_p50_ms: percentile(&latencies, 50.0),
        latency_p95_ms: percentile(&latencies, 95.0),
        // Denominator is ok_lines to match the accuracy metric; Error rows may also have incurred cost.
        cost_per_1k_usd: (!ok_lines.is_empty())
            .then_some(total_cost_usd / ok_lines.len() as f64 * 1000.0),
        total_cost_usd,
        models: models.into_iter().collect(),
        run,
    })
}

pub fn render_markdown(r: &Report) -> String {
    let c = &r.classification;
    let mut s = String::new();
    let _ = writeln!(s, "# Run `{}`\n", r.run.run_id);
    let _ = writeln!(
        s,
        "- Dataset: `{}`, mode {} ({:?})",
        r.run.dataset,
        r.run.mode.number(),
        r.run.mode
    );
    let served: Vec<String> = r.models.iter().map(|m| format!("`{m}`")).collect();
    let _ = writeln!(
        s,
        "- Requested model: `{}`; served by: {}",
        r.run.requested_model,
        served.join(", ")
    );
    let _ = writeln!(
        s,
        "- Rows: {} total, {} ok, {} errors, {} skipped (invalid input)",
        r.total, r.ok, r.errors, r.skipped_invalid
    );
    let _ = writeln!(
        s,
        "- Accuracy: {:.3}, macro-F1: {:.3} (n = {})",
        c.accuracy, c.macro_f1, c.n
    );
    let acc = |v: Option<f64>| v.map(|x| format!("{x:.3}")).unwrap_or_else(|| "n/a".into());
    let _ = writeln!(
        s,
        "- Accuracy by preprocessing: original bytes {}, re-encoded {}",
        acc(r.accuracy_passthrough),
        acc(r.accuracy_reencoded)
    );
    let ms = |v: Option<u64>| v.map(|x| format!("{x} ms")).unwrap_or_else(|| "n/a".into());
    let _ = writeln!(
        s,
        "- Latency p50 / p95: {} / {}",
        ms(r.latency_p50_ms),
        ms(r.latency_p95_ms)
    );
    let per_1k = r
        .cost_per_1k_usd
        .map(|v| format!(", ${v:.3} per 1k images"))
        .unwrap_or_default();
    let _ = writeln!(s, "- Cost: ${:.4} total{per_1k}", r.total_cost_usd);
    if let Some(iou) = &r.iou {
        let _ = writeln!(
            s,
            "- Box IoU (n = {}): mean {:.3}, IoU >= 0.5 on {:.1}%",
            iou.n,
            iou.mean,
            iou.at_50 * 100.0
        );
    }
    let _ = writeln!(
        s,
        "\n## Per class\n\n| class | precision | recall | f1 | support |\n|---|---|---|---|---|"
    );
    for class in &c.classes {
        let st = &c.per_class[class];
        let _ = writeln!(
            s,
            "| {class} | {:.3} | {:.3} | {:.3} | {} |",
            st.precision, st.recall, st.f1, st.support
        );
    }
    let _ = writeln!(
        s,
        "\n## Confusion matrix (rows = truth, columns = predicted)\n"
    );
    let _ = writeln!(s, "| truth \\ pred | {} |", c.classes.join(" | "));
    let _ = writeln!(s, "|---|{}", "---|".repeat(c.classes.len()));
    for (i, class) in c.classes.iter().enumerate() {
        let row: Vec<String> = c.confusion[i].iter().map(|v| v.to_string()).collect();
        let _ = writeln!(s, "| {class} | {} |", row.join(" | "));
    }
    s
}

pub fn write(run_dir: &Path, modes: &ModesFile) -> Result<Report> {
    let r = build(run_dir, modes)?;
    std::fs::write(run_dir.join("report.json"), serde_json::to_vec_pretty(&r)?)?;
    std::fs::write(run_dir.join("report.md"), render_markdown(&r))?;
    eprintln!("report: {}", run_dir.join("report.md").display());
    Ok(r)
}
