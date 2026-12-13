//! Resumable, concurrent batch evaluation. results.jsonl is append-only: raw responses
//! are never overwritten (`--overwrite` moves the old file aside first).

use crate::boxes::Rect;
use crate::config::Mode;
use crate::detector::{Detection, Detector};
use crate::fetch::{self, ManifestRow};
use crate::image_prep;
use crate::jev::JevError;
use crate::report;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Error,
    SkippedInvalid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResultLine {
    pub id: String,
    pub status: Status,
    pub truth: String,
    pub predicted: Option<String>,
    pub confidence: Option<f64>,
    #[serde(default)]
    pub probabilities: BTreeMap<String, f64>,
    pub artifact_box: Option<Rect>,
    pub box_confidence: Option<f64>,
    pub box_truth: Option<Rect>,
    pub iou: Option<f64>,
    /// True when the original bytes were sent untouched (no resample/re-encode).
    #[serde(default)]
    pub passthrough: Option<bool>,
    pub latency_ms: Option<u64>,
    pub cost: Option<f64>,
    pub model: Option<String>,
    pub error: Option<String>,
    pub raw: Option<Value>,
    pub ts: DateTime<Utc>,
    /// Choice options in the order they were offered (only for `--shuffle-options` runs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub option_order: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunMeta {
    pub run_id: String,
    pub dataset: String,
    pub mode: Mode,
    pub requested_model: String,
    pub created_at: DateTime<Utc>,
    /// Closed answer set (`--options`): the only choice options offered. Empty = every option in
    /// modes.toml (open set). Recorded so a resumed run can't silently mix the two.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    /// `--shuffle-options` seed: each image got its own option order. None = modes.toml order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shuffle_seed: Option<u64>,
}

pub struct EvalArgs {
    pub dataset: String,
    pub mode: Mode,
    pub limit: Option<usize>,
    pub concurrency: usize,
    pub run_id: Option<String>,
    pub overwrite: bool,
    pub data_dir: PathBuf,
    pub runs_dir: PathBuf,
    /// Skip the Box question (non-Jev decision models reject it).
    pub no_box: bool,
    /// Offer only these choice options (closed set, e.g. the classes a dataset actually contains).
    /// Empty = all options in modes.toml.
    pub options: Vec<String>,
    /// Offer the options in a random order per image, derived from this seed and the image id
    /// (option-order permutation test). None = modes.toml order.
    pub shuffle_seed: Option<u64>,
}

/// Deterministic per-image permutation of `names`: the same (seed, id) always gives the same order,
/// so a shuffled run can resume and be re-created. ChaCha8 seeded from seed ^ FNV-1a(id).
pub fn shuffled_order(names: &[String], seed: u64, id: &str) -> Vec<String> {
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    let fnv = id.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    });
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ fnv);
    let mut v = names.to_vec();
    v.shuffle(&mut rng);
    v
}

/// Options to drop so that only `keep` is offered, in modes.toml order. Empty `keep` = open set.
/// Errors on a name that isn't a configured option, or on fewer than 2 kept options.
pub fn closed_set_exclude(all: &[String], keep: &[String]) -> Result<Vec<String>> {
    if keep.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(bad) = keep.iter().find(|k| !all.contains(k)) {
        bail!(
            "--options: `{bad}` is not an option of this mode (have: {})",
            all.join(", ")
        );
    }
    let kept: HashSet<&String> = keep.iter().collect();
    if kept.len() < 2 {
        bail!("--options needs at least 2 distinct options");
    }
    Ok(all.iter().filter(|o| !kept.contains(o)).cloned().collect())
}

pub fn read_results(path: &Path) -> Result<Vec<ResultLine>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let f = std::fs::File::open(path)?;
    std::io::BufReader::new(f)
        .lines()
        .filter_map(|l| match l {
            Ok(s) if s.trim().is_empty() => None,
            Ok(s) => match serde_json::from_str::<ResultLine>(&s) {
                Ok(r) => Some(Ok(r)),
                Err(e) => {
                    eprintln!("warn: skipping malformed line in results.jsonl: {e}");
                    None
                }
            },
            Err(e) => Some(Err(anyhow::Error::from(e))),
        })
        .collect()
}

/// Later lines win (a retried row appends a new line).
pub fn latest_by_id(lines: Vec<ResultLine>) -> BTreeMap<String, ResultLine> {
    lines.into_iter().map(|l| (l.id.clone(), l)).collect()
}

fn is_final(s: Status) -> bool {
    matches!(s, Status::Ok | Status::SkippedInvalid)
}

fn base_line(row: &ManifestRow, truth: &str, status: Status) -> ResultLine {
    ResultLine {
        id: row.id.clone(),
        status,
        truth: truth.to_string(),
        predicted: None,
        confidence: None,
        probabilities: BTreeMap::new(),
        artifact_box: None,
        box_confidence: None,
        box_truth: row.box_truth,
        iou: None,
        passthrough: None,
        latency_ms: None,
        cost: None,
        model: None,
        error: None,
        raw: None,
        ts: Utc::now(),
        option_order: None,
    }
}

pub fn line_from_detection(
    row: &ManifestRow,
    truth: &str,
    d: &Detection,
    raw: Value,
    passthrough: bool,
) -> ResultLine {
    let mut l = base_line(row, truth, Status::Ok);
    l.passthrough = Some(passthrough);
    l.predicted = Some(d.verdict.clone());
    l.confidence = d.confidence;
    l.probabilities = d.probabilities.clone();
    l.artifact_box = d.artifact_box;
    l.box_confidence = d.box_confidence;
    l.iou = row.box_truth.zip(d.artifact_box).map(|(t, b)| t.iou(&b));
    l.latency_ms = Some(d.latency_ms);
    l.cost = d.cost;
    l.model = Some(d.model.clone());
    l.raw = Some(raw);
    l
}

pub fn line_from_error(row: &ManifestRow, truth: &str, status: Status, msg: String) -> ResultLine {
    let mut l = base_line(row, truth, status);
    l.error = Some(msg);
    l
}

/// Shared inputs for one eval row. Grouped so `process_row` stays under clippy's
/// argument limit (`too_many_arguments` is 7).
struct RowJob<'a> {
    det: &'a Detector,
    ds_dir: &'a Path,
    mode: Mode,
    include_box: bool,
    exclude: &'a [String],
}

async fn process_row(
    job: &RowJob<'_>,
    row: &ManifestRow,
    truth: &str,
    order: Option<Vec<String>>,
) -> Result<ResultLine, JevError> {
    let bytes = match tokio::fs::read(job.ds_dir.join(&row.path)).await {
        Ok(b) => b,
        Err(e) => {
            return Ok(line_from_error(
                row,
                truth,
                Status::Error,
                format!("read image: {e}"),
            ))
        }
    };
    let prepared = match tokio::task::spawn_blocking(move || image_prep::prepare(&bytes)).await {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            return Ok(line_from_error(
                row,
                truth,
                Status::SkippedInvalid,
                e.to_string(),
            ))
        }
        Err(e) => return Ok(line_from_error(row, truth, Status::Error, e.to_string())),
    };
    match job
        .det
        .detect_ordered(
            &prepared,
            job.mode,
            job.exclude,
            job.include_box,
            order.as_deref(),
        )
        .await
    {
        Ok((d, raw)) => {
            let mut l = line_from_detection(row, truth, &d, raw, prepared.passthrough);
            l.option_order = order;
            Ok(l)
        }
        Err(e @ JevError::Fatal { .. }) => Err(e),
        Err(e @ JevError::Rejected { .. }) => Ok(line_from_error(
            row,
            truth,
            Status::SkippedInvalid,
            e.to_string(),
        )),
        Err(JevError::Unparsed { msg, raw }) => {
            let mut l = line_from_error(
                row,
                truth,
                Status::Error,
                format!("unparseable response: {msg}"),
            );
            l.raw = Some(raw); // paid response kept for chain of custody
            Ok(l)
        }
        Err(e) => Ok(line_from_error(row, truth, Status::Error, e.to_string())),
    }
}

pub async fn run(detector: Arc<Detector>, args: EvalArgs) -> Result<PathBuf> {
    let mode = args.mode;
    let ds_dir = fetch::dataset_dir(&args.data_dir, &args.dataset);
    let manifest = fetch::load_manifest(&ds_dir).with_context(|| {
        format!(
            "no sample for `{0}`; run `fetch --dataset {0}` first",
            args.dataset
        )
    })?;
    let labeled: Vec<(ManifestRow, String)> = manifest
        .into_iter()
        .filter_map(|r| r.label(mode).map(|t| (r, t)))
        .collect();
    if labeled.is_empty() {
        bail!(
            "dataset `{}` has no mode {} labels",
            args.dataset,
            mode.number()
        );
    }

    let run_id = args.run_id.clone().unwrap_or_else(|| {
        format!(
            "{}-m{}-{}",
            args.dataset,
            mode.number(),
            Utc::now().format("%Y%m%dT%H%M%SZ")
        )
    });
    let all_names = detector.modes().get(mode).option_names();
    let exclude = closed_set_exclude(&all_names, &args.options)?;
    let offered: Vec<String> = all_names
        .into_iter()
        .filter(|o| !exclude.contains(o))
        .collect();
    let shuffle_seed = args.shuffle_seed;
    let run_dir = args.runs_dir.join(&run_id);
    std::fs::create_dir_all(&run_dir)?;
    let meta_path = run_dir.join("run.json");
    if meta_path.exists() {
        let meta: RunMeta = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
        if meta.options != args.options {
            bail!(
                "run `{run_id}` was made with options [{}]; refusing to resume with [{}]",
                meta.options.join(","),
                args.options.join(",")
            );
        }
        if meta.shuffle_seed != args.shuffle_seed {
            bail!(
                "run `{run_id}` was made with shuffle seed {:?}; refusing to resume with {:?}",
                meta.shuffle_seed,
                args.shuffle_seed
            );
        }
        if meta.dataset != args.dataset || meta.mode != mode {
            bail!(
                "run `{run_id}` is {} / mode {}; refusing to mix in {} / mode {}",
                meta.dataset,
                meta.mode.number(),
                args.dataset,
                mode.number()
            );
        }
    } else {
        let meta = RunMeta {
            run_id: run_id.clone(),
            dataset: args.dataset.clone(),
            mode,
            requested_model: detector.model().to_string(),
            created_at: Utc::now(),
            options: args.options.clone(),
            shuffle_seed: args.shuffle_seed,
        };
        std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta)?)?;
    }

    let results_path = run_dir.join("results.jsonl");
    if args.overwrite && results_path.exists() {
        let bak = run_dir.join(format!(
            "results.{}.jsonl.bak",
            Utc::now().format("%Y%m%dT%H%M%SZ")
        ));
        std::fs::rename(&results_path, &bak)?;
        eprintln!("previous results kept at {}", bak.display());
    }
    let done: HashSet<String> = latest_by_id(read_results(&results_path)?)
        .into_iter()
        .filter(|(_, l)| is_final(l.status))
        .map(|(id, _)| id)
        .collect();
    let mut todo: Vec<(ManifestRow, String)> = labeled
        .into_iter()
        .filter(|(r, _)| !done.contains(&r.id))
        .collect();
    if let Some(n) = args.limit {
        todo.truncate(n);
    }
    let total = todo.len();
    eprintln!(
        "{run_id}: {total} to process ({} already done), model {}",
        done.len(),
        detector.model()
    );

    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&results_path)?;
    let include_box = !args.no_box;
    let mut stream = futures::stream::iter(todo)
        .map(|(row, truth)| {
            let det = detector.clone();
            let dir = ds_dir.clone();
            let exclude = exclude.clone();
            let order = shuffle_seed.map(|s| shuffled_order(&offered, s, &row.id));
            async move {
                let job = RowJob {
                    det: &det,
                    ds_dir: &dir,
                    mode,
                    include_box,
                    exclude: &exclude,
                };
                process_row(&job, &row, &truth, order).await
            }
        })
        .buffer_unordered(args.concurrency.max(1));

    let (mut n, mut ok, mut correct, mut cost) = (0usize, 0usize, 0usize, 0.0f64);
    let mut fatal: Option<JevError> = None;
    while let Some(res) = stream.next().await {
        match res {
            Ok(line) => {
                writeln!(out, "{}", serde_json::to_string(&line)?)?;
                out.flush()?;
                n += 1;
                cost += line.cost.unwrap_or(0.0);
                if line.status == Status::Ok {
                    ok += 1;
                    if line.predicted.as_deref() == Some(line.truth.as_str()) {
                        correct += 1;
                    }
                }
                if n % 10 == 0 || n == total {
                    let acc = if ok == 0 {
                        0.0
                    } else {
                        correct as f64 / ok as f64
                    };
                    eprintln!("[{n}/{total}] ok={ok} acc={acc:.3} cost=${cost:.4}");
                }
            }
            Err(e) => {
                fatal = Some(e);
                break;
            }
        }
    }
    drop(stream);
    if let Some(e) = fatal {
        bail!("aborting run {run_id}: {e} (results so far are saved; fix it and re-run with --run-id {run_id})");
    }
    report::write(&run_dir, detector.modes())?;
    Ok(run_dir)
}
