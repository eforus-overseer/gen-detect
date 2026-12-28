//! Download HF parquet shards and draw a deterministic, stratified sample to `data/<key>/`.

use crate::boxes::Rect;
use crate::config::Mode;
use crate::datasets::{self, BoxTruthSpec, DatasetSpec, Fields, Labeler};
use anyhow::{bail, Context, Result};
use arrow_array::ArrayRef;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufRead, Cursor, Write};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FetchParams {
    pub dataset: String,
    pub repo: String,
    pub per_class: usize,
    pub seed: u64,
    pub keep_prob: f64,
    pub max_shards: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestRow {
    pub id: String,
    /// Relative to the dataset directory.
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub stratum: String,
    pub fields: Fields,
    pub mode1: Option<String>,
    pub mode2: Option<String>,
    pub box_truth: Option<Rect>,
}

impl ManifestRow {
    pub fn label(&self, mode: Mode) -> Option<String> {
        match mode {
            Mode::Binary => self.mode1.clone(),
            Mode::Generator => self.mode2.clone(),
            // Face-modification datasets are scored by face-mod/detect_face_mod.py, not `eval`.
            Mode::FaceMod => None,
        }
    }
}

pub fn dataset_dir(data_dir: &Path, key: &str) -> PathBuf {
    data_dir.join(key)
}

pub fn write_manifest(dir: &Path, rows: &[ManifestRow]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join("manifest.jsonl.tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    for r in rows {
        writeln!(f, "{}", serde_json::to_string(r)?)?;
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, dir.join("manifest.jsonl"))?;
    Ok(())
}

pub fn load_manifest(dir: &Path) -> Result<Vec<ManifestRow>> {
    let path = dir.join("manifest.jsonl");
    let f = std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
    std::io::BufReader::new(f)
        .lines()
        .filter(|l| l.as_ref().map(|l| !l.trim().is_empty()).unwrap_or(true))
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}

pub struct Sampler<'a> {
    spec: &'a DatasetSpec,
    labeler: Labeler,
    params: FetchParams,
    rng: ChaCha8Rng,
    counts: BTreeMap<String, usize>,
    dir: PathBuf,
    rows: Vec<ManifestRow>,
}

impl<'a> Sampler<'a> {
    pub fn new(spec: &'a DatasetSpec, params: FetchParams, dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir.join("images"))?;
        Ok(Sampler {
            spec,
            labeler: Labeler::new(spec)?,
            rng: ChaCha8Rng::seed_from_u64(params.seed),
            params,
            counts: BTreeMap::new(),
            dir: dir.to_path_buf(),
            rows: Vec::new(),
        })
    }

    pub fn rng(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    /// Number of strata known up front (single strata field with ClassLabel names, or none).
    fn expected_strata(&self) -> Option<usize> {
        match self.spec.strata.as_slice() {
            [only] => self
                .spec
                .fields
                .get(only)
                .map(|f| f.names.len())
                .filter(|n| *n > 0),
            [] => Some(1),
            _ => None,
        }
    }

    pub fn is_complete(&self) -> bool {
        match self.expected_strata() {
            Some(n) => {
                self.counts.len() >= n && self.counts.values().all(|c| *c >= self.params.per_class)
            }
            // Multi-field strata: total cardinality is unknown, so we can't tell if we're done.
            // The fetch always processes all shards up to max_shards. Use --max-shards to limit.
            None => false,
        }
    }

    pub fn counts(&self) -> &BTreeMap<String, usize> {
        &self.counts
    }

    pub fn into_rows(self) -> Vec<ManifestRow> {
        self.rows
    }

    fn stratum(&self, f: &Fields) -> String {
        if self.spec.strata.is_empty() {
            return "all".into();
        }
        self.spec
            .strata
            .iter()
            .map(|k| f.get(k).map(String::as_str).unwrap_or("?"))
            .collect::<Vec<_>>()
            .join("|")
    }

    pub fn sample_shard(&mut self, path: &Path, shard_idx: usize) -> Result<usize> {
        let file = std::fs::File::open(path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?
            .with_batch_size(64)
            .build()?;
        let mut row_base = 0usize;
        let mut kept = 0usize;
        for batch in reader {
            let batch = batch?;
            let col = |name: &str| -> Result<ArrayRef> {
                batch
                    .column_by_name(name)
                    .cloned()
                    .with_context(|| format!("column `{name}` not in {}", path.display()))
            };
            let image_col = col(&self.spec.image_column)?;
            let field_cols: Vec<(String, ArrayRef, Vec<String>)> = self
                .spec
                .fields
                .iter()
                .map(|(k, f)| Ok((k.clone(), col(&f.column)?, f.names.clone())))
                .collect::<Result<_>>()?;
            let truth_cols: Option<(ArrayRef, Option<ArrayRef>)> = match &self.spec.box_truth {
                Some(BoxTruthSpec::BboxXyxy {
                    column,
                    size_column,
                }) => Some((col(column)?, Some(col(size_column)?))),
                Some(BoxTruthSpec::Mask { column }) => Some((col(column)?, None)),
                None => None,
            };

            for r in 0..batch.num_rows() {
                let fields: Fields = field_cols
                    .iter()
                    .filter_map(|(k, c, names)| {
                        datasets::cell_string(c, r, names).map(|v| (k.clone(), v))
                    })
                    .collect();
                if self.labeler.excluded(&fields) {
                    continue;
                }
                let mode1 = self.labeler.label(Mode::Binary, &fields);
                let mode2 = self.labeler.label(Mode::Generator, &fields);
                if mode1.is_none() && mode2.is_none() {
                    continue;
                }
                let stratum = self.stratum(&fields);
                if self.counts.get(&stratum).copied().unwrap_or(0) >= self.params.per_class {
                    continue;
                }
                if !self.rng.gen_bool(self.params.keep_prob) {
                    continue;
                }
                let Some(bytes) = datasets::cell_bytes(&image_col, r) else {
                    continue;
                };
                let Ok(format) = image::guess_format(&bytes) else {
                    continue;
                };
                let Ok((width, height)) =
                    image::ImageReader::with_format(Cursor::new(&bytes), format).into_dimensions()
                else {
                    continue;
                };
                let box_truth = match &truth_cols {
                    Some((b, Some(size))) => datasets::cell_string(b, r, &[])
                        .zip(datasets::cell_string(size, r, &[]))
                        .and_then(|(b, s)| datasets::bbox_from_xyxy(&b, &s)),
                    Some((mask, None)) => {
                        datasets::cell_bytes(mask, r).and_then(|m| datasets::bbox_from_mask(&m))
                    }
                    None => None,
                };
                if self.spec.box_truth.is_some() && box_truth.is_none() {
                    continue;
                }
                let id = format!("{shard_idx:03}-{:06}", row_base + r);
                let ext = format.extensions_str().first().copied().unwrap_or("bin");
                let rel = format!("images/{id}.{ext}");
                std::fs::write(self.dir.join(&rel), &bytes)?;
                *self.counts.entry(stratum.clone()).or_default() += 1;
                self.rows.push(ManifestRow {
                    id,
                    path: rel,
                    width,
                    height,
                    stratum,
                    fields,
                    mode1,
                    mode2,
                    box_truth,
                });
                kept += 1;
            }
            row_base += batch.num_rows();
        }
        Ok(kept)
    }
}

struct Hf {
    http: reqwest::Client,
    token: Option<String>,
}

impl Hf {
    fn new() -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .user_agent(concat!("gen-detect/", env!("CARGO_PKG_VERSION")))
            .build()?;
        let token = std::env::var("HF_TOKEN")
            .ok()
            .filter(|t| !t.trim().is_empty());
        Ok(Hf { http, token })
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        let req = self.http.get(url);
        match &self.token {
            Some(t) => req.bearer_auth(t),
            None => req,
        }
    }

    async fn list_parquet(&self, repo: &str, prefix: &str) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Entry {
            path: String,
            #[serde(rename = "type")]
            kind: String,
        }
        let dir = prefix.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        let url =
            format!("https://huggingface.co/api/datasets/{repo}/tree/main/{dir}?recursive=true");
        let entries: Vec<Entry> = self
            .get(&url)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let mut files: Vec<String> = entries
            .into_iter()
            .filter(|e| {
                e.kind == "file" && e.path.starts_with(prefix) && e.path.ends_with(".parquet")
            })
            .map(|e| e.path)
            .collect();
        files.sort();
        Ok(files)
    }

    async fn download(&self, repo: &str, file: &str, cache_dir: &Path) -> Result<PathBuf> {
        let dest = cache_dir.join(file.replace('/', "__"));
        if dest.exists() {
            return Ok(dest);
        }
        tokio::fs::create_dir_all(cache_dir).await?;
        let tmp = dest.with_extension("part");
        let url = format!("https://huggingface.co/datasets/{repo}/resolve/main/{file}");
        let mut resp = self.get(&url).send().await?.error_for_status()?;
        let mut out = tokio::fs::File::create(&tmp).await?;
        while let Some(chunk) = resp.chunk().await? {
            out.write_all(&chunk).await?;
        }
        out.flush().await?;
        tokio::fs::rename(&tmp, &dest).await?;
        Ok(dest)
    }
}

/// Idempotent: the same params make no changes; different params need `overwrite`.
/// Downloaded shards are cached in `data/<key>/shards/` (delete it to reclaim disk).
pub async fn fetch(
    spec: &DatasetSpec,
    params: FetchParams,
    data_dir: &Path,
    overwrite: bool,
) -> Result<PathBuf> {
    let dir = dataset_dir(data_dir, &params.dataset);
    let manifest = dir.join("manifest.jsonl");
    let params_path = dir.join("fetch.json");
    if manifest.exists() && params_path.exists() {
        let prev: FetchParams = serde_json::from_slice(&std::fs::read(&params_path)?)?;
        if prev == params && !overwrite {
            eprintln!(
                "{}: sample already up to date ({})",
                params.dataset,
                manifest.display()
            );
            return Ok(manifest);
        }
        if !overwrite {
            bail!(
                "{}: existing sample used {prev:?}; pass --overwrite to rebuild",
                params.dataset
            );
        }
        let _ = std::fs::remove_dir_all(dir.join("images"));
    }

    let hf = Hf::new()?;
    let mut files = hf.list_parquet(&spec.repo, &spec.file_prefix).await?;
    if files.is_empty() {
        bail!("no parquet files under {}/{}", spec.repo, spec.file_prefix);
    }
    let mut sampler = Sampler::new(spec, params.clone(), &dir)?;
    files.shuffle(sampler.rng());
    files.truncate(params.max_shards.max(1));

    for (i, file) in files.iter().enumerate() {
        eprintln!("[{}/{}] {} ...", i + 1, files.len(), file);
        let local = hf.download(&spec.repo, file, &dir.join("shards")).await?;
        let kept = match sampler.sample_shard(&local, i) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("warning: skipping shard {} ({}): {e}", i + 1, file);
                0
            }
        };
        eprintln!("    kept {kept}; strata so far: {:?}", sampler.counts());
        if sampler.is_complete() {
            break;
        }
    }
    let counts = sampler.counts().clone();
    let rows = sampler.into_rows();
    // Commit atomically: stage fetch.json, write the manifest, then promote fetch.json last.
    // The fetch.json rename is the completion marker, so the idempotency guard (which requires
    // both files) only passes once everything is written. If killed after write_manifest but
    // before the rename, manifest.jsonl exists but fetch.json does not, so next run starts fresh.
    let params_tmp = params_path.with_extension("json.tmp");
    std::fs::write(&params_tmp, serde_json::to_vec_pretty(&params)?)?;
    write_manifest(&dir, &rows)?;
    std::fs::rename(&params_tmp, &params_path)?;
    let short: Vec<_> = counts
        .iter()
        .filter(|(_, c)| **c < params.per_class)
        .collect();
    if !short.is_empty() {
        eprintln!(
            "note: strata below --per-class {} (raise --max-shards to fill): {short:?}",
            params.per_class
        );
    }
    eprintln!(
        "{}: wrote {} rows to {}",
        params.dataset,
        rows.len(),
        manifest.display()
    );
    Ok(manifest)
}
