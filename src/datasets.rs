//! `datasets.toml` schema, label rules, and helpers that read arrow cells.

use crate::boxes::Rect;
use crate::config::Mode;
use anyhow::{Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef};
use arrow_schema::DataType;
use regex::Regex;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

pub type Fields = BTreeMap<String, String>;

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetsFile {
    pub datasets: BTreeMap<String, DatasetSpec>,
}

impl DatasetsFile {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("invalid {}", path.display()))
    }

    pub fn get(&self, key: &str) -> Result<&DatasetSpec> {
        self.datasets.get(key).with_context(|| {
            format!(
                "unknown dataset `{key}`; known: {}",
                self.datasets.keys().cloned().collect::<Vec<_>>().join(", ")
            )
        })
    }
}

fn default_max_shards() -> usize {
    4
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetSpec {
    pub repo: String,
    /// Only parquet files whose repo path starts with this are read.
    pub file_prefix: String,
    pub image_column: String,
    #[serde(default)]
    pub fields: BTreeMap<String, FieldSpec>,
    #[serde(default)]
    pub strata: Vec<String>,
    #[serde(default)]
    pub exclude: Vec<Rule>,
    #[serde(default)]
    pub mode1: Vec<Rule>,
    #[serde(default)]
    pub mode2: Vec<Rule>,
    pub box_truth: Option<BoxTruthSpec>,
    #[serde(default = "default_max_shards")]
    pub max_shards: usize,
    pub license: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FieldSpec {
    pub column: String,
    #[serde(default)]
    pub names: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Rule {
    pub field: Option<String>,
    #[serde(default)]
    pub pattern: Option<String>,
    #[serde(default)]
    pub class: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BoxTruthSpec {
    /// Pixel [x1, y1, x2, y2] in `column`, image [width, height] in `size_column`.
    BboxXyxy { column: String, size_column: String },
    /// Binary mask image in `column`; truth = bounding rect of pixels > 127.
    Mask { column: String },
}

struct CompiledRule {
    field: Option<String>,
    re: Regex,
    class: String,
}

impl CompiledRule {
    fn matches(&self, f: &Fields) -> bool {
        match &self.field {
            None => true,
            Some(name) => f.get(name).is_some_and(|v| self.re.is_match(v)),
        }
    }
}

fn compile(rules: &[Rule]) -> Result<Vec<CompiledRule>> {
    rules
        .iter()
        .map(|r| {
            let pattern = r.pattern.as_deref().unwrap_or(".*");
            Ok(CompiledRule {
                field: r.field.clone(),
                re: Regex::new(pattern).with_context(|| format!("bad regex `{pattern}`"))?,
                class: r.class.clone(),
            })
        })
        .collect()
}

pub struct Labeler {
    exclude: Vec<CompiledRule>,
    mode1: Vec<CompiledRule>,
    mode2: Vec<CompiledRule>,
}

impl Labeler {
    pub fn new(spec: &DatasetSpec) -> Result<Self> {
        Ok(Labeler {
            exclude: compile(&spec.exclude)?,
            mode1: compile(&spec.mode1)?,
            mode2: compile(&spec.mode2)?,
        })
    }

    pub fn excluded(&self, f: &Fields) -> bool {
        self.exclude.iter().any(|r| r.matches(f))
    }

    pub fn label(&self, mode: Mode, f: &Fields) -> Option<String> {
        let rules = match mode {
            Mode::Binary => &self.mode1,
            Mode::Generator => &self.mode2,
            Mode::FaceMod => return None,
        };
        rules.iter().find(|r| r.matches(f)).map(|r| r.class.clone())
    }
}

/// One cell as a string. Integer cells are mapped through `names` (HF ClassLabel).
pub fn cell_string(col: &ArrayRef, row: usize, names: &[String]) -> Option<String> {
    if col.is_null(row) {
        return None;
    }
    let s = arrow_cast::display::array_value_to_string(col, row).ok()?;
    if !names.is_empty() {
        if let Ok(i) = s.parse::<usize>() {
            return names.get(i).cloned();
        }
    }
    Some(s)
}

/// Raw bytes from a Binary column or an HF `Image` struct column (`{bytes, path}`).
pub fn cell_bytes(col: &ArrayRef, row: usize) -> Option<Vec<u8>> {
    if col.is_null(row) {
        return None;
    }
    match col.data_type() {
        DataType::Binary => Some(col.as_binary::<i32>().value(row).to_vec()),
        DataType::LargeBinary => Some(col.as_binary::<i64>().value(row).to_vec()),
        DataType::BinaryView => Some(col.as_binary_view().value(row).to_vec()),
        DataType::Struct(_) => cell_bytes(col.as_struct().column_by_name("bytes")?, row),
        _ => None,
    }
}

fn numbers(s: &str) -> Vec<f64> {
    use std::sync::OnceLock;
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"-?\d+(?:\.\d+)?").expect("static regex"));
    re.find_iter(s)
        .filter_map(|m| m.as_str().parse().ok())
        .collect()
}

pub fn bbox_from_xyxy(bbox: &str, size: &str) -> Option<Rect> {
    let (b, s) = (numbers(bbox), numbers(size));
    if b.len() != 4 || s.len() < 2 || s[0] <= 0.0 || s[1] <= 0.0 {
        return None;
    }
    Some(Rect {
        left: b[0] / s[0],
        top: b[1] / s[1],
        right: b[2] / s[0],
        bottom: b[3] / s[1],
    })
}

pub fn bbox_from_mask(mask_bytes: &[u8]) -> Option<Rect> {
    let img = image::load_from_memory(mask_bytes).ok()?.to_luma8();
    let (w, h) = img.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    let mut any = false;
    for (x, y, p) in img.enumerate_pixels() {
        if p.0[0] > 127 {
            any = true;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    any.then_some(Rect {
        left: x0 as f64 / w as f64,
        right: x1 as f64 / w as f64,
        top: y0 as f64 / h as f64,
        bottom: y1 as f64 / h as f64,
    })
}
