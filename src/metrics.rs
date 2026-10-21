use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassStats {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub support: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassMetrics {
    pub n: usize,
    pub accuracy: f64,
    /// Mean F1 over classes that appear in the ground truth.
    pub macro_f1: f64,
    pub classes: Vec<String>,
    pub per_class: BTreeMap<String, ClassStats>,
    /// rows = truth, cols = predicted, both in `classes` order
    pub confusion: Vec<Vec<usize>>,
}

/// `pairs` are (truth, predicted). `classes` fixes the order; unseen labels are appended.
pub fn classification(pairs: &[(String, String)], classes: &[String]) -> ClassMetrics {
    let mut classes = classes.to_vec();
    for (t, p) in pairs {
        for label in [t, p] {
            if !classes.contains(label) {
                classes.push(label.clone());
            }
        }
    }
    let idx = |label: &str| {
        classes
            .iter()
            .position(|c| c == label)
            .expect("label registered above")
    };
    let k = classes.len();
    let mut cm = vec![vec![0usize; k]; k];
    for (t, p) in pairs {
        cm[idx(t)][idx(p)] += 1;
    }
    let n = pairs.len();
    let correct: usize = (0..k).map(|i| cm[i][i]).sum();
    let mut per_class = BTreeMap::new();
    let (mut f1_sum, mut f1_count) = (0.0, 0usize);
    for (i, class) in classes.iter().enumerate() {
        let tp = cm[i][i] as f64;
        let predicted: usize = (0..k).map(|r| cm[r][i]).sum();
        let support: usize = cm[i].iter().sum();
        let precision = if predicted == 0 {
            0.0
        } else {
            tp / predicted as f64
        };
        let recall = if support == 0 {
            0.0
        } else {
            tp / support as f64
        };
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        if support > 0 {
            f1_sum += f1;
            f1_count += 1;
        }
        per_class.insert(
            class.clone(),
            ClassStats {
                precision,
                recall,
                f1,
                support,
            },
        );
    }
    ClassMetrics {
        n,
        accuracy: if n == 0 {
            0.0
        } else {
            correct as f64 / n as f64
        },
        macro_f1: if f1_count == 0 {
            0.0
        } else {
            f1_sum / f1_count as f64
        },
        classes,
        per_class,
        confusion: cm,
    }
}

/// Nearest-rank percentile.
pub fn percentile(values: &[u64], p: f64) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_unstable();
    let rank = ((p / 100.0) * v.len() as f64).ceil().max(1.0) as usize;
    Some(v[rank.min(v.len()) - 1])
}

pub fn mean(xs: &[f64]) -> Option<f64> {
    (!xs.is_empty()).then(|| xs.iter().sum::<f64>() / xs.len() as f64)
}
