use jev_gen_detect::metrics::{classification, mean, percentile};

fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter()
        .map(|(t, p)| (t.to_string(), p.to_string()))
        .collect()
}

#[test]
fn golden_two_class_example() {
    let m = classification(
        &pairs(&[("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]),
        &["a".into(), "b".into()],
    );
    assert_eq!(m.n, 4);
    assert!((m.accuracy - 0.75).abs() < 1e-12);
    assert_eq!(m.confusion, vec![vec![1, 1], vec![0, 2]]);
    let a = &m.per_class["a"];
    assert!((a.precision - 1.0).abs() < 1e-12 && (a.recall - 0.5).abs() < 1e-12);
    assert!((a.f1 - 2.0 / 3.0).abs() < 1e-12);
    let b = &m.per_class["b"];
    assert!((b.precision - 2.0 / 3.0).abs() < 1e-12 && (b.recall - 1.0).abs() < 1e-12);
    assert!((b.f1 - 0.8).abs() < 1e-12);
    assert!((m.macro_f1 - (2.0 / 3.0 + 0.8) / 2.0).abs() < 1e-12);
}

#[test]
fn unseen_labels_are_appended_and_zero_support_classes_skip_macro() {
    let m = classification(&pairs(&[("a", "z")]), &["a".into(), "dalle".into()]);
    assert_eq!(m.classes, ["a", "dalle", "z"]);
    assert_eq!(m.per_class["dalle"].support, 0);
    assert_eq!(m.macro_f1, 0.0); // only `a` has support, and its f1 is 0
                                 // class `a`: predicted = 0 → precision = 0, recall = 0 (tp=0, support=1)
    let a = &m.per_class["a"];
    assert_eq!(a.support, 1);
    assert_eq!(a.precision, 0.0);
    assert_eq!(a.recall, 0.0);
}

#[test]
fn empty_input() {
    let m = classification(&[], &["a".into()]);
    assert_eq!((m.n, m.accuracy), (0, 0.0));
}

#[test]
fn nearest_rank_percentiles() {
    assert_eq!(percentile(&[40, 10, 30, 20], 50.0), Some(20));
    assert_eq!(percentile(&[40, 10, 30, 20], 95.0), Some(40));
    assert_eq!(percentile(&[], 50.0), None);
    assert_eq!(mean(&[1.0, 2.0, 3.0]), Some(2.0));
    assert_eq!(mean(&[]), None);
    // boundary: p=0.0 uses .max(1.0) guard → first element
    assert_eq!(percentile(&[10, 20, 30], 0.0), Some(10));
    // boundary: p=100.0 → .min(len) clamp keeps index in bounds
    assert_eq!(percentile(&[10, 20, 30], 100.0), Some(30));
    // single element
    assert_eq!(percentile(&[42], 50.0), Some(42));
}
