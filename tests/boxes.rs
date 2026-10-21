use jev_gen_detect::boxes::Rect;

fn r(left: f64, top: f64, right: f64, bottom: f64) -> Rect {
    Rect {
        top,
        bottom,
        left,
        right,
    }
}

#[test]
fn iou_identical_is_one() {
    let a = r(0.1, 0.1, 0.5, 0.5);
    assert!((a.iou(&a) - 1.0).abs() < 1e-12);
}

#[test]
fn iou_disjoint_is_zero() {
    assert_eq!(r(0.0, 0.0, 0.2, 0.2).iou(&r(0.5, 0.5, 0.9, 0.9)), 0.0);
}

#[test]
fn iou_half_overlap() {
    // a = left half, b = middle half: inter 0.25, union 0.75
    let iou = r(0.0, 0.0, 0.5, 1.0).iou(&r(0.25, 0.0, 0.75, 1.0));
    assert!((iou - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn relative_to_removes_padding() {
    // content occupies the middle half horizontally (padding left/right)
    let content = r(0.25, 0.0, 0.75, 1.0);
    let b = r(0.25, 0.2, 0.5, 0.4).relative_to(&content);
    assert!((b.left - 0.0).abs() < 1e-12);
    assert!((b.right - 0.5).abs() < 1e-12);
    assert!((b.top - 0.2).abs() < 1e-12);
    assert!((b.bottom - 0.4).abs() < 1e-12);
}

#[test]
fn relative_to_clamps_into_unit_square() {
    let content = r(0.25, 0.0, 0.75, 1.0);
    let b = r(0.0, 0.0, 1.0, 1.0).relative_to(&content);
    assert_eq!((b.left, b.right), (0.0, 1.0));
}

#[test]
fn relative_to_removes_vertical_padding() {
    // content occupies the middle half vertically (padding top/bottom)
    let content = r(0.0, 0.25, 1.0, 0.75);
    let b = r(0.2, 0.25, 0.6, 0.5).relative_to(&content);
    assert!((b.top - 0.0).abs() < 1e-12);
    assert!((b.bottom - 0.5).abs() < 1e-12);
    assert!((b.left - 0.2).abs() < 1e-12);
    assert!((b.right - 0.6).abs() < 1e-12);
}
