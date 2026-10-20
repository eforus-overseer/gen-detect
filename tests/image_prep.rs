use image::{ImageFormat, Rgb, RgbImage};
use jev_gen_detect::boxes::Rect;
use jev_gen_detect::image_prep::{canvas_size, prepare, target_size, PrepError};
use std::io::Cursor;

fn encode(w: u32, h: u32, fmt: ImageFormat) -> Vec<u8> {
    let img = RgbImage::from_fn(w, h, |x, y| Rgb([(x % 256) as u8, (y % 256) as u8, 128]));
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), fmt).unwrap();
    out
}

#[test]
fn in_bounds_png_is_passed_through_untouched() {
    let bytes = encode(512, 400, ImageFormat::Png);
    let p = prepare(&bytes).unwrap();
    assert!(p.passthrough);
    assert_eq!(p.bytes, bytes);
    assert_eq!(p.mime, "image/png");
    assert_eq!((p.width, p.height), (512, 400));
    assert_eq!(p.content, Rect::full());
}

#[test]
fn in_bounds_jpeg_is_passed_through_untouched() {
    let bytes = encode(640, 480, ImageFormat::Jpeg);
    let p = prepare(&bytes).unwrap();
    assert!(p.passthrough);
    assert_eq!(p.mime, "image/jpeg");
}

#[test]
fn oversized_is_downscaled_to_max_side_as_png() {
    let p = prepare(&encode(3000, 2000, ImageFormat::Jpeg)).unwrap();
    assert!(!p.passthrough);
    assert_eq!(p.mime, "image/png");
    assert_eq!((p.width, p.height), (1568, 1045));
    assert_eq!(p.content, Rect::full());
}

#[test]
fn tiny_is_upscaled_to_min_pixels() {
    let p = prepare(&encode(100, 100, ImageFormat::Png)).unwrap();
    assert_eq!((p.width, p.height), (280, 280));
}

#[test]
fn extreme_aspect_is_padded_and_content_rect_recorded() {
    let p = prepare(&encode(4000, 100, ImageFormat::Png)).unwrap();
    assert_eq!((p.width, p.height), (1568, 256));
    // content is 1568x39 centred vertically: offset (256-39)/2 = 108
    assert!((p.content.top - 108.0 / 256.0).abs() < 1e-9);
    assert!((p.content.bottom - 147.0 / 256.0).abs() < 1e-9);
    assert_eq!((p.content.left, p.content.right), (0.0, 1.0));
}

#[test]
fn webp_is_converted_to_png() {
    let bytes = encode(400, 400, ImageFormat::WebP);
    let p = prepare(&bytes).unwrap();
    assert!(!p.passthrough);
    assert_eq!(p.mime, "image/png");
}

#[test]
fn garbage_is_rejected() {
    assert!(matches!(prepare(b"definitely not an image"), Err(PrepError::Decode(_))));
}

#[test]
fn target_and_canvas_sizes() {
    assert_eq!(target_size(1000, 800), (1000, 800));
    assert_eq!(target_size(3136, 3136), (1568, 1568));
    assert_eq!(target_size(100, 100), (280, 280));
    assert_eq!(target_size(4000, 100), (1568, 39));
    assert_eq!(canvas_size(1568, 39), (1568, 256));
    assert_eq!(canvas_size(256, 300), (262, 300)); // 256*300 < 78,400 -> widen
}

#[test]
fn data_url_has_mime_prefix() {
    let p = prepare(&encode(300, 300, ImageFormat::Png)).unwrap();
    assert!(p.data_url().starts_with("data:image/png;base64,iVBOR"));
}
