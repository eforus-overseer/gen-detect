use gen_detect::boxes::Rect;
use gen_detect::image_prep::{canvas_size, prepare, target_size, PrepError};
use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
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
    assert_eq!(p.bytes, bytes);
    assert_eq!(p.mime, "image/jpeg");
    assert_eq!((p.width, p.height), (640, 480));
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
    assert_eq!((p.width, p.height), (1568, 280));
    // content is 1568x39 centred vertically: offset (280-39)/2 = 120
    assert!((p.content.top - 120.0 / 280.0).abs() < 1e-9);
    assert!((p.content.bottom - 159.0 / 280.0).abs() < 1e-9);
    assert_eq!((p.content.left, p.content.right), (0.0, 1.0));
    let out = image::load_from_memory(&p.bytes).unwrap().to_rgb8();
    assert_eq!(*out.get_pixel(0, 0), Rgb([128, 128, 128]));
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
    assert!(matches!(
        prepare(b"definitely not an image"),
        Err(PrepError::Decode(_))
    ));
}

#[test]
fn target_and_canvas_sizes() {
    assert_eq!(target_size(1000, 800), (1000, 800));
    assert_eq!(target_size(3136, 3136), (1568, 1568));
    assert_eq!(target_size(100, 100), (280, 280));
    assert_eq!(target_size(4000, 100), (1568, 39));
    assert_eq!(canvas_size(1568, 39), (1568, 280));
    assert_eq!(canvas_size(256, 300), (280, 300)); // short side < 280 -> widen to 280
}

#[test]
fn data_url_has_mime_prefix() {
    let p = prepare(&encode(300, 300, ImageFormat::Png)).unwrap();
    assert!(p.data_url().starts_with("data:image/png;base64,iVBOR"));
}

#[test]
fn square_256_is_upscaled_not_passed_through() {
    // 256x256 = 65,536 px, below the 78,400 minimum
    let p = prepare(&encode(256, 256, ImageFormat::Png)).unwrap();
    assert!(!p.passthrough);
    assert_eq!((p.width, p.height), (280, 280));
}

#[test]
fn max_square_passes_through() {
    let mut bytes = Vec::new();
    RgbImage::new(1568, 1568)
        .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .unwrap();
    let p = prepare(&bytes).unwrap();
    assert!(p.passthrough);
    assert_eq!((p.width, p.height), (1568, 1568));
}

fn png_encoder(out: &mut Vec<u8>, w: u32, h: u32) -> png::Encoder<'_, &mut Vec<u8>> {
    let mut enc = png::Encoder::new(out, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc
}

#[test]
fn static_png_with_actl_in_text_chunk_is_accepted() {
    let mut bytes = Vec::new();
    {
        let mut enc = png_encoder(&mut bytes, 300, 300);
        enc.add_text_chunk(
            "parameters".into(),
            "workflow mentions acTL and IDAT".into(),
        )
        .unwrap();
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&vec![50u8; 300 * 300 * 3]).unwrap();
        writer.finish().unwrap();
    }
    let p = prepare(&bytes).unwrap();
    assert!(p.passthrough);
}

#[test]
fn apng_is_rejected() {
    let mut bytes = Vec::new();
    {
        let mut enc = png_encoder(&mut bytes, 300, 300);
        enc.set_animated(2, 0).unwrap();
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&vec![0u8; 300 * 300 * 3]).unwrap();
        writer
            .write_image_data(&vec![255u8; 300 * 300 * 3])
            .unwrap();
        writer.finish().unwrap();
    }
    assert!(matches!(prepare(&bytes), Err(PrepError::Animated)));
}

#[test]
fn transparent_pixels_become_gray() {
    let img = RgbaImage::from_pixel(300, 300, Rgba([255, 0, 0, 0]));
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::WebP)
        .unwrap();
    let p = prepare(&bytes).unwrap();
    assert!(!p.passthrough);
    let out = image::load_from_memory_with_format(&p.bytes, ImageFormat::Png)
        .unwrap()
        .to_rgb8();
    assert_eq!(
        out.get_pixel(out.width() / 2, out.height() / 2).0,
        [128, 128, 128]
    );
}

#[test]
fn png_trailing_bytes_after_iend_are_trimmed_but_still_passthrough() {
    // Scraped datasets sometimes append junk after IEND; Jev rejects such files with
    // "Invalid image request". The pixels are fine, so trim at IEND and still pass through.
    let clean = encode(400, 300, ImageFormat::Png);
    let mut dirty = clean.clone();
    dirty.extend_from_slice(&[0x38, 0x72, 0xfa, 0x34, 1, 2, 3, 4, 5, 6, 7, 8]);
    let p = prepare(&dirty).unwrap();
    assert!(p.passthrough);
    assert_eq!(
        p.bytes, clean,
        "trailing data must be cut exactly at the end of IEND"
    );
}

#[test]
fn compact_reencodes_resized_png_as_jpeg_with_same_geometry() {
    // A model with a small request-size limit (Cloudflare Clef) rejects multi-MB resized PNGs;
    // compact() keeps the same pixels/geometry but as a much smaller high-quality JPEG.
    // photo-like noise (a smooth gradient compresses better as PNG than JPEG, unlike real photos)
    let mut seed: u32 = 7;
    let noisy = RgbImage::from_fn(3000, 2000, |_, _| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let v = (seed >> 24) as u8;
        Rgb([v, v.wrapping_add(40), v.wrapping_add(90)])
    });
    let mut png = Vec::new();
    noisy
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .unwrap();
    let p = prepare(&png).unwrap();
    assert!(!p.passthrough);
    let c = p.compact().unwrap();
    assert_eq!(c.mime, "image/jpeg");
    assert_eq!((c.width, c.height), (p.width, p.height));
    assert_eq!(c.content, p.content);
    assert!(c.bytes.len() < p.bytes.len());
}

#[cfg(feature = "avif")]
#[test]
fn avif_is_decoded_and_converted_to_png() {
    // Made with `avifenc -q 60` from a 320x240 gradient PNG. The API only accepts PNG/JPEG,
    // so AVIF goes through the same decode -> re-encode path as WebP.
    let bytes = include_bytes!("fixtures/gradient-320x240.avif");
    let p = prepare(bytes).unwrap();
    assert!(!p.passthrough);
    assert_eq!(p.mime, "image/png");
    assert_eq!((p.width, p.height), (374, 280)); // short side 240 is upscaled to the 280 minimum
    let out = image::load_from_memory(&p.bytes).unwrap().to_rgb8();
    assert_eq!(out.dimensions(), (374, 280));
}
