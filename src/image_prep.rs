//! Make any input image acceptable to Jev while changing it as little as possible.
//! Resampling and re-encoding erase generator fingerprints, so an image that already
//! fits Jev's limits is sent byte-for-byte.

use crate::boxes::Rect;
use base64::Engine;
use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use std::io::Cursor;

pub const MIN_SIDE: u32 = 256;
pub const MAX_SIDE: u32 = 1568;
pub const MIN_PIXELS: u64 = 78_400;
pub const MAX_PIXELS: u64 = 2_458_624;
pub const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum PrepError {
    #[error("unsupported or corrupt image: {0}")]
    Decode(String),
    #[error("animated images are not supported")]
    Animated,
    #[error("image too large after encoding ({0} bytes)")]
    TooLarge(usize),
}

#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
    /// Where the original content sits inside the sent image. Full unless padded.
    pub content: Rect,
    /// True when the original bytes are sent untouched.
    pub passthrough: bool,
}

impl PreparedImage {
    pub fn data_url(&self) -> String {
        let b64 = base64::engine::general_purpose::STANDARD.encode(&self.bytes);
        format!("data:{};base64,{b64}", self.mime)
    }
}

fn in_bounds(w: u32, h: u32) -> bool {
    let px = w as u64 * h as u64;
    w.min(h) >= MIN_SIDE && w.max(h) <= MAX_SIDE && (MIN_PIXELS..=MAX_PIXELS).contains(&px)
}

/// Size to resample the content to: long side <= MAX_SIDE; otherwise grow until the
/// short side >= MIN_SIDE and total >= MIN_PIXELS, never past MAX_SIDE (padding covers the rest).
pub fn target_size(w: u32, h: u32) -> (u32, u32) {
    let (wf, hf) = (w as f64, h as f64);
    let long = wf.max(hf);
    let short = wf.min(hf);
    let max_scale = MAX_SIDE as f64 / long;
    let min_scale = (MIN_SIDE as f64 / short).max((MIN_PIXELS as f64 / (wf * hf)).sqrt());
    let s = if long > MAX_SIDE as f64 {
        max_scale
    } else if min_scale > 1.0 {
        min_scale.min(max_scale)
    } else {
        1.0
    };
    let round = |v: f64| if s > 1.0 { (v - 1e-6).ceil() } else { v.round() };
    (
        (round(wf * s) as u32).clamp(1, MAX_SIDE),
        (round(hf * s) as u32).clamp(1, MAX_SIDE),
    )
}

/// Canvas that satisfies the minimums; content is centred on it.
pub fn canvas_size(w: u32, h: u32) -> (u32, u32) {
    let (mut cw, mut ch) = (w.max(MIN_SIDE), h.max(MIN_SIDE));
    while (cw as u64) * (ch as u64) < MIN_PIXELS {
        if cw <= ch {
            cw += 1
        } else {
            ch += 1
        }
    }
    (cw, ch)
}

fn is_apng(bytes: &[u8]) -> bool {
    let end = bytes.windows(4).position(|w| w == b"IDAT").unwrap_or(bytes.len());
    bytes[..end].windows(4).any(|w| w == b"acTL")
}

fn decode_err(e: impl std::fmt::Display) -> PrepError {
    PrepError::Decode(e.to_string())
}

pub fn prepare(bytes: &[u8]) -> Result<PreparedImage, PrepError> {
    let format = image::guess_format(bytes).map_err(decode_err)?;
    if format == ImageFormat::Png && is_apng(bytes) {
        return Err(PrepError::Animated);
    }
    let mut decoder = ImageReader::with_format(Cursor::new(bytes), format)
        .into_decoder()
        .map_err(decode_err)?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder).map_err(decode_err)?;
    let (w, h) = (img.width(), img.height());

    let native_mime = match format {
        ImageFormat::Png => Some("image/png"),
        ImageFormat::Jpeg => Some("image/jpeg"),
        _ => None,
    };
    if let Some(mime) = native_mime {
        if orientation == Orientation::NoTransforms && in_bounds(w, h) && bytes.len() <= MAX_BYTES {
            return Ok(PreparedImage {
                bytes: bytes.to_vec(),
                mime,
                width: w,
                height: h,
                content: Rect::full(),
                passthrough: true,
            });
        }
    }

    img.apply_orientation(orientation); // Jev ignores EXIF, so bake it in
    let (w, h) = (img.width(), img.height());
    let (tw, th) = target_size(w, h);
    let resized = if (tw, th) == (w, h) {
        img.to_rgb8()
    } else {
        img.resize_exact(tw, th, FilterType::Lanczos3).to_rgb8()
    };
    let (cw, ch) = canvas_size(tw, th);
    let (ox, oy) = ((cw - tw) / 2, (ch - th) / 2);
    let mut canvas = RgbImage::new(cw, ch);
    image::imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);

    let mut out = Vec::new();
    canvas
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .map_err(decode_err)?;
    if out.len() > MAX_BYTES {
        return Err(PrepError::TooLarge(out.len()));
    }
    let content = Rect {
        left: ox as f64 / cw as f64,
        right: (ox + tw) as f64 / cw as f64,
        top: oy as f64 / ch as f64,
        bottom: (oy + th) as f64 / ch as f64,
    };
    Ok(PreparedImage { bytes: out, mime: "image/png", width: cw, height: ch, content, passthrough: false })
}
