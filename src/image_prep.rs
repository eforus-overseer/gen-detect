//! Make any input image acceptable to Jev while changing it as little as possible.
//! Resampling and re-encoding erase generator fingerprints, so an image that already
//! fits Jev's limits is sent byte-for-byte.

use crate::boxes::Rect;
use base64::Engine;
use image::codecs::png::PngDecoder;
use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage};
use std::io::Cursor;

// Jev's real minimum side is 280px (= sqrt(MIN_PIXELS)); the live Decisions API rejects a
// short side in [256, 279] with "Invalid image dimensions" even though an OpenRouter doc says
// 256. 280 is self-consistent with the 78,400-pixel floor.
pub const MIN_SIDE: u32 = 280;
pub const MAX_SIDE: u32 = 1568;
pub const MIN_PIXELS: u64 = 78_400;
pub const MAX_PIXELS: u64 = 2_458_624;
pub const MAX_BYTES: usize = 16 * 1024 * 1024;
/// Decoder allocation cap, so a hostile or huge input fails fast instead of eating gigabytes.
pub const MAX_DECODE_ALLOC: u64 = 256 * 1024 * 1024;
/// Matte and padding colour: neutral gray is less of an out-of-distribution cue than black bars.
pub const PAD_GRAY: u8 = 128;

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

    /// Same pixels and geometry, re-encoded as a high-quality JPEG (q92). Used as a one-time
    /// fallback when a model rejects a resized PNG for size: a 1568px photo is 4-8 MB as PNG,
    /// which some providers (Cloudflare Clef) refuse. Only meaningful for re-encoded images.
    pub fn compact(&self) -> Result<PreparedImage, PrepError> {
        let rgb = image::load_from_memory(&self.bytes)
            .map_err(decode_err)?
            .to_rgb8();
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92)
            .encode_image(&rgb)
            .map_err(decode_err)?;
        Ok(PreparedImage {
            bytes: out,
            mime: "image/jpeg",
            width: self.width,
            height: self.height,
            content: self.content,
            passthrough: false,
        })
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
    let round = |v: f64| {
        if s > 1.0 {
            (v - 1e-6).ceil()
        } else {
            v.round()
        }
    };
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

fn decode_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_DECODE_ALLOC);
    limits
}

/// Composite straight alpha onto a solid PAD_GRAY matte: out = a*c + (1-a)*PAD_GRAY.
fn flatten_alpha(img: &DynamicImage) -> RgbImage {
    let rgba = img.to_rgba8();
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let p = rgba.get_pixel(x, y).0;
        let a = p[3] as f32 / 255.0;
        let mix = |c: u8| (a * c as f32 + (1.0 - a) * PAD_GRAY as f32).round() as u8;
        Rgb([mix(p[0]), mix(p[1]), mix(p[2])])
    })
}

fn decode_err(e: impl std::fmt::Display) -> PrepError {
    PrepError::Decode(e.to_string())
}

/// Cut a PNG at the end of its IEND chunk. Scraped datasets sometimes append junk after IEND;
/// most decoders ignore it but Jev rejects the file ("Invalid image request"). The pixel data is
/// untouched, so the result is still a byte-for-byte passthrough of the actual image.
fn png_trim_trailing(bytes: &[u8]) -> &[u8] {
    let mut i = 8; // after the 8-byte signature
    while i + 8 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        let end = i.saturating_add(12).saturating_add(len); // length + type + data + crc
        if &bytes[i + 4..i + 8] == b"IEND" {
            return &bytes[..end.min(bytes.len())];
        }
        i = end;
    }
    bytes
}

pub fn prepare(bytes: &[u8]) -> Result<PreparedImage, PrepError> {
    let format = image::guess_format(bytes).map_err(decode_err)?;
    if format == ImageFormat::Png {
        // Parsed chunk info, not a byte scan: text chunks may legitimately contain "acTL"/"IDAT".
        let png =
            PngDecoder::with_limits(Cursor::new(bytes), decode_limits()).map_err(decode_err)?;
        if png.is_apng().map_err(decode_err)? {
            return Err(PrepError::Animated);
        }
    }
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(decode_limits());
    let mut decoder = reader.into_decoder().map_err(decode_err)?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder).map_err(decode_err)?;
    let (w, h) = (img.width(), img.height());

    let native_mime = match format {
        ImageFormat::Png => Some("image/png"),
        ImageFormat::Jpeg => Some("image/jpeg"),
        _ => None,
    };
    if let Some(mime) = native_mime {
        let send = if format == ImageFormat::Png {
            png_trim_trailing(bytes)
        } else {
            bytes
        };
        if orientation == Orientation::NoTransforms && in_bounds(w, h) && send.len() <= MAX_BYTES {
            return Ok(PreparedImage {
                bytes: send.to_vec(),
                mime,
                width: w,
                height: h,
                content: Rect::full(),
                passthrough: true,
            });
        }
    }

    img.apply_orientation(orientation); // Jev ignores EXIF, so bake it in
    if img.color().has_alpha() {
        img = DynamicImage::ImageRgb8(flatten_alpha(&img)); // full-res, before resampling
    }
    let (w, h) = (img.width(), img.height());
    let (tw, th) = target_size(w, h);
    let resized = if (tw, th) == (w, h) {
        img.to_rgb8()
    } else {
        img.resize_exact(tw, th, FilterType::Lanczos3).to_rgb8()
    };
    let (cw, ch) = canvas_size(tw, th);
    let (ox, oy) = ((cw - tw) / 2, (ch - th) / 2);
    // Neutral gray is less of an out-of-distribution cue than black bars.
    let mut canvas = RgbImage::from_pixel(cw, ch, Rgb([PAD_GRAY; 3]));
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
    Ok(PreparedImage {
        bytes: out,
        mime: "image/png",
        width: cw,
        height: ch,
        content,
        passthrough: false,
    })
}
