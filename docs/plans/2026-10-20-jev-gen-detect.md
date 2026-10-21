# jev-gen-detect Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A single Rust binary that detects AI-generated images with TypeSafe Jev Image (`choice`) + Jev Box (`box`) via OpenRouter, with a local web UI (`serve`), a one-shot CLI (`detect`), an HF-dataset sampler (`fetch`), and a resumable, cost-tracked eval harness (`eval`, `report`).

**Architecture:** One cargo package: all logic in `src/lib.rs` modules, thin `src/main.rs` (clap). An image is prepared (passthrough or resize/pad), then sent in **one** Decisions request with a `verdict` choice question and an `artifact` box question. The answer is parsed into a `Detection`. Datasets go through one generic parquet adapter driven by `config/datasets.toml`. Eval appends JSONL results (never overwritten) and renders `report.md`/`report.json`.

**Tech Stack:** Rust 1.92, tokio, reqwest 0.12 (rustls), axum 0.8, serde/serde_json/toml 0.8, image 0.25, parquet + arrow (60), regex, rand 0.8 + rand_chacha 0.3, clap 4, chrono, futures; dev: wiremock 0.6, tempfile, tower.

**Spec:** `docs/specs/2026-10-20-jev-gen-detect-design.md`

> **Review fixes supersede this text.** Tasks 2 and 3 were changed after code review: a parsed APNG check, decode limits, gray matte/padding, stricter `ModesFile` validation, a redacted `Settings` Debug, and broadened `config/modes.toml` wording. Where this plan and the committed code disagree for a finished task, **the code wins**. Don't paste plan snippets over it.

**Conventions for every task:**
- `cargo` isn't on the zsh PATH yet. Use `~/.cargo/bin/cargo` or run `. "$HOME/.cargo/env"` first.
- Commit as the repo-local identity (already configured). **No AI attribution** in any commit message.
- Run all commands from the repo root `/Users/efipecani/ActiveFence/Jev-Gen-Detect`.
- Several latest crate majors have breaking APIs (reqwest 0.13, rand 0.10, toml 1.x, hf-hub 1.0). Keep the majors pinned below. HF downloads use plain HTTP, so there's no `hf-hub` dependency.

## Jev API facts this plan relies on (verified 2026-10-20)

- `POST https://openrouter.ai/api/alpha/decisions`, `Authorization: Bearer $OPENROUTER_API_KEY`.
- Request: `{"model": "...", "state": [ "caption", {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}} ], "questions": {...}}`.
- Choice answer: `{"type":"choice","choice":"x","confidence":0.67,"probabilities":{"x":0.78,"y":0.22}}`.
- Box answer: `{"type":"box","box":{"top":..,"bottom":..,"left":..,"right":..},"confidence":0.93}`. It always returns a box.
- Envelope: `{"id":..,"model":"typesafe/jev-1.14-<date>","provider":"TypeSafe","answers":{..},"usage":{"input_tokens":..,"output_tokens":..,"cost":0.0000199}}`.
- Images: PNG/JPEG only, each side 256–1568 px, total 78,400–2,458,624 px, ≤16 MiB decoded, no APNG, EXIF orientation ignored.

## File structure

| File | Responsibility |
|------|----------------|
| `Cargo.toml` | deps |
| `src/lib.rs` | module list |
| `src/main.rs` | clap CLI wiring only |
| `src/boxes.rs` | `Rect` (fractional box), IoU, un-padding |
| `src/image_prep.rs` | Jev-compliant image preparation |
| `src/config.rs` | `Mode`, `ModesFile` (modes.toml), `Settings` (env) |
| `src/jev.rs` | OpenRouter Decisions client, retry, typed answers |
| `src/detector.rs` | payload building + answer interpretation → `Detection` |
| `src/metrics.rs` | confusion matrix, P/R/F1, percentiles |
| `src/datasets.rs` | `datasets.toml` schema, label rules, arrow cell helpers, box truth |
| `src/fetch.rs` | HF download + deterministic stratified sampling → manifest |
| `src/eval.rs` | resumable concurrent batch runner → results.jsonl |
| `src/report.rs` | report.json / report.md |
| `src/server.rs` | axum router, `/api/detect`, localhost-only serve |
| `static/index.html` | web UI (embedded with `include_str!`) |
| `config/modes.toml` | prompts/criteria for Mode 1 and Mode 2 |
| `config/datasets.toml` | dataset adapters |
| `tests/*.rs` | integration tests per module |

---

### Task 1: Crate scaffold + `Rect`

**Files:**
- Create: `Cargo.toml`, `src/lib.rs`, `src/main.rs`, `src/boxes.rs`
- Test: `tests/boxes.rs`

- [ ] **Step 1: Create `Cargo.toml`**

```toml
[package]
name = "jev-gen-detect"
version = "0.1.0"
edition = "2021"
license = "MIT"
description = "AI-generated image detection with TypeSafe Jev Image + Jev Box"

[dependencies]
anyhow = "1"
thiserror = "2"
clap = { version = "4", features = ["derive", "env"] }
tokio = { version = "1", features = ["full"] }
reqwest = { version = "0.12", default-features = false, features = ["json", "rustls-tls"] }
serde = { version = "1", features = ["derive"] }
serde_json = { version = "1", features = ["preserve_order"] }
toml = "0.8"
dotenvy = "0.15"
image = { version = "0.25", default-features = false, features = ["png", "jpeg", "webp"] }
base64 = "0.22"
regex = "1"
rand = "0.8"
rand_chacha = "0.3"
chrono = { version = "0.4", features = ["serde"] }
futures = "0.3"
axum = { version = "0.8", features = ["multipart"] }
parquet = { version = "60", default-features = false, features = ["arrow", "snap", "zstd", "lz4", "flate2", "flate2-zlib-rs"] }
arrow-array = "60"
arrow-schema = "60"
arrow-cast = "60"

[dev-dependencies]
wiremock = "0.6"
tempfile = "3"
tower = { version = "0.5", features = ["util"] }
```

- [ ] **Step 2: Create `src/lib.rs`** (modules are added as tasks land)

```rust
pub mod boxes;
```

- [ ] **Step 3: Create a placeholder `src/main.rs`**

```rust
fn main() {
    println!("jev-gen-detect: subcommands land in later tasks");
}
```

- [ ] **Step 4: Write the failing test `tests/boxes.rs`**

```rust
use jev_gen_detect::boxes::Rect;

fn r(left: f64, top: f64, right: f64, bottom: f64) -> Rect {
    Rect { top, bottom, left, right }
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
```

- [ ] **Step 5: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test boxes`
Expected: compile error (`boxes` module file missing).

- [ ] **Step 6: Implement `src/boxes.rs`**

```rust
use serde::{Deserialize, Serialize};

/// A box as fractions of image width/height, origin top-left (Jev's Box convention).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
}

impl Rect {
    pub fn full() -> Self {
        Rect { top: 0.0, bottom: 1.0, left: 0.0, right: 1.0 }
    }

    pub fn area(&self) -> f64 {
        (self.right - self.left).max(0.0) * (self.bottom - self.top).max(0.0)
    }

    pub fn iou(&self, other: &Rect) -> f64 {
        let inter = Rect {
            top: self.top.max(other.top),
            bottom: self.bottom.min(other.bottom),
            left: self.left.max(other.left),
            right: self.right.min(other.right),
        }
        .area();
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }

    /// Re-express `self` (in the padded frame) relative to `content`, a sub-rect of
    /// that frame holding the original image. Clamped to [0, 1].
    pub fn relative_to(&self, content: &Rect) -> Rect {
        let w = content.right - content.left;
        let h = content.bottom - content.top;
        let c = |v: f64| v.clamp(0.0, 1.0);
        Rect {
            left: c((self.left - content.left) / w),
            right: c((self.right - content.left) / w),
            top: c((self.top - content.top) / h),
            bottom: c((self.bottom - content.top) / h),
        }
    }
}
```

- [ ] **Step 7: Run tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test boxes`
Expected: `5 passed`. (The first build compiles every dependency and takes a few minutes. If a pinned version fails to resolve, bump the minor version, not the major.)

- [ ] **Step 8: Commit**

```bash
git add Cargo.toml Cargo.lock src tests
git commit -m "feat(core): scaffold crate and fractional Rect with IoU"
```

---

### Task 2: Image preparation

**Files:**
- Create: `src/image_prep.rs`
- Modify: `src/lib.rs` (add `pub mod image_prep;`)
- Test: `tests/image_prep.rs`

- [ ] **Step 1: Write the failing test `tests/image_prep.rs`**

```rust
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
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test image_prep`
Expected: compile error `could not find image_prep`.

- [ ] **Step 3: Implement `src/image_prep.rs`** and add `pub mod image_prep;` to `src/lib.rs`

```rust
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
```

- [ ] **Step 4: Run tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test image_prep`
Expected: `9 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/image_prep.rs src/lib.rs tests/image_prep.rs
git commit -m "feat(image): Jev-compliant prep with byte passthrough, EXIF fix, resize and pad"
```

---

### Task 3: Modes config + settings

**Files:**
- Create: `src/config.rs`, `src/jev.rs` (constants only for now), `config/modes.toml`
- Modify: `src/lib.rs`
- Test: `tests/config.rs`

- [ ] **Step 1: Create `config/modes.toml`**

```toml
# Prompts for both detector modes. Edit freely; no recompile needed.
# Option order is preserved in the request and in report tables.

state_caption = "Image under review:"
box_instructions = "the region of the image under review that shows the most telling sign of AI generation, such as malformed hands or fingers, garbled or nonsensical text, warped geometry, inconsistent lighting or shadows, or unnaturally smooth or repeating texture"

[mode1]
title = "Generated vs authentic"
instructions = "Was the image under review created by an AI image generator, or is it an authentic photograph of a real scene?"
negative = "authentic"

[[mode1.options]]
name = "generated"
description = "Fully or partly produced by an AI image generator (diffusion model, GAN, Midjourney, DALL-E, Stable Diffusion, or similar), including AI-inpainted or AI-edited regions."

[[mode1.options]]
name = "authentic"
description = "An unaltered photograph captured by a real camera, with no AI-generated content."

[mode2]
title = "Generator attribution"
instructions = "Which source most likely produced the image under review?"
negative = "real"

[[mode2.options]]
name = "real"
description = "An authentic camera photograph, not AI-generated."

[[mode2.options]]
name = "midjourney"
description = "Midjourney: highly polished, aesthetic, often cinematic or painterly lighting and composition."

[[mode2.options]]
name = "stable_diffusion"
description = "Stable Diffusion family (SD 1.x, SD 2.x, SDXL, and derivatives such as Wukong): latent-diffusion look, common hand and text failures."

[[mode2.options]]
name = "dalle"
description = "OpenAI DALL-E 2 or DALL-E 3: clean, smooth, illustrative rendering, often centred subjects."

[[mode2.options]]
name = "gan"
description = "A GAN (BigGAN, StyleGAN, DF-GAN, and similar): object-centric, lower-resolution images with GAN texture and checkerboard artifacts."

[[mode2.options]]
name = "other_diffusion"
description = "Another diffusion or autoregressive generator (ADM, GLIDE, VQDM, Imagen, Kandinsky, and similar)."
```

- [ ] **Step 2: Write the failing test `tests/config.rs`**

```rust
use jev_gen_detect::config::{Mode, ModesFile};
use std::path::Path;

#[test]
fn shipped_modes_file_loads_and_validates() {
    let m = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    let names: Vec<_> = m.get(Mode::Generator).options.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["real", "midjourney", "stable_diffusion", "dalle", "gan", "other_diffusion"]);
    assert_eq!(m.get(Mode::Binary).negative, "authentic");
    assert!(m.box_instructions.contains("AI generation"));
}

#[test]
fn negative_must_be_one_of_the_options() {
    let bad = r#"
state_caption = "c"
box_instructions = "b"
[mode1]
title = "t"
instructions = "i"
negative = "nope"
[[mode1.options]]
name = "generated"
description = "d"
[mode2]
title = "t"
instructions = "i"
negative = "real"
[[mode2.options]]
name = "real"
description = "d"
"#;
    let err = format!("{:#}", ModesFile::parse(bad).unwrap_err());
    assert!(err.contains("nope"), "{err}");
}

#[test]
fn mode_parse_and_number() {
    assert_eq!(Mode::parse("1"), Some(Mode::Binary));
    assert_eq!(Mode::parse("generator"), Some(Mode::Generator));
    assert_eq!(Mode::parse("3"), None);
    assert_eq!(Mode::Generator.number(), 2);
}
```

- [ ] **Step 3: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test config`
Expected: compile error `could not find config`.

- [ ] **Step 4: Implement**

`src/lib.rs`:

```rust
pub mod boxes;
pub mod config;
pub mod image_prep;
pub mod jev;
```

`src/jev.rs`, constants only (Task 4 replaces this file):

```rust
pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/alpha";
pub const DEFAULT_MODEL: &str = "~typesafe/jev-latest";
```

`src/config.rs`:

```rust
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Mode 1: generated vs authentic
    #[value(name = "1")]
    Binary,
    /// Mode 2: generator attribution
    #[value(name = "2")]
    Generator,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "1" | "binary" => Some(Mode::Binary),
            "2" | "generator" => Some(Mode::Generator),
            _ => None,
        }
    }

    pub fn number(self) -> u8 {
        match self {
            Mode::Binary => 1,
            Mode::Generator => 2,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModeOption {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModeConfig {
    pub title: String,
    pub instructions: String,
    /// The "not generated" option; the box is hidden when this is the verdict.
    pub negative: String,
    pub options: Vec<ModeOption>,
}

impl ModeConfig {
    pub fn option_names(&self) -> Vec<String> {
        self.options.iter().map(|o| o.name.clone()).collect()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModesFile {
    pub state_caption: String,
    pub box_instructions: String,
    pub mode1: ModeConfig,
    pub mode2: ModeConfig,
}

impl ModesFile {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let m: ModesFile = toml::from_str(text)?;
        for (label, mode) in [("mode1", &m.mode1), ("mode2", &m.mode2)] {
            if mode.options.is_empty() {
                bail!("{label} has no options");
            }
            if !mode.options.iter().any(|o| o.name == mode.negative) {
                bail!("{label}.negative = `{}` is not one of its options", mode.negative);
            }
        }
        Ok(m)
    }

    pub fn get(&self, mode: Mode) -> &ModeConfig {
        match mode {
            Mode::Binary => &self.mode1,
            Mode::Generator => &self.mode2,
        }
    }
}

/// Runtime settings from the environment (`.env` is loaded by main).
#[derive(Debug, Clone)]
pub struct Settings {
    pub api_key: String,
    pub model: String,
    pub base_url: String,
}

impl Settings {
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
            .context("OPENROUTER_API_KEY is not set (copy .env.example to .env and fill it in)")?;
        let env_or = |k: &str, d: &str| {
            std::env::var(k).ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| d.to_string())
        };
        Ok(Settings {
            api_key,
            model: env_or("JEV_MODEL", crate::jev::DEFAULT_MODEL),
            base_url: env_or("OPENROUTER_BASE_URL", crate::jev::DEFAULT_BASE_URL),
        })
    }
}
```

- [ ] **Step 5: Run tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test config`
Expected: `3 passed`.

- [ ] **Step 6: Commit**

```bash
git add config/modes.toml src/config.rs src/jev.rs src/lib.rs tests/config.rs
git commit -m "feat(config): modes.toml prompts for binary and generator-attribution modes"
```

---

### Task 4: Jev (OpenRouter Decisions) client

**Files:**
- Modify: `src/jev.rs` (replace the stub entirely)
- Test: `tests/jev_client.rs`

- [ ] **Step 1: Write the failing test `tests/jev_client.rs`**

```rust
use jev_gen_detect::jev::{Answer, JevClient, JevError};
use serde_json::json;
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn ok_body() -> serde_json::Value {
    json!({
        "id": "gen-dec-1", "model": "typesafe/jev-1.14-20261001", "provider": "TypeSafe",
        "answers": {
            "verdict": {"type": "choice", "choice": "generated", "confidence": 0.8,
                        "probabilities": {"generated": 0.9, "authentic": 0.1}},
            "artifact": {"type": "box", "box": {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.6},
                         "confidence": 0.7}
        },
        "usage": {"input_tokens": 900, "output_tokens": 20, "cost": 0.00012}
    })
}

#[tokio::test]
async fn parses_choice_and_box_answers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/decisions"))
        .and(header("authorization", "Bearer k"))
        .and(body_partial_json(json!({"model": "m", "state": ["s"]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    let d = c.decide(json!(["s"]), json!({})).await.unwrap();
    assert_eq!(d.model, "typesafe/jev-1.14-20261001");
    assert!((d.usage.cost - 0.00012).abs() < 1e-12);
    match &d.answers["verdict"] {
        Answer::Choice { choice, probabilities, .. } => {
            assert_eq!(choice, "generated");
            assert_eq!(probabilities["authentic"], 0.1);
        }
        other => panic!("unexpected {other:?}"),
    }
    match &d.answers["artifact"] {
        Answer::Locate { rect, confidence } => {
            assert_eq!(rect.left, 0.2);
            assert_eq!(*confidence, 0.7);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn retries_429_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "0"))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .with_priority(2)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m").with_max_attempts(3);
    assert!(c.decide(json!([]), json!({})).await.is_ok());
}

#[tokio::test]
async fn gives_up_after_max_attempts_on_5xx() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503).insert_header("retry-after", "0"))
        .expect(2)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m").with_max_attempts(2);
    assert!(matches!(c.decide(json!([]), json!({})).await, Err(JevError::Transient(_))));
}

#[tokio::test]
async fn auth_failure_is_fatal_and_not_retried() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_string("bad key"))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    assert!(matches!(c.decide(json!([]), json!({})).await, Err(JevError::Fatal { status: 401, .. })));
}

#[tokio::test]
async fn oversized_input_is_rejected_not_retried() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(413))
        .expect(1)
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    assert!(matches!(c.decide(json!([]), json!({})).await, Err(JevError::Rejected { status: 413, .. })));
}

#[tokio::test]
async fn malformed_body_is_a_shape_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"model": "m"})))
        .mount(&server)
        .await;
    let c = JevClient::new(server.uri(), "k", "m");
    assert!(matches!(c.decide(json!([]), json!({})).await, Err(JevError::Shape(_))));
}
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test jev_client`
Expected: compile errors (`JevClient`, `Answer`, `JevError` not found).

- [ ] **Step 3: Replace `src/jev.rs`**

```rust
//! Minimal client for OpenRouter's Decisions API (TypeSafe Jev).

use crate::boxes::Rect;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Duration;

pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/alpha";
pub const DEFAULT_MODEL: &str = "~typesafe/jev-latest";

#[derive(Debug, thiserror::Error)]
pub enum JevError {
    /// Auth, billing, or unknown model: nothing else will succeed, so abort the batch.
    #[error("fatal API error {status}: {body}")]
    Fatal { status: u16, body: String },
    /// This particular input was refused (400/413/422): skip the row.
    #[error("request rejected {status}: {body}")]
    Rejected { status: u16, body: String },
    #[error("transient failure after retries: {0}")]
    Transient(String),
    #[error("unexpected response shape: {0}")]
    Shape(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Choice {
        choice: String,
        #[serde(default)]
        confidence: f64,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
    },
    #[serde(rename = "box")]
    Locate {
        #[serde(rename = "box")]
        rect: Rect,
        #[serde(default)]
        confidence: f64,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub cost: f64,
}

#[derive(Debug, Clone)]
pub struct Decision {
    /// Dated snapshot that served the request (e.g. `typesafe/jev-1.14-20261001`).
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    pub usage: Usage,
    pub raw: Value,
}

pub struct JevClient {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    pub model: String,
    max_attempts: u32,
}

impl JevClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .user_agent(concat!("jev-gen-detect/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("reqwest client");
        Self { http, base_url: base_url.into(), api_key: api_key.into(), model: model.into(), max_attempts: 5 }
    }

    pub fn with_max_attempts(mut self, n: u32) -> Self {
        self.max_attempts = n.max(1);
        self
    }

    pub async fn decide(&self, state: Value, questions: Value) -> Result<Decision, JevError> {
        let body = json!({ "model": self.model, "state": state, "questions": questions });
        let url = format!("{}/decisions", self.base_url.trim_end_matches('/'));
        let mut attempt = 0;
        loop {
            attempt += 1;
            let retry_after = match self.http.post(&url).bearer_auth(&self.api_key).json(&body).send().await {
                Err(e) => {
                    if attempt >= self.max_attempts {
                        return Err(JevError::Transient(e.to_string()));
                    }
                    None
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok());
                    let text = resp.text().await.unwrap_or_default();
                    match status {
                        200..=299 => return parse_decision(&text),
                        401 | 402 | 403 | 404 => return Err(JevError::Fatal { status, body: text }),
                        429 | 500..=599 => {
                            if attempt >= self.max_attempts {
                                return Err(JevError::Transient(format!("{status}: {text}")));
                            }
                            retry_after
                        }
                        _ => return Err(JevError::Rejected { status, body: text }),
                    }
                }
            };
            tokio::time::sleep(backoff(attempt, retry_after)).await;
        }
    }
}

fn backoff(attempt: u32, retry_after: Option<u64>) -> Duration {
    if let Some(secs) = retry_after {
        return Duration::from_secs(secs.min(60));
    }
    let base = 500u64.saturating_mul(2u64.saturating_pow(attempt - 1)).min(20_000);
    Duration::from_millis(base + rand::random::<u64>() % 250)
}

pub fn parse_decision(text: &str) -> Result<Decision, JevError> {
    let shape = |e: serde_json::Error| JevError::Shape(e.to_string());
    let raw: Value = serde_json::from_str(text).map_err(shape)?;
    let answers = raw
        .get("answers")
        .cloned()
        .ok_or_else(|| JevError::Shape(format!("missing `answers` in {text}")))?;
    let answers: BTreeMap<String, Answer> = serde_json::from_value(answers).map_err(shape)?;
    let usage: Usage = match raw.get("usage") {
        Some(u) => serde_json::from_value(u.clone()).map_err(shape)?,
        None => Usage::default(),
    };
    let model = raw.get("model").and_then(Value::as_str).unwrap_or_default().to_string();
    Ok(Decision { model, answers, usage, raw })
}
```

- [ ] **Step 4: Run tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test jev_client`
Expected: `6 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/jev.rs tests/jev_client.rs
git commit -m "feat(jev): OpenRouter Decisions client with typed answers and retry policy"
```

---

### Task 5: Detector + `detect` CLI

**Files:**
- Create: `src/detector.rs`
- Modify: `src/lib.rs` (add `pub mod detector;`), `src/main.rs` (replace)
- Test: `tests/detector.rs`

- [ ] **Step 1: Write the failing test `tests/detector.rs`**

```rust
use image::{ImageFormat, Rgb, RgbImage};
use jev_gen_detect::boxes::Rect;
use jev_gen_detect::config::{Mode, ModesFile};
use jev_gen_detect::detector::{build_questions, build_state, interpret, Detector};
use jev_gen_detect::image_prep::prepare;
use jev_gen_detect::jev::{parse_decision, Decision, JevClient, JevError};
use serde_json::json;
use std::io::Cursor;
use std::path::Path;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn modes() -> ModesFile {
    ModesFile::load(Path::new("config/modes.toml")).unwrap()
}

fn png(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    RgbImage::from_pixel(w, h, Rgb([10, 20, 30])).write_to(&mut Cursor::new(&mut out), ImageFormat::Png).unwrap();
    out
}

fn decision(verdict: &str) -> Decision {
    parse_decision(
        &json!({
            "model": "typesafe/jev-1.14-20261001",
            "answers": {
                "verdict": {"type": "choice", "choice": verdict, "confidence": 0.6,
                            "probabilities": {"generated": 0.8, "authentic": 0.2}},
                "artifact": {"type": "box", "box": {"top": 0.0, "bottom": 1.0, "left": 0.25, "right": 0.5},
                             "confidence": 0.9}
            },
            "usage": {"input_tokens": 1, "cost": 0.0002}
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn questions_contain_choice_and_box_with_ordered_criteria() {
    let m = modes();
    let q = build_questions(m.get(Mode::Generator), &m.box_instructions);
    assert_eq!(q["verdict"]["type"], "choice");
    let keys: Vec<_> = q["verdict"]["criteria"].as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys, ["real", "midjourney", "stable_diffusion", "dalle", "gan", "other_diffusion"]);
    assert_eq!(q["artifact"]["type"], "box");
    assert!(q["artifact"].get("criteria").is_none());
}

#[test]
fn state_is_caption_then_image_part() {
    let img = prepare(&png(300, 300)).unwrap();
    let s = build_state("Image under review:", &img);
    assert_eq!(s[0], "Image under review:");
    assert_eq!(s[1]["type"], "image_url");
    assert!(s[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
}

#[test]
fn generated_verdict_shows_box_mapped_out_of_padding() {
    let m = modes();
    let content = Rect { left: 0.25, right: 0.75, top: 0.0, bottom: 1.0 };
    let d = interpret(&decision("generated"), Mode::Binary, m.get(Mode::Binary), &content, 42).unwrap();
    assert_eq!(d.verdict, "generated");
    assert!(!d.is_negative && d.show_box);
    let b = d.artifact_box.unwrap();
    assert!((b.left - 0.0).abs() < 1e-12 && (b.right - 0.5).abs() < 1e-12);
    assert_eq!(d.box_confidence, Some(0.9));
    assert_eq!(d.model, "typesafe/jev-1.14-20261001");
    assert_eq!(d.latency_ms, 42);
    assert!((d.cost.unwrap() - 0.0002).abs() < 1e-12);
    assert_eq!(d.confidence, Some(0.6));
}

#[test]
fn authentic_verdict_hides_box_but_keeps_it() {
    let m = modes();
    let d = interpret(&decision("authentic"), Mode::Binary, m.get(Mode::Binary), &Rect::full(), 1).unwrap();
    assert!(d.is_negative);
    assert!(!d.show_box);
    assert!(d.artifact_box.is_some());
}

#[test]
fn missing_verdict_is_a_shape_error() {
    let m = modes();
    let d = parse_decision(r#"{"model":"x","answers":{}}"#).unwrap();
    assert!(matches!(interpret(&d, Mode::Binary, m.get(Mode::Binary), &Rect::full(), 0), Err(JevError::Shape(_))));
}

#[tokio::test]
async fn detect_end_to_end_against_mock() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(decision("generated").raw))
        .mount(&server)
        .await;
    let det = Detector::new(JevClient::new(server.uri(), "k", "~typesafe/jev-latest"), modes());
    let (d, raw) = det.detect(&prepare(&png(300, 300)).unwrap(), Mode::Binary).await.unwrap();
    assert_eq!(d.verdict, "generated");
    assert_eq!(raw["model"], "typesafe/jev-1.14-20261001");
}
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test detector`
Expected: compile error `could not find detector`.

- [ ] **Step 3: Implement `src/detector.rs`** and add `pub mod detector;` to `src/lib.rs`

```rust
use crate::boxes::Rect;
use crate::config::{Mode, ModeConfig, ModesFile};
use crate::image_prep::PreparedImage;
use crate::jev::{Answer, Decision, JevClient, JevError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::time::Instant;

pub const VERDICT_Q: &str = "verdict";
pub const BOX_Q: &str = "artifact";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    pub mode: Mode,
    pub verdict: String,
    pub is_negative: bool,
    /// Box is always returned by Jev; only show it when the verdict is not the negative class.
    pub show_box: bool,
    /// None when Jev omitted it (never faked as 0.0).
    pub confidence: Option<f64>,
    pub probabilities: BTreeMap<String, f64>,
    /// Artifact box in fractions of the ORIGINAL image (padding removed).
    pub artifact_box: Option<Rect>,
    pub box_confidence: Option<f64>,
    pub model: String,
    /// USD from `usage.cost`; None when the response didn't report it.
    pub cost: Option<f64>,
    pub latency_ms: u64,
}

pub fn build_state(caption: &str, img: &PreparedImage) -> Value {
    json!([caption, { "type": "image_url", "image_url": { "url": img.data_url() } }])
}

pub fn build_questions(m: &ModeConfig, box_instructions: &str) -> Value {
    let criteria: Map<String, Value> =
        m.options.iter().map(|o| (o.name.clone(), Value::String(o.description.clone()))).collect();
    json!({
        VERDICT_Q: { "type": "choice", "instructions": m.instructions, "criteria": criteria },
        BOX_Q: { "type": "box", "instructions": box_instructions },
    })
}

pub fn interpret(d: &Decision, mode: Mode, m: &ModeConfig, content: &Rect, latency_ms: u64) -> Result<Detection, JevError> {
    let (verdict, confidence, probabilities) = match d.answers.get(VERDICT_Q) {
        Some(Answer::Choice { choice, confidence, probabilities }) => (choice.clone(), *confidence, probabilities.clone()),
        other => return Err(JevError::Shape(format!("expected a choice answer for `{VERDICT_Q}`, got {other:?}"))),
    };
    let (artifact_box, box_confidence) = match d.answers.get(BOX_Q) {
        Some(Answer::Locate { rect, confidence }) => (Some(rect.relative_to(content)), *confidence),
        _ => (None, None),
    };
    let is_negative = verdict == m.negative;
    Ok(Detection {
        mode,
        show_box: !is_negative && artifact_box.is_some(),
        is_negative,
        verdict,
        confidence,
        probabilities,
        artifact_box,
        box_confidence,
        model: d.model.clone(),
        cost: d.usage.cost,
        latency_ms,
    })
}

pub struct Detector {
    client: JevClient,
    modes: ModesFile,
}

impl Detector {
    pub fn new(client: JevClient, modes: ModesFile) -> Self {
        Self { client, modes }
    }

    pub fn modes(&self) -> &ModesFile {
        &self.modes
    }

    /// Model id as requested (may be an alias); `Detection::model` is what actually served.
    pub fn model(&self) -> &str {
        &self.client.model
    }

    /// One request: choice verdict + artifact box. Returns the detection and the raw response.
    pub async fn detect(&self, img: &PreparedImage, mode: Mode) -> Result<(Detection, Value), JevError> {
        let m = self.modes.get(mode);
        let started = Instant::now();
        let decision = self
            .client
            .decide(build_state(&self.modes.state_caption, img), build_questions(m, &self.modes.box_instructions))
            .await?;
        match interpret(&decision, mode, m, &img.content, started.elapsed().as_millis() as u64) {
            Ok(detection) => Ok((detection, decision.raw)),
            // a paid response we can't use: keep the raw body for chain of custody
            Err(e) => Err(JevError::Unparsed { msg: e.to_string(), raw: decision.raw }),
        }
    }
}
```

- [ ] **Step 4: Run tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test detector`
Expected: `6 passed`.

- [ ] **Step 5: Replace `src/main.rs` with the CLI skeleton and `detect`**

```rust
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use jev_gen_detect::config::{Mode, ModesFile, Settings};
use jev_gen_detect::detector::Detector;
use jev_gen_detect::image_prep;
use jev_gen_detect::jev::JevClient;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "jev-gen-detect", version, about = "AI-generated image detection with TypeSafe Jev Image + Jev Box")]
struct Cli {
    /// Directory holding modes.toml and datasets.toml
    #[arg(long, global = true, default_value = "config")]
    config_dir: PathBuf,
    /// Where `fetch` stores dataset samples
    #[arg(long, global = true, default_value = "data")]
    data_dir: PathBuf,
    /// Where `eval` stores runs
    #[arg(long, global = true, default_value = "runs")]
    runs_dir: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Classify one image and print the detection as JSON
    Detect {
        image: PathBuf,
        #[arg(long, value_enum, default_value = "1")]
        mode: Mode,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Detect { image, mode } => {
            let detector = build_detector(&cli.config_dir)?;
            let bytes = std::fs::read(&image).with_context(|| format!("read {}", image.display()))?;
            let prepared = image_prep::prepare(&bytes)?;
            let (detection, _raw) = detector.detect(&prepared, mode).await?;
            println!("{}", serde_json::to_string_pretty(&detection)?);
        }
    }
    Ok(())
}

fn build_detector(config_dir: &Path) -> Result<Detector> {
    let settings = Settings::from_env()?;
    let modes = ModesFile::load(&config_dir.join("modes.toml"))?;
    Ok(Detector::new(JevClient::new(settings.base_url, settings.api_key, settings.model), modes))
}
```

- [ ] **Step 6: Build and check the CLI help**

Run: `~/.cargo/bin/cargo run -q -- detect --help`
Expected: usage text showing `<IMAGE>` and `--mode <MODE>` with possible values `1, 2`.

- [ ] **Step 7: Commit**

```bash
git add src/detector.rs src/lib.rs src/main.rs tests/detector.rs
git commit -m "feat(detector): single-request choice+box detection and detect CLI"
```

---

### Task 6: Metrics

**Files:**
- Create: `src/metrics.rs`
- Modify: `src/lib.rs` (add `pub mod metrics;`)
- Test: `tests/metrics.rs`

- [ ] **Step 1: Write the failing test `tests/metrics.rs`**

```rust
use jev_gen_detect::metrics::{classification, mean, percentile};

fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter().map(|(t, p)| (t.to_string(), p.to_string())).collect()
}

#[test]
fn golden_two_class_example() {
    let m = classification(&pairs(&[("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]), &["a".into(), "b".into()]);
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
}
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test metrics`
Expected: compile error `could not find metrics`.

- [ ] **Step 3: Implement `src/metrics.rs`** and add `pub mod metrics;` to `src/lib.rs`

```rust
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
    let idx = |label: &str| classes.iter().position(|c| c == label).expect("label registered above");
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
        let precision = if predicted == 0 { 0.0 } else { tp / predicted as f64 };
        let recall = if support == 0 { 0.0 } else { tp / support as f64 };
        let f1 = if precision + recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) };
        if support > 0 {
            f1_sum += f1;
            f1_count += 1;
        }
        per_class.insert(class.clone(), ClassStats { precision, recall, f1, support });
    }
    ClassMetrics {
        n,
        accuracy: if n == 0 { 0.0 } else { correct as f64 / n as f64 },
        macro_f1: if f1_count == 0 { 0.0 } else { f1_sum / f1_count as f64 },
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
```

- [ ] **Step 4: Run tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test metrics`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/metrics.rs src/lib.rs tests/metrics.rs
git commit -m "feat(metrics): confusion matrix, per-class P/R/F1, percentiles"
```

---

### Task 7: Dataset adapters + `fetch`

**Files:**
- Create: `src/datasets.rs`, `src/fetch.rs`, `config/datasets.toml`
- Modify: `src/lib.rs` (add `pub mod datasets; pub mod fetch;`), `src/main.rs` (add `Fetch`)
- Test: `tests/datasets.rs`, `tests/fetch.rs`

- [ ] **Step 1: Check the COCO-inpainted validation file prefix**

Run:
```bash
curl -s "https://huggingface.co/api/datasets/KhangTruong/COCO-inpainted/tree/main/data" | python3 -c "import sys,json; print(sorted({x['path'].rsplit('-',1)[0] for x in json.load(sys.stdin)}))"
```
Expected: a list of prefixes such as `['data/train', 'data/validation']`. Use the validation one as `file_prefix` below. If there's no validation prefix, use `data/train-`.

- [ ] **Step 2: Create `config/datasets.toml`**

```toml
# One entry per Hugging Face dataset, all read by one generic parquet adapter.
# fields.<name> = { column, names? }: `names` maps integer ClassLabel values to strings.
# Rules are checked in order and the first match wins. A rule without `field` always matches.
# Rows matching any `exclude` rule are dropped before sampling.
# strata = fields whose joined values define the balanced-sampling buckets (--per-class each).

[datasets.tiny-genimage]
repo = "TheKernel01/Tiny-GenImage"
file_prefix = "data/validation-"
image_column = "image"
strata = ["generator"]
max_shards = 4
license = "cc-by-nc-sa-4.0"
fields.generator = { column = "generator", names = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"] }
mode1 = [
  { field = "generator", pattern = "^Real$", class = "authentic" },
  { class = "generated" },
]
mode2 = [
  { field = "generator", pattern = "^Real$", class = "real" },
  { field = "generator", pattern = "^Midjourney$", class = "midjourney" },
  { field = "generator", pattern = "^(SD14|SD15|Wukong)$", class = "stable_diffusion" },
  { field = "generator", pattern = "^BigGAN$", class = "gan" },
  { field = "generator", pattern = "^(ADM|GLIDE|VQDM)$", class = "other_diffusion" },
]

[datasets.community-forensics]
repo = "OwensLab/CommunityForensics-Eval"
file_prefix = "data/CompEval-"
image_column = "image_data"
strata = ["label", "model_name"]
max_shards = 40
fields.label = { column = "label" }
fields.model_name = { column = "model_name" }
fields.architecture = { column = "architecture" }
fields.nsfw_flag = { column = "nsfw_flag" }
exclude = [{ field = "nsfw_flag", pattern = "(?i)^true$" }]
mode1 = [
  { field = "label", pattern = "^0$", class = "authentic" },
  { field = "label", pattern = "^1$", class = "generated" },
]
mode2 = [
  { field = "label", pattern = "^0$", class = "real" },
  { field = "model_name", pattern = "(?i)dall", class = "dalle" },
  { field = "model_name", pattern = "(?i)midjourney", class = "midjourney" },
  { field = "model_name", pattern = "(?i)(stable|sdxl|^sd[-_ ]?\\d|^sd$)", class = "stable_diffusion" },
  { field = "architecture", pattern = "(?i)gan", class = "gan" },
  { field = "label", pattern = "^1$", class = "other_diffusion" },
]

[datasets.openimages-inpainted]
repo = "XAI/OpenImages-Inpainted"
file_prefix = "data/test-"
image_column = "image_aft"
max_shards = 1
fields.label = { column = "label" }
fields.original_size = { column = "original_size" }
box_truth = { kind = "bbox_xyxy", column = "bbox_original", size_column = "original_size" }
mode1 = [{ class = "generated" }]

[datasets.coco-inpainted]
repo = "KhangTruong/COCO-inpainted"
file_prefix = "data/validation"
image_column = "image"
max_shards = 1
box_truth = { kind = "mask", column = "mask" }
mode1 = [{ class = "generated" }]
```

- [ ] **Step 3: Write the failing test `tests/datasets.rs`**

```rust
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, BinaryArray, Int64Array, ListArray, StringArray, StructArray};
use arrow_schema::{DataType, Field};
use image::{GrayImage, ImageFormat, Luma};
use jev_gen_detect::config::Mode;
use jev_gen_detect::datasets::{bbox_from_mask, bbox_from_xyxy, cell_bytes, cell_string, DatasetsFile, Fields, Labeler};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

fn fields(kv: &[(&str, &str)]) -> Fields {
    kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn shipped() -> DatasetsFile {
    DatasetsFile::load(Path::new("config/datasets.toml")).unwrap()
}

#[test]
fn tiny_genimage_labels() {
    let ds = shipped();
    let l = Labeler::new(ds.get("tiny-genimage").unwrap()).unwrap();
    assert_eq!(l.label(Mode::Binary, &fields(&[("generator", "Real")])).as_deref(), Some("authentic"));
    assert_eq!(l.label(Mode::Binary, &fields(&[("generator", "SD15")])).as_deref(), Some("generated"));
    assert_eq!(l.label(Mode::Generator, &fields(&[("generator", "Wukong")])).as_deref(), Some("stable_diffusion"));
    assert_eq!(l.label(Mode::Generator, &fields(&[("generator", "BigGAN")])).as_deref(), Some("gan"));
    assert_eq!(l.label(Mode::Generator, &fields(&[("generator", "GLIDE")])).as_deref(), Some("other_diffusion"));
}

#[test]
fn community_forensics_labels_and_nsfw_exclusion() {
    let ds = shipped();
    let l = Labeler::new(ds.get("community-forensics").unwrap()).unwrap();
    let real = fields(&[("label", "0"), ("model_name", "DFGAN"), ("architecture", "GAN"), ("nsfw_flag", "False")]);
    assert_eq!(l.label(Mode::Generator, &real).as_deref(), Some("real"));
    assert!(!l.excluded(&real));
    let dalle = fields(&[("label", "1"), ("model_name", "DALLE3"), ("architecture", "Diffusion")]);
    assert_eq!(l.label(Mode::Generator, &dalle).as_deref(), Some("dalle"));
    let gan = fields(&[("label", "1"), ("model_name", "DFGAN"), ("architecture", "GAN")]);
    assert_eq!(l.label(Mode::Generator, &gan).as_deref(), Some("gan"));
    assert!(l.excluded(&fields(&[("nsfw_flag", "True")])));
}

#[test]
fn box_only_dataset_has_no_mode2() {
    let ds = shipped();
    let l = Labeler::new(ds.get("coco-inpainted").unwrap()).unwrap();
    assert_eq!(l.label(Mode::Binary, &Fields::new()).as_deref(), Some("generated"));
    assert_eq!(l.label(Mode::Generator, &Fields::new()), None);
}

#[test]
fn unknown_dataset_error_lists_keys() {
    let err = shipped().get("nope").unwrap_err().to_string();
    assert!(err.contains("tiny-genimage"), "{err}");
}

#[test]
fn cell_string_maps_class_labels_and_renders_lists() {
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![4]));
    let names: Vec<String> = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney"].iter().map(|s| s.to_string()).collect();
    assert_eq!(cell_string(&ints, 0, &names).as_deref(), Some("Midjourney"));
    let strs: ArrayRef = Arc::new(StringArray::from(vec![Some("DFGAN"), None]));
    assert_eq!(cell_string(&strs, 0, &[]).as_deref(), Some("DFGAN"));
    assert_eq!(cell_string(&strs, 1, &[]), None);
    let list: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(vec![Some(vec![
        Some(830),
        Some(162),
        Some(918),
        Some(237),
    ])]));
    assert_eq!(cell_string(&list, 0, &[]).as_deref(), Some("[830, 162, 918, 237]"));
}

#[test]
fn cell_bytes_reads_binary_and_hf_image_struct() {
    let bin: ArrayRef = Arc::new(BinaryArray::from(vec![Some(b"abc".as_ref())]));
    assert_eq!(cell_bytes(&bin, 0), Some(b"abc".to_vec()));
    let s: ArrayRef = Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("bytes", DataType::Binary, true)),
            Arc::new(BinaryArray::from(vec![Some(b"xyz".as_ref())])) as ArrayRef,
        ),
        (Arc::new(Field::new("path", DataType::Utf8, true)), Arc::new(StringArray::from(vec![Some("a.png")])) as ArrayRef),
    ]));
    assert_eq!(cell_bytes(&s, 0), Some(b"xyz".to_vec()));
}

#[test]
fn bbox_truth_from_xyxy_and_mask() {
    let r = bbox_from_xyxy("[830, 162, 918, 237]", "[1024, 705]").unwrap();
    assert!((r.left - 830.0 / 1024.0).abs() < 1e-12 && (r.bottom - 237.0 / 705.0).abs() < 1e-12);
    assert!(bbox_from_xyxy("[1, 2]", "[10, 10]").is_none());

    let mut mask = GrayImage::new(100, 50);
    for y in 5..25 {
        for x in 10..30 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }
    let mut png = Vec::new();
    mask.write_to(&mut Cursor::new(&mut png), ImageFormat::Png).unwrap();
    let r = bbox_from_mask(&png).unwrap();
    assert_eq!((r.left, r.right, r.top, r.bottom), (0.1, 0.3, 0.1, 0.5));
    let mut empty = Vec::new();
    GrayImage::new(10, 10).write_to(&mut Cursor::new(&mut empty), ImageFormat::Png).unwrap();
    assert!(bbox_from_mask(&empty).is_none());
}
```

- [ ] **Step 4: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test datasets`
Expected: compile error `could not find datasets`.

- [ ] **Step 5: Implement `src/datasets.rs`** and add `pub mod datasets;` to `src/lib.rs`

```rust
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
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("invalid {}", path.display()))
    }

    pub fn get(&self, key: &str) -> Result<&DatasetSpec> {
        self.datasets.get(key).with_context(|| {
            format!("unknown dataset `{key}`; known: {}", self.datasets.keys().cloned().collect::<Vec<_>>().join(", "))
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
        Ok(Labeler { exclude: compile(&spec.exclude)?, mode1: compile(&spec.mode1)?, mode2: compile(&spec.mode2)? })
    }

    pub fn excluded(&self, f: &Fields) -> bool {
        self.exclude.iter().any(|r| r.matches(f))
    }

    pub fn label(&self, mode: Mode, f: &Fields) -> Option<String> {
        let rules = match mode {
            Mode::Binary => &self.mode1,
            Mode::Generator => &self.mode2,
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
    let re = Regex::new(r"-?\d+(?:\.\d+)?").expect("static regex");
    re.find_iter(s).filter_map(|m| m.as_str().parse().ok()).collect()
}

pub fn bbox_from_xyxy(bbox: &str, size: &str) -> Option<Rect> {
    let (b, s) = (numbers(bbox), numbers(size));
    if b.len() != 4 || s.len() < 2 || s[0] <= 0.0 || s[1] <= 0.0 {
        return None;
    }
    Some(Rect { left: b[0] / s[0], top: b[1] / s[1], right: b[2] / s[0], bottom: b[3] / s[1] })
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
    any.then(|| Rect {
        left: x0 as f64 / w as f64,
        right: x1 as f64 / w as f64,
        top: y0 as f64 / h as f64,
        bottom: y1 as f64 / h as f64,
    })
}
```

- [ ] **Step 6: Run the datasets tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test datasets`
Expected: `7 passed`. If the list rendering in `cell_string_maps_class_labels_and_renders_lists` differs (e.g. no spaces), change the test's expected string to match the actual rendering and confirm `numbers()` still parses it. Only the numbers matter downstream.

- [ ] **Step 7: Write the failing test `tests/fetch.rs`**

It runs the sampler against a parquet file written locally, so it needs no network.

```rust
use arrow_array::{ArrayRef, BinaryArray, Int64Array, RecordBatch};
use image::{ImageFormat, Rgb, RgbImage};
use jev_gen_detect::datasets::DatasetsFile;
use jev_gen_detect::fetch::{load_manifest, write_manifest, FetchParams, Sampler};
use parquet::arrow::ArrowWriter;
use std::io::Cursor;
use std::sync::Arc;

fn png() -> Vec<u8> {
    let mut out = Vec::new();
    RgbImage::from_pixel(300, 300, Rgb([1, 2, 3])).write_to(&mut Cursor::new(&mut out), ImageFormat::Png).unwrap();
    out
}

const SPEC: &str = r#"
[datasets.toy]
repo = "x/y"
file_prefix = "data/"
image_column = "image"
strata = ["generator"]
fields.generator = { column = "generator", names = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney"] }
mode1 = [{ field = "generator", pattern = "^Real$", class = "authentic" }, { class = "generated" }]
mode2 = [{ field = "generator", pattern = "^Real$", class = "real" }, { field = "generator", pattern = "^Midjourney$", class = "midjourney" }]
"#;

#[test]
fn sampler_balances_strata_and_writes_images() {
    let tmp = tempfile::tempdir().unwrap();
    let shard = tmp.path().join("toy.parquet");
    let img = png();
    let gens: Vec<i64> = (0..20).map(|i| if i % 2 == 0 { 0 } else { 4 }).collect();
    let batch = RecordBatch::try_from_iter(vec![
        ("image", Arc::new(BinaryArray::from(vec![Some(img.as_slice()); 20])) as ArrayRef),
        ("generator", Arc::new(Int64Array::from(gens)) as ArrayRef),
    ])
    .unwrap();
    let mut w = ArrowWriter::try_new(std::fs::File::create(&shard).unwrap(), batch.schema(), None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();

    let ds: DatasetsFile = toml::from_str(SPEC).unwrap();
    let spec = ds.get("toy").unwrap();
    let params = FetchParams { dataset: "toy".into(), repo: "x/y".into(), per_class: 3, seed: 7, keep_prob: 1.0, max_shards: 1 };
    let out = tmp.path().join("out");
    let mut s = Sampler::new(spec, params, &out).unwrap();
    assert_eq!(s.sample_shard(&shard, 0).unwrap(), 6);
    // only 2 of the 5 named generators exist in this shard, so the sample is not complete
    assert!(!s.is_complete());
    assert_eq!(s.counts().get("Real"), Some(&3));
    let rows = s.into_rows();
    assert_eq!(rows.iter().filter(|r| r.mode2.as_deref() == Some("midjourney")).count(), 3);
    assert!(out.join(&rows[0].path).exists());
    assert_eq!((rows[0].width, rows[0].height), (300, 300));

    write_manifest(&out, &rows).unwrap();
    assert_eq!(load_manifest(&out).unwrap().len(), 6);
}
```

- [ ] **Step 8: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test fetch`
Expected: compile error `could not find fetch`.

- [ ] **Step 9: Implement `src/fetch.rs`** and add `pub mod fetch;` to `src/lib.rs`

```rust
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
            [only] => self.spec.fields.get(only).map(|f| f.names.len()).filter(|n| *n > 0),
            [] => Some(1),
            _ => None,
        }
    }

    pub fn is_complete(&self) -> bool {
        match self.expected_strata() {
            Some(n) => self.counts.len() >= n && self.counts.values().all(|c| *c >= self.params.per_class),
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
        self.spec.strata.iter().map(|k| f.get(k).map(String::as_str).unwrap_or("?")).collect::<Vec<_>>().join("|")
    }

    pub fn sample_shard(&mut self, path: &Path, shard_idx: usize) -> Result<usize> {
        let file = std::fs::File::open(path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.with_batch_size(64).build()?;
        let mut row_base = 0usize;
        let mut kept = 0usize;
        for batch in reader {
            let batch = batch?;
            let col = |name: &str| -> Result<ArrayRef> {
                batch.column_by_name(name).cloned().with_context(|| format!("column `{name}` not in {}", path.display()))
            };
            let image_col = col(&self.spec.image_column)?;
            let field_cols: Vec<(String, ArrayRef, Vec<String>)> = self
                .spec
                .fields
                .iter()
                .map(|(k, f)| Ok((k.clone(), col(&f.column)?, f.names.clone())))
                .collect::<Result<_>>()?;
            let truth_cols: Option<(ArrayRef, Option<ArrayRef>)> = match &self.spec.box_truth {
                Some(BoxTruthSpec::BboxXyxy { column, size_column }) => Some((col(column)?, Some(col(size_column)?))),
                Some(BoxTruthSpec::Mask { column }) => Some((col(column)?, None)),
                None => None,
            };

            for r in 0..batch.num_rows() {
                let fields: Fields = field_cols
                    .iter()
                    .filter_map(|(k, c, names)| datasets::cell_string(c, r, names).map(|v| (k.clone(), v)))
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
                let Some(bytes) = datasets::cell_bytes(&image_col, r) else { continue };
                let Ok(format) = image::guess_format(&bytes) else { continue };
                let Ok((width, height)) = image::ImageReader::with_format(Cursor::new(&bytes), format).into_dimensions() else {
                    continue;
                };
                let box_truth = match &truth_cols {
                    Some((b, Some(size))) => datasets::cell_string(b, r, &[])
                        .zip(datasets::cell_string(size, r, &[]))
                        .and_then(|(b, s)| datasets::bbox_from_xyxy(&b, &s)),
                    Some((mask, None)) => datasets::cell_bytes(mask, r).and_then(|m| datasets::bbox_from_mask(&m)),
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
                self.rows.push(ManifestRow { id, path: rel, width, height, stratum, fields, mode1, mode2, box_truth });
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
            .user_agent(concat!("jev-gen-detect/", env!("CARGO_PKG_VERSION")))
            .build()?;
        let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.trim().is_empty());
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
        let url = format!("https://huggingface.co/api/datasets/{repo}/tree/main/{dir}?recursive=true");
        let entries: Vec<Entry> = self.get(&url).send().await?.error_for_status()?.json().await?;
        let mut files: Vec<String> = entries
            .into_iter()
            .filter(|e| e.kind == "file" && e.path.starts_with(prefix) && e.path.ends_with(".parquet"))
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
pub async fn fetch(spec: &DatasetSpec, params: FetchParams, data_dir: &Path, overwrite: bool) -> Result<PathBuf> {
    let dir = dataset_dir(data_dir, &params.dataset);
    let manifest = dir.join("manifest.jsonl");
    let params_path = dir.join("fetch.json");
    if manifest.exists() && params_path.exists() {
        let prev: FetchParams = serde_json::from_slice(&std::fs::read(&params_path)?)?;
        if prev == params && !overwrite {
            eprintln!("{}: sample already up to date ({})", params.dataset, manifest.display());
            return Ok(manifest);
        }
        if !overwrite {
            bail!("{}: existing sample used {prev:?}; pass --overwrite to rebuild", params.dataset);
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
        let kept = sampler.sample_shard(&local, i)?;
        eprintln!("    kept {kept}; strata so far: {:?}", sampler.counts());
        if sampler.is_complete() {
            break;
        }
    }
    let counts = sampler.counts().clone();
    let rows = sampler.into_rows();
    write_manifest(&dir, &rows)?;
    std::fs::write(&params_path, serde_json::to_vec_pretty(&params)?)?;
    let short: Vec<_> = counts.iter().filter(|(_, c)| **c < params.per_class).collect();
    if !short.is_empty() {
        eprintln!("note: strata below --per-class {} (raise --max-shards to fill): {short:?}", params.per_class);
    }
    eprintln!("{}: wrote {} rows to {}", params.dataset, rows.len(), manifest.display());
    Ok(manifest)
}
```

- [ ] **Step 10: Run the fetch test and confirm it passes**

Run: `~/.cargo/bin/cargo test --test fetch`
Expected: `1 passed`.

- [ ] **Step 11: Wire `fetch` into `src/main.rs`**

Add these imports at the top:

```rust
use jev_gen_detect::datasets::DatasetsFile;
use jev_gen_detect::fetch::{self, FetchParams};
```

Add this variant to `enum Cmd`:

```rust
    /// Download a dataset sample from Hugging Face into --data-dir
    Fetch {
        #[arg(long)]
        dataset: String,
        /// Images per stratum (e.g. per generator)
        #[arg(long, default_value_t = 50)]
        per_class: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        /// Probability of keeping an eligible row (spreads the sample across each shard)
        #[arg(long, default_value_t = 0.25)]
        keep_prob: f64,
        /// Override the dataset's max_shards from datasets.toml
        #[arg(long)]
        max_shards: Option<usize>,
        #[arg(long)]
        overwrite: bool,
    },
```

Add this arm to `match cli.cmd`:

```rust
        Cmd::Fetch { dataset, per_class, seed, keep_prob, max_shards, overwrite } => {
            let ds = DatasetsFile::load(&cli.config_dir.join("datasets.toml"))?;
            let spec = ds.get(&dataset)?;
            let params = FetchParams {
                dataset: dataset.clone(),
                repo: spec.repo.clone(),
                per_class,
                seed,
                keep_prob,
                max_shards: max_shards.unwrap_or(spec.max_shards),
            };
            fetch::fetch(spec, params, &cli.data_dir, overwrite).await?;
        }
```

- [ ] **Step 12: Live check (network, free): fetch a small sample**

Run: `~/.cargo/bin/cargo run -q -- fetch --dataset tiny-genimage --per-class 2 --max-shards 1`
Expected: one ~430 MB shard downloads, the strata counts are printed, and `data/tiny-genimage/manifest.jsonl` has up to 18 rows (9 generators × 2).
Run it again and expect `sample already up to date`.

- [ ] **Step 13: Live check: the openimages box geometry**

Run: `~/.cargo/bin/cargo run -q -- fetch --dataset openimages-inpainted --per-class 3`, then
`python3 -c "import json;[print(r['width'],r['height'],r['fields']['original_size']) for r in map(json.loads,open('data/openimages-inpainted/manifest.jsonl'))]"`
Expected: `width height` match `original_size` (same values, or the same aspect ratio). If they don't (for example `image_aft` is a crop), switch `image_column` to an image whose size matches `original_size`, or switch the box truth to `bbox_crop_aft` with `crop_aft_size` in `config/datasets.toml`. Then rerun with `--overwrite`.

- [ ] **Step 13b: Live check: CommunityForensics generator names → Mode 2 classes**

Run: `~/.cargo/bin/cargo run -q -- fetch --dataset community-forensics --per-class 2 --max-shards 40`, then
`python3 -c "import json,collections;c=collections.Counter((r['fields'].get('model_name'),r['fields'].get('architecture'),r['mode2']) for r in map(json.loads,open('data/community-forensics/manifest.jsonl')) if r['fields'].get('label')=='1');[print(*k,n) for k,n in sorted(c.items())]"`
Expected: one line per (model_name, architecture, mode2 class). Check each mapping by hand. Most CF generators are community Stable Diffusion fine-tunes with arbitrary names, so any SD-derived model that falls into `other_diffusion` needs a fix. Use the `architecture` field if it marks SD-family models (for example "LDM"/"SD"), or add explicit `model_name` patterns, to the `mode2` rules in `config/datasets.toml`. Do this before the `stable_diffusion` rule's fallthrough applies. Then rerun the fetch with `--overwrite` and add the corrected mapping as a case in `community_forensics_labels_and_nsfw_exclusion`.

- [ ] **Step 14: Commit**

```bash
git add config/datasets.toml src/datasets.rs src/fetch.rs src/lib.rs src/main.rs tests/datasets.rs tests/fetch.rs
git commit -m "feat(fetch): generic HF parquet adapter with deterministic stratified sampling"
```

---

### Task 8: Eval runner + report

**Files:**
- Create: `src/eval.rs`, `src/report.rs`
- Modify: `src/lib.rs` (add `pub mod eval; pub mod report;`), `src/main.rs` (add `Eval`, `Report`)
- Test: `tests/report.rs`, `tests/eval.rs`

- [ ] **Step 1: Write the failing test `tests/report.rs`**

```rust
use chrono::Utc;
use jev_gen_detect::config::{Mode, ModesFile};
use jev_gen_detect::eval::{ResultLine, RunMeta, Status};
use jev_gen_detect::report;
use std::io::Write;
use std::path::Path;

fn line(id: &str, status: Status, truth: &str, pred: Option<&str>, lat: u64, cost: f64, iou: Option<f64>) -> ResultLine {
    ResultLine {
        id: id.into(),
        status,
        truth: truth.into(),
        predicted: pred.map(Into::into),
        confidence: Some(0.5),
        probabilities: Default::default(),
        artifact_box: None,
        box_confidence: None,
        box_truth: None,
        iou,
        passthrough: Some(true),
        latency_ms: Some(lat),
        cost: Some(cost),
        model: Some("typesafe/jev-1.14-20261001".into()),
        error: None,
        raw: None,
        ts: Utc::now(),
    }
}

#[test]
fn report_uses_latest_line_per_id() {
    let tmp = tempfile::tempdir().unwrap();
    let meta = RunMeta {
        run_id: "r1".into(),
        dataset: "toy".into(),
        mode: Mode::Binary,
        requested_model: "~typesafe/jev-latest".into(),
        created_at: Utc::now(),
    };
    std::fs::write(tmp.path().join("run.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    let mut f = std::fs::File::create(tmp.path().join("results.jsonl")).unwrap();
    for l in [
        line("1", Status::Ok, "generated", Some("generated"), 100, 0.001, Some(0.6)),
        line("2", Status::Error, "authentic", None, 0, 0.0, None),
        line("2", Status::Ok, "authentic", Some("generated"), 300, 0.002, None),
        line("3", Status::Ok, "authentic", Some("authentic"), 200, 0.001, None),
        line("4", Status::SkippedInvalid, "generated", None, 0, 0.0, None),
    ] {
        writeln!(f, "{}", serde_json::to_string(&l).unwrap()).unwrap();
    }
    drop(f);

    let modes = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    let r = report::write(tmp.path(), &modes).unwrap();
    assert_eq!((r.total, r.ok, r.errors, r.skipped_invalid), (4, 3, 0, 1));
    assert!((r.classification.accuracy - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(r.classification.classes, ["generated", "authentic"]);
    assert_eq!(r.latency_p50_ms, Some(200));
    assert!((r.accuracy_passthrough.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(r.accuracy_reencoded, None);
    assert!((r.total_cost_usd - 0.004).abs() < 1e-12);
    assert!((r.cost_per_1k_usd.unwrap() - 0.004 / 3.0 * 1000.0).abs() < 1e-9);
    let iou = r.iou.unwrap();
    assert_eq!(iou.n, 1);
    assert!((iou.mean - 0.6).abs() < 1e-12 && (iou.at_50 - 1.0).abs() < 1e-12);
    let md = std::fs::read_to_string(tmp.path().join("report.md")).unwrap();
    assert!(md.contains("Accuracy: 0.667"), "{md}");
    assert!(md.contains("| generated |"), "{md}");
    assert!(tmp.path().join("report.json").exists());
}
```

- [ ] **Step 2: Write the failing test `tests/eval.rs`**

```rust
use image::{ImageFormat, Rgb, RgbImage};
use jev_gen_detect::config::{Mode, ModesFile};
use jev_gen_detect::detector::Detector;
use jev_gen_detect::eval::{self, read_results, EvalArgs, Status};
use jev_gen_detect::fetch::{write_manifest, ManifestRow};
use jev_gen_detect::jev::JevClient;
use serde_json::json;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn setup(tmp: &Path) -> PathBuf {
    let dir = tmp.join("data/toy");
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let mut png = Vec::new();
    RgbImage::from_pixel(300, 300, Rgb([9, 9, 9])).write_to(&mut Cursor::new(&mut png), ImageFormat::Png).unwrap();
    std::fs::write(dir.join("images/a.png"), &png).unwrap();
    std::fs::write(dir.join("images/b.png"), &png).unwrap();
    std::fs::write(dir.join("images/bad.png"), b"garbage").unwrap();
    let row = |id: &str, path: &str, label: &str| ManifestRow {
        id: id.into(),
        path: path.into(),
        width: 300,
        height: 300,
        stratum: "all".into(),
        fields: Default::default(),
        mode1: Some(label.into()),
        mode2: None,
        box_truth: None,
    };
    write_manifest(
        &dir,
        &[row("a", "images/a.png", "generated"), row("b", "images/b.png", "authentic"), row("bad", "images/bad.png", "generated")],
    )
    .unwrap();
    tmp.join("data")
}

fn ok_body() -> serde_json::Value {
    json!({"model": "typesafe/jev-1.14-20261001",
           "answers": {"verdict": {"type": "choice", "choice": "generated", "confidence": 0.9,
                                   "probabilities": {"generated": 0.95, "authentic": 0.05}},
                       "artifact": {"type": "box", "box": {"top": 0.1, "bottom": 0.2, "left": 0.1, "right": 0.2},
                                    "confidence": 0.5}},
           "usage": {"input_tokens": 10, "cost": 0.0001}})
}

fn args(data_dir: PathBuf, runs_dir: PathBuf, mode: Mode) -> EvalArgs {
    EvalArgs { dataset: "toy".into(), mode, limit: None, concurrency: 2, run_id: Some("run-a".into()), overwrite: false, data_dir, runs_dir }
}

fn detector(uri: String) -> Arc<Detector> {
    let modes = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    Arc::new(Detector::new(JevClient::new(uri, "k", "m").with_max_attempts(1), modes))
}

#[tokio::test]
async fn eval_writes_results_and_resumes_without_new_calls() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let runs = tmp.path().join("runs");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .expect(2)
        .mount(&server)
        .await;

    let run_dir = eval::run(detector(server.uri()), args(data.clone(), runs.clone(), Mode::Binary)).await.unwrap();
    let lines = read_results(&run_dir.join("results.jsonl")).unwrap();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines.iter().filter(|l| l.status == Status::Ok).count(), 2);
    assert_eq!(lines.iter().filter(|l| l.status == Status::SkippedInvalid).count(), 1);
    assert!(lines.iter().any(|l| l.raw.is_some()));
    assert!(lines.iter().filter(|l| l.status == Status::Ok).all(|l| l.passthrough == Some(true)));
    assert!(run_dir.join("report.md").exists());

    // second run: every row is final, so no new API calls (the mock expects exactly 2 in total)
    eval::run(detector(server.uri()), args(data, runs, Mode::Binary)).await.unwrap();
    assert_eq!(read_results(&run_dir.join("results.jsonl")).unwrap().len(), 3);
}

#[tokio::test]
async fn fatal_error_aborts_the_run() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let server = MockServer::start().await;
    Mock::given(method("POST")).respond_with(ResponseTemplate::new(401)).mount(&server).await;
    let err = eval::run(detector(server.uri()), args(data, tmp.path().join("runs"), Mode::Binary)).await.unwrap_err();
    assert!(err.to_string().contains("aborting"), "{err}");
}

#[tokio::test]
async fn mode_without_labels_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let data = setup(tmp.path());
    let server = MockServer::start().await;
    let err = eval::run(detector(server.uri()), args(data, tmp.path().join("runs"), Mode::Generator)).await.unwrap_err();
    assert!(err.to_string().contains("no mode 2 labels"), "{err}");
}
```

- [ ] **Step 3: Run both and confirm they fail**

Run: `~/.cargo/bin/cargo test --test report --test eval`
Expected: compile errors (`eval`, `report` modules missing).

- [ ] **Step 4: Implement `src/eval.rs`**

```rust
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunMeta {
    pub run_id: String,
    pub dataset: String,
    pub mode: Mode,
    pub requested_model: String,
    pub created_at: DateTime<Utc>,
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
}

pub fn read_results(path: &Path) -> Result<Vec<ResultLine>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let f = std::fs::File::open(path)?;
    std::io::BufReader::new(f)
        .lines()
        .filter(|l| l.as_ref().map(|l| !l.trim().is_empty()).unwrap_or(true))
        .map(|l| Ok(serde_json::from_str(&l?)?))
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
    }
}

pub fn line_from_detection(row: &ManifestRow, truth: &str, d: &Detection, raw: Value, passthrough: bool) -> ResultLine {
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

async fn process_row(det: &Detector, ds_dir: &Path, mode: Mode, row: &ManifestRow, truth: &str) -> Result<ResultLine, JevError> {
    let bytes = match tokio::fs::read(ds_dir.join(&row.path)).await {
        Ok(b) => b,
        Err(e) => return Ok(line_from_error(row, truth, Status::Error, format!("read image: {e}"))),
    };
    let prepared = match tokio::task::spawn_blocking(move || image_prep::prepare(&bytes)).await {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return Ok(line_from_error(row, truth, Status::SkippedInvalid, e.to_string())),
        Err(e) => return Ok(line_from_error(row, truth, Status::Error, e.to_string())),
    };
    match det.detect(&prepared, mode).await {
        Ok((d, raw)) => Ok(line_from_detection(row, truth, &d, raw, prepared.passthrough)),
        Err(e @ JevError::Fatal { .. }) => Err(e),
        Err(e @ JevError::Rejected { .. }) => Ok(line_from_error(row, truth, Status::SkippedInvalid, e.to_string())),
        Err(JevError::Unparsed { msg, raw }) => {
            let mut l = line_from_error(row, truth, Status::Error, format!("unparseable response: {msg}"));
            l.raw = Some(raw); // paid response kept for chain of custody
            Ok(l)
        }
        Err(e) => Ok(line_from_error(row, truth, Status::Error, e.to_string())),
    }
}

pub async fn run(detector: Arc<Detector>, args: EvalArgs) -> Result<PathBuf> {
    let mode = args.mode;
    let ds_dir = fetch::dataset_dir(&args.data_dir, &args.dataset);
    let manifest = fetch::load_manifest(&ds_dir)
        .with_context(|| format!("no sample for `{0}`; run `fetch --dataset {0}` first", args.dataset))?;
    let labeled: Vec<(ManifestRow, String)> =
        manifest.into_iter().filter_map(|r| r.label(mode).map(|t| (r, t))).collect();
    if labeled.is_empty() {
        bail!("dataset `{}` has no mode {} labels", args.dataset, mode.number());
    }

    let run_id = args
        .run_id
        .clone()
        .unwrap_or_else(|| format!("{}-m{}-{}", args.dataset, mode.number(), Utc::now().format("%Y%m%dT%H%M%SZ")));
    let run_dir = args.runs_dir.join(&run_id);
    std::fs::create_dir_all(&run_dir)?;
    let meta_path = run_dir.join("run.json");
    if meta_path.exists() {
        let meta: RunMeta = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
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
        };
        std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta)?)?;
    }

    let results_path = run_dir.join("results.jsonl");
    if args.overwrite && results_path.exists() {
        let bak = run_dir.join(format!("results.{}.jsonl.bak", Utc::now().format("%Y%m%dT%H%M%SZ")));
        std::fs::rename(&results_path, &bak)?;
        eprintln!("previous results kept at {}", bak.display());
    }
    let done: HashSet<String> = latest_by_id(read_results(&results_path)?)
        .into_iter()
        .filter(|(_, l)| is_final(l.status))
        .map(|(id, _)| id)
        .collect();
    let mut todo: Vec<(ManifestRow, String)> = labeled.into_iter().filter(|(r, _)| !done.contains(&r.id)).collect();
    if let Some(n) = args.limit {
        todo.truncate(n);
    }
    let total = todo.len();
    eprintln!("{run_id}: {total} to process ({} already done), model {}", done.len(), detector.model());

    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&results_path)?;
    let mut stream = futures::stream::iter(todo)
        .map(|(row, truth)| {
            let det = detector.clone();
            let dir = ds_dir.clone();
            async move { process_row(&det, &dir, mode, &row, &truth).await }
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
                    let acc = if ok == 0 { 0.0 } else { correct as f64 / ok as f64 };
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
```

- [ ] **Step 5: Implement `src/report.rs`** and add `pub mod eval; pub mod report;` to `src/lib.rs`

```rust
use crate::config::ModesFile;
use crate::eval::{latest_by_id, read_results, RunMeta, Status};
use crate::metrics::{classification, mean, percentile, ClassMetrics};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IouStats {
    pub n: usize,
    pub mean: f64,
    /// Share of boxes with IoU >= 0.5.
    pub at_50: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub run: RunMeta,
    pub total: usize,
    pub ok: usize,
    pub errors: usize,
    pub skipped_invalid: usize,
    pub classification: ClassMetrics,
    /// Accuracy split by whether the image was sent untouched. A large gap means
    /// preprocessing (not the image content) may be driving the verdict.
    pub accuracy_passthrough: Option<f64>,
    pub accuracy_reencoded: Option<f64>,
    pub iou: Option<IouStats>,
    pub latency_p50_ms: Option<u64>,
    pub latency_p95_ms: Option<u64>,
    pub total_cost_usd: f64,
    pub cost_per_1k_usd: Option<f64>,
    pub models: Vec<String>,
}

pub fn build(run_dir: &Path, modes: &ModesFile) -> Result<Report> {
    let meta_path = run_dir.join("run.json");
    let meta_bytes = std::fs::read(&meta_path).with_context(|| format!("read {}", meta_path.display()))?;
    let run: RunMeta = serde_json::from_slice(&meta_bytes)?;
    let lines: Vec<_> = latest_by_id(read_results(&run_dir.join("results.jsonl"))?).into_values().collect();
    let count = |s: Status| lines.iter().filter(|l| l.status == s).count();
    let ok_lines: Vec<_> = lines.iter().filter(|l| l.status == Status::Ok).collect();

    let pairs: Vec<(String, String)> =
        ok_lines.iter().filter_map(|l| l.predicted.clone().map(|p| (l.truth.clone(), p))).collect();
    let classification = classification(&pairs, &modes.get(run.mode).option_names());
    let acc_where = |want: bool| {
        let sel: Vec<_> = ok_lines.iter().filter(|l| l.passthrough == Some(want)).collect();
        (!sel.is_empty()).then(|| {
            sel.iter().filter(|l| l.predicted.as_deref() == Some(l.truth.as_str())).count() as f64 / sel.len() as f64
        })
    };

    let ious: Vec<f64> = ok_lines.iter().filter_map(|l| l.iou).collect();
    let iou = mean(&ious).map(|m| IouStats {
        n: ious.len(),
        mean: m,
        at_50: ious.iter().filter(|v| **v >= 0.5).count() as f64 / ious.len() as f64,
    });
    let latencies: Vec<u64> = ok_lines.iter().filter_map(|l| l.latency_ms).collect();
    let total_cost_usd: f64 = lines.iter().filter_map(|l| l.cost).sum();
    let models: BTreeSet<String> = ok_lines.iter().filter_map(|l| l.model.clone()).collect();

    Ok(Report {
        total: lines.len(),
        ok: ok_lines.len(),
        errors: count(Status::Error),
        skipped_invalid: count(Status::SkippedInvalid),
        classification,
        accuracy_passthrough: acc_where(true),
        accuracy_reencoded: acc_where(false),
        iou,
        latency_p50_ms: percentile(&latencies, 50.0),
        latency_p95_ms: percentile(&latencies, 95.0),
        cost_per_1k_usd: (!ok_lines.is_empty()).then(|| total_cost_usd / ok_lines.len() as f64 * 1000.0),
        total_cost_usd,
        models: models.into_iter().collect(),
        run,
    })
}

pub fn render_markdown(r: &Report) -> String {
    let c = &r.classification;
    let mut s = String::new();
    let _ = writeln!(s, "# Run `{}`\n", r.run.run_id);
    let _ = writeln!(s, "- Dataset: `{}`, mode {} ({:?})", r.run.dataset, r.run.mode.number(), r.run.mode);
    let served: Vec<String> = r.models.iter().map(|m| format!("`{m}`")).collect();
    let _ = writeln!(s, "- Requested model: `{}`; served by: {}", r.run.requested_model, served.join(", "));
    let _ = writeln!(s, "- Rows: {} total, {} ok, {} errors, {} skipped (invalid input)", r.total, r.ok, r.errors, r.skipped_invalid);
    let _ = writeln!(s, "- Accuracy: {:.3}, macro-F1: {:.3} (n = {})", c.accuracy, c.macro_f1, c.n);
    let acc = |v: Option<f64>| v.map(|x| format!("{x:.3}")).unwrap_or_else(|| "n/a".into());
    let _ = writeln!(s, "- Accuracy by preprocessing: original bytes {}, re-encoded {}", acc(r.accuracy_passthrough), acc(r.accuracy_reencoded));
    let ms = |v: Option<u64>| v.map(|x| format!("{x} ms")).unwrap_or_else(|| "n/a".into());
    let _ = writeln!(s, "- Latency p50 / p95: {} / {}", ms(r.latency_p50_ms), ms(r.latency_p95_ms));
    let per_1k = r.cost_per_1k_usd.map(|v| format!(", ${v:.3} per 1k images")).unwrap_or_default();
    let _ = writeln!(s, "- Cost: ${:.4} total{per_1k}", r.total_cost_usd);
    if let Some(iou) = &r.iou {
        let _ = writeln!(s, "- Box IoU (n = {}): mean {:.3}, IoU >= 0.5 on {:.1}%", iou.n, iou.mean, iou.at_50 * 100.0);
    }
    let _ = writeln!(s, "\n## Per class\n\n| class | precision | recall | f1 | support |\n|---|---|---|---|---|");
    for class in &c.classes {
        let st = &c.per_class[class];
        let _ = writeln!(s, "| {class} | {:.3} | {:.3} | {:.3} | {} |", st.precision, st.recall, st.f1, st.support);
    }
    let _ = writeln!(s, "\n## Confusion matrix (rows = truth, columns = predicted)\n");
    let _ = writeln!(s, "| truth \\ pred | {} |", c.classes.join(" | "));
    let _ = writeln!(s, "|---|{}", "---|".repeat(c.classes.len()));
    for (i, class) in c.classes.iter().enumerate() {
        let row: Vec<String> = c.confusion[i].iter().map(|v| v.to_string()).collect();
        let _ = writeln!(s, "| {class} | {} |", row.join(" | "));
    }
    s
}

pub fn write(run_dir: &Path, modes: &ModesFile) -> Result<Report> {
    let r = build(run_dir, modes)?;
    std::fs::write(run_dir.join("report.json"), serde_json::to_vec_pretty(&r)?)?;
    std::fs::write(run_dir.join("report.md"), render_markdown(&r))?;
    eprintln!("report: {}", run_dir.join("report.md").display());
    Ok(r)
}
```

- [ ] **Step 6: Run both tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test report --test eval`
Expected: `4 passed` (1 + 3).

- [ ] **Step 7: Wire `eval` and `report` into `src/main.rs`**

Add imports:

```rust
use jev_gen_detect::eval::{self, EvalArgs};
use jev_gen_detect::report;
use std::sync::Arc;
```

Add variants to `enum Cmd`:

```rust
    /// Run the detector over a fetched dataset sample (resumable)
    Eval {
        #[arg(long)]
        dataset: String,
        #[arg(long, value_enum, default_value = "1")]
        mode: Mode,
        /// Only process the first N pending rows (cheap smoke test)
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 8)]
        concurrency: usize,
        /// Resume or extend an existing run
        #[arg(long)]
        run_id: Option<String>,
        /// Move existing results aside and start the run over
        #[arg(long)]
        overwrite: bool,
    },
    /// Re-render report.md / report.json for a run (no API calls)
    Report {
        #[arg(long)]
        run_id: String,
    },
```

Add match arms:

```rust
        Cmd::Eval { dataset, mode, limit, concurrency, run_id, overwrite } => {
            let detector = Arc::new(build_detector(&cli.config_dir)?);
            let args = EvalArgs {
                dataset,
                mode,
                limit,
                concurrency,
                run_id,
                overwrite,
                data_dir: cli.data_dir,
                runs_dir: cli.runs_dir,
            };
            let run_dir = eval::run(detector, args).await?;
            println!("{}", std::fs::read_to_string(run_dir.join("report.md"))?);
        }
        Cmd::Report { run_id } => {
            let modes = ModesFile::load(&cli.config_dir.join("modes.toml"))?;
            let run_dir = cli.runs_dir.join(run_id);
            report::write(&run_dir, &modes)?;
            println!("{}", std::fs::read_to_string(run_dir.join("report.md"))?);
        }
```

- [ ] **Step 8: Build and confirm**

Run: `~/.cargo/bin/cargo build -q && ~/.cargo/bin/cargo run -q -- eval --help`
Expected: help text listing `--dataset`, `--mode`, `--limit`, `--concurrency`, `--run-id`, `--overwrite`.

- [ ] **Step 9: Commit**

```bash
git add src/eval.rs src/report.rs src/lib.rs src/main.rs tests/eval.rs tests/report.rs
git commit -m "feat(eval): resumable concurrent eval with append-only results and markdown report"
```

---

### Task 9: Web UI + `serve`

**Files:**
- Create: `src/server.rs`, `static/index.html`
- Modify: `src/lib.rs` (add `pub mod server;`), `src/main.rs` (add `Serve`)
- Test: `tests/server.rs`

- [ ] **Step 1: Create `static/index.html`**

The page builds every dynamic node with `createElement` and text nodes. It never parses API strings as HTML, so the model ID or an error message can't inject markup.

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>jev-gen-detect</title>
<style>
  :root { --bg:#0f1115; --panel:#171a21; --line:#2a2f3a; --text:#e6e8ee; --muted:#8b93a7; --gen:#ff5d5d; --auth:#3ecf8e; --accent:#7aa2ff; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 24px; border-bottom:1px solid var(--line); display:flex; gap:14px; align-items:baseline; }
  header h1 { font-size:15px; margin:0; letter-spacing:.02em; }
  header .sub, .muted { color:var(--muted); }
  header .model { margin-left:auto; color:var(--muted); font:12px ui-monospace, monospace; }
  main { display:grid; grid-template-columns:minmax(0,1fr) 340px; gap:24px; padding:24px; max-width:1240px; margin:0 auto; }
  @media (max-width: 860px) { main { grid-template-columns:1fr; } }
  #drop { border:1px dashed var(--line); border-radius:12px; min-height:440px; display:flex; align-items:center; justify-content:center; background:var(--panel); cursor:pointer; padding:16px; }
  #drop.over { border-color:var(--accent); }
  #stage { position:relative; display:none; }
  #stage img { display:block; max-width:100%; max-height:72vh; border-radius:4px; }
  #box { position:absolute; display:none; border:2px solid var(--gen); border-radius:2px; box-shadow:0 0 0 9999px rgba(0,0,0,.38); pointer-events:none; }
  #box span { position:absolute; top:-21px; left:-2px; background:var(--gen); color:#fff; font-size:11px; padding:1px 6px; border-radius:3px; white-space:nowrap; }
  aside { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; align-self:start; }
  .modes { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-bottom:18px; }
  .modes button { background:transparent; color:var(--muted); border:1px solid var(--line); border-radius:8px; padding:8px; font:inherit; font-size:12px; cursor:pointer; text-align:left; }
  .modes button b { display:block; color:var(--text); font-size:13px; }
  .modes button.active { border-color:var(--accent); background:rgba(122,162,255,.08); }
  .verdict { font-size:26px; font-weight:650; margin:2px 0; text-transform:capitalize; }
  .gen { color:var(--gen); } .auth { color:var(--auth); }
  .bars { margin-top:14px; }
  .bar { margin:7px 0; }
  .bar .label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); }
  .bar.top .label { color:var(--text); }
  .bar .track { height:6px; background:var(--line); border-radius:3px; overflow:hidden; }
  .bar .fill { height:100%; background:var(--accent); transition:width .3s; }
  dl { display:grid; grid-template-columns:auto 1fr; gap:4px 12px; font-size:12px; color:var(--muted); margin:18px 0 0; }
  dd { margin:0; color:var(--text); font-family:ui-monospace, monospace; word-break:break-all; }
  .err { color:var(--gen); }
</style>
</head>
<body>
<header>
  <h1>jev-gen-detect</h1>
  <span class="sub">AI-generated image detection with Jev Image + Jev Box</span>
  <span class="model" id="model"></span>
</header>
<main>
  <section id="drop" title="Click, drop, or paste an image">
    <p class="muted" id="hint">Drop an image here, click to choose, or paste (PNG, JPEG, WebP)</p>
    <div id="stage"><img id="img" alt="image under review"><div id="box"><span>most telling artifact</span></div></div>
    <input type="file" id="file" accept="image/png,image/jpeg,image/webp" hidden>
  </section>
  <aside>
    <div class="modes">
      <button data-mode="1" class="active"><b>Mode 1</b>generated / authentic</button>
      <button data-mode="2"><b>Mode 2</b>which generator</button>
    </div>
    <div id="result"><p class="muted">No image yet.</p></div>
  </aside>
</main>
<script>
const $ = (s) => document.querySelector(s);
let mode = "1", file = null;

// Build DOM nodes; string children become text nodes (never parsed as HTML).
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k === "style") Object.assign(n.style, v);
    else n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined) n.append(c);
  return n;
}
const show = (...nodes) => $("#result").replaceChildren(...nodes);

fetch("/api/health").then((r) => r.json()).then((h) => { $("#model").textContent = h.model; });

document.querySelectorAll(".modes button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".modes button").forEach((x) => x.classList.toggle("active", x === b));
  mode = b.dataset.mode;
  if (file) run();
}));

const drop = $("#drop");
drop.onclick = () => $("#file").click();
$("#file").onchange = (e) => load(e.target.files[0]);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); load(e.dataTransfer.files[0]); };
document.onpaste = (e) => { const f = [...e.clipboardData.files][0]; if (f) load(f); };

function load(f) {
  if (!f) return;
  file = f;
  $("#img").src = URL.createObjectURL(f);
  $("#stage").style.display = "inline-block";
  $("#hint").style.display = "none";
  run();
}

async function run() {
  $("#box").style.display = "none";
  show(el("p", { class: "muted" }, "Asking Jev..."));
  const fd = new FormData();
  fd.append("mode", mode);
  fd.append("image", file);
  const t0 = performance.now();
  try {
    const r = await fetch("/api/detect", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    render(j, Math.round(performance.now() - t0));
  } catch (e) {
    show(el("p", { class: "err" }, String(e.message)));
  }
}

function render(j, rtt) {
  const label = (s) => String(s).replace(/_/g, " ");
  const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
  const probs = Object.entries(j.probabilities).sort((a, b) => b[1] - a[1]);
  const meta = [
    ["served by", j.model],
    ["Jev latency", `${j.latency_ms} ms (round trip ${rtt} ms)`],
    ["cost", j.cost == null ? "n/a" : `$${Number(j.cost).toFixed(6)}`],
    ["sent", `${j.sent_width}x${j.sent_height} ${j.passthrough ? "(original bytes)" : "(resized)"}`],
  ];
  if (j.artifact_box) {
    const bc = j.box_confidence == null ? "n/a" : pct(j.box_confidence, 0);
    meta.push(["box", `${bc} conf${j.show_box ? "" : " (hidden: verdict is not generated)"}`]);
  }
  show(
    el("div", { class: "muted" }, "Verdict"),
    el("div", { class: `verdict ${j.is_negative ? "auth" : "gen"}` }, label(j.verdict)),
    el("div", { class: "muted" }, j.confidence == null ? "confidence n/a" : `confidence ${pct(j.confidence, 0)}`),
    el("div", { class: "bars" }, probs.map(([k, v]) =>
      el("div", { class: k === j.verdict ? "bar top" : "bar" },
        el("div", { class: "label" }, el("span", {}, label(k)), el("span", {}, pct(v))),
        el("div", { class: "track" }, el("div", { class: "fill", style: { width: pct(v) } }))))),
    el("dl", {}, meta.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))])),
  );
  if (j.show_box && j.artifact_box) {
    const b = j.artifact_box;
    Object.assign($("#box").style, {
      display: "block",
      left: `${b.left * 100}%`, top: `${b.top * 100}%`,
      width: `${(b.right - b.left) * 100}%`, height: `${(b.bottom - b.top) * 100}%`,
    });
  }
}
</script>
</body>
</html>
```

- [ ] **Step 2: Write the failing test `tests/server.rs`**

```rust
use axum::body::Body;
use axum::http::{Request, StatusCode};
use image::{ImageFormat, Rgb, RgbImage};
use jev_gen_detect::config::ModesFile;
use jev_gen_detect::detector::Detector;
use jev_gen_detect::jev::JevClient;
use jev_gen_detect::server::router;
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use tower::ServiceExt;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn multipart(mode: &str, image: Option<&[u8]>) -> (String, Vec<u8>) {
    let b = "XBOUNDARYX";
    let mut body = format!("--{b}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\n{mode}\r\n").into_bytes();
    if let Some(img) = image {
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(img);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{b}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={b}"), body)
}

async fn app() -> (axum::Router, MockServer) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "typesafe/jev-1.14-20261001",
            "answers": {"verdict": {"type": "choice", "choice": "midjourney", "confidence": 0.7,
                                    "probabilities": {"midjourney": 0.8, "real": 0.2}},
                        "artifact": {"type": "box", "box": {"top": 0.1, "bottom": 0.3, "left": 0.1, "right": 0.3},
                                     "confidence": 0.6}},
            "usage": {"input_tokens": 5, "cost": 0.0001}})))
        .mount(&server)
        .await;
    let modes = ModesFile::load(Path::new("config/modes.toml")).unwrap();
    let det = Detector::new(JevClient::new(server.uri(), "k", "~typesafe/jev-latest"), modes);
    (router(Arc::new(det)), server)
}

async fn call(app: axum::Router, mode: &str, image: Option<&[u8]>) -> (StatusCode, Value) {
    let (ct, body) = multipart(mode, image);
    let req = Request::builder().method("POST").uri("/api/detect").header("content-type", ct).body(Body::from(body)).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

fn png() -> Vec<u8> {
    let mut out = Vec::new();
    RgbImage::from_pixel(320, 320, Rgb([5, 5, 5])).write_to(&mut Cursor::new(&mut out), ImageFormat::Png).unwrap();
    out
}

#[tokio::test]
async fn index_is_served() {
    let (app, _s) = app().await;
    let resp = app.oneshot(Request::builder().uri("/").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let html = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    assert!(String::from_utf8_lossy(&html).contains("jev-gen-detect"));
}

#[tokio::test]
async fn detect_returns_verdict_and_box() {
    let (app, _s) = app().await;
    let (status, j) = call(app, "2", Some(&png())).await;
    assert_eq!(status, StatusCode::OK, "{j}");
    assert_eq!(j["verdict"], "midjourney");
    assert_eq!(j["show_box"], true);
    assert_eq!(j["passthrough"], true);
    assert_eq!(j["sent_width"], 320);
}

#[tokio::test]
async fn missing_image_is_400() {
    let (app, _s) = app().await;
    assert_eq!(call(app, "1", None).await.0, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn garbage_image_is_422() {
    let (app, _s) = app().await;
    assert_eq!(call(app, "1", Some(b"nope")).await.0, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn bad_mode_is_400() {
    let (app, _s) = app().await;
    assert_eq!(call(app, "9", Some(&png())).await.0, StatusCode::BAD_REQUEST);
}
```

- [ ] **Step 3: Run it and confirm it fails**

Run: `~/.cargo/bin/cargo test --test server`
Expected: compile error `could not find server`.

- [ ] **Step 4: Implement `src/server.rs`** and add `pub mod server;` to `src/lib.rs`

```rust
//! Local-only web UI. Binds to 127.0.0.1; never expose this publicly.

use crate::config::Mode;
use crate::detector::{Detection, Detector};
use crate::image_prep;
use crate::jev::JevError;
use anyhow::Result;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::Arc;

pub const INDEX_HTML: &str = include_str!("../static/index.html");
const MAX_UPLOAD: usize = 40 * 1024 * 1024;

#[derive(Serialize)]
pub struct DetectResponse {
    #[serde(flatten)]
    pub detection: Detection,
    pub sent_width: u32,
    pub sent_height: u32,
    pub passthrough: bool,
}

pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

fn bad(e: impl std::fmt::Display) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, e.to_string())
}

pub fn router(detector: Arc<Detector>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/health", get(health))
        .route("/api/detect", post(detect))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(detector)
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn health(State(d): State<Arc<Detector>>) -> Json<Value> {
    Json(json!({ "ok": true, "model": d.model() }))
}

async fn detect(State(d): State<Arc<Detector>>, mut mp: Multipart) -> Result<Json<DetectResponse>, ApiError> {
    let mut mode = Mode::Binary;
    let mut image = None;
    while let Some(field) = mp.next_field().await.map_err(bad)? {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "mode" => {
                let t = field.text().await.map_err(bad)?;
                mode = Mode::parse(t.trim()).ok_or_else(|| bad(format!("unknown mode `{t}`")))?;
            }
            "image" => image = Some(field.bytes().await.map_err(bad)?),
            _ => {}
        }
    }
    let bytes = image.ok_or_else(|| bad("missing `image` field"))?;
    let prepared = tokio::task::spawn_blocking(move || image_prep::prepare(&bytes))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    let (detection, _raw) = d.detect(&prepared, mode).await.map_err(|e| match e {
        JevError::Rejected { .. } => ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        _ => ApiError(StatusCode::BAD_GATEWAY, e.to_string()),
    })?;
    Ok(Json(DetectResponse {
        detection,
        sent_width: prepared.width,
        sent_height: prepared.height,
        passthrough: prepared.passthrough,
    }))
}

pub async fn serve(detector: Arc<Detector>, port: u16) -> Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("jev-gen-detect UI on http://{addr} (model {})", detector.model());
    axum::serve(listener, router(detector)).await?;
    Ok(())
}
```

- [ ] **Step 5: Run tests and confirm they pass**

Run: `~/.cargo/bin/cargo test --test server`
Expected: `5 passed`.

- [ ] **Step 6: Wire `serve` into `src/main.rs`**

Add import `use jev_gen_detect::server;` and this variant:

```rust
    /// Local web UI on 127.0.0.1
    Serve {
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
```

And this arm:

```rust
        Cmd::Serve { port } => {
            let detector = Arc::new(build_detector(&cli.config_dir)?);
            server::serve(detector, port).await?;
        }
```

- [ ] **Step 7: Run the full suite, clippy and fmt**

Run: `~/.cargo/bin/cargo test && ~/.cargo/bin/cargo clippy --all-targets -- -D warnings && ~/.cargo/bin/cargo fmt --check`
Expected: all tests pass and there are no clippy warnings. If `fmt --check` reports diffs, run `cargo fmt` and re-run.

- [ ] **Step 8: Commit**

```bash
git add src/server.rs static/index.html src/lib.rs src/main.rs tests/server.rs
git commit -m "feat(ui): localhost web UI with mode toggle, probability bars and box overlay"
```

---

### Task 10: README, license, CI, push

**Files:**
- Create: `README.md`, `LICENSE`, `.github/workflows/ci.yml`

- [ ] **Step 1: Create `README.md`**

````markdown
# jev-gen-detect

Fast AI-generated image detection in Rust, built on TypeSafe **Jev Image** (multimodal multiple choice)
and **Jev Box** (localization), called through OpenRouter.

- **Mode 1** asks whether an image is `generated` or `authentic`.
- **Mode 2** asks which generator made it: `real / midjourney / stable_diffusion / dalle / gan / other_diffusion`.
- Each request also asks Jev Box for the **most telling artifact region**. The UI only draws it when the
  verdict isn't authentic, because Box always returns a box.

## Setup

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # if Rust isn't installed
cp .env.example .env   # add OPENROUTER_API_KEY
cargo build --release
```

## Use

```bash
cargo run --release -- serve                       # http://127.0.0.1:8080
cargo run --release -- detect photo.jpg --mode 2   # JSON to stdout
```

## Evaluate on Hugging Face datasets

```bash
cargo run --release -- fetch --dataset tiny-genimage --per-class 50
cargo run --release -- eval  --dataset tiny-genimage --mode 1 --limit 5   # smoke test first
cargo run --release -- eval  --dataset tiny-genimage --mode 2 --run-id tg-m2
cargo run --release -- report --run-id tg-m2
```

| key | dataset | used for |
|---|---|---|
| `tiny-genimage` | TheKernel01/Tiny-GenImage | Mode 1 + Mode 2 (8 generators + real) |
| `community-forensics` | OwensLab/CommunityForensics-Eval | harder held-out set (NSFW-flagged rows dropped) |
| `openimages-inpainted` | XAI/OpenImages-Inpainted | Box IoU against the inpainted bbox |
| `coco-inpainted` | KhangTruong/COCO-inpainted | Box IoU against the inpainting mask |

Each sample is deterministic (`--seed`). Runs can be resumed (rows already done are skipped), and
`results.jsonl` is append-only and keeps every raw Jev response. `report.md` includes accuracy, per-class
P/R/F1, the confusion matrix, Box IoU, p50/p95 latency, and cost per 1k images (from `usage.cost`).

Datasets and prompts are configured in `config/datasets.toml` and `config/modes.toml`.
`data/` and `runs/` are gitignored. Check each dataset's license before you reuse its images.

## Notes

- Images already inside Jev's limits (PNG/JPEG, 256-1568 px per side) are sent byte-for-byte, so generator
  fingerprints survive. Anything else is EXIF-rotated, resized with Lanczos, and sent as lossless PNG.
- `JEV_MODEL` defaults to `~typesafe/jev-latest`. Every result records the dated snapshot that served it.
- The server only binds to `127.0.0.1`.
````

- [ ] **Step 2: Create `LICENSE`**: the standard MIT license text, `Copyright (c) 2026 eforus-overseer`.

- [ ] **Step 3: Create `.github/workflows/ci.yml`**

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
        with:
          components: clippy, rustfmt
      - uses: Swatinem/rust-cache@v2
      - run: cargo fmt --check
      - run: cargo clippy --all-targets -- -D warnings
      - run: cargo test
```

- [ ] **Step 4: Commit and push**

```bash
git add README.md LICENSE .github/workflows/ci.yml
git commit -m "docs: README, MIT license and CI"
git push
```
Expected: the push succeeds (repo-local credential helper → `eforus-overseer`).

---

### Task 11: Live smoke test (needs `OPENROUTER_API_KEY` in `.env`; costs cents)

- [ ] **Step 1: One image through the CLI**

Run: `~/.cargo/bin/cargo run -q --release -- detect "data/tiny-genimage/images/$(ls data/tiny-genimage/images | head -1)" --mode 2`
Expected: JSON containing `verdict`, `probabilities` for all six classes, `artifact_box`, and `model` starting with `typesafe/jev-1.14`. If you get a `400` mentioning box or model, set `JEV_MODEL=typesafe/jev-1.14` in `.env` and retry.

- [ ] **Step 2: Eval smoke test**

Run: `~/.cargo/bin/cargo run -q --release -- eval --dataset tiny-genimage --mode 1 --limit 5 --run-id smoke-m1`
Expected: 5 rows processed, and a report printed with cost under $0.05. Run the same command again and expect `0 to process (5 already done)`.

- [ ] **Step 3: UI check**

Run: `~/.cargo/bin/cargo run -q --release -- serve`, open http://127.0.0.1:8080, drop a generated image, and switch between Mode 1 and Mode 2.
Expected: the verdict, probability bars, and the box overlay on generated verdicts all appear.

- [ ] **Step 4: Record results**

Note the smoke-test numbers (accuracy on 5, latency, cost) for the user. Never commit `runs/` or `data/`.
