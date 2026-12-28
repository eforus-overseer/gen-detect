# Face-Modification & Deepfake Detector (`face-mod/`)

In the main `gen-detect` Mode 1 benchmarks, **Face-swap deepfakes (Hemg)** was by far the worst-performing dataset across every model (best F1 `0.441`, with 5 of 7 models below `0.07` F1 and GPT-6 Luna at `0.008` F1 / `0.567` AUROC).

The root cause is **task mismatch**: Mode 1 asks whether the *image as a whole* was created or altered by an AI image generator. In a face-swap deepfake, 85–95% of the frame (background, clothes, body, hair, camera noise) is a real photograph—only the face region was swapped or manipulated.

This directory provides a standalone, specialized face-modification evaluation harness (`detect_face_mod.py`) and cross-dataset error-analysis suite (`analyze_errors.py`) benchmarked across **6 face-manipulation datasets** (`n = 5,500` balanced images total, **0 API errors**) and **all 7 active decision models**:

| Model | Provider / Endpoint | Model ID | Median Latency (224–260 px) | Cost / 1k calls |
|---|---|---|---:|---:|
| **Gemini Decision 2** | OpenRouter Decisions | `google/gemini-decision-2` (`…-20261215`) | ~620 ms | ~$0.126 |
| **Microsoft Decision 1.1** | OpenRouter Decisions | `microsoft/microsoft-decision-1.1` (`…-20261117`) | ~270 ms | ~$0.017 |
| **Liquid D1 Ultra** | OpenRouter Decisions | `liquid/d1-ultra` (`…-20261015`) | ~225 ms | ~$0.011 |
| **Cloudflare Clef** | OpenRouter Decisions | `cloudflare/clef` | ~250 ms | ~$0.068 |
| **TypeSafe Jev 1.14** | OpenRouter Decisions | `~typesafe/jev-latest` | ~130 ms | ~$0.014 |
| **Perplexity Decider v1.2** | OpenRouter Decisions | `perplexity/pplx-decider-v1.2` (`…-20261016`) | ~220 ms | ~$0.0055 |
| **GPT-6 Luna** | OpenAI Decisions | `gpt-6-luna` | ~195 ms | ~$0.049–0.087 |

*Prior Gemini Decision 1 runs are retained in `results/` for reference and superseded by Gemini Decision 2 in all active tables.*

---

## Cross-Model × Cross-Dataset Matrices

![Face-Modification Detection Across All 7 Decision Models](error-analysis/matrix_all_models.png)

### 1. Ranking Quality — Face-Mod AUROC (Δ vs Mode 1 Baseline)

| Model | Hemg (n=1,000) | ThinothW (n=1,000) | FF++ Cropped (n=1,000) | WildDeepfake (n=1,000) | DF40 18-meth. (n=1,000) | FFHQ-FaceFusion (n=500) | **Macro Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Decision 2** | **0.732** (-0.037) | **0.762** (+0.015) | 0.640 (+0.019) | **0.722** (+0.017) | 0.668 (+0.038) | **0.757** (+0.068) | **0.714** (+0.020) |
| **Microsoft Decision 1.1** | 0.720 (-0.005) | 0.716 (+0.065) | **0.686** (+0.032) | 0.712 (+0.036) | **0.724** (+0.110) | 0.571 (+0.037) | **0.688** (+0.046) |
| **Liquid D1 Ultra** | 0.597 (-0.074) | 0.741 (+0.030) | 0.651 (+0.003) | 0.721 (+0.071) | 0.595 (+0.000) | 0.717 (+0.061) | **0.670** (+0.015) |
| **GPT-6 Luna (ens.*)** | 0.727 (+0.161) | 0.696 (-0.029) | 0.606 (+0.019) | 0.678 (+0.096) | 0.570 (-0.144) | 0.707 (+0.093) | **0.664** (+0.033) |
| **Cloudflare Clef** | 0.588 (-0.093) | 0.678 (+0.053) | 0.649 (+0.026) | 0.653 (+0.045) | 0.699 (+0.091) | 0.673 (+0.021) | **0.657** (+0.024) |
| **TypeSafe Jev 1.14** | 0.566 (-0.067) | 0.701 (+0.037) | 0.651 (-0.004) | 0.609 (+0.025) | 0.688 (+0.023) | 0.670 (+0.086) | **0.647** (+0.017) |
| **Perplexity Decider v1.2** | 0.606 (-0.048) | 0.640 (+0.006) | 0.635 (+0.029) | 0.582 (+0.035) | 0.687 (+0.033) | 0.679 (+0.025) | **0.638** (+0.013) |

### 2. Low-False-Positive Operating Point — Face-Mod F1 @ FPR ≤ 10% (Δ vs Baseline)

| Model | Hemg | ThinothW | FF++ Cropped | WildDeepfake | DF40 | FFHQ-FaceFusion | **Macro Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Decision 2** | **0.583** (-0.018) | **0.640** (+0.061) | 0.413 (+0.042) | **0.511** (+0.047) | 0.468 (+0.057) | 0.455 (+0.042) | **0.511** (+0.039) |
| **Microsoft Decision 1.1** | 0.512 (-0.018) | 0.511 (+0.078) | **0.477** (+0.037) | 0.418 (+0.030) | **0.581** (+0.132) | 0.173 (-0.005) | **0.445** (+0.042) |
| **GPT-6 Luna (ens.*)** | 0.544 (+0.342) | 0.507 (-0.008) | 0.368 (+0.066) | 0.403 (+0.231) | 0.339 (-0.140) | 0.451 (+0.127) | **0.435** (+0.103) |
| **Liquid D1 Ultra** | 0.308 (-0.139) | 0.513 (+0.033) | 0.395 (-0.008) | 0.472 (+0.118) | 0.272 (-0.100) | **0.481** (+0.178) | **0.407** (+0.014) |
| **TypeSafe Jev 1.14** | 0.297 (-0.069) | 0.419 (+0.025) | 0.372 (+0.012) | 0.398 (-0.013) | 0.475 (+0.002) | 0.310 (+0.119) | **0.379** (+0.013) |
| **Cloudflare Clef** | 0.240 (-0.200) | 0.421 (+0.067) | 0.385 (+0.056) | 0.331 (+0.088) | 0.463 (+0.107) | 0.431 (+0.073) | **0.379** (+0.032) |
| **Perplexity Decider v1.2** | 0.329 (-0.095) | 0.353 (+0.003) | 0.348 (+0.053) | 0.279 (+0.044) | 0.375 (-0.018) | 0.397 (+0.143) | **0.347** (+0.021) |

### 3. Default Threshold (0.5 Argmax) — Baseline F1 → Face-Mod F1

| Model | Hemg | ThinothW | FF++ Cropped | WildDeepfake | DF40 | FFHQ-FaceFusion | **Macro Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Decision 2** | 0.151 → **0.348** | 0.458 → **0.613** | 0.342 → **0.521** | 0.139 → **0.551** | 0.399 → **0.602** | 0.487 → **0.546** | 0.330 → **0.530** |
| **Liquid D1 Ultra** | 0.035 → **0.114** | 0.335 → **0.513** | 0.179 → **0.513** | 0.100 → **0.520** | 0.199 → **0.447** | 0.144 → 0.091 | 0.165 → **0.367** |
| **Microsoft Decision 1.1** | 0.084 → **0.102** | 0.402 → **0.427** | 0.081 → **0.188** | 0.102 → **0.248** | 0.321 → **0.383** | **0.645** → 0.636† | 0.272 → **0.331** |
| **TypeSafe Jev 1.14** | 0.069 → **0.131** | 0.329 → **0.427** | 0.135 → **0.343** | 0.176 → **0.397** | 0.165 → **0.306** | 0.201 → **0.261** | 0.179 → **0.311** |
| **Cloudflare Clef** | 0.012 → **0.072** | 0.109 → **0.233** | 0.091 → **0.222** | 0.012 → **0.135** | 0.084 → **0.151** | 0.173 → 0.159 | 0.080 → **0.162** |
| **Perplexity Decider v1.2** | 0.024 → **0.032** | 0.091 → 0.047 | 0.016 → **0.031** | 0.004 → **0.035** | 0.024 → **0.028** | 0.000 → 0.000 | 0.026 → **0.029** |
| **GPT-6 Luna (ens.*)** | 0.008 → **0.681*** | 0.158 → **0.634*** | 0.043 → **0.552*** | 0.000 → **0.639*** | 0.102 → **0.528*** | 0.039 → **0.660*** | 0.058 → **0.616*** |

**GPT-6 Luna is strongly conservative at default 0.5 argmax (single-view Face-Mod argmax F1 is `0.004–0.069`); `ens.` is the offline 50/50 rank-average ensemble of `forensic` + `two_view` evaluated at median rank 0.5 (WildDeepfake single-view `forensic` AUROC is `0.695`, ensemble `0.678`).*
*†Microsoft Decision 1.1 over-predicts `deepfake` on 1024 px PNG `FFHQ-FaceFusion` (high recall, high FPR; AUROC is only `0.571`).*

### Key Takeaways

1. **Gemini Decision 2 + Direct binary Face-Mod prompt** is the **#1 overall model** on Face-Mod AUROC (`0.714` macro mean, #1 on 4/6 datasets), F1@FPR≤10% (`0.511` macro mean, #1 on 3/6 datasets), and single-view argmax F1 (`0.530` macro mean, improving on **6/6 datasets** by `+0.059` to `+0.412`).
2. **Microsoft Decision 1.1** (`~$0.017/1k`) is the **#2 overall model** (`0.688` macro AUROC, `+0.046` largest average AUROC gain from the Face-Mod prompt) and **#1 on DF40 (`0.724` AUROC, `0.581` F1@10%) and FF++ (`0.686` AUROC, `0.477` F1@10%)**, but struggles on 1024 px PNG `FFHQ-FaceFusion` (`0.571` AUROC).
3. **Liquid D1 Ultra** (`~$0.011/1k`) is the strongest ultra-low-cost generalizer on cropped and high-res sets: **#2 on ThinothW (`0.741` AUROC) and WildDeepfake (`0.721` AUROC)**, and **#1 on FFHQ F1@FPR≤10% (`0.481`)**, lifting argmax F1 by `+0.248` to `+0.420` on FF++, WildDeepfake, and DF40.
4. **Cloudflare Clef** (`~$0.068/1k`, using automatic JPEG q92 fallback on >3.5 MB PNGs) improves AUROC on **5/6 datasets** (all cropped sets: `DF40 0.699`, `ThinothW 0.678`, `FFHQ 0.673`) and is **#1 on DF40 Face-Reenactment** (`0.659` AUROC — see [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md)).
5. **Perplexity Decider v1.2** (`~$0.0055/1k`, 23× cheaper than Gemini Decision 2) is ultra-conservative at 0.5 argmax (`0.000–0.047` F1) and requires threshold calibration, but its probability ranking improves with Face-Mod on **5/6 datasets** (`DF40 0.687`, `FFHQ 0.679`) and ranks **#2 on DF40 Face-Reenactment** (`0.619` AUROC).
6. **TypeSafe Jev 1.14** (`~$0.014/1k`, `~130 ms` median latency) is the fastest model tested, improves argmax F1 on **6/6 datasets**, and hits `0.701` AUROC on ThinothW and `0.688` AUROC on DF40.
7. **Every single model's macro-mean AUROC and F1@FPR≤10% improves** when switching from the whole-image Mode 1 baseline prompt to the dedicated Face-Mod prompt (`+0.013` to `+0.046` AUROC across all 7 models).

---

## Methodology

### Prompts & Decision States

#### 1. Baseline (Published Mode 1 Prompt)
- **Caption:** `Image under review:`
- **Instructions:** `Was the image under review created or altered by an AI image generator, or is it authentic?`
- **States:** `generated` / `authentic` (identical to `src/jev.rs`).

#### 2. Face-Mod Direct Prompt (`--prompt direct --states binary`) — Used for All OpenRouter Decision Models
- **Caption:** `Image under review:`
- **Instructions:**
  > Is this a deepfake image, meaning at least one person's face was swapped, replaced, or altered by deepfake or AI face manipulation? Or is it a real, unaltered photograph of real people? Answer deepfake even if most of the picture looks like a normal photo.
- **States:**
  - `real`: *"A real, unaltered photograph: every face is the person's own face as captured by the camera."*
  - `deepfake`: *"A deepfake: at least one face was swapped, replaced, or altered by deepfake or AI face manipulation."*

#### 3. Face-Mod Forensic Checklist Prompt (`--prompt forensic --states binary`) — Best for GPT-6 Luna
- **Caption:** `Image under review:` (`forensic`) or `Image under review: the full photo first, then an enlarged view of its central area.` (`two_view`).
- **States (`binary`):** `authentic_face` / `face_modified`.

> **Why binary states?** On 100-image Hemg pilots with GPT-6 Luna, expanding to 3 states (adding `uncertain`) or 4 states (splitting `face_swap_splice` vs `synthetic_or_retouched_face` + `uncertain`) dropped AUROC from `0.726` down to `0.506–0.531` by splitting probability mass across too many labels.

### Image Handling & View Methods

- `baseline` and `forensic` send raw JPEG bytes unchanged when `min(w, h) >= 280`, otherwise Lanczos-upscale to the 280 px floor (matching `src/image_prep.rs`).
- For providers with payload limits (e.g. Cloudflare Clef's ~4 MB PNG cap on 1024 px `FFHQ-FaceFusion`), `detect_face_mod.py` automatically falls back to high-quality JPEG (q92), yielding 0 API errors across all 5,500 images.

---

## Usage

```bash
# Dry-run to inspect prompt, image views, and worst-case cost
python3 face-mod/detect_face_mod.py --dataset df40 --model google/gemini-decision-2 \
    --method forensic --states binary --prompt direct --dry-run

# Run Gemini Decision 2 (Direct binary Face-Mod) on a prepared manifest
python3 face-mod/detect_face_mod.py --dataset df40 --model google/gemini-decision-2 \
    --method forensic --states binary --prompt direct --concurrency 10 --budget 12.00

# Compare against Microsoft Decision 1.1, Liquid D1 Ultra, Cloudflare Clef, or Perplexity Decider v1.2
python3 face-mod/detect_face_mod.py --dataset df40 --model microsoft/microsoft-decision-1.1 \
    --method forensic --states binary --prompt direct --concurrency 10 --budget 12.00

# Recompute all cross-dataset metrics, per-method tables, matrix chart, and PNG contact sheets
python3 face-mod/analyze_errors.py
```
