# Face-Modification & Deepfake Detector (`face-mod/`)

In the main `gen-detect` Mode 1 benchmarks, **Face-swap deepfakes (Hemg)** was by far the worst-performing dataset across every model (best F1 `0.441`, with 5 of 7 models below `0.07` F1 and GPT-6 Luna at `0.008` F1 / `0.567` AUROC).

The root cause is **task mismatch**: Mode 1 asks whether the *image as a whole* was created or altered by an AI image generator. In a face-swap deepfake, 85–95% of the frame (background, clothes, body, hair, camera noise) is a real photograph—only the face region was swapped or manipulated.

This directory provides a standalone, specialized face-modification evaluation harness (`detect_face_mod.py`) and cross-dataset error-analysis suite (`analyze_errors.py`) benchmarked across **6 face-manipulation datasets** (`n = 5,500` images total) and **3 decision models**: **Gemini Decision 1**, **GPT-6 Luna**, and **TypeSafe Jev**.

---

## Methodology

### Prompts & Decision States

Two binary face-modification prompt families were designed and compared against the published Mode 1 `baseline`:

#### 1. Baseline (Published Mode 1 Prompt)
- **Caption:** `Image under review:`
- **Instructions:** `Was the image under review created or altered by an AI image generator, or is it authentic?`
- **States:**
  - `generated`: *"Fully or partly produced by an AI image generator (diffusion model, GAN, Midjourney, DALL-E, Stable Diffusion, or similar), including images where a region was AI-inpainted or AI-edited."*
  - `authentic`: *"Not produced or altered by an AI image generator: a camera photograph or other human-made image, even if resized, cropped, compressed, or conventionally edited."*

#### 2. Face-Mod Direct Prompt (`--prompt direct --states binary`) — Best for Gemini Decision 1 & TypeSafe Jev
- **Caption:** `Image under review:`
- **Instructions:**
  > Is this a deepfake image, meaning at least one person's face was swapped, replaced, or altered by deepfake or AI face manipulation? Or is it a real, unaltered photograph of real people? Answer deepfake even if most of the picture looks like a normal photo.
- **States:**
  - `real`: *"A real, unaltered photograph: every face is the person's own face as captured by the camera."*
  - `deepfake`: *"A deepfake: at least one face was swapped, replaced, or altered by deepfake or AI face manipulation."*

#### 3. Face-Mod Forensic Checklist Prompt (`--prompt forensic --states binary`) — Best for GPT-6 Luna
- **Caption:** varies by view method (e.g., `Image under review:` for `forensic`; `Image under review: the full photo first, then an enlarged view of its central area.` for `two_view`).
- **Instructions:**
  > Look only at the faces in the image under review. Has any face been modified: swapped with another person's face, replaced or re-enacted by a deepfake model, or generated or heavily retouched by AI? Or is every face an unmodified camera capture? The rest of the photo (background, body, clothes, other people) may be a completely real photograph even when a face was modified, so do not judge the image as a whole and do not look for a fully AI-generated scene. Check each face for: a visible seam, halo, or blur where the face meets the hair, ears, jawline, or neck; skin texture, sharpness, noise, or colour on the face that does not match the neck, ears, or hands; lighting or shadows on the face that disagree with the rest of the scene; warped or asymmetric eyes, teeth, glasses, or face outline; a face that looks pasted on, airbrushed, or oddly smooth. The images are small and JPEG-compressed, so ordinary blur, low resolution, compression, makeup, unusual lighting, or an odd expression alone do not mean a face was modified.
- **States (`binary`):**
  - `authentic_face`: *"Every face is an unmodified camera capture of a real person, even if blurry, compressed, low resolution, made up, or oddly lit."*
  - `face_modified`: *"At least one face was swapped, replaced, re-enacted, generated, or heavily altered by a deepfake or AI face model, even if the rest of the photo is real."*

> **Why binary states?** On 100-image Hemg pilots with GPT-6 Luna, expanding to 3 states (adding `uncertain`) or 4 states (splitting `face_swap_splice` vs `synthetic_or_retouched_face` + `uncertain`) dropped AUROC from `0.726` down to `0.506–0.531` by splitting probability mass across too many labels. Binary states performed best across every model.

### View Methods

| Method | Input Sent to Model | Notes |
|---|---|---|
| `baseline` | Single image (passthrough JPEG if ≥280 px, else Lanczos-upscaled to 280 px floor) | Identical to published Mode 1 |
| `forensic` | Single image (same preprocessing as `baseline`) | Isolates prompt effect |
| `upscale` | Single image Lanczos-upscaled by `--scale` (default `3×`) | Tested on pilots |
| `two_view` | Two images: (1) full image, (2) enlarged 70% center crop (`--scale 3` for low-res, `--scale 1` for 1024 px) | Combined offline with `forensic` via 50/50 rank-average ensemble (`luna_ensemble`) |
| `residual` | Two images: (1) full image, (2) amplified high-frequency residual (`128 + 6*(img - blur)`) | Tested on pilots |

---

## Cross-Dataset Benchmark Results

All 6 datasets are balanced 50% real / 50% fake (`n = 1,000` each except FFHQ-FaceFusion at `n = 500`), evaluated with 0 API errors.

| Dataset | Domain | Model | Baseline F1 (argmax) | Face-Mod F1 (argmax) | Baseline AUROC | Face-Mod AUROC | Face-Mod F1@FPR≤10% |
|---|---|---|---:|---:|---:|---:|---:|
| **Hemg** (`n=1,000`) | Full-scene 256×256 face swaps | Gemini Decision 1 | 0.399 | **0.464** (+0.065) | **0.772** | 0.729 | 0.599 |
| | | GPT-6 Luna (ens.*) | 0.008 | **0.681*** | 0.567 | **0.727** (+0.160) | **0.544** (+0.343) |
| | | TypeSafe Jev | 0.069 | — | 0.632 | — | — |
| **ThinothW** (`n=1,000`) | 260×260 RetinaFace crops (DF40 + OpenFake) | Gemini Decision 1 | 0.564 | **0.707** (+0.143) | 0.695 | **0.772** (+0.077) | **0.558** (+0.166) |
| | | GPT-6 Luna (ens.*) | 0.158 | **0.634*** | **0.725** | 0.696 | 0.507 |
| | | TypeSafe Jev | 0.329 | **0.427** (+0.098) | 0.664 | **0.701** (+0.037) | **0.419** (+0.025) |
| **FF++ Face Cropped** (`n=1,000`) | 224×224 MTCNN crops, 5 methods | Gemini Decision 1 | 0.419 | **0.631** (+0.212) | **0.706** | 0.689 | 0.483 |
| | | GPT-6 Luna (ens.*) | 0.043 | **0.552*** | 0.587 | **0.606** (+0.019) | **0.368** (+0.066) |
| | | TypeSafe Jev | 0.135 | **0.343** (+0.208) | **0.655** | 0.651 | **0.372** (+0.011) |
| **WildDeepfake** (`n=1,000`) | 224×224 in-the-wild internet deepfakes | Gemini Decision 1 | 0.347 | **0.594** (+0.247) | **0.629** | 0.624 | 0.321 |
| | | GPT-6 Luna (forensic / ens.*) | 0.000 | **0.639*** | 0.582 | **0.695** (+0.113) | **0.403** (+0.231) |
| | | TypeSafe Jev | 0.176 | **0.397** (+0.221) | 0.584 | **0.609** (+0.025) | 0.398 |
| **DF40** (`n=1,000`) | 18 modern forgery methods across 4 categories | Gemini Decision 1 | 0.533 | **0.689** (+0.156) | 0.758 | **0.780** (+0.022) | 0.609 |
| | | GPT-6 Luna (ens.*) | 0.102 | **0.528*** | **0.714** | 0.570 | 0.339 |
| | | TypeSafe Jev | 0.165 | **0.306** (+0.141) | 0.665 | **0.688** (+0.023) | **0.475** (+0.002) |
| **FFHQ-FaceFusion** (`n=500`) | 1024×1024 high-res FaceFusion + GPEN swaps | Gemini Decision 1 | 0.680 | **0.711** (+0.031) | 0.693 | **0.763** (+0.070) | **0.543** (+0.155) |
| | | GPT-6 Luna (ens.*) | 0.039 | **0.660*** | 0.614 | **0.707** (+0.093) | **0.451** (+0.127) |
| | | TypeSafe Jev | 0.201 | **0.261** (+0.060) | 0.584 | **0.670** (+0.086) | **0.310** (+0.119) |

**GPT-6 Luna is strongly conservative at default 0.5 argmax (single-view argmax F1 is 0.00–0.16); `ens.` is the offline 50/50 rank-average ensemble of `forensic` + `two_view` evaluated at median rank 0.5.*

### Key Takeaways

1. **Gemini Decision 1 + Direct binary Face-Mod prompt** improves argmax F1 on **6/6 datasets** (`+0.031` to `+0.247`), boosts AUROC on modern deepfake benchmarks (`ThinothW 0.772`, `DF40 0.780`, `FFHQ-FaceFusion 0.763`), and cuts median latency nearly in half on cropped datasets (`389–432 ms` vs `699–751 ms`).
2. **TypeSafe Jev + Direct binary Face-Mod prompt** improves argmax F1 on **5/5 tested datasets** (`+0.060` to `+0.221`) at ~`$0.014` per 1,000 images and ~`130 ms` median latency.
3. **GPT-6 Luna + Forensic + Two-View ensemble** delivers large AUROC and low-FPR gains on full-scene, noisy, and high-res face swaps (`Hemg +0.160 AUROC`, `WildDeepfake +0.113`, `FFHQ +0.093`), though on tight crops mixing entire-face synthesis and reenactment (`DF40`, `ThinothW`), Luna's general baseline prompt ranks better than the splice-focused forensic checklist.
4. **Full visual error analysis**—including TP/FP/FN/TN contact sheets, Baseline→Face-Mod flip examples, DF40 18-method and FF++ 5-method breakdowns, sharpness-shortcut controls, and cross-dataset threshold transfer—is in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

---

## Usage

```bash
# Dry-run to inspect prompt, image views, and worst-case cost
python3 face-mod/detect_face_mod.py --dataset hemg --model google/gemini-decision-1 \
    --method forensic --states binary --prompt direct --dry-run

# Run Gemini Decision 1 (Direct binary Face-Mod) on a prepared manifest
python3 face-mod/detect_face_mod.py --manifest data/thinothw-deepfake-test/manifest.jsonl \
    --dataset-name thinothw --model google/gemini-decision-1 \
    --method forensic --states binary --prompt direct --concurrency 12 --budget 3.00

# Run GPT-6 Luna two-view (full photo + 3x enlarged center crop)
python3 face-mod/detect_face_mod.py --dataset hemg --model gpt-6-luna \
    --method two_view --states binary --prompt forensic --scale 3 --concurrency 12 --budget 3.00

# Recompute all cross-dataset metrics, per-method tables, and PNG contact sheets
python3 face-mod/analyze_errors.py
```
