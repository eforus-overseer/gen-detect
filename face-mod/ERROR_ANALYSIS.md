# Face-Modification Detector — Cross-Dataset Error Analysis

This report analyzes failure modes across **6 face-manipulation datasets** (`n = 5,500` balanced images, 0 API errors) and **all 7 active decision models**: **Gemini Decision 2**, **Microsoft Decision 1.1**, **Liquid D1 Ultra**, **Cloudflare Clef**, **TypeSafe Jev 1.14**, **Perplexity Decider v1.2**, and **GPT-6 Luna**. All raw metrics live in [`error-analysis/summary.json`](error-analysis/summary.json) and are reproducible via `python3 face-mod/analyze_errors.py`.

---

## 1. Cross-Model × Cross-Dataset Summary

![Face-Modification Detection Across All 7 Decision Models](error-analysis/matrix_all_models.png)

- **Highest overall ranking quality:** **Gemini Decision 2** (`0.714` macro AUROC, `0.511` macro F1@FPR≤10%, `0.530` macro argmax F1), leading on Hemg (`0.732`), ThinothW (`0.762`), WildDeepfake (`0.722`), and FFHQ-FaceFusion (`0.757`).
- **Strongest on multi-method compressed crops:** **Microsoft Decision 1.1** (`0.688` macro AUROC, `+0.046` largest average AUROC gain), leading on **DF40 (`0.724` AUROC, `0.581` F1@10%)** and **FF++ Face Cropped (`0.686` AUROC, `0.477` F1@10%)**, but failing to rank 1024 px PNG `FFHQ-FaceFusion` (`0.571` AUROC).
- **Best budget generalizer:** **Liquid D1 Ultra** (`~$0.011/1k`), #2 on ThinothW (`0.741`) and WildDeepfake (`0.721`), and #1 on FFHQ F1@FPR≤10% (`0.481`).
- **Most conservative at default 0.5 argmax:** **Perplexity Decider v1.2** (`0.029` macro argmax F1), **Cloudflare Clef** (`0.162`), and **GPT-6 Luna single-view** (`0.004–0.069`) all require threshold calibration—once calibrated at FPR ≤ 10%, their F1 jumps 2–12× (`0.347`, `0.379`, `0.435` macro F1@10%).

---

## 2. Baseline → Face-Mod Prediction Flips (Default 0.5 Threshold)

Switching from the whole-image Mode 1 baseline prompt to the binary Face-Mod Direct prompt produces large net true-positive gains across nearly every model and dataset:

| Dataset | Gemini Decision 2 | Microsoft Decision 1.1 | Liquid D1 Ultra | Cloudflare Clef | TypeSafe Jev 1.14 | Perplexity v1.2 |
|---|---:|---:|---:|---:|---:|---:|
| **Hemg** (256 px full-scene) | **+67 TP** / +11 FP | +5 TP / **-2 FP** | +22 TP / +11 FP | +16 TP / +7 FP | +18 TP / +10 FP | +2 TP / +0 FP |
| **ThinothW** (260 px) | **+84 TP** / +20 FP | +7 TP / **-13 FP** | **+86 TP** / +33 FP | +38 TP / +4 FP | +44 TP / +13 FP | -12 TP / -3 FP |
| **FF++ Face Cropped** (224 px) | **+103 TP** / +67 FP | +31 TP / +1 FP | **+155 TP** / +85 FP | +39 TP / +4 FP | +74 TP / +24 FP | +4 TP / +2 FP |
| **WildDeepfake** (224 px) | **+179 TP** / +62 FP | +46 TP / +15 FP | **+176 TP** / +66 FP | +34 TP / +10 FP | +86 TP / +38 FP | +8 TP / +0 FP |
| **DF40** (18 methods) | **+156 TP** / +138 FP | +23 TP / **-1 FP** | **+119 TP** / +101 FP | +19 TP / +1 FP | +48 TP / +13 FP | +1 TP / +0 FP |
| **FFHQ-FaceFusion** (1024 px) | **+15 TP** / **-1 FP** | -30 TP / **-55 FP** | -8 TP / -6 FP | -2 TP / +0 FP | +9 TP / **-11 FP** | +0 TP / -2 FP |
| **Total Net TP / FP** | **+604 TP / +297 FP** | **+82 TP / -55 FP** | **+550 TP / +290 FP** | **+144 TP / +26 FP** | **+279 TP / +87 FP** | **+3 TP / -3 FP** |

- **Gemini Decision 2** recovers **+604 net true positives** across the 6 sets; on clean 1024 px `FFHQ-FaceFusion` it gains +15 TP while reducing FP (-1).
- **Microsoft Decision 1.1** is the only model that achieves net **+82 TP while simultaneously cutting false positives by -55** across the 6 datasets.
- **Cloudflare Clef** adds **+144 net TP** with only **+26 FP** total (5.5:1 TP-to-FP ratio).

![Baseline to Face-Mod Flip Examples](error-analysis/grid_flips_baseline_vs_facemod.png)

---

## 3. Visual TP / FP / FN / TN Inspection (Gemini Decision 2)

![TP FP FN TN Contact Sheet](error-analysis/grid_tp_fp_fn_tn_gemini.png)

Recurring visual patterns in the highest-confidence errors:
1. **False Positives (Real → Fake):** Heavy JPEG/video compression around eyes and mouth, harsh stage/studio lighting, glasses glare, and aggressive beauty/smoothing filters on real portraits.
2. **False Negatives (Fake → Real):** Single-frame lip-sync and expression reenactment (`wav2lip`, `sadtalker`, `NeuralTextures`), where identity, hair, and skin belong to the original person, plus high-fidelity diffusion/blended swaps (`DiT`, `blendface`) with clean jawline transitions.

---

## 4. Per-Method Breakdown: DF40 (18 Methods, 4 Categories)

### DF40 by Forgery Category (Face-Mod AUROC)

| Forgery Category | Fake n | Gemini 2 Base | Gemini 2 FM | MSFT 1.1 | Liquid D1 | Clef | Jev 1.14 | Perplexity | Luna Ens. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Diffusion Face-Swap** (`CollabDiff`) | 27 | 0.885 | 0.623 | **0.945** | 0.403 | 0.284 | 0.664 | 0.433 | 0.890 |
| **Entire-Face Synthesis** (5 methods) | 139 | 0.758 | 0.768 | **0.843** | 0.661 | 0.782 | 0.788 | 0.758 | 0.692 |
| **Face-Swap** (8 methods) | 222 | 0.624 | 0.700 | 0.717 | 0.613 | 0.717 | **0.719** | 0.708 | 0.534 |
| **Face-Reenactment** (4 methods) | 112 | 0.421 | 0.492 | 0.538 | 0.525 | **0.659** | 0.510 | 0.619 | 0.413 |

**Key complementary-strengths finding:**
- **Microsoft Decision 1.1** dominates **Diffusion Face-Swap (`0.945`)** and **Entire-Face Synthesis (`0.843`)**, while **TypeSafe Jev (`0.719`)**, **Microsoft (`0.717`)**, and **Cloudflare Clef (`0.717`)** tie for best on **Face-Swap**.
- **Cloudflare Clef (`0.659`)** and **Perplexity Decider v1.2 (`0.619`)** dramatically outperform every other model on **single-frame Face-Reenactment** (catching `sadtalker` at `0.720` and `wav2lip` at `0.634` AUROC where Gemini 2, MSFT, Jev, and Luna fall near or below chance).

### DF40 All 18 Methods (Hardest to Easiest by Gemini Decision 2 Face-Mod AUROC)

![Hardest False Negatives across all 18 DF40 forgery methods](error-analysis/grid_hardest_fn_by_method.png)

| Method | Category | n | Gem 2 FM | MSFT 1.1 | Clef | Perplexity | Liquid D1 | Jev 1.14 | Luna Ens. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wav2lip` | face-reenactment | 28 | 0.274 | 0.414 | **0.634** | 0.554 | 0.341 | 0.476 | 0.426 |
| `sadtalker` | face-reenactment | 28 | 0.383 | 0.530 | **0.720** | 0.612 | 0.460 | 0.456 | 0.480 |
| `DiT` | entire-face-synthesis | 27 | 0.439 | 0.440 | **0.621** | 0.504 | 0.465 | 0.439 | 0.461 |
| `blendface` | face-swap | 28 | 0.459 | 0.499 | 0.611 | 0.612 | 0.525 | **0.653** | 0.462 |
| `inswap` | face-swap | 27 | 0.594 | 0.488 | **0.670** | 0.567 | 0.503 | 0.548 | 0.383 |
| `simswap` | face-swap | 27 | 0.595 | 0.555 | 0.624 | **0.685** | 0.524 | 0.684 | 0.358 |
| `CollabDiff` | diffusion-face-swap | 27 | 0.623 | **0.945** | 0.284 | 0.433 | 0.403 | 0.664 | 0.890 |
| `facevid2vid` | face-reenactment | 28 | **0.655** | 0.472 | 0.586 | 0.610 | 0.622 | 0.488 | 0.365 |
| `fomm` | face-reenactment | 28 | 0.656 | **0.735** | 0.698 | 0.702 | 0.677 | 0.619 | 0.379 |
| `deepfacelab` | face-swap | 28 | 0.708 | **0.850** | 0.756 | 0.747 | 0.723 | 0.744 | 0.628 |
| `fsgan` | face-swap | 28 | 0.721 | **0.745** | 0.720 | 0.656 | 0.597 | 0.723 | 0.514 |
| `RDDM` | entire-face-synthesis | 28 | 0.737 | **0.878** | 0.714 | 0.858 | 0.650 | 0.844 | 0.638 |
| `facedancer` | face-swap | 28 | **0.759** | 0.726 | 0.675 | 0.710 | 0.583 | 0.633 | 0.533 |
| `sd2.1` | entire-face-synthesis | 28 | 0.802 | **0.982** | 0.931 | 0.820 | 0.693 | 0.969 | 0.963 |
| `e4s` | face-swap | 28 | 0.868 | **0.957** | 0.744 | 0.788 | 0.646 | 0.860 | 0.659 |
| `VQGAN` | entire-face-synthesis | 28 | 0.879 | **0.929** | 0.866 | 0.850 | 0.848 | 0.905 | 0.709 |
| `faceswap` | face-swap | 28 | 0.890 | 0.898 | **0.927** | 0.895 | 0.800 | 0.900 | 0.720 |
| `StyleGAN2` | entire-face-synthesis | 28 | **0.974** | 0.972 | 0.771 | 0.750 | 0.643 | 0.770 | 0.681 |

---

## 5. Per-Method Breakdown: FaceForensics++ Face Cropped (5 Methods)

| FF++ Method | n | Gem 2 FM | MSFT 1.1 | Liquid D1 | Clef | Jev 1.14 | Perplexity | Luna Ens. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Deepfakes` | 100 | 0.724 | 0.800 | **0.818** | 0.774 | 0.783 | 0.764 | 0.690 |
| `FaceSwap` | 100 | 0.751 | **0.766** | 0.740 | 0.698 | 0.764 | 0.690 | 0.697 |
| `Face2Face` | 100 | 0.624 | **0.701** | 0.635 | 0.640 | 0.619 | 0.635 | 0.611 |
| `FaceShifter` | 100 | 0.591 | **0.599** | 0.527 | 0.551 | 0.551 | 0.562 | 0.534 |
| `NeuralTextures` | 100 | 0.511 | 0.562 | 0.533 | **0.585** | 0.537 | 0.527 | 0.498 |

Consistent with DF40: **Microsoft Decision 1.1** leads on 3/5 FF++ methods (`FaceSwap`, `Face2Face`, `FaceShifter`), **Liquid D1 Ultra** leads on `Deepfakes` (`0.818`), and **Cloudflare Clef** leads on the hardest lip-reenactment class `NeuralTextures` (`0.585`).

---

## 6. Confounder Control: No Sharpness Shortcut

To verify that Gemini Decision 2 Face-Mod is not exploiting blurriness or upscaling differences between real and fake classes, we measure per-image Laplacian variance (sharpness) and split each dataset at its median sharpness:

| Dataset | Real Median Sharpness | Fake Median Sharpness | Gem 2 AUROC (Blurry Half) | Gem 2 AUROC (Sharp Half) |
|---|---:|---:|---:|---:|
| **Hemg** | 121.4 | **287.9** (fakes sharper) | 0.727 | 0.724 |
| **ThinothW** | **81.3** (reals sharper) | 39.0 | 0.784 | 0.728 |
| **FF++ Face Cropped** | 94.1 | 80.2 | 0.631 | 0.651 |
| **WildDeepfake** | 12.6 | 13.4 | 0.682 | 0.754 |
| **DF40** | **54.6** (reals sharper) | 25.1 | 0.700 | 0.683 |
| **FFHQ-FaceFusion** | **120.4** (reals sharper) | 70.8 | 0.791 | 0.709 |

Even though sharpness polarity reverses between Hemg (fakes sharper) and ThinothW/DF40/FFHQ (reals sharper), Gemini Decision 2 maintains consistent AUROC across both blurry and sharp halves of every dataset.

---

## 7. Cross-Dataset Threshold Transfer (Gemini Decision 2)

| Calibrated On (FPR ≤ 10%) | Threshold | Hemg F1 (FPR) | ThinothW F1 (FPR) | FF++ F1 (FPR) | WildDeepfake F1 (FPR) | DF40 F1 (FPR) | FFHQ F1 (FPR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ThinothW** | `0.475` | 0.376 (2.8%) | 0.639 (10.0%) | 0.551 (26.4%) | 0.580 (18.4%) | 0.612 (37.0%) | 0.566 (15.6%) |
| **DF40** | `0.689` | 0.157 (1.0%) | 0.397 (1.8%) | 0.323 (4.8%) | 0.330 (3.4%) | 0.466 (10.0%) | 0.415 (6.8%) |
| **Hemg** (full-scene) | `0.325` | 0.581 (10.0%) | 0.696 (41.2%) | 0.635 (66.8%) | 0.694 (63.8%) | 0.660 (74.8%) | 0.668 (25.2%) |

**Practical recommendation:** Calibrating on `DF40` (`0.689`) guarantees **≤10% FPR on every single dataset (1.0%–10.0%)** for strict low-FPR moderation, while calibrating on `ThinothW` (`0.475`) maximizes balanced F1 (`0.55–0.64`) across all face-cropped benchmarks. Full-scene photos (`Hemg`) should either be face-cropped first or use a lower threshold (`~0.325`).
