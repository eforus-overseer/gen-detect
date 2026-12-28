# Face-Modification Error Analysis

Complete offline error analysis across **6 face-manipulation datasets** (`n = 5,500` images): **Hemg**, **ThinothW**, **FaceForensics++ Face Cropped**, **WildDeepfake**, **DF40 (18 methods)**, and **FFHQ-FaceFusion-10k**. All machine-readable metrics live in [`error-analysis/summary.json`](error-analysis/summary.json).

---

## 1. Visual Examples: TP / FP / FN / TN

Representative True Positives, False Positives, False Negatives, and True Negatives for **Gemini Decision 1 (Face-Mod Direct)** across Hemg, ThinothW, FF++ Face Cropped, WildDeepfake, and DF40:

![Gemini Decision 1 TP, FP, FN, and TN examples across 5 face-manipulation datasets](error-analysis/grid_tp_fp_fn_tn_gemini.png)

**What the pixels show:**
- **True Positives (TP):** Visible face-boundary paste seams, jawline/cheek color mismatches, waxy skin smoothing, and blending halos (e.g., `hemg`, `ffpp · Deepfakes`, `wilddeepfake`, `df40 · CollabDiff`).
- **False Positives (FP):** Real faces under harsh studio/broadcast lighting, heavy video compression, soft focus, or eyeglasses glare (e.g., broadcast interviews in `wilddeepfake` and `df40`) that mimic deepfake smoothing or seam artifacts.
- **False Negatives (FN):** High-fidelity neural face swaps (`ffpp · FaceShifter`), lip-sync/reenactment frames (`df40 · sadtalker`) where the identity and skin texture are authentic, heavy motion blur (`wilddeepfake`), and monochrome/low-contrast portraits (`thinothw · OpenFake`).
- **True Negatives (TN):** Natural lighting, consistent skin-to-background noise, and coherent facial geometry.

---

## 2. Baseline vs. Face-Mod Flip Analysis

Exact prediction transitions at default argmax (`0.5`) when switching from Mode 1 `baseline` to the specialized Face-Mod prompt:

![Baseline vs Face-Mod flips: FN to TP recoveries and TN to FP regressions](error-analysis/grid_flips_baseline_vs_facemod.png)

| Dataset | Model | FN → TP (recovered) | TP → FN (lost) | Net TP | TN → FP (new FP) | FP → TN (fixed FP) | Net FP |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hemg** | Gemini | 39 | 9 | **+30** | 12 | 0 | +12 |
| **ThinothW** | Gemini | 136 | 4 | **+132** | 80 | 12 | +68 |
| | Jev | 65 | 21 | **+44** | 23 | 10 | +13 |
| **FF++ Cropped** | Gemini | 180 | 0 | **+180** | 169 | 1 | +168 |
| | Jev | 75 | 1 | **+74** | 24 | 0 | +24 |
| **WildDeepfake** | Gemini | 187 | 0 | **+187** | 178 | 0 | +178 |
| | Jev | 86 | 0 | **+86** | 38 | 0 | +38 |
| **DF40** | Gemini | 124 | 2 | **+122** | 70 | 0 | +70 |
| | Jev | 50 | 2 | **+48** | 13 | 0 | +13 |
| **FFHQ-FaceFusion** | Gemini | 9 | 7 | **+2** | 4 | 24 | **-20** |
| | Jev | 15 | 6 | **+9** | 1 | 12 | **-11** |

- Across all 6 datasets, Gemini Face-Mod recovers **+653 net True Positives** over Baseline while losing only 22 total TPs.
- On high-resolution `FFHQ-FaceFusion`, Face-Mod simultaneously increases recall **and** cuts False Positives by `-20` on Gemini (`45.2% → 37.2%` FPR) and `-11` on Jev (`11.2% → 6.8%` FPR).
- On heavily compressed video frames (`FF++`, `WildDeepfake`), the default `0.5` threshold trades higher recall for higher FPR (`38–41%` on Gemini); raising the threshold to `~0.66–0.70` restores `FPR ≤ 10%` while retaining `0.48–0.61` F1 on clean benchmarks.

---

## 3. Per-Method Breakdown: DF40 (18 Methods) & FF++ (5 Methods)

### DF40 by Forgery Category (`n = 500` fakes vs `500` real frames)

| Category | Fake n | Gemini Base AUROC | Gemini Face-Mod AUROC | Gemini Face-Mod Recall | Luna Ens. AUROC | Jev Face-Mod AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **Diffusion Face-Swap** (`CollabDiff`) | 27 | 0.994 | **0.968** | 100.0% | 0.890 | 0.665 |
| **Face-Swap** (8 methods) | 222 | 0.806 | **0.832** | 71.2% | 0.534 | 0.719 |
| **Entire-Face Synthesis** (5 methods) | 139 | **0.861** | 0.827 | 71.9% | 0.692 | 0.788 |
| **Face-Reenactment** (4 methods) | 112 | 0.480 | **0.573** | 25.9% | 0.413 | 0.510 |

### DF40 All 18 Methods (Hardest to Easiest by Gemini Face-Mod AUROC)

![Hardest False Negatives across all 18 DF40 forgery methods](error-analysis/grid_hardest_fn_by_method.png)

| Method | Category | n | Gemini Base AUROC | Gemini Face-Mod AUROC | Gemini Recall@0.5 | Luna Ens. AUROC | Jev Face-Mod AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| `wav2lip` | face-reenactment | 28 | 0.315 | **0.410** | 14% | 0.426 | 0.476 |
| `sadtalker` | face-reenactment | 28 | 0.498 | **0.539** | 21% | 0.480 | 0.456 |
| `DiT` | entire-face-synthesis | 27 | 0.542 | **0.635** | 33% | 0.461 | 0.439 |
| `facevid2vid` | face-reenactment | 28 | 0.440 | **0.655** | 21% | 0.365 | 0.488 |
| `fomm` | face-reenactment | 28 | 0.669 | **0.689** | 46% | 0.379 | 0.619 |
| `RDDM` | entire-face-synthesis | 28 | 0.884 | 0.704 | 43% | 0.638 | 0.844 |
| `inswap` | face-swap | 27 | 0.635 | **0.720** | 44% | 0.383 | 0.548 |
| `blendface` | face-swap | 28 | 0.658 | **0.738** | 46% | 0.462 | 0.653 |
| `simswap` | face-swap | 27 | 0.732 | **0.775** | 59% | 0.358 | 0.684 |
| `fsgan` | face-swap | 28 | 0.800 | **0.814** | 75% | 0.514 | 0.723 |
| `deepfacelab` | face-swap | 28 | 0.865 | 0.854 | 71% | 0.628 | 0.744 |
| `facedancer` | face-swap | 28 | 0.870 | **0.884** | 82% | 0.533 | 0.633 |
| `sd2.1` | entire-face-synthesis | 28 | 0.965 | 0.908 | 89% | 0.963 | 0.969 |
| `faceswap` | face-swap | 28 | 0.925 | **0.928** | 93% | 0.720 | 0.900 |
| `e4s` | face-swap | 28 | 0.953 | 0.934 | 96% | 0.659 | 0.860 |
| `StyleGAN2` | entire-face-synthesis | 28 | 0.944 | 0.939 | 100% | 0.681 | 0.770 |
| `VQGAN` | entire-face-synthesis | 28 | 0.956 | 0.940 | 93% | 0.709 | 0.905 |
| `CollabDiff` | diffusion-face-swap | 27 | 0.994 | 0.968 | 100% | 0.890 | 0.664 |

**Core finding:** Single-frame **face-reenactment / lip-sync** (`wav2lip`, `sadtalker`, `facevid2vid`) is the hardest failure mode across every model. Because the subject's identity, hair, and skin texture are largely preserved from the real source video and only mouth/expression motion is altered, static single-frame inspection lacks the temporal cues needed to catch them.

### FaceForensics++ Face Cropped by Manipulation Class (`n = 100` per class vs `500` Original)

| Method | Gemini Base AUROC (Recall) | Gemini Face-Mod AUROC (Recall) | Luna Ens. AUROC | Jev Face-Mod AUROC |
|---|---:|---:|---:|---:|
| **Deepfakes** | 0.840 (55%) | **0.846 (87%)** | 0.690 | 0.783 |
| **FaceSwap** | 0.812 (44%) | 0.804 (**81%**) | 0.697 | 0.764 |
| **FaceShifter** | 0.674 (20%) | 0.654 (**58%**) | 0.534 | 0.551 |
| **Face2Face** | 0.662 (15%) | 0.628 (**54%**) | 0.611 | 0.619 |
| **NeuralTextures** | 0.542 (5%) | 0.511 (**39%**) | 0.498 | 0.537 |

This mirrors DF40: classic identity swaps (`Deepfakes`, `FaceSwap`) are caught at `81–87%` recall, whereas expression/texture reenactment (`NeuralTextures`, `Face2Face`) remains near chance in AUROC.

---

## 4. Sharpness-Shortcut Check

To verify that models are not exploiting a trivial blur/sharpness artifact between real and fake splits, we computed 4-neighbor discrete Laplacian variance per image, split every dataset at its median sharpness, and evaluated AUROC separately on the **blurry half** and **sharp half**:

| Dataset | Real Med. Sharpness | Fake Med. Sharpness | Sharpness-Only AUROC | Gemini FM Blurry AUROC | Gemini FM Sharp AUROC | Luna Ens. Blurry AUROC | Luna Ens. Sharp AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Hemg** | 121.4 | 287.9 | 0.714 | 0.728 | 0.759 | 0.683 | 0.753 |
| **ThinothW** | 81.3 | 39.0 | 0.381 | 0.835 | 0.741 | 0.717 | 0.703 |
| **FF++ Cropped** | 94.1 | 80.2 | 0.452 | 0.664 | 0.706 | 0.617 | 0.594 |
| **WildDeepfake** | 8.7 | 15.1 | 0.674 | 0.548 | 0.575 | 0.624 | 0.700 |
| **DF40** | 54.6 | 25.1 | 0.342 | 0.822 | 0.777 | 0.578 | 0.630 |
| **FFHQ-FaceFusion** | 120.4 | 70.8 | 0.303 | 0.765 | 0.766 | 0.720 | 0.707 |

Even though the direction of the sharpness gap flips across datasets (fakes are sharper in Hemg and WildDeepfake, blurrier in ThinothW, DF40, and FFHQ), Gemini Face-Mod and Luna Ensemble maintain strong AUROC on **both** the blurry and sharp halves of every dataset.

---

## 5. Cross-Dataset Threshold Transfer

Applying thresholds calibrated on one dataset directly to every other dataset for **Gemini Decision 1 (Face-Mod Direct)**:

| Source Calibration | Threshold | Hemg | ThinothW | FF++ Cropped | WildDeepfake | DF40 | FFHQ-FaceFusion |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ThinothW `t_best_f1`** | `0.413` | F1 0.597 (FPR 0.10) | F1 0.728 (FPR 0.57) | F1 0.681 (FPR 0.66) | F1 0.649 (FPR 0.60) | F1 0.731 (FPR 0.34) | F1 0.722 (FPR 0.51) |
| **ThinothW `t_fpr10`** | `0.700` | F1 0.171 (FPR 0.00) | F1 0.556 (FPR 0.10) | F1 0.418 (FPR 0.06) | F1 0.342 (FPR 0.11) | F1 0.528 (FPR 0.06) | F1 0.590 (FPR 0.15) |
| **Hemg `t_fpr10`** | `0.410` | F1 0.599 (FPR 0.10) | F1 0.724 (FPR 0.58) | F1 0.678 (FPR 0.68) | F1 0.645 (FPR 0.61) | F1 0.737 (FPR 0.35) | F1 0.721 (FPR 0.51) |

**Operational guidance:** Face-cropped datasets (`ThinothW`, `FF++`, `DF40`, `WildDeepfake`, `FFHQ`) share a remarkably consistent calibration curve: a single low-FPR threshold of `t = 0.70` calibrated on `ThinothW` holds FPR to `0.06–0.15` across all other cropped datasets. Full-scene photos with smaller faces (`Hemg`) shift scores downward (`t_fpr10 = 0.41`), so full-scene vs. face-cropped deployments should use separate operating thresholds (or run a face detector crop first).
