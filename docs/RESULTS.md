# Evaluation results: six decision models on AI-image detection

Everything we measured, on which data, and how to reproduce it. All numbers come from the live
OpenRouter Decisions API (October to December 2026). Positive class = `generated`; precision, recall
and F1 answer "is this image AI-generated?". We report P/R/F1, never accuracy.

| model | id (served snapshot) |
|---|---|
| **TypeSafe Jev 1.14** | `~typesafe/jev-latest` (`typesafe/jev-1.14-20261014`) |
| **Perplexity Decider v1.2** | `perplexity/pplx-decider-v1.2` (`…-20261016`) |
| **Cloudflare Clef** | `cloudflare/clef` |
| **Google Gemini Decision 1** | `google/gemini-decision-1` (`…-20261111`) |
| **Liquid D1 Ultra** | `liquid/d1-ultra` (`…-20261015`) |
| **Microsoft Decision 1.1** | `microsoft/microsoft-decision-1.1` (`…-20261117`) |

OpenAI `openai/gpt-6-luna-decisions` was requested but **not scored**: the API returns
`403 Policy Violation: this user has been blocked for a previous policy violation` for this account.

The same model is reachable directly as `gpt-6-luna` on OpenAI's own Decisions API
(`POST https://api.openai.com/v1/decisions`, `OPENAI_API_KEY`; `--model gpt-6-luna`,
`openai/gpt-6-luna` or `openai-direct/gpt-6-luna`). In December 2026 it was run in Mode 1 on the four
Hugging Face sets (GenImage + CommunityForensics, AI art, face swaps, Defactify), on the same images
as the other models. The three Kaggle sets were not run for it and are marked N/A. Mode 2 was not run.

GPT-6 Luna is high-precision / low-recall, close to Perplexity and Clef: precision 0.989 on
GenImage + CF and 0.996 on Defactify, with recall 0.524 and 0.603 (F1 0.685 and 0.751). On AI art it
reaches F1 0.848, near the best models. On face swaps it called only 3 of 1,000 images generated
(recall 0.004, F1 0.008). Every image got a verdict (0 errors). Median latency per image was 222 ms
(GenImage + CF), 284 ms (AI art), 205 ms (face swaps) and 220 ms (Defactify). Cost per 1,000 images
was $0.066, $0.125, $0.028 and $0.068; the whole Mode 1 run cost $0.755.

Reproduce: `python3 scripts/luna_mode1.py --datasets defactify --target 7522 --out runs/defactify-luna`
(also `tiny-genimage,community-forensics` target 5000, `deepfake-faces` and `real-vs-ai-art` target
1000). It scores the same balanced sample as `scripts/binary_eval.py` and keeps each detect response
(probabilities, latency, cost) in `results.jsonl`.

## TL;DR

1. **Gemini Decision 1 has the best F1 on 5 of 7 datasets**, and it gets there without giving up
   recall. On Kaggle AI-vs-Human it reaches P 0.965 / R 0.994 (F1 0.979, Jev 0.852); on Defactify
   F1 0.941 (Jev 0.891); on GenImage + CommunityForensics 0.912 (Jev 0.832). Jev keeps the lead only
   on the two sets where every model is weak (face swaps, CIFAKE).
2. **Operating points still differ.** Perplexity, Clef and Liquid are high-precision / low-recall
   (precision 0.96 to 0.99 on most sets, recall 0.3 to 0.9). Microsoft sits in the middle (balanced
   recall 0.85 to 0.93, precision 0.71 to 0.98). Jev and Gemini are the high-recall end, and Gemini
   keeps precision above 0.94 on every set except AI art and CIFAKE.
3. **Face swaps and tiny images remain blind spots.** Gemini is the only new model with meaningful
   recall on face swaps (0.278 vs 0.02 to 0.04 for Liquid and Microsoft). At 32×32 px (CIFAKE) no
   model is good; Gemini 0.447 F1, Jev 0.615.
4. **Generator attribution (Mode 2) is far harder, and the answer menu matters.** The best macro-F1 is
   0.43 on datasets with 4 to 10 generator families. On a 2,013-image set covering 14 of the 15
   families (OpenFake+), it falls to 0.12 to 0.22 (Gemini best), and to 0.16 at most once Grok's
   visible watermark is set aside. Offering only the generators a dataset contains changes the score
   by −0.03 to +0.10 depending on the model. Reordering the options changes no ranking. Gemini and
   Microsoft ignore order entirely, and Jev is the most order-sensitive: it changes 12 to 13% of its
   picks, against 5 to 6% on a plain repeat. See [Mode 2](#mode-2-which-generator-made-it).
5. **Data quality matters as much as the model.** One popular HF dataset turned out to be mislabeled
   and one Kaggle dataset was a byte-for-byte copy of an HF one; both were caught by inspection before
   they could distort the conclusions.

## Results (Mode 1, binary generated vs authentic)

`n` = images per set (balanced 50/50 unless noted). Identical images across all six models: same seed,
same targets. Best F1 per row in bold.

<!-- BEGIN mode1-f1 -->
| dataset | n | Jev F1 | Perplexity F1 | Clef F1 | Gemini F1 | Liquid F1 | Microsoft F1 | GPT-6 Luna F1 |
|---|---|---|---|---|---|---|---|---|
| GenImage + CommunityForensics | 1,644 | 0.832 | 0.522 | 0.474 | **0.912** | 0.719 | 0.868 | 0.685 |
| Kaggle AI-vs-Human (stock photos) | 4,000 | 0.852 | 0.569 | 0.607 | **0.979** | 0.910 | 0.857 | N/A |
| tristanzhang32 AI-vs-real (Kaggle) | 1,000 | 0.912 | 0.822 | 0.873 | **0.951** | 0.941 | 0.840 | N/A |
| AI art vs real art (OmAlve) | 868 | 0.812 | 0.849 | 0.856 | **0.862** | 0.849 | 0.795 | 0.848 |
| Face-swap deepfakes (Hemg) | 1,000 | **0.441** | 0.016 | 0.004 | 0.431 | 0.047 | 0.069 | 0.008 |
| CIFAKE, 32x32 px (Kaggle) | 1,000 | **0.615** | 0.028 | 0.020 | 0.447 | 0.024 | 0.043 | N/A |
| Defactify (MS COCO real + 5 generators) | 7,522 | 0.891 | 0.594 | 0.612 | **0.941** | 0.848 | 0.926 | 0.751 |
<!-- END mode1-f1 -->

![Precision, recall and F1 by dataset](charts/prf1-by-dataset-light.png)

![Operating points by dataset](charts/operating-points-light.png)

### Full table

† = a few images never got a verdict (HTTP error after retries) and are excluded, so n is slightly
below the nominal size: Gemini GenImage + CF 1,643 and Kaggle 3,998; Liquid AI art 866. N/A = not run for that model (GPT-6 Luna on the three Kaggle sets). Everywhere
else every image was scored.

<!-- BEGIN mode1-full -->
| dataset | model | precision | recall | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|
| GenImage + CF | TypeSafe Jev | 0.857 | 0.809 | 0.832 | 665 | 111 | 157 | 711 |
|  | Perplexity Decider | 0.993 | 0.354 | 0.522 | 291 | 2 | 531 | 820 |
|  | Cloudflare Clef | 0.981 | 0.313 | 0.474 | 257 | 5 | 565 | 817 |
|  | Gemini Decision 1 † | 0.972 | 0.859 | 0.912 | 705 | 20 | 116 | 802 |
|  | Liquid D1 Ultra | 0.987 | 0.566 | 0.719 | 465 | 6 | 357 | 816 |
|  | Microsoft Decision 1.1 | 0.886 | 0.850 | 0.868 | 699 | 90 | 123 | 732 |
|  | GPT-6 Luna | 0.989 | 0.524 | 0.685 | 431 | 5 | 391 | 817 |
| Kaggle AI-vs-Human | TypeSafe Jev | 0.758 | 0.973 | 0.852 | 1,945 | 622 | 55 | 1,378 |
|  | Perplexity Decider | 0.978 | 0.401 | 0.569 | 802 | 18 | 1,198 | 1,982 |
|  | Cloudflare Clef | 0.975 | 0.440 | 0.607 | 997 | 26 | 1,267 | 2,230 |
|  | Gemini Decision 1 † | 0.965 | 0.994 | 0.979 | 1,986 | 73 | 12 | 1,927 |
|  | Liquid D1 Ultra | 0.974 | 0.854 | 0.910 | 1,708 | 46 | 292 | 1,954 |
|  | Microsoft Decision 1.1 | 0.826 | 0.890 | 0.857 | 1,780 | 374 | 220 | 1,626 |
|  | GPT-6 Luna | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| tristanzhang32 | TypeSafe Jev | 0.857 | 0.974 | 0.912 | 487 | 81 | 13 | 419 |
|  | Perplexity Decider | 0.967 | 0.714 | 0.822 | 357 | 12 | 143 | 488 |
|  | Cloudflare Clef | 0.957 | 0.802 | 0.873 | 401 | 18 | 99 | 482 |
|  | Gemini Decision 1 | 0.943 | 0.960 | 0.951 | 480 | 29 | 20 | 471 |
|  | Liquid D1 Ultra | 0.955 | 0.928 | 0.941 | 464 | 22 | 36 | 478 |
|  | Microsoft Decision 1.1 | 0.763 | 0.934 | 0.840 | 467 | 145 | 33 | 355 |
|  | GPT-6 Luna | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| AI art (OmAlve) | TypeSafe Jev | 0.715 | 0.940 | 0.812 | 408 | 163 | 26 | 271 |
|  | Perplexity Decider | 0.893 | 0.809 | 0.849 | 351 | 42 | 83 | 392 |
|  | Cloudflare Clef | 0.862 | 0.850 | 0.856 | 368 | 59 | 65 | 375 |
|  | Gemini Decision 1 | 0.815 | 0.915 | 0.862 | 397 | 90 | 37 | 344 |
|  | Liquid D1 Ultra † | 0.821 | 0.880 | 0.849 | 380 | 83 | 52 | 351 |
|  | Microsoft Decision 1.1 | 0.713 | 0.899 | 0.795 | 390 | 157 | 44 | 277 |
|  | GPT-6 Luna | 0.841 | 0.855 | 0.848 | 371 | 70 | 63 | 364 |
| Face swaps (Hemg) | TypeSafe Jev | 0.647 | 0.334 | 0.441 | 167 | 91 | 333 | 409 |
|  | Perplexity Decider | 1.000 | 0.008 | 0.016 | 4 | 0 | 496 | 500 |
|  | Cloudflare Clef | 1.000 | 0.002 | 0.004 | 1 | 0 | 499 | 500 |
|  | Gemini Decision 1 | 0.959 | 0.278 | 0.431 | 139 | 6 | 361 | 494 |
|  | Liquid D1 Ultra | 1.000 | 0.024 | 0.047 | 12 | 0 | 488 | 500 |
|  | Microsoft Decision 1.1 | 0.947 | 0.036 | 0.069 | 18 | 1 | 482 | 499 |
|  | GPT-6 Luna | 0.667 | 0.004 | 0.008 | 2 | 1 | 498 | 499 |
| CIFAKE 32x32 | TypeSafe Jev | 0.564 | 0.676 | 0.615 | 338 | 261 | 162 | 239 |
|  | Perplexity Decider | 0.875 | 0.014 | 0.028 | 7 | 1 | 493 | 499 |
|  | Cloudflare Clef | 0.556 | 0.010 | 0.020 | 5 | 4 | 495 | 496 |
|  | Gemini Decision 1 | 0.595 | 0.358 | 0.447 | 179 | 122 | 321 | 378 |
|  | Liquid D1 Ultra | 0.857 | 0.012 | 0.024 | 6 | 1 | 494 | 499 |
|  | Microsoft Decision 1.1 | 0.917 | 0.022 | 0.043 | 11 | 1 | 489 | 499 |
|  | GPT-6 Luna | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Defactify | TypeSafe Jev | 0.926 | 0.858 | 0.891 | 3,227 | 257 | 534 | 3,504 |
|  | Perplexity Decider | 0.968 | 0.429 | 0.594 | 1,612 | 54 | 2,149 | 3,707 |
|  | Cloudflare Clef | 0.996 | 0.442 | 0.612 | 1,661 | 7 | 2,099 | 3,752 |
|  | Gemini Decision 1 | 0.973 | 0.911 | 0.941 | 3,426 | 94 | 335 | 3,667 |
|  | Liquid D1 Ultra | 0.993 | 0.740 | 0.848 | 2,783 | 20 | 978 | 3,741 |
|  | Microsoft Decision 1.1 | 0.982 | 0.877 | 0.926 | 3,299 | 62 | 462 | 3,699 |
|  | GPT-6 Luna | 0.996 | 0.603 | 0.751 | 2,268 | 8 | 1,493 | 3,753 |
<!-- END mode1-full -->

### Findings per dataset

- **tristanzhang32** — the strongest results for most models. Jev P 0.857 / R 0.974 (F1 0.912), near-perfect recall;
  Perplexity keeps its usual profile (precision 0.967, recall 0.714); Gemini reaches F1 0.951. Jev initially rejected 2 of the
  PNGs (HTTP 400 "Invalid image request"); they had 32–37 KB of junk appended after the PNG `IEND`
  marker. `image_prep` now trims PNGs at `IEND` (pixels unchanged, still passthrough), and both then
  classified correctly.
- **CIFAKE** — labels verified correct by eye (FAKE = clean Stable-Diffusion renders of CIFAR-10
  classes, REAL = genuine CIFAR photos), so this is a real limitation, not bad data: at 32×32 px
  no model has enough signal (best F1: Jev 0.615, Gemini 0.447). Perplexity says "authentic" to almost everything (recall 0.014).
- **AI art (OmAlve)** — the one domain where the high-precision models catch up: Perplexity F1 0.849 and Clef 0.856 beat Jev's 0.812; Gemini edges all of them at 0.862.
- **Face swaps (Hemg deepfake)** — all weak (best F1: Jev 0.441, Gemini 0.431; the rest below 0.07); localized face manipulation is a different problem from
  whole-image generation.
- **Kaggle AI-vs-Human / GenImage pool** — Jev well ahead of Perplexity and Clef on F1 (0.852 / 0.832 vs 0.52 to 0.61); Perplexity ahead on precision. Gemini beats Jev on both (F1 0.979 / 0.912).

### GPT-6 Luna ROC curves and thresholds

At the default 0.5 verdict GPT-6 Luna looks weak on F1, but its saved per-image probabilities separate generated from real images well on three of the four sets; it is just conservative. The chart draws the full GPT-6 Luna ROC curve for each Hugging Face set (diamond = its default 0.5 verdict, ring = the threshold with the best F1). The other six models appear only as dots at their default 0.5 operating points, because only their confusion-matrix totals were saved, not per-image probabilities.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/luna-roc-dark.png">
  <img alt="Mode 1 ROC curves for GPT-6 Luna on GenImage + CommunityForensics, AI art, face swaps and Defactify, with the other six models shown as dots at their default 0.5 operating points" src="charts/luna-roc-light.png">
</picture>

| dataset | AUROC | F1 at default 0.5 | best F1 | best-F1 threshold |
|---|---:|---:|---:|---:|
| GenImage + CommunityForensics | 0.916 | 0.685 | 0.874 | 0.01 |
| AI art (OmAlve) | 0.889 | 0.848 | 0.851 | 0.55 |
| Face swaps (Hemg) | 0.567 | 0.008 | 0.405 | 0.01 |
| Defactify | 0.953 | 0.751 | 0.924 | 0.01 |

- **Defactify** (AUROC 0.953): F1 rises from 0.751 at 0.5 to 0.924 at threshold 0.01.
- **GenImage + CommunityForensics** (AUROC 0.916): F1 rises from 0.685 at 0.5 to 0.874 at threshold 0.01.
- **AI art** (AUROC 0.889): already near its best around 0.5 (F1 0.848, vs 0.851 at 0.55).
- **Face swaps** (AUROC 0.567): close to chance at every threshold; the best non-trivial F1 is 0.405 at 0.01.

A threshold here means "generated" when P(generated) is at least that value. The default verdict calls an image generated only when P(generated) is above 0.5. Curve data: [`charts/results-roc-luna.json`](charts/results-roc-luna.json).

**Follow-up: dedicated face-modification detector (`face-mod/`).** Because localized face swaps fail under Mode 1's whole-image prompt, [`face-mod/detect_face_mod.py`](../face-mod/detect_face_mod.py) evaluates dedicated binary face-modification prompts across 6 benchmarks (Hemg, ThinothW, FaceForensics++ Face Cropped, WildDeepfake, DF40 18-method, and FFHQ-FaceFusion; `n = 5,500` total, 0 API errors) and all 7 active decision models. Every model improves macro AUROC and F1@FPR≤10% over baseline: **Gemini Decision 2** leads overall (`0.714` macro AUROC, `0.511` F1@10%, improving argmax F1 on 6/6 datasets), **Microsoft Decision 1.1** leads on DF40 (`0.724` AUROC) and FF++ (`0.686`), **Liquid D1 Ultra** leads on FFHQ F1@10% (`0.481`) and ranks #2 on ThinothW (`0.741`) and WildDeepfake (`0.721`), and **Cloudflare Clef** (`0.659`) and **Perplexity Decider v1.2** (`0.619`) lead on DF40 face-reenactment. See [`face-mod/README.md`](../face-mod/README.md) and [`face-mod/ERROR_ANALYSIS.md`](../face-mod/ERROR_ANALYSIS.md) for full cross-model matrices, visual heatmaps, per-method breakdowns, and TP/FP/FN/TN contact sheets.

Mode 2 (which generator) now has its own section below, covering all six models on every dataset with
generator labels. An earlier 6-class spot check (Jev, n=24) is superseded by it.

Worked examples: on a hand-labeled folder of 25 images (22 AI from Gemini/ChatGPT and others, 3 real
photos), Jev classified **23/25** correctly — all 3 real photos correct, 2 AI images missed.

## Mode 2: which generator made it?

One `choice` question asks which generator family produced the image. It's scored against each dataset's
generator labels. Datasets with generator ground truth: **Defactify** (real, Stable Diffusion 2.1/XL/3,
DALL-E 3, Midjourney; 22,587 images), **Tiny-GenImage** (1,301) and **Community-Forensics** (1,056). Every
image is scored once per model and condition.

### Why we test two answer sets

The production question offers 15 families (`real`, `midjourney`, `stable_diffusion`, `openai`, `flux`,
`google`, `qwen`, `seedream`, `hunyuan`, `kling`, `grok`, `firefly`, `ideogram`, `gan`, `other_diffusion`).
Each dataset only contains 4 to 10 of them. On Defactify, 11 of the 15 options can never be right, yet the
open-set runs pick them on up to 14% of images (table below). Gemini, for example, answered `flux` 2,281
times on a dataset with no FLUX images.

Offering options that aren't in the data can hurt in two separate ways, and we measure each:

1. **Leak at pick time.** Probability lands on an impossible option, which wins the argmax. We remove this
   post hoc: the same open-set answers, with the argmax re-taken over only the dataset's classes, from
   the stored per-option probabilities (*open, re-picked*; no new API calls).
2. **Interference in scoring.** The extra options change how the model scores the real candidates. Only
   a re-run can measure this: the same images, with only the dataset's classes offered (*closed*,
   `eval --options`). The gap between *open, re-picked* and *closed* is this effect.

So each model and dataset has three numbers: **open** (15 options), **open, re-picked**, and **closed**.

**Research context.** We found no controlled study that adds distractors to a fixed question for
decision models. The closest evidence:

- **Song, Zheng, Ma and Zhou (Tencent), "Understanding Jev-Style System One Models: Does Structure Reduce
  Selection Bias?", [arXiv:2610.35826](https://arxiv.org/html/2610.35826v1), Oct 2026.** Jev 1.13/1.14,
  12 Jev reproductions (including `pplx-decider-v1.1-27b`) and six chat LLMs, each question shown in 8
  option orders. Jev's accuracy moves by under 2 points across orders, but *which* questions it gets right
  churns: it loses 25 to 26% of initially correct answers under reordering, against 8 to 9% under plain
  repetition. On LEXam its changed-choice rate rises from 22 to 23% at 4 options to 67 to 75% at 32. The
  authors stress this is observational ("groups contain different questions... and do not isolate the
  effect of adding distractors"), and the churn persists even at 4 options. Their recommendation is to
  track individual correct choices across equivalent presentations, not just aggregate accuracy.
- **Label Space Reduction, [arXiv:2502.08436](https://arxiv.org/html/2502.08436v2) (2025).** For chat
  LLMs on zero-shot classification, pruning the label set to the relevant options raises macro-F1 by 7.0%
  on average (up to 14.2%) for Llama-3.1-70B and 3.3% (up to 11.1%) for Claude 3.5 Sonnet.
- **Distractor design for RLVR, [arXiv:2603.12826](https://arxiv.org/html/2603.12826) (ACL Findings 2026).**
  A mismatch between the option counts seen in training and at test time degrades performance more than
  the option count itself. A plausible mechanism for decision models tuned on short menus.
- **OpenRouter's Jev guide and Decisions API reference** give no guidance on option count or
  irrelevant options. They do warn that "Probabilities differ between models on the same question, so
  pick thresholds again for each model you try."

**What this changes, and what it doesn't.** The closed set is *oracle* knowledge, since a deployed
detector doesn't know which generators it will meet. So **closed** measures attribution ability among
the right candidates, and **open** measures the realistic 15-way question. We report both and don't
replace one with the other. Option order is fixed (the `modes.toml` order) for every model and condition.
Given the order effects above, we also ran a permutation test: see
[Does option order matter?](#does-option-order-matter).

**Ground-truth fix (Dec 2026).** Labels are frozen into each dataset's manifest at fetch time.
Community-Forensics had been fetched before Mode 2 grew to 15 families, so 130 of its 634 generator labels
were stale: 60 DALL-E 3 images labeled `dalle` instead of `openai`, and 35 Imagen 3 and 35 FLUX-dev images
labeled `other_diffusion` instead of `google` and `flux`. `scripts/relabel_manifest.py` re-applies the
current rules (Defactify and Tiny-GenImage were already correct), and `scripts/merge_m2.py` takes truth
from the manifest, not from the copy stored in each result. Earlier Community-Forensics Mode 2 numbers
are superseded.

A second pass fixed three more Community-Forensics generators (207 images). The rules had no `firefly`
or `ideogram` entry, so 63 Firefly 2/3 and 84 Ideogram v1/v2 images fell through to `other_diffusion`.
And 60 `kvikontent_midjourney_v6` images were labeled `midjourney`. That model is an open-weights
latent-diffusion fine-tune that imitates Midjourney's style, so it is now `stable_diffusion`. That leaves
24 real Midjourney images, and the dataset now has 10 classes instead of 8. The open runs were re-scored
from their stored answers, with no new calls. The closed runs were re-run with all 10 classes offered; the
8-option runs are kept as `runs/m2c8-community-forensics-*`. Community-Forensics open-set macro-F1
fell by 0.02 to 0.04 for every model. Closed-set scores moved by −0.04 to +0.01, and Jev was the only
one to rise. The main reason for the drop is that `firefly` is now scored and no model ever names it
(F1 0.00 for all six). Midjourney is also hard now, with just 24 images: models name it 120 to 300
times, and its F1 is about 0.1.

**Metrics.** Per-class precision / recall / F1 and **macro-F1**, the mean F1 over classes present in the
dataset. Accuracy is not reported.

### Results: macro-F1, open vs closed

Best per row in bold. *closed − open* is the total effect of offering only the dataset's classes. All
three conditions are scored on the same images (those with a verdict in both runs). The bracket is a
paired bootstrap 95% CI (1,000 resamples of images), and ✱ marks a change whose CI excludes zero.
Perplexity on Defactify is scored on 20,142 images, because its open-set baseline covered only those.
Everywhere else every image counts except Gemini's 1 to 3 images with no verdict.

<!-- BEGIN mode2-macro -->
| dataset | condition | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| Tiny-GenImage | open (15) | 0.373 | 0.216 | 0.179 | **0.385** | 0.243 | 0.261 |
|  | open, re-picked | 0.381 | 0.237 | 0.214 | **0.420** | 0.261 | 0.264 |
|  | closed (5) | 0.390 | 0.251 | 0.224 | **0.394** | 0.282 | 0.361 |
| | closed − open<br><sub>95% CI</sub> | *+0.017*<br><sub>[-0.004, +0.037]</sub> | *+0.035* ✱<br><sub>[+0.018, +0.055]</sub> | *+0.045* ✱<br><sub>[+0.028, +0.063]</sub> | *+0.009*<br><sub>[-0.020, +0.036]</sub> | *+0.039* ✱<br><sub>[+0.019, +0.059]</sub> | *+0.100* ✱<br><sub>[+0.076, +0.125]</sub> |
| Community-Forensics | open (15) | 0.199 | 0.153 | 0.123 | **0.263** | 0.203 | 0.238 |
|  | open, re-picked | 0.205 | 0.153 | 0.123 | **0.263** | 0.202 | 0.238 |
|  | closed (10) | 0.196 | 0.148 | 0.120 | **0.268** | 0.207 | 0.252 |
| | closed − open<br><sub>95% CI</sub> | *-0.003*<br><sub>[-0.016, +0.010]</sub> | *-0.005*<br><sub>[-0.021, +0.009]</sub> | *-0.003*<br><sub>[-0.011, +0.005]</sub> | *+0.005*<br><sub>[-0.009, +0.018]</sub> | *+0.004*<br><sub>[-0.009, +0.018]</sub> | *+0.014*<br><sub>[-0.004, +0.032]</sub> |
| Defactify | open (15) | **0.389** | 0.268 | 0.220 | 0.344 | 0.220 | 0.181 |
|  | open, re-picked | **0.397** | 0.260 | 0.221 | 0.343 | 0.220 | 0.209 |
|  | closed (4) | 0.413 | 0.248 | 0.194 | **0.430** | 0.268 | 0.232 |
| | closed − open<br><sub>95% CI</sub> | *+0.024* ✱<br><sub>[+0.019, +0.027]</sub> | *-0.020* ✱<br><sub>[-0.023, -0.015]</sub> | *-0.026* ✱<br><sub>[-0.030, -0.022]</sub> | *+0.086* ✱<br><sub>[+0.081, +0.092]</sub> | *+0.048* ✱<br><sub>[+0.044, +0.053]</sub> | *+0.051* ✱<br><sub>[+0.047, +0.054]</sub> |
| OpenFake+ (14 of 15) | open (15) | 0.182 | 0.147 | 0.121 | **0.216** | 0.188 | 0.169 |
|  | open, re-picked | 0.181 | 0.147 | 0.121 | **0.216** | 0.187 | 0.169 |
<!-- END mode2-macro -->

Share of open-set answers that named a family the dataset doesn't contain:

<!-- BEGIN mode2-leak -->
| dataset | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|
| Tiny-GenImage | 3.9% | 4.4% | 6.5% | 7.2% | 2.0% | 0.6% |
| Community-Forensics | 0.0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% |
| Defactify | 4.4% | 7.5% | 0.9% | 13.9% | 11.8% | 7.4% |
| OpenFake+ (14 of 15) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
<!-- END mode2-leak -->

### What the open/closed comparison shows

1. **Impossible options do change the answers, but by model and by dataset.** On Defactify (11 of 15
   options impossible) all six changes are outside the noise. Four models improve with the short menu:
   Gemini +0.086, Microsoft +0.051, Liquid +0.048 and Jev +0.024. Two get worse: Perplexity −0.020 and
   Clef −0.026. On Tiny-GenImage (10 impossible) four of six improve, and Jev and Gemini move within
   the noise. On Community-Forensics (10 real classes, so only 5 impossible) nothing moves. The
   largest change is Microsoft's +0.014, and its CI includes zero. That fits "more impossible options,
   bigger effect," but three datasets can't separate menu length from what's in each dataset. Under
   the earlier, wrong labels Jev seemed to drop 0.030 here. That came from the 8-option menu, which
   left out `ideogram` and `firefly` although the dataset contains both. It also explains the old 2–7%
   "impossible" open-set picks on this dataset: most of them were `ideogram` picks, and those were
   correct. The share is now 0.1% or less.
2. **Two different failure modes, as the research predicts.** For Jev and Gemini the free re-pick
   recovers as much as the closed re-run, or more (Gemini on Tiny-GenImage: re-picked 0.420, closed
   0.394). Their extra options cost something only at the final pick, and that can be undone after
   the fact. Microsoft is the opposite case. It almost never picks an impossible option (0.6% on
   Tiny-GenImage), so re-picking changes nothing (0.261 to 0.264), yet the closed run reaches 0.361.
   With the short menu it names `stable_diffusion` 127 times instead of 12 (F1 0.07 to 0.49) and stops
   over-calling `real` (908 picks instead of 1,069, for 400 real images). The extra options were
   changing how it scored the real candidates. This is the interference effect, in its clearest form.
3. **Gemini on Defactify, the largest gain, is partly an oracle hint.** With 15 options Gemini named
   `flux` 2,295 times and `ideogram` 761 times on a dataset that has neither. Re-picking moves most of
   those to `midjourney`, which doesn't help (0.343). The closed run moves them to `stable_diffusion`
   instead (4,482 picks instead of 1,344, F1 0.18 to 0.49), which is right: Defactify's Stable
   Diffusion class includes SD 3, which looks a lot like FLUX. Telling the model "no FLUX here" is
   exactly the knowledge a deployed detector doesn't have.
4. **A shorter menu isn't always better.** Clef on Defactify turns more conservative when the set is
   closed. It answers `real` for 16,073 images instead of 13,497, and `midjourney` F1 falls from 0.28
   to 0.20. Perplexity loses on `openai` (F1 0.39 to 0.29). Changing the menu reshapes the whole distribution, not
   just the impossible options' share, and the direction differs from one model to the next.
5. **Rankings hold, and attribution stays hard.** Gemini is the best or close to the best in every
   condition. Jev leads open-set Defactify, and Gemini passes it when closed. No model goes above
   0.43 macro-F1 in any condition.

**What we'd do in production.** Keep the 15-way question, since a detector can't know which
generators it will face, and keep the menu no longer than it needs to be. Treat any change to the
option list as something to re-validate per model, because the same change helped Microsoft by 0.10
and hurt Clef by 0.03. When a deployment really does know its candidate set, re-picking among the
allowed options is free and works well for Jev and Gemini. For Microsoft and Liquid, the restricted
set has to go into the question itself (`--options`), which means a re-run.

### One set with almost every generator: OpenFake+

The three datasets above each contain 4 to 10 of the 15 families. To score the 15-way question on data
where nearly every option *can* be right, we built `all15`: 2,013 images covering 14 of the 15
families, 150 per family, spread evenly across the generators inside each.

- **[OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) v2.1** (`core/validation` and
  `core/test`; politically themed content) supplies 12 families, for example: `openai` = 30 each of
  gpt-image-1, gpt-image-1.5, gpt-image-2, DALL-E 3 and Sora 2. `google` = Imagen 3, Imagen 4,
  Nano Banana 2 and Nano Banana Pro. `flux` = 11 FLUX variants (FLUX.1, FLUX.2, Klein, Chroma, LoRAs).
  `stable_diffusion` = 28 SD bases and community fine-tunes. `qwen` = Qwen-Image and Z-Image (Alibaba
  Tongyi). `kling` = Kolors (our `kling` option names it). Real photos come from DOCCI, ImageNet, LAION
  and Pexels.
- **Firefly**: all 63 Firefly 2/3 images from Community-Forensics. OpenFake has none.
- **GAN**: 90 BigGAN (Tiny-GenImage) and 60 DF-GAN (Community-Forensics) images.
- **Not covered: `hunyuan`.** OpenFake only has Hunyuan *video* frames, and we left video frames out.
  It is the one option that can never be right here, and no model picked it.
- **Left out rather than guessed:** a random-weights test model (`tiny-random-sana`) and
  codename entries whose maker we couldn't verify (`aurora`, `halfmoon`, `frames`, `lumina`,
  `mystic`, `anima`).

OpenFake's generator labels are assigned by its pipeline, not checked by hand, according to its card.

| | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|
| macro-F1, 14 families | 0.182 | 0.147 | 0.121 | **0.216** | 0.188 | 0.169 |
| macro-F1 without `grok` | 0.124 | 0.090 | 0.066 | **0.158** | 0.129 | 0.110 |
| generated images answered `real` (of 1,863) | 341 | 657 | 588 | 362 | 547 | 627 |

**What it shows.**

1. **With every family in play, attribution mostly collapses.** Macro-F1 is 0.12 to 0.22, about half
   of the best scores on the 4- to 10-class datasets. The same ranking holds: Gemini first, Clef last.
2. **`grok` is solved by a watermark, not by attribution.** All 150 Grok 2 images carry a visible
   "Grok" logo in the bottom-right corner, and every model scores F1 0.84 to 0.97 on them. Without
   `grok`, macro-F1 drops to 0.07 to 0.16. Treat the Grok number as a watermark-reading test.
3. **Two answers absorb almost everything.** Every model names `midjourney` for 544 to 807 of the
   2,013 images (150 are Midjourney), and `real` for 482 to 804. Recall on `real` is 0.94 to 1.00, but
   precision is only 0.18 to 0.29, because 341 to 657 generated images are called real.
4. **Six families are effectively never recognized.** Every model has F1 ≤ 0.09 on `qwen`, `kling`,
   `seedream`, `firefly`, `google` and `other_diffusion`. This includes Gemini on Google's own Imagen and Nano
   Banana images (F1 0.09). GAN images are the exception: Gemini 0.68, Liquid 0.66, Microsoft 0.55,
   Jev 0.52.
5. **This set doesn't test the menu effect.** Only `hunyuan` is impossible, and no model ever picked
   it, so re-picking changes nothing (≤ 0.001) and there is no closed run.

Per-class P/R/F1 for every model is in the *OpenFake+ (14 of 15)* table below.

### Does option order matter?

Every run above offers the 15 options in one fixed order (`modes.toml`). Song et al. (above) found that
Jev keeps its aggregate score under reordering but changes *which* questions it gets right. So we asked
the open 15-way question again on Tiny-GenImage (1,301 images) and OpenFake+ (2,013) in two ways:

- **retest:** the same fixed order, asked a second time. Any change is the model's own run-to-run noise.
- **shuffled ×3:** a different random order for every image (`eval --shuffle-options <seed>`, seeds 1 to
  3). The order is derived from the seed and the image id, and saved in each result row.

Disagreement beyond the retest level is the effect of order. *Correct answers lost* is Song et al.'s
metric: of the images the fixed order got right, the share a re-ask gets wrong. The CI is a paired
bootstrap over images, and ✱ marks a CI that excludes zero.

<!-- BEGIN perm-summary -->
| dataset | model | n | fixed | retest | shuffled ×3 | shuffled − fixed<br><sub>95% CI</sub> | pick changed vs fixed<br><sub>retest / shuffled</sub> | correct answers lost<br><sub>retest / shuffled</sub> |
|---|---|---|---|---|---|---|---|---|
| Tiny-GenImage | Jev | 1,301 | 0.373 | 0.380 | 0.358 / 0.351 / 0.356 | *-0.018* ✱<br><sub>[-0.032, -0.002]</sub> | 6% / 12% | 2% / 7% |
| Tiny-GenImage | Perplexity | 1,301 | 0.216 | 0.216 | 0.213 / 0.196 / 0.203 | *-0.012*<br><sub>[-0.025, +0.002]</sub> | 0% / 5% | 0% / 3% |
| Tiny-GenImage | Clef | 1,301 | 0.179 | 0.181 | 0.181 / 0.179 / 0.182 | *+0.002*<br><sub>[-0.007, +0.010]</sub> | 2% / 2% | 0% / 0% |
| Tiny-GenImage | Gemini | 1,300 | 0.385 | 0.385 | 0.385 / 0.385 / 0.385 | *+0.000*<br><sub>[-0.000, +0.000]</sub> | 0% / 0% | 0% / 0% |
| Tiny-GenImage | Liquid | 1,301 | 0.243 | 0.244 | 0.253 / 0.254 / 0.246 | *+0.008*<br><sub>[-0.005, +0.022]</sub> | 7% / 11% | 2% / 3% |
| Tiny-GenImage | Microsoft | 1,301 | 0.261 | 0.261 | 0.261 / 0.261 / 0.261 | *+0.000*<br><sub>[-0.000, +0.000]</sub> | 0% / 0% | 0% / 0% |
| OpenFake+ | Jev | 2,013 | 0.182 | 0.184 | 0.180 / 0.173 / 0.171 | *-0.007* ✱<br><sub>[-0.014, -0.001]</sub> | 5% / 13% | 3% / 10% |
| OpenFake+ | Perplexity | 2,013 | 0.147 | 0.147 | 0.150 / 0.159 / 0.145 | *+0.004*<br><sub>[-0.003, +0.011]</sub> | 0% / 9% | 0% / 5% |
| OpenFake+ | Clef | 2,011 | 0.121 | 0.119 | 0.123 / 0.121 / 0.122 | *+0.001*<br><sub>[-0.002, +0.004]</sub> | 5% / 5% | 4% / 3% |
| OpenFake+ | Gemini | 2,013 | 0.216 | 0.216 | 0.216 / 0.216 / 0.216 | *+0.000*<br><sub>[-0.000, +0.000]</sub> | 0% / 0% | 0% / 0% |
| OpenFake+ | Liquid | 2,006 | 0.188 | 0.188 | 0.184 / 0.187 / 0.189 | *-0.001*<br><sub>[-0.007, +0.005]</sub> | 0% / 14% | 0% / 6% |
| OpenFake+ | Microsoft | 2,013 | 0.169 | 0.169 | 0.169 / 0.169 / 0.169 | *+0.000*<br><sub>[-0.000, +0.000]</sub> | 0% / 0% | 0% / 0% |
<!-- END perm-summary -->

![Share of Mode 2 answers that change on a repeat vs under a shuffled option order](charts/order-sensitivity-light.png)

![Mode 2 macro-F1 with the fixed order vs three shuffled orders](charts/order-macro-f1-light.png)

With a random order per image, a model that ignores position picks each of the 15 slots equally often
(6.7% per slot, 33% per third). The χ² test checks the pick-position histogram against that uniform
expectation:

<!-- BEGIN perm-position -->
| dataset | model | slot 1 | slots 1–5 | slots 11–15 | χ² p |
|---|---|---|---|---|---|
| Tiny-GenImage | Jev | 8% | 36% | 33% | 0.008 |
| Tiny-GenImage | Perplexity | 7% | 34% | 32% | 0.666 |
| Tiny-GenImage | Clef | 6% | 34% | 34% | 0.211 |
| Tiny-GenImage | Gemini | 6% | 35% | 34% | 0.250 |
| Tiny-GenImage | Liquid | 7% | 35% | 32% | 0.036 |
| Tiny-GenImage | Microsoft | 6% | 34% | 33% | 0.478 |
| OpenFake+ | Jev | 7% | 34% | 34% | <0.001 |
| OpenFake+ | Perplexity | 7% | 34% | 32% | 0.051 |
| OpenFake+ | Clef | 6% | 33% | 34% | 0.599 |
| OpenFake+ | Gemini | 6% | 33% | 34% | 0.498 |
| OpenFake+ | Liquid | 6% | 33% | 33% | 0.010 |
| OpenFake+ | Microsoft | 6% | 34% | 33% | 0.089 |
<!-- END perm-position -->

1. **Gemini and Microsoft ignore option order completely.** Every shuffled run returns the same
   probabilities as the fixed run, to the last digit, for every image. The retest does too, so both are
   deterministic. The repeats were billed in full and took normal time, so this isn't a response
   cache. These two models seem to score each option on its own, or to canonicalize the menu before
   scoring. We can't tell which from outside.
2. **Clef is order-blind within its noise.** It changes 2 to 5% of picks under reordering, and the
   same 2 to 5% on a plain repeat.
3. **Jev is order-sensitive, as Song et al. reported, but less.** Reordering changes 12 to 13% of its
   picks, against 5 to 6% on a repeat. It loses 7 to 10% of its correct answers, against 2 to 3% on a
   repeat. Song et al. measured 25 to 26% against 8 to 9%. Its macro-F1 is slightly lower with shuffled
   orders (−0.018 on Tiny-GenImage, −0.007 on OpenFake+, both ✱). So the fixed order we used is, if
   anything, a little kind to Jev. Jev is also the only model whose pick position isn't uniform after
   correcting for 12 tests (Bonferroni, p < 0.004), and only on OpenFake+ (p < 0.001; Tiny-GenImage
   p = 0.008). There's no simple first-slot or last-slot preference, though: slot shares range from
   5.7% to 7.8%, against 6.7% expected.
4. **Perplexity and Liquid move their picks but not their score.** Reordering changes 5 to 9%
   (Perplexity) and 11 to 14% (Liquid) of picks, far above their repeat noise (0% and 0 to 7%), yet
   macro-F1 stays within noise. Wrong answers get swapped for other wrong answers. Liquid's position
   p-values (0.04, 0.01) don't survive the correction, and show no first-slot preference.
5. **No ranking changes.** Every model keeps its place on both datasets under every order. The
   largest average macro-F1 change is 0.018, and the largest for a single order is 0.020. So the
   fixed-order Mode 2 results above hold. Single-image attributions are less stable: reordering changes
   the answer for 5 to 14% of images with Jev, Perplexity and Liquid. Averaging over several orders
   would steady them, at the cost of extra calls.

### Per-class results

<!-- BEGIN mode2-classes -->
#### Tiny-GenImage: closed (dataset classes only)

Each cell is precision / recall / F1.

| class | support | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| gan | 126 | 0.31 / 0.40 / 0.35 | 0.67 / 0.11 / 0.19 | 0.27 / 0.05 / 0.08 | 0.54 / 0.21 / 0.30 | 0.23 / 0.54 / 0.33 | 0.20 / 0.36 / 0.26 |
| midjourney | 113 | 0.57 / 0.43 / 0.49 | 0.72 / 0.27 / 0.40 | 0.64 / 0.33 / 0.43 | 0.96 / 0.22 / 0.36 | 0.94 / 0.29 / 0.45 | 0.87 / 0.30 / 0.45 |
| other_diffusion | 399 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.20 / 0.00 / 0.01 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| real | 400 | 0.51 / 0.97 / 0.67 | 0.34 / 0.99 / 0.51 | 0.34 / 1.00 / 0.51 | 0.57 / 0.99 / 0.72 | 0.41 / 0.99 / 0.58 | 0.44 / 0.99 / 0.61 |
| stable_diffusion | 263 | 0.42 / 0.46 / 0.44 | 0.35 / 0.10 / 0.16 | 0.35 / 0.06 / 0.10 | 0.44 / 0.87 / 0.58 | 0.73 / 0.03 / 0.06 | 0.75 / 0.36 / 0.49 |
| **macro-F1** | | **0.390** | **0.251** | **0.224** | **0.394** | **0.282** | **0.361** |

Images with no verdict (excluded): Gemini 1.

#### Community-Forensics: closed (dataset classes only)

Each cell is precision / recall / F1.

| class | support | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| firefly | 63 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| flux | 35 | 0.08 / 0.06 / 0.07 | 0.09 / 0.23 / 0.13 | 0.00 / 0.00 / 0.00 | 0.09 / 0.17 / 0.12 | 0.15 / 0.49 / 0.23 | 0.00 / 0.00 / 0.00 |
| gan | 60 | 0.90 / 0.28 / 0.43 | 1.00 / 0.13 / 0.23 | 0.80 / 0.07 / 0.12 | 0.82 / 0.77 / 0.79 | 0.63 / 0.75 / 0.69 | 0.74 / 0.85 / 0.79 |
| google | 35 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| ideogram | 84 | 0.21 / 0.19 / 0.20 | 0.25 / 0.10 / 0.14 | 0.25 / 0.07 / 0.11 | 0.36 / 0.20 / 0.26 | 0.39 / 0.08 / 0.14 | 0.34 / 0.19 / 0.24 |
| midjourney | 24 | 0.05 / 0.54 / 0.09 | 0.06 / 0.38 / 0.10 | 0.05 / 0.58 / 0.09 | 0.05 / 0.58 / 0.10 | 0.05 / 0.25 / 0.08 | 0.06 / 0.46 / 0.11 |
| openai | 60 | 0.14 / 0.08 / 0.10 | 0.23 / 0.08 / 0.12 | 0.10 / 0.15 / 0.12 | 0.22 / 0.17 / 0.19 | 0.14 / 0.08 / 0.10 | 0.22 / 0.43 / 0.29 |
| other_diffusion | 110 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.33 / 0.04 / 0.07 | 0.00 / 0.00 / 0.00 | 0.50 / 0.04 / 0.07 |
| real | 422 | 0.74 / 0.86 / 0.80 | 0.59 / 0.99 / 0.74 | 0.64 / 0.94 / 0.76 | 0.82 / 0.99 / 0.90 | 0.62 / 0.99 / 0.77 | 0.69 / 0.98 / 0.81 |
| stable_diffusion | 163 | 0.28 / 0.26 / 0.27 | 0.06 / 0.01 / 0.02 | 0.00 / 0.00 / 0.00 | 0.50 / 0.18 / 0.26 | 0.30 / 0.04 / 0.07 | 0.57 / 0.13 / 0.21 |
| **macro-F1** | | **0.196** | **0.148** | **0.120** | **0.268** | **0.207** | **0.252** |

Images with no verdict (excluded): Gemini 1.

#### Defactify: closed (dataset classes only)

Each cell is precision / recall / F1.

| class | support | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| midjourney | 3,797 | 0.27 / 0.34 / 0.30 | 0.18 / 0.20 / 0.19 | 0.20 / 0.19 / 0.20 | 0.25 / 0.27 / 0.26 | 0.19 / 0.14 / 0.16 | 0.17 / 0.22 / 0.19 |
| openai | 3,692 | 0.24 / 0.27 / 0.25 | 0.39 / 0.24 / 0.29 | 0.19 / 0.12 / 0.15 | 0.41 / 0.44 / 0.43 | 0.18 / 0.22 / 0.19 | 0.10 / 0.15 / 0.12 |
| real | 3,761 | 0.44 / 0.97 / 0.61 | 0.25 / 1.00 / 0.40 | 0.23 / 1.00 / 0.38 | 0.37 / 1.00 / 0.54 | 0.31 / 1.00 / 0.47 | 0.33 / 1.00 / 0.50 |
| stable_diffusion | 11,337 | 0.76 / 0.36 / 0.49 | 0.65 / 0.06 / 0.11 | 0.76 / 0.03 / 0.06 | 0.86 / 0.34 / 0.49 | 0.56 / 0.15 / 0.24 | 0.82 / 0.06 / 0.11 |
| **macro-F1** | | **0.413** | **0.248** | **0.194** | **0.430** | **0.268** | **0.232** |

Images with no verdict (excluded): Gemini 3.

#### Tiny-GenImage: open (15 options)

Each cell is precision / recall / F1.

| class | support | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| gan | 126 | 0.33 / 0.38 / 0.36 | 0.73 / 0.09 / 0.16 | 0.57 / 0.03 / 0.06 | 0.37 / 0.38 / 0.38 | 0.28 / 0.42 / 0.33 | 0.26 / 0.21 / 0.23 |
| midjourney | 113 | 0.65 / 0.33 / 0.43 | 0.66 / 0.17 / 0.27 | 0.41 / 0.25 / 0.31 | 0.56 / 0.30 / 0.39 | 0.88 / 0.20 / 0.32 | 0.86 / 0.28 / 0.43 |
| other_diffusion | 399 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.09 / 0.01 / 0.03 |
| real | 400 | 0.46 / 0.97 / 0.63 | 0.34 / 0.99 / 0.51 | 0.34 / 0.98 / 0.51 | 0.47 / 1.00 / 0.64 | 0.38 / 1.00 / 0.55 | 0.37 / 1.00 / 0.54 |
| stable_diffusion | 263 | 0.51 / 0.40 / 0.45 | 0.47 / 0.08 / 0.14 | 0.67 / 0.01 / 0.01 | 0.67 / 0.42 / 0.52 | 0.50 / 0.01 / 0.01 | 0.83 / 0.04 / 0.07 |
| **macro-F1** | | **0.373** | **0.216** | **0.179** | **0.385** | **0.243** | **0.261** |

Images with no verdict (excluded): Gemini 1.

#### Community-Forensics: open (15 options)

Each cell is precision / recall / F1.

| class | support | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| firefly | 63 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| flux | 35 | 0.04 / 0.03 / 0.03 | 0.10 / 0.26 / 0.14 | 0.00 / 0.00 / 0.00 | 0.09 / 0.23 / 0.13 | 0.14 / 0.43 / 0.22 | 0.00 / 0.00 / 0.00 |
| gan | 60 | 0.83 / 0.33 / 0.48 | 1.00 / 0.08 / 0.15 | 0.71 / 0.08 / 0.15 | 0.82 / 0.78 / 0.80 | 0.76 / 0.67 / 0.71 | 0.83 / 0.75 / 0.79 |
| google | 35 | 0.00 / 0.00 / 0.00 | 1.00 / 0.03 / 0.06 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| ideogram | 84 | 0.22 / 0.19 / 0.20 | 0.27 / 0.08 / 0.13 | 0.19 / 0.08 / 0.12 | 0.32 / 0.22 / 0.26 | 0.22 / 0.05 / 0.08 | 0.35 / 0.19 / 0.25 |
| midjourney | 24 | 0.05 / 0.46 / 0.08 | 0.06 / 0.38 / 0.10 | 0.05 / 0.54 / 0.09 | 0.05 / 0.50 / 0.09 | 0.05 / 0.29 / 0.09 | 0.05 / 0.50 / 0.09 |
| openai | 60 | 0.17 / 0.12 / 0.14 | 0.28 / 0.15 / 0.20 | 0.10 / 0.17 / 0.13 | 0.29 / 0.15 / 0.20 | 0.16 / 0.13 / 0.15 | 0.26 / 0.17 / 0.20 |
| other_diffusion | 110 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.33 / 0.01 / 0.02 | 0.00 / 0.00 / 0.00 | 0.35 / 0.15 / 0.21 |
| real | 422 | 0.73 / 0.88 / 0.80 | 0.59 / 0.99 / 0.74 | 0.62 / 0.93 / 0.75 | 0.80 / 0.99 / 0.88 | 0.61 / 1.00 / 0.76 | 0.67 / 0.98 / 0.79 |
| stable_diffusion | 163 | 0.28 / 0.24 / 0.26 | 0.06 / 0.01 / 0.02 | 0.00 / 0.00 / 0.00 | 0.54 / 0.17 / 0.25 | 0.43 / 0.02 / 0.04 | 0.44 / 0.03 / 0.05 |
| **macro-F1** | | **0.199** | **0.153** | **0.123** | **0.263** | **0.203** | **0.238** |

Images with no verdict (excluded): Gemini 1.

#### Defactify: open (15 options)

Each cell is precision / recall / F1.

| class | support | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| midjourney | 3,797 | 0.27 / 0.33 / 0.30 | 0.21 / 0.20 / 0.20 | 0.23 / 0.36 / 0.28 | 0.25 / 0.40 / 0.31 | 0.19 / 0.17 / 0.18 | 0.15 / 0.18 / 0.16 |
| openai | 3,692 | 0.32 / 0.14 / 0.20 | 0.59 / 0.29 / 0.39 | 0.17 / 0.13 / 0.15 | 0.45 / 0.26 / 0.33 | 0.22 / 0.17 / 0.19 | 0.19 / 0.09 / 0.12 |
| real | 3,761 | 0.39 / 0.98 / 0.56 | 0.25 / 1.00 / 0.41 | 0.28 / 1.00 / 0.43 | 0.38 / 1.00 / 0.55 | 0.29 / 1.00 / 0.44 | 0.26 / 1.00 / 0.41 |
| stable_diffusion | 11,337 | 0.74 / 0.38 / 0.51 | 0.60 / 0.04 / 0.07 | 0.75 / 0.01 / 0.01 | 0.87 / 0.10 / 0.18 | 0.65 / 0.03 / 0.06 | 0.92 / 0.01 / 0.03 |
| **macro-F1** | | **0.389** | **0.268** | **0.220** | **0.344** | **0.220** | **0.181** |

Images with no verdict (excluded): Gemini 3.

#### OpenFake+ (14 of 15): open (15 options)

Each cell is precision / recall / F1.

| class | support | Jev | Perplexity | Clef | Gemini | Liquid | Microsoft |
|---|---|---|---|---|---|---|---|
| firefly | 63 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| flux | 150 | 0.05 / 0.03 / 0.04 | 0.08 / 0.11 / 0.09 | 0.00 / 0.00 / 0.00 | 0.08 / 0.11 / 0.09 | 0.07 / 0.15 / 0.10 | 0.00 / 0.00 / 0.00 |
| gan | 150 | 0.88 / 0.37 / 0.52 | 1.00 / 0.09 / 0.16 | 0.46 / 0.03 / 0.06 | 0.92 / 0.53 / 0.68 | 0.77 / 0.58 / 0.66 | 0.90 / 0.40 / 0.55 |
| google | 150 | 0.00 / 0.00 / 0.00 | 0.14 / 0.01 / 0.01 | 0.00 / 0.00 / 0.00 | 1.00 / 0.05 / 0.09 | 0.50 / 0.02 / 0.04 | 0.00 / 0.00 / 0.00 |
| grok | 150 | 1.00 / 0.87 / 0.93 | 1.00 / 0.81 / 0.89 | 1.00 / 0.72 / 0.84 | 1.00 / 0.93 / 0.97 | 1.00 / 0.90 / 0.95 | 1.00 / 0.88 / 0.94 |
| ideogram | 150 | 0.09 / 0.12 / 0.10 | 0.10 / 0.07 / 0.08 | 0.10 / 0.08 / 0.09 | 0.09 / 0.13 / 0.11 | 0.05 / 0.01 / 0.02 | 0.11 / 0.10 / 0.10 |
| kling | 150 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| midjourney | 150 | 0.14 / 0.69 / 0.23 | 0.13 / 0.53 / 0.20 | 0.12 / 0.65 / 0.20 | 0.14 / 0.63 / 0.22 | 0.14 / 0.53 / 0.23 | 0.14 / 0.71 / 0.23 |
| openai | 150 | 0.15 / 0.11 / 0.13 | 0.27 / 0.10 / 0.15 | 0.11 / 0.15 / 0.13 | 0.27 / 0.12 / 0.17 | 0.11 / 0.06 / 0.08 | 0.16 / 0.09 / 0.12 |
| other_diffusion | 150 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.31 / 0.03 / 0.06 | 0.10 / 0.02 / 0.03 |
| qwen | 150 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| real | 150 | 0.29 / 0.94 / 0.45 | 0.18 / 0.98 / 0.31 | 0.20 / 0.97 / 0.33 | 0.29 / 1.00 / 0.45 | 0.21 / 1.00 / 0.35 | 0.19 / 0.97 / 0.32 |
| seedream | 150 | 0.00 / 0.00 / 0.00 | 0.33 / 0.01 / 0.03 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.25 / 0.01 / 0.01 | 0.00 / 0.00 / 0.00 |
| stable_diffusion | 150 | 0.14 / 0.16 / 0.15 | 0.22 / 0.10 / 0.14 | 0.21 / 0.03 / 0.05 | 0.40 / 0.18 / 0.25 | 0.25 / 0.09 / 0.13 | 0.38 / 0.04 / 0.07 |
| **macro-F1** | | **0.182** | **0.147** | **0.121** | **0.216** | **0.188** | **0.169** |

Images with no verdict (excluded): Clef 2, Liquid 7.

<!-- END mode2-classes -->

### Confusion matrices

<!-- BEGIN mode2-confusion -->
<details><summary>Tiny-GenImage, TypeSafe Jev, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | gan | midjourney | openai | ideogram | flux |
|---|---|---|---|---|---|---|---|
| real | 390 | 5 | 0 | 1 | 1 | 3 | 0 |
| other_diffusion | 216 | 66 | 94 | 1 | 20 | 2 | 0 |
| stable_diffusion | 126 | 105 | 2 | 18 | 5 | 7 | 0 |
| gan | 71 | 7 | 48 | 0 | 0 | 0 | 0 |
| midjourney | 40 | 23 | 0 | 37 | 10 | 1 | 2 |

</details>

<details><summary>Tiny-GenImage, TypeSafe Jev, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | gan | midjourney |
|---|---|---|---|---|
| real | 389 | 8 | 0 | 3 |
| other_diffusion | 170 | 119 | 109 | 1 |
| stable_diffusion | 107 | 122 | 1 | 33 |
| gan | 62 | 14 | 50 | 0 |
| midjourney | 36 | 26 | 2 | 49 |

</details>

<details><summary>Tiny-GenImage, Perplexity Decider, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | openai | midjourney | flux | gan | ideogram |
|---|---|---|---|---|---|---|---|
| real | 398 | 0 | 1 | 1 | 0 | 0 | 0 |
| other_diffusion | 356 | 22 | 16 | 1 | 0 | 4 | 0 |
| stable_diffusion | 220 | 22 | 6 | 8 | 6 | 0 | 1 |
| gan | 110 | 3 | 2 | 0 | 0 | 11 | 0 |
| midjourney | 69 | 0 | 11 | 19 | 14 | 0 | 0 |

</details>

<details><summary>Tiny-GenImage, Perplexity Decider, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | midjourney | gan | other_diffusion |
|---|---|---|---|---|---|
| real | 398 | 1 | 1 | 0 | 0 |
| other_diffusion | 349 | 44 | 0 | 6 | 0 |
| stable_diffusion | 223 | 27 | 11 | 1 | 1 |
| gan | 109 | 3 | 0 | 14 | 0 |
| midjourney | 75 | 3 | 31 | 0 | 4 |

</details>

<details><summary>Tiny-GenImage, Cloudflare Clef, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | openai | midjourney | gan | ideogram | stable_diffusion |
|---|---|---|---|---|---|---|
| real | 393 | 1 | 4 | 0 | 2 | 0 |
| other_diffusion | 366 | 25 | 3 | 3 | 2 | 0 |
| stable_diffusion | 203 | 21 | 34 | 0 | 3 | 2 |
| gan | 117 | 4 | 0 | 4 | 0 | 1 |
| midjourney | 59 | 26 | 28 | 0 | 0 | 0 |

</details>

<details><summary>Tiny-GenImage, Cloudflare Clef, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | stable_diffusion | gan |
|---|---|---|---|---|
| real | 399 | 1 | 0 | 0 |
| other_diffusion | 375 | 1 | 17 | 6 |
| stable_diffusion | 223 | 19 | 15 | 6 |
| gan | 118 | 0 | 2 | 6 |
| midjourney | 63 | 37 | 9 | 4 |

</details>

<details><summary>Tiny-GenImage, Gemini Decision 1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | gan | midjourney | flux | openai | ideogram | grok |
|---|---|---|---|---|---|---|---|---|
| real | 399 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| other_diffusion | 267 | 49 | 67 | 5 | 0 | 9 | 2 | 0 |
| stable_diffusion | 65 | 111 | 14 | 21 | 27 | 18 | 5 | 1 |
| gan | 72 | 5 | 48 | 1 | 0 | 0 | 0 | 0 |
| midjourney | 47 | 1 | 0 | 34 | 21 | 9 | 1 | 0 |

</details>

<details><summary>Tiny-GenImage, Gemini Decision 1, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | gan | midjourney | other_diffusion |
|---|---|---|---|---|---|
| real | 397 | 3 | 0 | 0 | 0 |
| other_diffusion | 185 | 191 | 22 | 0 | 1 |
| stable_diffusion | 29 | 229 | 0 | 1 | 3 |
| gan | 47 | 53 | 26 | 0 | 0 |
| midjourney | 40 | 47 | 0 | 25 | 1 |

</details>

<details><summary>Tiny-GenImage, Liquid D1 Ultra, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | gan | midjourney | openai | flux | stable_diffusion |
|---|---|---|---|---|---|---|
| real | 399 | 1 | 0 | 0 | 0 | 0 |
| other_diffusion | 317 | 80 | 0 | 0 | 0 | 2 |
| stable_diffusion | 191 | 58 | 3 | 7 | 2 | 2 |
| gan | 73 | 53 | 0 | 0 | 0 | 0 |
| midjourney | 73 | 1 | 22 | 7 | 10 | 0 |

</details>

<details><summary>Tiny-GenImage, Liquid D1 Ultra, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | gan | midjourney | stable_diffusion | other_diffusion |
|---|---|---|---|---|---|
| real | 395 | 5 | 0 | 0 | 0 |
| other_diffusion | 287 | 112 | 0 | 0 | 0 |
| stable_diffusion | 152 | 101 | 2 | 8 | 0 |
| gan | 58 | 68 | 0 | 0 | 0 |
| midjourney | 71 | 5 | 33 | 3 | 1 |

</details>

<details><summary>Tiny-GenImage, Microsoft Decision 1.1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | gan | other_diffusion | midjourney | stable_diffusion | openai |
|---|---|---|---|---|---|---|
| real | 399 | 0 | 0 | 1 | 0 | 0 |
| other_diffusion | 345 | 48 | 6 | 0 | 0 | 0 |
| stable_diffusion | 159 | 29 | 58 | 4 | 10 | 3 |
| gan | 99 | 27 | 0 | 0 | 0 | 0 |
| midjourney | 67 | 0 | 7 | 32 | 2 | 5 |

</details>

<details><summary>Tiny-GenImage, Microsoft Decision 1.1, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | gan | stable_diffusion | midjourney | other_diffusion |
|---|---|---|---|---|---|
| real | 398 | 0 | 1 | 1 | 0 |
| other_diffusion | 280 | 119 | 0 | 0 | 0 |
| stable_diffusion | 103 | 59 | 95 | 4 | 2 |
| gan | 80 | 46 | 0 | 0 | 0 |
| midjourney | 47 | 0 | 31 | 34 | 1 |

</details>

<details><summary>Community-Forensics, TypeSafe Jev, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | stable_diffusion | ideogram | openai | flux | gan |
|---|---|---|---|---|---|---|---|
| real | 373 | 5 | 6 | 30 | 6 | 0 | 2 |
| stable_diffusion | 48 | 70 | 39 | 3 | 1 | 0 | 2 |
| other_diffusion | 33 | 36 | 37 | 0 | 3 | 1 | 0 |
| ideogram | 20 | 18 | 5 | 16 | 8 | 17 | 0 |
| firefly | 19 | 35 | 4 | 1 | 1 | 3 | 0 |
| openai | 0 | 37 | 3 | 11 | 7 | 2 | 0 |
| gan | 7 | 0 | 33 | 0 | 0 | 0 | 20 |
| google | 7 | 15 | 4 | 4 | 3 | 2 | 0 |
| flux | 3 | 10 | 5 | 6 | 10 | 1 | 0 |
| midjourney | 4 | 11 | 3 | 2 | 3 | 1 | 0 |

</details>

<details><summary>Community-Forensics, TypeSafe Jev, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | stable_diffusion | ideogram | openai | flux | gan |
|---|---|---|---|---|---|---|---|
| real | 364 | 8 | 10 | 36 | 3 | 0 | 1 |
| stable_diffusion | 42 | 75 | 42 | 2 | 1 | 0 | 1 |
| other_diffusion | 29 | 41 | 35 | 1 | 3 | 1 | 0 |
| ideogram | 18 | 20 | 8 | 16 | 9 | 13 | 0 |
| firefly | 17 | 39 | 1 | 0 | 2 | 4 | 0 |
| openai | 0 | 39 | 3 | 11 | 5 | 2 | 0 |
| gan | 5 | 0 | 38 | 0 | 0 | 0 | 17 |
| google | 7 | 15 | 4 | 3 | 4 | 2 | 0 |
| flux | 3 | 12 | 5 | 6 | 7 | 2 | 0 |
| midjourney | 4 | 13 | 2 | 2 | 2 | 1 | 0 |

</details>

<details><summary>Community-Forensics, Perplexity Decider, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | stable_diffusion | openai | ideogram | gan | google | seedream |
|---|---|---|---|---|---|---|---|---|---|
| real | 417 | 1 | 0 | 0 | 1 | 3 | 0 | 0 | 0 |
| stable_diffusion | 107 | 28 | 20 | 2 | 5 | 1 | 0 | 0 | 0 |
| other_diffusion | 68 | 22 | 10 | 7 | 2 | 1 | 0 | 0 | 0 |
| ideogram | 36 | 20 | 20 | 0 | 1 | 7 | 0 | 0 | 0 |
| firefly | 22 | 27 | 8 | 0 | 4 | 1 | 0 | 0 | 1 |
| openai | 0 | 29 | 13 | 0 | 9 | 9 | 0 | 0 | 0 |
| gan | 28 | 0 | 0 | 27 | 0 | 0 | 5 | 0 | 0 |
| google | 11 | 14 | 9 | 0 | 0 | 0 | 0 | 1 | 0 |
| flux | 8 | 7 | 9 | 0 | 8 | 3 | 0 | 0 | 0 |
| midjourney | 7 | 9 | 5 | 0 | 2 | 1 | 0 | 0 | 0 |

</details>

<details><summary>Community-Forensics, Perplexity Decider, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | stable_diffusion | ideogram | openai | gan | firefly |
|---|---|---|---|---|---|---|---|---|
| real | 417 | 1 | 0 | 0 | 3 | 1 | 0 | 0 |
| stable_diffusion | 107 | 30 | 20 | 2 | 1 | 3 | 0 | 0 |
| other_diffusion | 68 | 22 | 10 | 8 | 1 | 1 | 0 | 0 |
| ideogram | 38 | 19 | 19 | 0 | 8 | 0 | 0 | 0 |
| firefly | 23 | 26 | 9 | 0 | 1 | 4 | 0 | 0 |
| openai | 0 | 30 | 12 | 0 | 11 | 5 | 0 | 2 |
| gan | 27 | 0 | 0 | 25 | 0 | 0 | 8 | 0 |
| google | 12 | 12 | 9 | 0 | 2 | 0 | 0 | 0 |
| flux | 8 | 9 | 8 | 0 | 3 | 7 | 0 | 0 |
| midjourney | 8 | 9 | 4 | 0 | 2 | 1 | 0 | 0 |

</details>

<details><summary>Community-Forensics, Cloudflare Clef, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | ideogram | gan | stable_diffusion |
|---|---|---|---|---|---|---|
| real | 393 | 16 | 0 | 12 | 0 | 1 |
| stable_diffusion | 83 | 64 | 14 | 1 | 1 | 0 |
| other_diffusion | 51 | 40 | 16 | 0 | 1 | 2 |
| ideogram | 32 | 31 | 14 | 7 | 0 | 0 |
| firefly | 12 | 44 | 7 | 0 | 0 | 0 |
| openai | 1 | 41 | 10 | 8 | 0 | 0 |
| gan | 40 | 0 | 13 | 0 | 5 | 2 |
| google | 11 | 16 | 5 | 3 | 0 | 0 |
| flux | 4 | 15 | 11 | 5 | 0 | 0 |
| midjourney | 5 | 13 | 6 | 0 | 0 | 0 |

</details>

<details><summary>Community-Forensics, Cloudflare Clef, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | ideogram | stable_diffusion | gan |
|---|---|---|---|---|---|---|
| real | 398 | 17 | 1 | 6 | 0 | 0 |
| stable_diffusion | 80 | 71 | 11 | 0 | 0 | 1 |
| other_diffusion | 47 | 46 | 14 | 0 | 3 | 0 |
| ideogram | 30 | 33 | 15 | 6 | 0 | 0 |
| firefly | 10 | 46 | 7 | 0 | 0 | 0 |
| openai | 1 | 43 | 9 | 7 | 0 | 0 |
| gan | 39 | 0 | 14 | 0 | 3 | 4 |
| google | 11 | 19 | 3 | 2 | 0 | 0 |
| flux | 5 | 16 | 11 | 3 | 0 | 0 |
| midjourney | 5 | 14 | 5 | 0 | 0 | 0 |

</details>

<details><summary>Community-Forensics, Gemini Decision 1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | gan | ideogram | stable_diffusion | openai | other_diffusion |
|---|---|---|---|---|---|---|---|---|
| real | 417 | 0 | 1 | 0 | 4 | 0 | 0 | 0 |
| stable_diffusion | 18 | 94 | 11 | 2 | 4 | 27 | 6 | 1 |
| other_diffusion | 18 | 48 | 14 | 8 | 1 | 15 | 5 | 1 |
| ideogram | 27 | 10 | 28 | 0 | 18 | 0 | 0 | 0 |
| firefly | 14 | 35 | 7 | 0 | 2 | 1 | 4 | 0 |
| openai | 0 | 30 | 7 | 0 | 14 | 0 | 9 | 0 |
| gan | 8 | 0 | 0 | 47 | 0 | 5 | 0 | 0 |
| google | 11 | 7 | 11 | 0 | 5 | 0 | 0 | 1 |
| flux | 3 | 10 | 8 | 0 | 6 | 1 | 7 | 0 |
| midjourney | 5 | 12 | 4 | 0 | 2 | 1 | 0 | 0 |

</details>

<details><summary>Community-Forensics, Gemini Decision 1, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | stable_diffusion | gan | ideogram | openai | other_diffusion |
|---|---|---|---|---|---|---|---|---|
| real | 417 | 1 | 0 | 1 | 0 | 3 | 0 | 0 |
| stable_diffusion | 15 | 95 | 10 | 29 | 2 | 2 | 9 | 1 |
| other_diffusion | 14 | 50 | 10 | 18 | 8 | 0 | 6 | 4 |
| ideogram | 26 | 15 | 23 | 0 | 0 | 17 | 1 | 1 |
| firefly | 15 | 34 | 5 | 1 | 0 | 1 | 5 | 2 |
| openai | 0 | 28 | 7 | 0 | 0 | 13 | 10 | 2 |
| gan | 6 | 0 | 0 | 8 | 46 | 0 | 0 | 0 |
| google | 9 | 12 | 6 | 0 | 0 | 3 | 3 | 2 |
| flux | 4 | 8 | 6 | 1 | 0 | 6 | 10 | 0 |
| midjourney | 4 | 14 | 2 | 0 | 0 | 2 | 2 | 0 |

</details>

<details><summary>Community-Forensics, Liquid D1 Ultra, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | gan | openai | ideogram | stable_diffusion |
|---|---|---|---|---|---|---|---|
| real | 422 | 0 | 0 | 0 | 0 | 0 | 0 |
| stable_diffusion | 87 | 45 | 14 | 7 | 7 | 0 | 3 |
| other_diffusion | 66 | 20 | 7 | 6 | 7 | 0 | 4 |
| ideogram | 38 | 7 | 28 | 0 | 7 | 4 | 0 |
| firefly | 30 | 15 | 7 | 0 | 11 | 0 | 0 |
| openai | 0 | 29 | 13 | 0 | 8 | 10 | 0 |
| gan | 20 | 0 | 0 | 40 | 0 | 0 | 0 |
| google | 17 | 5 | 12 | 0 | 0 | 1 | 0 |
| flux | 6 | 5 | 15 | 0 | 7 | 2 | 0 |
| midjourney | 6 | 7 | 8 | 0 | 2 | 1 | 0 |

</details>

<details><summary>Community-Forensics, Liquid D1 Ultra, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | gan | openai | stable_diffusion | ideogram |
|---|---|---|---|---|---|---|---|
| real | 420 | 0 | 0 | 2 | 0 | 0 | 0 |
| stable_diffusion | 86 | 42 | 13 | 11 | 5 | 6 | 0 |
| other_diffusion | 63 | 19 | 5 | 12 | 3 | 8 | 0 |
| ideogram | 38 | 7 | 29 | 0 | 2 | 1 | 7 |
| firefly | 27 | 13 | 10 | 1 | 11 | 1 | 0 |
| openai | 0 | 28 | 17 | 0 | 5 | 2 | 8 |
| gan | 15 | 0 | 0 | 45 | 0 | 0 | 0 |
| google | 16 | 5 | 13 | 0 | 0 | 0 | 1 |
| flux | 6 | 3 | 17 | 0 | 6 | 1 | 2 |
| midjourney | 5 | 6 | 9 | 0 | 3 | 1 | 0 |

</details>

<details><summary>Community-Forensics, Microsoft Decision 1.1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | gan | other_diffusion | ideogram | openai | stable_diffusion |
|---|---|---|---|---|---|---|---|
| real | 412 | 2 | 0 | 0 | 8 | 0 | 0 |
| stable_diffusion | 70 | 59 | 2 | 24 | 1 | 3 | 4 |
| other_diffusion | 53 | 26 | 7 | 17 | 1 | 3 | 3 |
| ideogram | 23 | 37 | 0 | 1 | 16 | 7 | 0 |
| firefly | 17 | 37 | 0 | 3 | 0 | 6 | 0 |
| openai | 0 | 38 | 0 | 1 | 11 | 10 | 0 |
| gan | 15 | 0 | 45 | 0 | 0 | 0 | 0 |
| google | 14 | 15 | 0 | 0 | 4 | 2 | 0 |
| flux | 7 | 14 | 0 | 2 | 4 | 7 | 1 |
| midjourney | 9 | 12 | 0 | 0 | 1 | 1 | 1 |

</details>

<details><summary>Community-Forensics, Microsoft Decision 1.1, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | gan | ideogram | stable_diffusion | other_diffusion |
|---|---|---|---|---|---|---|---|
| real | 412 | 2 | 0 | 0 | 8 | 0 | 0 |
| stable_diffusion | 67 | 46 | 20 | 6 | 1 | 21 | 2 |
| other_diffusion | 50 | 21 | 8 | 12 | 1 | 14 | 4 |
| ideogram | 22 | 28 | 17 | 0 | 16 | 0 | 1 |
| firefly | 13 | 25 | 21 | 0 | 1 | 2 | 1 |
| openai | 0 | 24 | 26 | 0 | 10 | 0 | 0 |
| gan | 9 | 0 | 0 | 51 | 0 | 0 | 0 |
| google | 13 | 10 | 8 | 0 | 4 | 0 | 0 |
| flux | 8 | 8 | 14 | 0 | 5 | 0 | 0 |
| midjourney | 6 | 11 | 6 | 0 | 1 | 0 | 0 |

</details>

<details><summary>Defactify, TypeSafe Jev, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | midjourney | openai | ideogram | flux | gan | google |
|---|---|---|---|---|---|---|---|---|
| stable_diffusion | 3979 | 4333 | 1352 | 1011 | 437 | 213 | 11 | 1 |
| midjourney | 1640 | 695 | 1252 | 133 | 58 | 0 | 19 | 0 |
| real | 3688 | 45 | 3 | 2 | 21 | 0 | 2 | 0 |
| openai | 139 | 741 | 2051 | 531 | 229 | 0 | 1 | 0 |

</details>

<details><summary>Defactify, TypeSafe Jev, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | midjourney | openai |
|---|---|---|---|---|
| stable_diffusion | 3114 | 4107 | 1336 | 2780 |
| midjourney | 1444 | 702 | 1280 | 371 |
| real | 3654 | 74 | 3 | 30 |
| openai | 81 | 492 | 2124 | 995 |

</details>

<details><summary>Defactify, Perplexity Decider, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | flux | stable_diffusion | seedream | ideogram | firefly | google | qwen | gan | hunyuan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stable_diffusion | 6822 | 1068 | 447 | 1322 | 397 | 15 | 20 | 2 | 21 | 1 | 1 | 0 |
| midjourney | 2374 | 673 | 218 | 13 | 98 | 0 | 0 | 1 | 0 | 3 | 0 | 0 |
| real | 3349 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| openai | 624 | 1455 | 944 | 21 | 162 | 33 | 14 | 24 | 1 | 8 | 1 | 1 |

</details>

<details><summary>Defactify, Perplexity Decider, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | stable_diffusion |
|---|---|---|---|---|
| stable_diffusion | 6872 | 1574 | 1050 | 620 |
| midjourney | 2449 | 665 | 180 | 86 |
| real | 3348 | 0 | 0 | 10 |
| openai | 737 | 1532 | 780 | 239 |

</details>

<details><summary>Defactify, Cloudflare Clef, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | ideogram | stable_diffusion | gan | flux |
|---|---|---|---|---|---|---|---|
| stable_diffusion | 6882 | 2029 | 2228 | 74 | 83 | 40 | 1 |
| midjourney | 2314 | 1369 | 94 | 5 | 11 | 4 | 0 |
| real | 3756 | 1 | 1 | 0 | 2 | 1 | 0 |
| openai | 545 | 2570 | 482 | 79 | 15 | 1 | 0 |

</details>

<details><summary>Defactify, Cloudflare Clef, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | stable_diffusion |
|---|---|---|---|---|
| stable_diffusion | 8215 | 953 | 1838 | 331 |
| midjourney | 2973 | 736 | 60 | 28 |
| real | 3760 | 0 | 0 | 1 |
| openai | 1125 | 2049 | 440 | 78 |

</details>

<details><summary>Defactify, Gemini Decision 1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | openai | stable_diffusion | ideogram | gan | seedream | google | hunyuan | grok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stable_diffusion | 3871 | 2375 | 2187 | 1092 | 1173 | 568 | 55 | 5 | 2 | 3 | 3 |
| midjourney | 2060 | 1526 | 51 | 72 | 55 | 27 | 2 | 0 | 4 | 0 | 0 |
| real | 3760 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| openai | 177 | 2209 | 57 | 962 | 116 | 165 | 0 | 6 | 0 | 0 | 0 |

</details>

<details><summary>Defactify, Gemini Decision 1, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | stable_diffusion | midjourney | openai |
|---|---|---|---|---|
| stable_diffusion | 3689 | 3875 | 1622 | 2148 |
| midjourney | 2359 | 263 | 1024 | 151 |
| real | 3755 | 6 | 0 | 0 |
| openai | 246 | 338 | 1480 | 1628 |

</details>

<details><summary>Defactify, Liquid D1 Ultra, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | flux | gan | stable_diffusion | ideogram | other_diffusion | seedream | google |
|---|---|---|---|---|---|---|---|---|---|---|
| stable_diffusion | 5734 | 1208 | 2147 | 1421 | 399 | 380 | 18 | 16 | 7 | 7 |
| midjourney | 2698 | 636 | 109 | 22 | 251 | 76 | 1 | 3 | 0 | 1 |
| real | 3755 | 0 | 2 | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| openai | 960 | 1470 | 632 | 162 | 238 | 125 | 43 | 42 | 13 | 7 |

</details>

<details><summary>Defactify, Liquid D1 Ultra, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | openai | stable_diffusion | midjourney |
|---|---|---|---|---|
| stable_diffusion | 4972 | 3567 | 1760 | 1038 |
| midjourney | 2627 | 161 | 478 | 531 |
| real | 3756 | 2 | 3 | 0 |
| openai | 732 | 796 | 873 | 1291 |

</details>

<details><summary>Defactify, Microsoft Decision 1.1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | openai | other_diffusion | stable_diffusion | ideogram | gan |
|---|---|---|---|---|---|---|---|
| stable_diffusion | 6454 | 2245 | 1343 | 1026 | 148 | 105 | 16 |
| midjourney | 2979 | 687 | 26 | 97 | 3 | 1 | 4 |
| real | 3758 | 0 | 2 | 0 | 0 | 1 | 0 |
| openai | 1202 | 1738 | 327 | 363 | 10 | 42 | 10 |

</details>

<details><summary>Defactify, Microsoft Decision 1.1, closed (dataset classes only): rows = truth, columns = predicted</summary>

| truth \ pred | real | openai | midjourney | stable_diffusion |
|---|---|---|---|---|
| stable_diffusion | 3762 | 4881 | 2014 | 680 |
| midjourney | 2829 | 75 | 846 | 47 |
| real | 3756 | 5 | 0 | 0 |
| openai | 959 | 560 | 2073 | 100 |

</details>

<details><summary>OpenFake+ (14 of 15), TypeSafe Jev, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | midjourney | real | ideogram | stable_diffusion | grok | openai | flux | gan | google |
|---|---|---|---|---|---|---|---|---|---|
| gan | 0 | 61 | 0 | 33 | 0 | 0 | 0 | 56 | 0 |
| midjourney | 103 | 12 | 1 | 19 | 0 | 7 | 8 | 0 | 0 |
| real | 3 | 141 | 3 | 1 | 0 | 0 | 2 | 0 | 0 |
| ideogram | 37 | 52 | 18 | 11 | 0 | 10 | 22 | 0 | 0 |
| stable_diffusion | 51 | 25 | 13 | 24 | 0 | 20 | 11 | 6 | 0 |
| qwen | 38 | 47 | 19 | 31 | 0 | 10 | 5 | 0 | 0 |
| other_diffusion | 78 | 17 | 17 | 13 | 0 | 14 | 10 | 1 | 0 |
| kling | 145 | 1 | 0 | 3 | 0 | 0 | 1 | 0 | 0 |
| openai | 81 | 7 | 29 | 9 | 0 | 17 | 7 | 0 | 0 |
| flux | 17 | 57 | 40 | 18 | 0 | 12 | 5 | 1 | 0 |
| google | 55 | 30 | 32 | 6 | 0 | 12 | 15 | 0 | 0 |
| seedream | 106 | 9 | 16 | 3 | 0 | 8 | 8 | 0 | 0 |
| grok | 6 | 4 | 3 | 4 | 130 | 0 | 1 | 0 | 2 |
| firefly | 34 | 19 | 1 | 3 | 0 | 2 | 4 | 0 | 0 |

</details>

<details><summary>OpenFake+ (14 of 15), Perplexity Decider, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | grok | ideogram | stable_diffusion | openai | gan | google | seedream | qwen | other_diffusion | firefly |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gan | 108 | 0 | 0 | 0 | 0 | 28 | 1 | 13 | 0 | 0 | 0 | 0 | 0 |
| midjourney | 51 | 79 | 16 | 0 | 0 | 1 | 2 | 0 | 1 | 0 | 0 | 0 | 0 |
| real | 147 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ideogram | 78 | 31 | 29 | 0 | 10 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| stable_diffusion | 47 | 42 | 27 | 0 | 8 | 15 | 9 | 0 | 1 | 0 | 0 | 0 | 1 |
| qwen | 92 | 31 | 16 | 0 | 5 | 3 | 1 | 0 | 0 | 2 | 0 | 0 | 0 |
| other_diffusion | 35 | 64 | 28 | 0 | 5 | 5 | 11 | 0 | 2 | 0 | 0 | 0 | 0 |
| kling | 17 | 128 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| openai | 21 | 79 | 19 | 0 | 15 | 1 | 15 | 0 | 0 | 0 | 0 | 0 | 0 |
| flux | 84 | 17 | 17 | 0 | 24 | 2 | 5 | 0 | 0 | 0 | 1 | 0 | 0 |
| google | 55 | 42 | 29 | 0 | 17 | 3 | 2 | 0 | 1 | 0 | 0 | 1 | 0 |
| seedream | 25 | 84 | 20 | 0 | 7 | 5 | 4 | 0 | 2 | 2 | 1 | 0 | 0 |
| grok | 22 | 0 | 2 | 121 | 2 | 0 | 2 | 0 | 0 | 1 | 0 | 0 | 0 |
| firefly | 22 | 27 | 8 | 0 | 1 | 0 | 4 | 0 | 0 | 1 | 0 | 0 | 0 |

</details>

<details><summary>OpenFake+ (14 of 15), Cloudflare Clef, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | midjourney | real | openai | ideogram | grok | stable_diffusion | gan |
|---|---|---|---|---|---|---|---|
| gan | 0 | 126 | 16 | 0 | 0 | 3 | 5 |
| midjourney | 98 | 37 | 15 | 0 | 0 | 0 | 0 |
| real | 4 | 146 | 0 | 0 | 0 | 0 | 0 |
| ideogram | 47 | 75 | 15 | 12 | 0 | 0 | 1 |
| stable_diffusion | 63 | 48 | 26 | 7 | 0 | 4 | 2 |
| qwen | 46 | 69 | 24 | 8 | 0 | 0 | 3 |
| other_diffusion | 83 | 27 | 28 | 10 | 0 | 2 | 0 |
| flux | 31 | 77 | 22 | 20 | 0 | 0 | 0 |
| google | 66 | 42 | 16 | 25 | 0 | 1 | 0 |
| seedream | 109 | 16 | 12 | 10 | 0 | 3 | 0 |
| grok | 4 | 33 | 3 | 2 | 108 | 0 | 0 |
| kling | 132 | 8 | 7 | 0 | 0 | 2 | 0 |
| openai | 81 | 17 | 23 | 24 | 0 | 4 | 0 |
| firefly | 43 | 13 | 7 | 0 | 0 | 0 | 0 |

</details>

<details><summary>OpenFake+ (14 of 15), Gemini Decision 1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | midjourney | real | ideogram | flux | grok | gan | stable_diffusion | openai | google | seedream | other_diffusion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gan | 0 | 61 | 0 | 0 | 0 | 80 | 9 | 0 | 0 | 0 | 0 |
| midjourney | 95 | 31 | 0 | 21 | 0 | 0 | 1 | 2 | 0 | 0 | 0 |
| real | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ideogram | 33 | 56 | 20 | 36 | 0 | 0 | 1 | 4 | 0 | 0 | 0 |
| stable_diffusion | 52 | 22 | 15 | 18 | 0 | 6 | 27 | 9 | 0 | 0 | 1 |
| qwen | 41 | 48 | 27 | 17 | 0 | 1 | 7 | 9 | 0 | 0 | 0 |
| other_diffusion | 75 | 18 | 19 | 26 | 0 | 0 | 5 | 6 | 0 | 1 | 0 |
| kling | 139 | 3 | 0 | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| openai | 65 | 9 | 30 | 24 | 0 | 0 | 4 | 18 | 0 | 0 | 0 |
| flux | 24 | 55 | 46 | 17 | 0 | 0 | 1 | 6 | 0 | 1 | 0 |
| google | 51 | 31 | 34 | 21 | 0 | 0 | 2 | 4 | 7 | 0 | 0 |
| seedream | 93 | 11 | 19 | 16 | 0 | 0 | 6 | 5 | 0 | 0 | 0 |
| grok | 2 | 3 | 1 | 4 | 140 | 0 | 0 | 0 | 0 | 0 | 0 |
| firefly | 35 | 14 | 2 | 7 | 0 | 0 | 1 | 4 | 0 | 0 | 0 |

</details>

<details><summary>OpenFake+ (14 of 15), Liquid D1 Ultra, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | flux | grok | gan | openai | stable_diffusion | ideogram | other_diffusion | google | seedream | firefly |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gan | 63 | 0 | 0 | 0 | 87 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| midjourney | 40 | 79 | 27 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| real | 150 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ideogram | 77 | 17 | 47 | 0 | 2 | 3 | 1 | 2 | 1 | 0 | 0 | 0 |
| stable_diffusion | 38 | 40 | 28 | 0 | 15 | 12 | 13 | 1 | 2 | 0 | 1 | 0 |
| qwen | 74 | 32 | 16 | 0 | 5 | 13 | 5 | 2 | 1 | 0 | 2 | 0 |
| other_diffusion | 32 | 51 | 46 | 0 | 2 | 3 | 6 | 5 | 5 | 0 | 0 | 0 |
| flux | 85 | 17 | 22 | 0 | 1 | 14 | 4 | 7 | 0 | 0 | 0 | 0 |
| google | 47 | 34 | 39 | 0 | 0 | 11 | 2 | 10 | 1 | 3 | 0 | 3 |
| seedream | 24 | 61 | 42 | 0 | 0 | 2 | 10 | 4 | 3 | 3 | 1 | 0 |
| grok | 10 | 0 | 3 | 135 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| kling | 9 | 128 | 6 | 0 | 0 | 1 | 4 | 0 | 1 | 0 | 0 | 0 |
| openai | 19 | 69 | 31 | 0 | 0 | 9 | 6 | 9 | 1 | 0 | 0 | 0 |
| firefly | 29 | 16 | 8 | 0 | 0 | 8 | 1 | 0 | 1 | 0 | 0 | 0 |

</details>

<details><summary>OpenFake+ (14 of 15), Microsoft Decision 1.1, open (15 options): rows = truth, columns = predicted</summary>

| truth \ pred | real | midjourney | ideogram | grok | openai | gan | other_diffusion | stable_diffusion |
|---|---|---|---|---|---|---|---|---|
| gan | 90 | 0 | 0 | 0 | 0 | 60 | 0 | 0 |
| midjourney | 36 | 106 | 0 | 0 | 8 | 0 | 0 | 0 |
| real | 146 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| ideogram | 96 | 36 | 15 | 0 | 1 | 0 | 2 | 0 |
| stable_diffusion | 60 | 51 | 4 | 0 | 21 | 4 | 4 | 6 |
| qwen | 73 | 47 | 10 | 0 | 10 | 3 | 5 | 2 |
| other_diffusion | 33 | 91 | 11 | 0 | 11 | 0 | 3 | 1 |
| kling | 8 | 133 | 0 | 0 | 4 | 0 | 3 | 2 |
| openai | 29 | 80 | 23 | 0 | 14 | 0 | 2 | 2 |
| flux | 91 | 25 | 26 | 0 | 5 | 0 | 3 | 0 |
| google | 52 | 56 | 33 | 0 | 5 | 0 | 2 | 2 |
| seedream | 27 | 101 | 16 | 0 | 4 | 0 | 1 | 1 |
| grok | 15 | 2 | 0 | 132 | 0 | 0 | 1 | 0 |
| firefly | 17 | 37 | 0 | 0 | 6 | 0 | 3 | 0 |

</details>

<!-- END mode2-confusion -->

## Datasets

| key | source | size | how fetched | notes |
|---|---|---|---|---|
| `tiny-genimage` | HF `TheKernel01/Tiny-GenImage` | 35k | `fetch` (parquet) | 8 generators + real ImageNet; Mode 1 + Mode 2 labels |
| `community-forensics` | HF `OwensLab/CommunityForensics-Eval` | 52k | `fetch` (parquet) | many generators; NSFW-flagged rows dropped |
| Kaggle AI-vs-Human | Kaggle `alessandrasala79/ai-vs-human-generated-dataset` | 80k labeled | `kaggle_eval.py` (per-file, batched delete) | human side is retouched stock photography; run capped at 15k by Kaggle HTTP 429 |
| `real-vs-ai-art` | HF `OmAlve/Real-VS-AI-Art` | 972 | `fetch` (parquet) | 538 AI / 434 real art → 868 balanced |
| `deepfake-faces` | HF `Hemg/deepfake-and-real-images` | 190k | `fetch` (parquet) | face swaps; all 256px (upscaled to Jev's 280px floor) |
| `ai-art` | HF `Hemg/AI-Generated-vs-Real-Images-Datasets` | 153k | `fetch` (parquet) | **invalid — excluded** (see below) |
| `kg-cifake` | Kaggle `birdy654/cifake-real-and-ai-generated-synthetic-images` | 120k | full download + `folder_dataset.py` | all 32×32 (upscaled ~9× to 280px); test split |
| `kg-tristan` | Kaggle `tristanzhang32/ai-generated-images-vs-real-images` | 60k (52 GB) | `folder_dataset.py --kaggle` (only sampled files) | too big to download whole; 500+500 from `test/` |
| — | Kaggle `cashbowman/ai-generated-images-vs-real-images` | 975 | full download | **duplicate of `real-vs-ai-art`** — not scored (see below) |
| `openfake` | HF `ComplexDataLab/OpenFake` (tag `v2.1`) | 150k (val + test) | `openfake_fetch.py` (metadata index, then only the needed row groups, 13.8 GB) | 1,800 images, 12 Mode 2 families; CC-BY-NC |
| `all15` | `openfake` + Community-Forensics Firefly / DF-GAN + Tiny-GenImage BigGAN | 2,013 | `build_all15.py` (manifest only, no copies) | 14 of 15 Mode 2 families; Mode 2 only |

### Datasets we rejected, and why

- **`Hemg/AI-Generated-vs-Real-Images-Datasets` — labels don't match content.** A visual check showed
  the "AiArtData" class holds face-swap photos and "RealArt" is mostly 32×32 CIFAR thumbnails (boats,
  planes, cars). Jev scored *below chance* (0.378), which is what flagged it. Kept in
  `config/datasets.toml` with a warning, for reproducibility only.
- **`cashbowman/ai-generated-images-vs-real-images` — byte-for-byte duplicate.** An MD5 comparison
  found all 971 images of `OmAlve/Real-VS-AI-Art` inside it (974 files). Scoring it would just repeat
  the OmAlve result, so it's treated as the same dataset.

## Method

**Same input for every model.** Each image is sent once to OpenRouter's Decisions API with:

- `state`: the caption `"Image under review:"` followed by the image as a base64 data URL.
- `questions`: one `choice` question (from `config/modes.toml`):
  - instructions: *"Was the image under review created or altered by an AI image generator, or is it
    authentic?"*
  - `generated`: *"Fully or partly produced by an AI image generator (diffusion model, GAN, Midjourney,
    DALL-E, Stable Diffusion, or similar), including images where a region was AI-inpainted or
    AI-edited."*
  - `authentic`: *"Not produced or altered by an AI image generator: a camera photograph or other
    human-made image, even if resized, cropped, compressed, or conventionally edited."*
- Jev also gets a `box` question (the artifact region); the other models don't (`--no-box`), because Box
  is Jev-only. The box doesn't affect the verdict being compared.

All six are System-One decision models: no prompt engineering beyond the label definitions, no
few-shot examples; they return a probability per option. We control the input, not each provider's
internal templating.

**Image handling.** Images already within Jev's limits (PNG/JPEG, 280–1568 px per side) are sent
byte-for-byte so generator fingerprints survive; others are EXIF-rotated, Lanczos-resized, and padded
with neutral gray. Each result records whether the image was passed through or re-encoded.

**Sampling.** Fixed seed (7), balanced per class, deterministic — every model's run on a
dataset scores the identical images. Scoring is parallelized with `--shards 4`.

## Reproduce

```bash
cargo build --release                              # the harness drives target/release/gen-detect

# HF parquet datasets
cargo run --release -- fetch --dataset deepfake-faces --per-class 500 --keep-prob 0.5
python3 scripts/binary_eval.py --datasets deepfake-faces --target 1000            # Jev
python3 scripts/binary_eval.py --datasets deepfake-faces --target 1000 \
    --model perplexity/pplx-decider-v1.2 --no-box --out runs/faces-pplx              # Perplexity

# Kaggle folder datasets
kaggle datasets download birdy654/cifake-real-and-ai-generated-synthetic-images -p data/kg-cifake/raw --unzip
python3 scripts/folder_dataset.py --key kg-cifake --local data/kg-cifake/raw --gen test/FAKE --real test/REAL
python3 scripts/folder_dataset.py --key kg-tristan --kaggle tristanzhang32/ai-generated-images-vs-real-images \
    --gen test/fake --real test/real

# parallel scoring + combined metrics
for k in 0 1 2 3; do python3 scripts/binary_eval.py --datasets kg-cifake --shards 4 --shard-index $k --out runs/x & done; wait
python3 scripts/partial_metrics.py runs/x

# Kaggle AI-vs-Human head-to-head on the same images Jev scored (--keep caches the download for the next model)
python3 scripts/kaggle_compare.py --n 4000 --model google/gemini-decision-1 --keep --out runs/kaggle-gemini

# new models on every benchmark set (bash script; 4 shards per set, resumable)
scripts/run_models.sh google/gemini-decision-1 gemini     # also: liquid/d1-ultra liquid, microsoft/microsoft-decision-1.1 msft

# merge raw runs into docs/charts/results.json, redraw charts, refresh the tables
python3 scripts/merge_results.py && python3 scripts/make_charts.py && python3 scripts/render_tables.py

# GPT-6 Luna ROC data + charts (reads runs/*-luna/results.jsonl; make_charts.py draws luna-roc-*.png too)
python3 scripts/export_roc_luna.py && python3 scripts/make_charts.py

# Mode 2: fix stale manifest labels, then open (15 options) and closed (--options) runs per model
python3 scripts/relabel_manifest.py community-forensics          # writes a timestamped .bak first
scripts/run_m2_matrix.sh '~typesafe/jev-latest' jev --box          # also pplx, clef, gemini, liquid, msft
cargo run --release -- eval --dataset defactify --mode 2 --no-box --model google/gemini-decision-1 \
    --options real,midjourney,stable_diffusion,openai --run-id m2c-defactify-gemini   # one closed run, by hand
python3 scripts/merge_m2.py                                        # three conditions + paired bootstrap CIs

# Mode 2 on (almost) all 15 families: OpenFake + Firefly/GAN from the sets above
uv run -q --with huggingface_hub --with pyarrow --with pillow python scripts/openfake_fetch.py index
uv run -q --with huggingface_hub --with pyarrow --with pillow python scripts/openfake_fetch.py sample --per-class 150 --max-groups 400
uv run -q --with huggingface_hub --with pyarrow --with pillow python scripts/openfake_fetch.py download
python3 scripts/build_all15.py
scripts/run_all15.sh google/gemini-decision-1 gemini              # per model; --box for Jev
python3 scripts/merge_m2.py

# option-order permutation test (open 15-way question; 3 shuffled orders + a same-order retest)
scripts/run_perm.sh google/gemini-decision-1 gemini                # per model; --box for Jev
scripts/run_retest.sh google/gemini-decision-1 gemini              # per model; --box for Jev
python3 scripts/merge_perm.py
```

Cost per 1,000 images (Mode 1): Gemini about $0.12, Jev about $0.05, Liquid about $0.03, Microsoft about
$0.02, Perplexity less ($0.02/1M input tokens).
`runs/` (raw results) and `data/` are gitignored.
