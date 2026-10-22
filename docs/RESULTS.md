# Evaluation results — Jev vs Perplexity Decider

Everything we measured, on which data, and how to reproduce it. All numbers are from the live
OpenRouter Decisions API, October 2026. Positive class = `generated` (precision/recall are for
"is this image AI-generated?").

- **TypeSafe Jev 1.14** (`~typesafe/jev-latest`, served as `typesafe/jev-1.14-20261014`)
- **Perplexity Decider v1.2** (`perplexity/pplx-decider-v1.2`, served as `…-20261016`)

## TL;DR

1. **The two models sit at opposite operating points.** Jev is high-recall (catches most AI images,
   flags more real ones); Perplexity is high-precision (rarely wrong when it says "generated", but
   misses many). On most sets Jev wins F1/accuracy; Perplexity wins on AI art.
2. **Face-swap deepfakes are a blind spot for both.** When only the face is manipulated in an
   otherwise real photo, Jev catches ~1/3 and Perplexity almost none.
3. **Tiny images defeat both.** On CIFAKE (32×32 px, upscaled ~9× to Jev's 280px floor) both are at
   chance; the artifacts they rely on aren't there at that resolution.
4. **Best single result: tristanzhang32**, Jev 0.906 accuracy (P 0.857 / R 0.974), Perplexity 0.845.
5. **Data quality matters as much as the model.** One popular HF dataset turned out to be mislabeled
   and one Kaggle dataset was a byte-for-byte copy of an HF one; both were caught by inspection
   before they could distort the conclusions.

## Results (Mode 1, binary generated vs authentic)

`n` = images scored (balanced 50/50 unless noted). P = precision, R = recall, Acc = accuracy.

| dataset | domain | n | Jev P / R / F1 / Acc | Perplexity P / R / F1 / Acc |
|---|---|---|---|---|
| GenImage + CommunityForensics (pooled) | ImageNet photos vs many generators | 1,644 | 0.857 / 0.809 / 0.832 / **0.837** | 0.993 / 0.354 / 0.522 / 0.676 |
| Kaggle AI-vs-Human (alessandrasala79), same 4k | stock photos vs AI | 4,000 | 0.758 / 0.973 / 0.852 / **0.831** | 0.978 / 0.401 / 0.569 / 0.696 |
| Kaggle AI-vs-Human (alessandrasala79), Jev only | stock photos vs AI | 15,084 | 0.764 / 0.975 / 0.857 / 0.838 | — |
| OmAlve/Real-VS-AI-Art | AI art vs human art | 868 | 0.715 / 0.940 / 0.812 / 0.782 | 0.893 / 0.809 / 0.849 / **0.856** |
| Hemg/deepfake-and-real-images | face-swap deepfakes | 1,000 | 0.647 / 0.334 / 0.441 / 0.576 | 1.000 / 0.008 / 0.016 / 0.504 |
| CIFAKE (birdy654) | 32×32 CIFAR-10 vs Stable Diffusion | 1,000 | 0.564 / 0.676 / 0.615 / **0.577** | 0.875 / 0.014 / 0.028 / 0.506 |
| tristanzhang32 AI-vs-real (test split) | photos vs AI | 1,000 | 0.857 / 0.974 / 0.912 / **0.906** | 0.967 / 0.714 / 0.822 / 0.845 |

### Findings per dataset

- **tristanzhang32** — the strongest results for both. Jev 0.906 accuracy with near-perfect recall;
  Perplexity keeps its usual profile (precision 0.967, recall 0.714). Jev initially rejected 2 of the
  PNGs (HTTP 400 "Invalid image request"); they had 32–37 KB of junk appended after the PNG `IEND`
  marker. `image_prep` now trims PNGs at `IEND` (pixels unchanged, still passthrough), and both then
  classified correctly.
- **CIFAKE** — labels verified correct by eye (FAKE = clean Stable-Diffusion renders of CIFAR-10
  classes, REAL = genuine CIFAR photos), so this is a real limitation, not bad data: at 32×32 px
  neither model has enough signal. Perplexity says "authentic" to almost everything (recall 0.014).
- **AI art (OmAlve)** — the one domain where Perplexity beats Jev on accuracy.
- **Face swaps (Hemg deepfake)** — both weak; localized face manipulation is a different problem from
  whole-image generation.
- **Kaggle AI-vs-Human / GenImage pool** — Jev ahead on F1 and accuracy; Perplexity ahead on precision.

Per-source consistency check on the pooled set (Jev): Tiny-GenImage acc 0.838 (n=895),
CommunityForensics acc 0.836 (n=749).

Mode 2 (which generator, 6 classes) on Tiny-GenImage — scored with the original 6-class option set (real / midjourney / stable_diffusion / dalle / gan / other), as a direct, unconstrained Mode 2 call. Mode 2 has since been expanded to 15 families (see the README); it hasn't been re-benchmarked, and on spot checks attribution stays weak (a Gemini image was ranked `flux` first) (the
web UI instead makes Mode 2 conditional on Mode 1; see the README): Jev accuracy ~0.38 on n=24. Generator
attribution is far harder than binary detection; predictions collapse toward `stable_diffusion`.

Worked examples: on a hand-labeled folder of 25 images (22 AI from Gemini/ChatGPT and others, 3 real
photos), Jev classified **23/25** correctly — all 3 real photos correct, 2 AI images missed.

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

### Datasets we rejected, and why

- **`Hemg/AI-Generated-vs-Real-Images-Datasets` — labels don't match content.** A visual check showed
  the "AiArtData" class holds face-swap photos and "RealArt" is mostly 32×32 CIFAR thumbnails (boats,
  planes, cars). Jev scored *below chance* (0.378), which is what flagged it. Kept in
  `config/datasets.toml` with a warning, for reproducibility only.
- **`cashbowman/ai-generated-images-vs-real-images` — byte-for-byte duplicate.** An MD5 comparison
  found all 971 images of `OmAlve/Real-VS-AI-Art` inside it (974 files). Scoring it would just repeat
  the OmAlve result, so it's treated as the same dataset.

## Method

**Same input for both models.** Each image is sent once to OpenRouter's Decisions API with:

- `state`: the caption `"Image under review:"` followed by the image as a base64 data URL.
- `questions`: one `choice` question (from `config/modes.toml`):
  - instructions: *"Was the image under review created or altered by an AI image generator, or is it
    authentic?"*
  - `generated`: *"Fully or partly produced by an AI image generator (diffusion model, GAN, Midjourney,
    DALL-E, Stable Diffusion, or similar), including images where a region was AI-inpainted or
    AI-edited."*
  - `authentic`: *"Not produced or altered by an AI image generator: a camera photograph or other
    human-made image, even if resized, cropped, compressed, or conventionally edited."*
- Jev also gets a `box` question (the artifact region); Perplexity doesn't (`--no-box`), because Box
  is Jev-only. The box doesn't affect the verdict being compared.

Both are System-One decision models: no prompt engineering beyond the label definitions, no
few-shot examples; they return a probability per option. We control the input, not each provider's
internal templating.

**Image handling.** Images already within Jev's limits (PNG/JPEG, 280–1568 px per side) are sent
byte-for-byte so generator fingerprints survive; others are EXIF-rotated, Lanczos-resized, and padded
with neutral gray. Each result records whether the image was passed through or re-encoded.

**Sampling.** Fixed seed (7), balanced per class, deterministic — the Jev and Perplexity runs on a
dataset score the identical images. Scoring is parallelized with `--shards 4`.

## Reproduce

```bash
cargo build --release                              # the harness drives target/release/jev-gen-detect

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

# Kaggle AI-vs-Human head-to-head on the same images Jev scored
python3 scripts/kaggle_compare.py --n 4000
```

Cost: about $0.05 per 1,000 images for Jev and less for Perplexity ($0.02/1M input tokens).
`runs/` (raw results) and `data/` are gitignored.
