# gen-detect

AI-generated image detection with **decision models**, benchmarked head-to-head. A fast Rust detector and
web UI that sends the same images to three decision models through OpenRouter's Decisions API: TypeSafe
**Jev** (plus **Jev Box** for localization), **Perplexity Decider** and **Cloudflare Clef**. Results are scored
with precision, recall and F1 across seven datasets.

## What's a decision model?

A decision model is a transformer LLM that is fine-tuned or post-trained to make decisions rather than
chat. It's the same kind of network as a chat model; for example, Clef is a fine-tune of Qwen3.8-27B. What
differs is the contract. A chat LLM generates free text autoregressively, sampling one token at a time, and
you parse a label out of its reply. A decision model reads a **`state`** (here: a caption plus the image)
and a set of **typed questions**, then returns **typed, probabilistic answers**:

- `choice` gives a probability for every option, e.g. generated 66% / authentic 34%
- `noul` gives P(yes) for a yes/no question
- `score` gives a distribution over the levels of a rubric
- `box` (Jev only) gives region coordinates plus a confidence

Your code thresholds those numbers; there's no prose to parse. That makes decision models a natural fit
for classification tasks like this one, and the per-option probabilities are what make the
precision/recall trade-offs below measurable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/decision-vs-chat-dark.png">
  <img alt="Flowchart comparing a chat LLM (prompt, transformer, sample one token and repeat, free text, parse the reply) with a decision model (state plus typed questions, fine-tuned transformer, score the allowed answers, typed probabilistic answers, threshold the numbers)" src="docs/diagrams/decision-vs-chat-light.png">
</picture>

<sub>Interactive version with hover notes: [`docs/diagrams/decision-vs-chat.html`](docs/diagrams/decision-vs-chat.html). Terminology from the
models' OpenRouter descriptions.</sub>

---

## Web UI

Drop an image, pick a model and mode, get an instant verdict with probability bars and an artifact-region overlay.

![Live UI classification — a chocolate-lab image flagged generated, red box on the most telling region](docs/showcase/img/ui-live-classification.png)

**Same image, two models — the precision/recall tradeoff in one shot.** Switch between models on the same image (results are cached per model/mode, so you only pay once). Here Jev flags the image **generated** with a red artifact box; Perplexity calls it **authentic**. That's the pattern across the benchmarks: Jev favours recall, Perplexity favours precision.

| TypeSafe Jev → generated (with box) | Perplexity Decider → authentic (no box) |
|:---:|:---:|
| ![Jev verdict — generated](docs/showcase/img/ui-model-jev.png) | ![Perplexity verdict — authentic](docs/showcase/img/ui-model-pplx.png) |

**Mode 2 — 15 generator families with logos.**

![Mode 2 with generator logos](docs/showcase/img/ui-logos-mode2.png)

**Mode 2 follows Mode 1.** If Mode 1 says *authentic*, Mode 2 shows *real* with no extra API call (left). If Mode 1 says *generated*, Mode 2 names the generator (right).

| Authentic image → Mode 2 = real | Generated image → Mode 2 names a generator |
|:---:|:---:|
| ![Mode 2 gated — real](docs/showcase/img/ui-mode2-gated-real.png) | ![Mode 2 gated — generator named](docs/showcase/img/ui-mode2-gated-generator.png) |

---

## Benchmark results

Across **7 datasets**, all three models scored on identical images.

![Precision, recall and F1 by dataset](docs/charts/prf1-by-dataset-light.png)

![Operating-point scatter — Jev high-recall, Perplexity+Clef high-precision](docs/charts/operating-points-light.png)

Full results: **[docs/RESULTS.md](docs/RESULTS.md)**

| dataset | n | Jev F1 | Perplexity F1 | Clef F1 |
|---|---|---|---|---|
| **Defactify** (MS COCO + SD/DALL-E/MJ, cleanest benchmark) | 7,522 | **0.891** | 0.594 | 0.612 |
| **tristanzhang32** (Kaggle test split) | 1,000 | **0.912** | 0.822 | **0.873** |
| **Kaggle AI-vs-Human** (stock photos) | 4k–15k | **0.852** | 0.569 | 0.607 |
| **GenImage + CommunityForensics** | 1,644 | **0.832** | 0.522 | 0.474 |
| **AI art** (OmAlve) | ~867 | 0.812 | **0.849** | **0.856** |
| Face swaps (256px) | 1,000 | 0.441 | 0.016 | 0.004 |
| CIFAKE 32×32 px | 1,000 | 0.615 | 0.028 | 0.020 |

**Jev** — highest F1 on most sets; best for coverage. **Perplexity / Clef** — near-perfect precision; best when a false alarm is costly. Cost: ~$0.05/1k images. Latency: ~450 ms median.

---

## Annotated examples

Gemini and ChatGPT images correctly flagged **generated**, with a red box marking the most telling region.

| ![](docs/showcase/img/disinfo-ballot-cnn.jpg) | ![](docs/showcase/img/disinfo-climate-cnn.jpg) |
|:---:|:---:|
| Fake CNN: ballot fraud claim — detected **generated 98%** | Fake CNN: climate task force — detected **generated 96%** |

| ![](docs/showcase/img/disinfo-political-cartoon.jpg) | ![](docs/showcase/img/disinfo-fake-portrait.jpg) |
|:---:|:---:|
| AI-generated political propaganda — detected **generated 100%** | AI-generated fake executive portrait — detected **generated 96%**, artifact box on wrist |

---

## What it does

| Mode | Question | Options |
|---|---|---|
| **Mode 1** | Generated or authentic? | `generated`, `authentic` |
| **Mode 2** | Which generator? | `real`, `midjourney`, `stable_diffusion`, `flux`, `openai`, `google`, `qwen`, `seedream`, `hunyuan`, `kling`, `grok`, `firefly`, `ideogram`, `gan`, `other_diffusion` |

Each request sends the choice question **and** a Jev Box question in a single API call. Box localises the most telling artifact region; it is shown only when the verdict is not authentic.

---

## Setup

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # if Rust isn't installed
cp .env.example .env            # add OPENROUTER_API_KEY
cargo build --release
```

| env key | required | purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | ✅ | reaches Jev, Perplexity, Clef via OpenRouter Decisions API |
| `JEV_MODEL` | — | defaults to `~typesafe/jev-latest` |
| `HF_TOKEN` | — | for gated HF datasets / higher rate limits |
| `KAGGLE_TOKEN` | — | for Kaggle datasets |

## Use

```bash
# Web UI — opens browser automatically, Exit button to stop
cargo run --release -- serve

# One-shot CLI
cargo run --release -- detect photo.jpg --mode 1
cargo run --release -- detect photo.jpg --mode 2 --model perplexity/pplx-decider-v1.2 --no-box

# Serve with all three models in the dropdown (default)
cargo run --release -- serve --compare-model "perplexity/pplx-decider-v1.2,cloudflare/clef"
```

## Evaluate on datasets

```bash
cargo run --release -- fetch  --dataset defactify --per-class 500
cargo run --release -- eval   --dataset defactify --mode 1 --limit 5 --run-id smoke
cargo run --release -- eval   --dataset defactify --mode 1 --run-id defactify-m1
cargo run --release -- report --run-id defactify-m1
```

Datasets wired up in `config/datasets.toml`:

| key | source | domain |
|---|---|---|
| `defactify` | HF `Rajarshi-Roy-research/Defactify_Image_Dataset` | MS COCO real + SD/SDXL/SD3/DALL-E3/MJ — proper test split |
| `tiny-genimage` | HF `TheKernel01/Tiny-GenImage` | ImageNet + 8 generators |
| `community-forensics` | HF `OwensLab/CommunityForensics-Eval` | many generators (NSFW rows dropped) |
| `real-vs-ai-art` | HF `OmAlve/Real-VS-AI-Art` | AI art vs human art |
| `deepfake-faces` | HF `Hemg/deepfake-and-real-images` | face swaps |
| `openimages-inpainted` | HF `XAI/OpenImages-Inpainted` | inpainting (Box IoU) |
| `coco-inpainted` | HF `KhangTruong/COCO-inpainted` | inpainting (Box IoU) |

Kaggle datasets via `scripts/folder_dataset.py` (folder-per-class structure):

```bash
python3 scripts/folder_dataset.py --key kg-tristan \
    --kaggle tristanzhang32/ai-generated-images-vs-real-images \
    --gen test/fake --real test/real
python3 scripts/binary_eval.py --datasets kg-tristan --target 1000
```

## Python harness

```bash
python3 scripts/binary_eval.py --limit 10                          # smoke test
python3 scripts/binary_eval.py --target 5000                       # full HF pool
python3 scripts/binary_eval.py --model perplexity/pplx-decider-v1.2 --no-box
python3 scripts/binary_eval.py --shards 4 --shard-index 0 ...     # 4 parallel workers
python3 scripts/partial_metrics.py runs/my-run/                    # combine shards
python3 scripts/kaggle_compare.py --n 4000                         # Jev vs model on Kaggle
```

---

## Notes

- Images within Jev's limits (PNG/JPEG, **280–1568 px per side**) are sent byte-for-byte so generator fingerprints survive. Others are EXIF-rotated, Lanczos-resized, padded with neutral gray. (280 px = √78,400; the live API rejects [256, 279] despite a doc saying 256.)
- Cloudflare Clef rejects large resized PNGs (>~4 MB); `image_prep::compact()` retries automatically as JPEG.
- `JEV_MODEL` defaults to `~typesafe/jev-latest`; every result records the dated snapshot that served it.
- `data/`, `runs/`, `.env` are gitignored. Check each dataset's license before reusing its images.
- `serve` binds to `127.0.0.1` only.


<!-- codex-pixel-art -->
## Project visual

![Pixel-art cover for gen-detect](assets/project-cover.png)

<sub>Pixel-art adaptation of [OpenMoji DNA](https://github.com/hfg-gmuend/openmoji/blob/master/color/618x618/1F9EC.png) by OpenMoji contributors, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Source: OpenMoji.</sub>
