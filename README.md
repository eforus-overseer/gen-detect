# jev-gen-detect

Fast AI-generated image detection in Rust, built on TypeSafe **Jev Image** (multimodal multiple choice)
and **Jev Box** (localization), called through OpenRouter.

- **Mode 1** asks whether an image is `generated` or `authentic`.
- **Mode 2** asks which generator family made it, out of 15: `real`, `midjourney`, `stable_diffusion`
  (Stability), `flux` (Black Forest Labs), `openai` (DALL-E, GPT image), `google` (Imagen, Gemini image),
  `qwen` (Alibaba), `seedream` (ByteDance), `hunyuan` (Tencent), `kling` (Kuaishou), `grok` (xAI),
  `firefly` (Adobe), `ideogram`, `gan`, `other_diffusion`. Families, not exact model ids, are defined in
  `config/modes.toml`.
- Each request also asks Jev Box for the **most telling artifact region**. It's shown only when the
  verdict isn't authentic, because Box always returns a box.

## Setup

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # if Rust isn't installed
cp .env.example .env            # then edit .env (see below)
cargo build --release
```

`.env` keys:

| key | required | purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | yes | reaches Jev through OpenRouter's Decisions API |
| `JEV_MODEL` | no | model id; defaults to `~typesafe/jev-latest` (alias for the newest release) |
| `HF_TOKEN` | no | only for gated Hugging Face datasets or higher download rate limits |

If `cargo` isn't on your PATH after installing rustup, run `. "$HOME/.cargo/env"` (or open a new shell).

## Web UI

```bash
cargo run --release -- serve                 # http://127.0.0.1:8080 (default port)
cargo run --release -- serve --port 9000     # pick another port
```

Open the printed URL, then **drop an image** onto the panel (or click to choose, or paste with ⌘V/Ctrl-V).
Accepts PNG, JPEG, or WebP. Use the **Mode 1 / Mode 2** toggle top-right.

You'll see the verdict, a probability bar per option, and — when the verdict isn't authentic/real — a
blue box marking the region Jev found most telling, labelled with its confidence (e.g. `artifact · 72%`).
Below that: the served model, latency, cost, and whether the image was sent byte-for-byte or resized.

**Logos.** Each generator family and each classifier is shown with its logo, from Wikimedia Commons
(sources and licenses in [`static/logos/ATTRIBUTION.md`](static/logos/ATTRIBUTION.md)); families with no
logo on Commons (TypeSafe, Black Forest Labs, Ideogram, GAN, other) get a text badge.

**Model dropdown.** The panel has a model selector: **TypeSafe Jev** (default, with the Box artifact
region) or **Perplexity Decider** (`perplexity/pplx-decider-v1.2`, choice only — Box is Jev-only).
Change or disable the second model with `serve --compare-model <id>` (`--compare-model ""` to hide it).

Behaviour worth knowing:

- **Switching modes or models doesn't re-classify.** Each image's result is cached per (model, mode), so flipping Mode 1 ↔ 2
  shows the stored result instantly instead of making (and paying for) another call. Loading a new image
  clears the cache.
- **Mode 2 is conditional on Mode 1, so the two can't contradict each other.** Mode 2 ("which
  generator?") only makes sense once Mode 1 has said "generated", so selecting Mode 2 always uses Mode 1's
  answer for the same image and model, running Mode 1 first if needed:
  - Mode 1 = **authentic** → Mode 2 shows **real**, taken from Mode 1, with a note and **no extra API call**.
  - Mode 1 = **generated** → Mode 2 runs with `real` removed, so the model must name a generator.

  This holds whichever mode you open first. It applies to the web UI; `detect --mode 2` and
  `eval --mode 2` call Mode 2 directly (eval needs the unconstrained answer to score attribution against
  ground-truth labels).

The server binds to `127.0.0.1` only — it is not reachable from other machines. **Stop it with Ctrl-C**
(or, if backgrounded: `lsof -ti:8080 | xargs kill`).

## One-shot CLI

```bash
cargo run --release -- detect photo.jpg --mode 1   # prints JSON to stdout
cargo run --release -- detect photo.jpg --mode 2
```

## Evaluate on Hugging Face datasets (Rust harness)

Per-dataset accuracy, F1, confusion matrix, Box IoU, latency, and cost. Smoke-test with `--limit` first.

```bash
cargo run --release -- fetch  --dataset tiny-genimage --per-class 50
cargo run --release -- eval   --dataset tiny-genimage --mode 1 --limit 5 --run-id smoke   # cheap check
cargo run --release -- eval   --dataset tiny-genimage --mode 2 --run-id tg-m2             # full run
cargo run --release -- report --run-id tg-m2                                              # re-render report
```

| key | dataset | used for |
|---|---|---|
| `tiny-genimage` | TheKernel01/Tiny-GenImage | Mode 1 + Mode 2 (8 generators + real) |
| `community-forensics` | OwensLab/CommunityForensics-Eval | harder held-out set (NSFW-flagged rows dropped) |
| `openimages-inpainted` | XAI/OpenImages-Inpainted | Box IoU against the inpainted bbox |
| `coco-inpainted` | KhangTruong/COCO-inpainted | Box IoU against the inpainting mask |

Each sample is deterministic (`--seed`). Runs resume (rows already done are skipped; `--overwrite` redoes
them). `runs/<id>/results.jsonl` is append-only and keeps every raw Jev response; `report.md` has accuracy,
per-class P/R/F1, the confusion matrix, Box IoU, p50/p95 latency, and cost per 1k images (from `usage.cost`).

## Binary precision/recall across datasets (Python harness)

`scripts/binary_eval.py` pools several datasets into one balanced generated-vs-authentic set and scores
each image through the Rust `detect` binary (Mode 1), so image prep, retries, and key redaction match the
real detector. Pure stdlib — no extra Python packages. Reports precision, recall, F1, and a per-source
accuracy breakdown for the `generated` class.

```bash
# build the binary the harness calls, and set OPENROUTER_API_KEY in .env, first
cargo build --release

python3 scripts/binary_eval.py --limit 10            # cheap smoke test (~$0.001)
python3 scripts/binary_eval.py --target 5000         # full run; balances to whatever's available
python3 scripts/binary_eval.py --skip-fetch          # reuse already-downloaded samples
python3 scripts/binary_eval.py --overwrite           # re-score from scratch
```

Folder-structured datasets (one folder per class, common on Kaggle) go through
`scripts/folder_dataset.py`, which samples N per class and writes the same manifest `fetch` does:

```bash
python3 scripts/folder_dataset.py --key kg-cifake --local data/kg-cifake/raw --gen test/FAKE --real test/REAL
python3 scripts/folder_dataset.py --key kg-tristan --kaggle tristanzhang32/ai-generated-images-vs-real-images \
    --gen test/fake --real test/real            # downloads only the sampled files
python3 scripts/binary_eval.py --datasets kg-cifake --target 1000
```

Key flags: `--datasets a,b` (score specific already-fetched dataset keys instead of the default pool),
`--model <id>` + `--no-box` (compare another decision model), `--shards N --shard-index K` (parallel
workers; `partial_metrics.py <out-dir>` combines them), `--target N` (total images, balanced across the two classes), `--limit N` (cap scored images),
`--concurrency N` (parallel `detect` calls, default 8), `--seed N`, `--out DIR` (default `runs/binary-eval`).
It's resumable — errored rows are retried on the next run; successful verdicts are not re-scored. Output is
`results.csv` (one row per image) plus `summary.json`. The datasets and sample sizes it pools are the
`DATASETS` list near the top of the script; edit there to change the mix.

## Measured results (live API, Oct 2026)

Full write-up — every dataset, method, caveats, and reproduce commands — is in
**[docs/RESULTS.md](docs/RESULTS.md)**. Example outputs are in [docs/showcase/](docs/showcase/).

Binary generated-vs-authentic, Jev vs Perplexity Decider on identical images (accuracy):

| dataset | n | Jev | Perplexity |
|---|---|---|---|
| GenImage + CommunityForensics | 1,644 | **0.837** | 0.676 |
| Kaggle AI-vs-Human (stock photos) | 4,000 | **0.831** | 0.696 |
| AI art vs real art (OmAlve) | 868 | 0.782 | **0.856** |
| Face-swap deepfakes (Hemg) | 1,000 | 0.576 | 0.504 |
| tristanzhang32 AI-vs-real (Kaggle) | 1,000 | **0.906** | 0.845 |
| CIFAKE, 32×32 (Kaggle) | 1,000 | 0.577 | 0.506 |

Jev is high-recall, Perplexity high-precision (it almost never flags a real image, but misses many
AI ones). Face swaps and tiny 32×32 images (CIFAKE) are blind spots for both. Cost is about **$0.05 per 1,000 images**; median
latency ~450 ms. Mode 2 (which generator) is much harder: ~0.38 accuracy on a small sample.

## Notes

- Images already inside Jev's limits (PNG/JPEG, **280–1568 px per side**, 78,400–2,458,624 px total) are sent
  byte-for-byte, so generator fingerprints survive. Anything else is EXIF-rotated, resized with Lanczos, and
  sent as lossless PNG. (280 = √78,400; the live API rejects a short side in [256, 279] even though an
  OpenRouter doc says 256.)
- Jev Box always returns a box, even on authentic images, so the box is only surfaced when the verdict is
  not authentic/real.
- `JEV_MODEL` defaults to `~typesafe/jev-latest`. Every result records the dated snapshot that actually
  served it, so results stay reproducible as the alias moves.
- Datasets and prompts are configured in `config/datasets.toml` and `config/modes.toml` — no recompile needed.
- `data/`, `runs/`, and `.env` are gitignored. Check each dataset's license before reusing its images.
