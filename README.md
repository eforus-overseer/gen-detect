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

- Images already inside Jev's limits (PNG/JPEG, 280-1568 px per side) are sent byte-for-byte, so generator
  fingerprints survive. Anything else is EXIF-rotated, resized with Lanczos, and sent as lossless PNG.
- `JEV_MODEL` defaults to `~typesafe/jev-latest`. Every result records the dated snapshot that served it.
- The server only binds to `127.0.0.1`.
