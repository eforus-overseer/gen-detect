# jev-gen-detect — Design

Date: 2026-10-20
Status: approved (brainstorm), pending implementation plan

## Goal

A fast, local AI-generated-image detector built on TypeSafe **Jev Image** (multimodal `choice`)
and **Jev Box** (`box` localization), reached through OpenRouter. It has a local web UI for
single images and a batch eval harness that scores the detector on Hugging Face datasets.

It's a personal POC, published on GitHub as `eforus-overseer/jev-gen-detect` (public).

## Non-goals

- Training or fine-tuning a model. Jev is used as-is.
- Public serving. The server binds to `127.0.0.1` only.
- Generator-level ground truth for Box (no dataset provides it).

## Jev access (verified 2026-10-20)

- Endpoint: `POST https://openrouter.ai/api/alpha/decisions`, `Authorization: Bearer $OPENROUTER_API_KEY`.
- Model: `JEV_MODEL` env, default `~typesafe/jev-latest` (alias that tracks the newest release;
  currently `typesafe/jev-1.14`). Box requires Jev 1.14+. Every result records the
  **resolved** model id from the response, so the alias is reproducible after the fact.
- Images go inline in `state` as `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`.
- Box returns `{top,bottom,left,right}` as 0–1 fractions from the top-left corner, plus `confidence`.
  **Box has no "not found" answer.** It always returns a box, so it is only asked when the
  verdict is not authentic/real.
- Pricing: input tokens only, output is free. `usage.cost` (USD) is included in each response
  and summed in reports.
- Requests containing images run in Jev's "long-context mode" (slower, less accurate per
  TypeSafe). That's expected, and it's why latency is measured.

## Modes

Both modes are defined in `config/modes.yaml` (instructions and criteria), so prompts can be
changed without recompiling.

| Mode | Question | Options |
|------|----------|---------|
| 1 — binary | `choice` | `generated`, `authentic` |
| 2 — generator attribution | `choice` | `real`, `midjourney`, `stable_diffusion`, `dalle`, `gan`, `other_diffusion` |

**Box step (both modes):** when the verdict is not `authentic`/`real`, a second request asks a
`box` question for "the region with the most telling generation artifact (e.g. malformed
hands, garbled text, broken texture, impossible geometry)". The UI draws it, and the eval stores it.

## Datasets

Each dataset has an adapter that maps its source labels to mode classes through `config/datasets.yaml`.

| Key | HF id | Use |
|-----|-------|-----|
| `tiny-genimage` | `TheKernel01/Tiny-GenImage` | Primary set for Mode 1 and Mode 2 (`label`, `generator`) |
| `community-forensics` | `OwensLab/CommunityForensics-Eval` | Harder held-out set (`label`, `model_name`, `architecture`); **drop rows where `nsfw_flag` is set** |
| `openimages-inpainted` | `XAI/OpenImages-Inpainted` | Box localization track: IoU against `bbox_original` |
| `coco-inpainted` | `KhangTruong/COCO-inpainted` | Box localization track: IoU against the bounding rectangle of `mask` |

Mapping example for GenImage: `sd14`/`sd15`/`wukong` → `stable_diffusion`; `adm`/`glide`/`vqdm` →
`other_diffusion`; `biggan` → `gan`; `midjourney` → `midjourney`; real → `real`. The exact
generator index→name mapping is checked against the dataset card during implementation.

## Architecture

A single Rust binary, `jev-gen-detect`, organized as a cargo workspace with a lib crate plus a thin bin.

### Subcommands

- `serve [--port 8080]`: axum on `127.0.0.1`. Serves one embedded static page (HTML/JS, no
  build step) with drag-and-drop, a Mode 1 / Mode 2 toggle, the verdict, per-option probability bars,
  a canvas Box overlay, cost, latency, and the resolved model. API: `POST /api/detect` (multipart image + mode).
- `fetch --dataset <key> --per-class N --seed S`: downloads parquet shards with `hf-hub`,
  samples balanced classes deterministically, and writes `data/<key>/manifest.jsonl` plus image files.
  Running it again with the same args is a no-op.
- `eval --mode 1|2 --dataset <key> [--limit N] [--concurrency 8] [--overwrite] [--no-box]`:
  writes `runs/<run_id>/results.jsonl` (one line per image: id, truth, raw response, parsed
  answer, latency, cost, timestamp). It resumes by skipping ids already present. Raw responses
  are never overwritten unless `--overwrite` is passed. It finishes by writing `report.md` +
  `report.json`. `--run-id` is how an existing run is resumed.
- `detect <image> --mode 1|2`: one-shot, prints JSON.

### Library modules (each is independently testable)

- `config`: loads `.env` and the YAML configs.
- `image_prep`: decodes, converts to RGB, resizes and pads so each side is within 280–1568 px,
  and re-encodes PNG/JPEG under 16 MiB. Animated images are rejected. Errors happen before any API spend.
- `jev_client`: the OpenRouter Decisions client (reqwest + tokio). It retries 429/5xx with
  exponential backoff and jitter, and caps concurrency with a semaphore. It returns typed answers
  plus `usage` and the resolved model.
- `modes`: builds the question payloads from `modes.yaml` and parses the answers into a `Verdict`.
- `datasets`: per-dataset adapters that map labels and handle the `nsfw_flag` filter.
- `metrics`: accuracy, per-class precision/recall/F1, confusion matrix, IoU, latency p50/p95, cost.
  Pure functions.
- `report`: renders markdown and JSON.

### Data flow

image → `image_prep` → `modes` (choice payload) → `jev_client` → verdict →
(if not authentic) box payload → `jev_client` → box → result line / UI response.

## Error handling

- A failure on one row is recorded as `status: "error"` with a message, and the batch continues.
- Invalid or oversized images are rejected locally (`status: "skipped_invalid"`), with zero cost.
- Auth/config errors (missing key, unknown model) fail fast before the batch starts. The
  first request acts as a probe.

## Testing

- `cargo test`: unit tests for `image_prep` (bounds, aspect ratio, format), `metrics` (golden values),
  `modes` (payload snapshots and answer parsing), dataset label mapping; `jev_client` against
  `wiremock` (success, 429 retry, 5xx, malformed body).
- Live smoke test: `eval --mode 1 --dataset tiny-genimage --limit 5` before any full run.

## Repo conventions

- Layout: `crates/`, `config/`, `docs/`, `static/`, `tests/`. `.env.example` documents
  `OPENROUTER_API_KEY` and `JEV_MODEL`.
- Gitignored: `.env`, `data/`, `runs/`, `target/`.
- No AI/assistant attribution in commits, PRs, issues or code (hard rule in `CLAUDE.md`).
- Conventional commit messages (`feat(scope): ...`).
