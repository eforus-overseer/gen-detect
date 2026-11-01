# gen-detect

Personal project (GitHub: `eforus-overseer/gen-detect`, private; formerly `jev-gen-detect`). It's an
AI-generated-image detector built on decision models (TypeSafe Jev with Jev Box, Perplexity Decider,
Cloudflare Clef) reached through OpenRouter's Decisions API. Rust.
Design: `docs/specs/2026-10-20-jev-gen-detect-design.md`.

## Hard rules

- **No AI/assistant attribution anywhere.** No "Generated with Claude Code", no
  `Co-Authored-By: Claude`, no "made by AI" in commits, PR titles/bodies, issues, comments, or code.
- **Identity:** commits use `eforus-overseer <eforus-overseer@users.noreply.github.com>` (set in
  the local git config). Never use a work identity or work email here.
- **GitHub:** use the `eforus-overseer` account. The shell may have a stale `GITHUB_TOKEN`; run
  gh as `GH_TOKEN=$(env -u GITHUB_TOKEN gh auth token -u eforus-overseer) gh ...`.
- Secrets stay in `.env` (gitignored). `data/` and `runs/` are never committed.
- `serve` binds to `127.0.0.1` only.
- Cost: smoke-test with `--limit 5` before any full eval.

## Jev facts (verified 2026-10-20)

- `POST https://openrouter.ai/api/alpha/decisions`, Bearer `OPENROUTER_API_KEY`.
- Images go inline in `state`: `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`.
- Box returns 0-1 `{top,bottom,left,right}` + `confidence`, and **always returns a box** (no "not
  found"), so only ask it when the verdict isn't authentic.
- Image constraints: PNG/JPEG, 280-1568 px per side, 78,400-2,458,624 px total, max 16 MiB.
  (280 = sqrt(78,400); the live API rejects a short side in [256,279] despite a doc saying 256.
  Images within limits are sent byte-for-byte; others are resized/padded. See `src/image_prep.rs`.)

## Commands

- `cargo test`
- `cargo run --release -- serve` | `fetch` | `eval` | `detect` (see README for each)
- `cargo run --release -- serve` runs the UI on 127.0.0.1:8080; stop with Ctrl-C (or
  `lsof -ti:8080 | xargs kill` if backgrounded).
- `python3 scripts/binary_eval.py --limit 10` — Python precision/recall harness (smoke-test first);
  drives the release `detect` binary, so build it first. Full run: `--target 5000`.

Conventional commits: `feat(scope): ...`, `fix(scope): ...`.
