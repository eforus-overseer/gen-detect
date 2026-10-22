# jev-gen-detect — showcase

Real detector output on AI-generated images. The verdict banner and the blue **Jev Box**
artifact region (with its confidence) are drawn on each image by the detector; Box is shown
only when the verdict isn't authentic.

## Live web UI

A single classification through `cargo run -- serve`, captured with Playwright. Verdict
**generated (78%)**, probability bars, the blue artifact box on the most telling region, and
the per-request metadata (served model, latency, cost, sent size).

![live UI classification](img/ui-live-classification.png)

## Model dropdown: Jev vs Perplexity on the same image

Same AI-generated image, two models. Jev flags it **generated** with an artifact box; Perplexity
Decider calls it **authentic** (no box — Box is Jev-only). This matches the benchmarks: Jev favors
recall, Perplexity favors precision.

| TypeSafe Jev | Perplexity Decider |
|---|---|
| ![jev](img/ui-model-jev.png) | ![pplx](img/ui-model-pplx.png) |

## Annotated examples (Mode 1)

All four are AI-generated (Gemini / ChatGPT), correctly flagged `generated` with the artifact box.

| image | verdict |
|---|---|
| ![](img/ai-gemini-1.jpg) | generated · 98% |
| ![](img/ai-gemini-2.jpg) | generated · 98% |
| ![](img/ai-chatgpt-1.jpg) | generated · 66% |
| ![](img/ai-chatgpt-2.jpg) | generated · 86% |

> These are synthetic (AI-generated) images, safe to include. The full local example set
> (`docs/examples/`, which includes real photos) stays gitignored. Annotated with
> `scripts/annotate_examples.py`; the UI shot with Playwright via `cargo run -- serve`.
