# gen-detect — showcase

Real detector output on AI-generated images. The verdict banner and the red **Jev Box**
regions (the most telling artifacts) are drawn on each image by the detector; boxes are shown
only when the verdict isn't authentic.

## Live web UI

A single classification through `cargo run -- serve`, captured with Playwright. A chocolate-lab
photo that Jev flags **generated** (a borderline ~66% call): the verdict, probability bars, a red
box on the most telling region (the mouth), and the per-request metadata.

![live UI classification](img/ui-live-classification.png)

## Model dropdown: Jev vs Perplexity on the same image

The same chocolate-lab image, two models. Jev flags it **generated** with a red box; Perplexity
Decider calls it **authentic** (no box — Box is Jev-only). This matches the benchmarks: Jev favors
recall, Perplexity favors precision.

| TypeSafe Jev | Perplexity Decider |
|---|---|
| ![jev](img/ui-model-jev.png) | ![pplx](img/ui-model-pplx.png) |

## Any model in the dropdown: Gemini Decision 1, Mode 2

The dropdown holds 7 decision models: Jev, Perplexity, Clef, Gemini Decision 2 and 1, Liquid D1 Ultra and
Microsoft Decision 1.1. In this screenshot Gemini Decision 1 attributes a generated portrait to Flux at 37%,
with Midjourney second at 23%. It cost $0.000157 and took 963 ms. The image was wider than the API allows,
so it was resized to 1568×466 before sending.

![Gemini Decision 1, Mode 2 — Flux 37%](img/ui-gemini-mode2-flux.png)

## Generator families with logos (Mode 2)

Mode 2 distinguishes 15 model families, each with its logo (text badges where none is wired up), showing
the top 5 with a "show more" toggle. Note how thinly the probability spreads — no family is a clear winner.
Attribution remains much harder than real-vs-generated detection; more classes make the output more
specific, not more accurate.

![Mode 2 with family logos](img/ui-logos-mode2.png)

## File metadata first: when the file has no metadata, the pixels decide

Before any model call, the UI reads the uploaded file's own metadata (C2PA, AIGC label, XMP/IPTC,
EXIF, PNG text). If it names a generator, the metadata answers and no model is called. If it
doesn't, the pixels are classified as usual.

These two images were posted on X as "Muse Image 2" generations
([post](https://x.com/chrisonss/status/2136104641221755345) and the
[earlier post it quotes](https://x.com/chrisonss/status/2135716125165957139)). Neither JPEG carries
EXIF, XMP or C2PA data, so with **Check file metadata first** on, TypeSafe Jev classifies the pixels
and flags both **generated** in Mode 1.

| jungle-stream image → generated · 78.0% | coastal image → generated · 80.0% |
|---|---|
| ![](img/ui-muse-image2-jungle-mode1.png) | ![](img/ui-muse-image2-coast-mode1.png) |

## Mode 2 follows Mode 1

Mode 2 (which generator) is conditional on Mode 1, so the two always agree. On a real photo, opening
Mode 2 runs Mode 1 first; Mode 1 says authentic, so Mode 2 shows **real** with no second API call
(left). On an AI image, Mode 1 says generated, and only then does Mode 2 run, with `real` removed, so it
names a generator (right).

| real photo → Mode 2 = real (from Mode 1) | AI image → Mode 2 names a generator |
|---|---|
| ![](img/ui-mode2-gated-real.png) | ![](img/ui-mode2-gated-generator.png) |

## Annotated examples (Mode 1)

Four AI-generated disinformation images, correctly flagged `generated`, each with the red box on
the most telling region.

| image | what it is | verdict |
|---|---|---|
| ![](img/disinfo-ballot-cnn.jpg) | fake CNN "ballot fraud" graphic | generated · 100% |
| ![](img/disinfo-climate-cnn.jpg) | fake CNN "climate task force" | generated · 96% |
| ![](img/disinfo-political-cartoon.jpg) | AI political propaganda cartoon | generated · 100% |
| ![](img/disinfo-fake-portrait.jpg) | synthetic executive portrait | generated · 96% |

> These are synthetic (AI-generated) images, safe to include. The full local example set
> (`docs/examples/`, which includes real photos) stays gitignored. Annotated with
> `scripts/annotate_examples.py`; UI shots with Playwright via `cargo run -- serve`.
