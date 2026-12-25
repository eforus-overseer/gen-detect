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

**Metadata present: a real ChatGPT image with its C2PA manifest.** A
[ChatGPT image of a cat on a skateboard](https://github.com/contentauth/example-assets/blob/main/images/ChatGPT_Image.png)
from the Content Authenticity Initiative's example assets (MIT) still carries its original C2PA
manifest: claim generator **ChatGPT**, software agent **GPT-4o**, signer **OpenAI**. With **Check file
metadata first** on, the UI answers **Openai** in Mode 2 in 5 ms at $0.000000, with no model call.
The signature is intact, but OpenAI's signer is not on the bundled trust list and its signing
certificate has expired, so the card says **signed, signer not verified**.

![Mode 2 answered from a ChatGPT image's C2PA manifest](img/ui-chatgpt-c2pa-metadata.png)

These two images were posted on X as "Muse Image 2" generations
([post](https://x.com/chrisonss/status/2136104641221755345) and the
[earlier post it quotes](https://x.com/chrisonss/status/2135716125165957139)). Neither JPEG carries
EXIF, XMP or C2PA data, so with **Check file metadata first** on, TypeSafe Jev classifies the pixels
and flags both **generated** in Mode 1.

| jungle-stream image → generated · 78.0% | coastal image → generated · 80.0% |
|---|---|
| ![](img/ui-muse-image2-jungle-mode1.png) | ![](img/ui-muse-image2-coast-mode1.png) |

**Mode 2 on the same two images (open-set attribution).** Muse Image 2 is not one of the 15 Mode 2
options, so the models can only name the closest family they know. In the UI, Mode 2 runs only after
Mode 1 says *generated*, with `real` removed. TypeSafe Jev picks **Midjourney** for both: 39.0% for the
jungle-stream image (then Flux 22.0%) and 25.0% for the coastal image (then Grok 22.0%, Flux 19.0%).

| jungle-stream image → Midjourney · 39.0% | coastal image → Midjourney · 25.0% |
|---|---|
| ![](img/ui-muse-image2-jungle-mode2.png) | ![](img/ui-muse-image2-coast-mode2.png) |

Through the `detect --mode 2` CLI, which scores all 15 options including `real` and is not gated on Mode 1:

| model | jungle-stream image | coastal image |
|---|---|---|
| TypeSafe Jev (`jev-1.16`) | midjourney 32%, real 24%, flux 14% | real 25%, flux 18%, midjourney 16%, grok 15% |
| Gemini Decision 1 | flux 41.7%, midjourney 16.0%, real 11.3% | real 46.9%, flux 14.8%, midjourney 11.1% |
| Perplexity Decider | real 59.6%, flux 11.8%, midjourney 7.2% | real 51.9%, flux 13.8%, google 6.8% |
| OpenAI GPT-6 Luna (direct, `gpt-6-luna`) | real 31%, stable_diffusion 24%, flux 16%, midjourney 11%, openai 10% | real 92%, stable_diffusion 3% |

In Mode 1, GPT-6 Luna calls both images **authentic**: generated 28% / authentic 72% for the jungle-stream image, and generated 1% / authentic 99% for the coastal image.

The top pick changes with the model and the probability is spread thin: attribution is much harder
than real-vs-generated detection, especially for a generator outside the option set.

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

## Sample gallery: 50 GPT-6 Luna true positives

`cargo run -- serve` shows a scrollable gallery under the drop area with 50 AI-generated benchmark
images that GPT-6 Luna correctly called generated in Mode 1 (20 Defactify, 11 Tiny-GenImage,
13 Community Forensics, 6 AI art). Dataset filter chips narrow it, and clicking a thumbnail loads
the image and classifies it with the selected model and mode. The images and their manifest are in
[`static/samples/`](../../static/samples/).
