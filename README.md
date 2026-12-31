# GenDetect: Same Image. Different Verdicts.

[![GenDetect compares AI image detectors on the same inputs. In one demo example, Jev says generated and Decider says authentic. Illustration.](docs/showcase/img/gen-detect-readme.png)](https://eforus-overseer.github.io/gen-detect/)

**GenDetect is a Rust CLI, local web app, and benchmark for AI-generated image detection.** Run the same image through different models, inspect their scores, and see where they disagree.

[Explore the demo gallery](https://eforus-overseer.github.io/gen-detect/#demo) · [Run locally](#setup) · [Read the full results](docs/RESULTS.md)

| Task | What GenDetect shows |
|---|---|
| **Whole-image detection** | Six decision models compared across seven datasets, with a separate partial run for GPT-6 Luna. |
| **Generator attribution** | Scores across 15 candidate families. A top guess is not proof of origin. |
| **Face modification** | A separate [benchmark](face-mod/README.md) for edits that may affect just one part of an otherwise real image. |

### What the benchmark makes clear

In the whole-image detection benchmark, **Gemini Decision 1 scored 0.979 F1 on stock photos**. On the Hemg face-swap set, **Jev led with 0.441 F1**. These are different datasets and different winning models, both tested with the whole-image setup. For edits to part of an image, see the separate [face-modification benchmark](face-mod/README.md).

**Try it:** after [setup](#setup), run `cargo run --release -- serve` and choose a sample or upload your own. The app runs locally; images that need model inference are sent to the selected API provider.

## Web UI

### Same image. Different verdicts.

TypeSafe Jev flags this example as generated and highlights a region. Perplexity Decider calls it authentic. This is one comparison, not a verdict you should rely on by itself.

| TypeSafe Jev → generated (with box) | Perplexity Decider → authentic (no box) |
|:---:|:---:|
| ![Jev verdict — generated](docs/showcase/img/ui-model-jev.png) | ![Perplexity verdict — authentic](docs/showcase/img/ui-model-pplx.png) |

<details>
<summary>UI walkthrough, supported models, and provenance examples</summary>

Drop, pick or paste an image (PNG, JPEG, WebP or AVIF), choose a model and a mode, and get an instant verdict with probability bars. For Jev you also get an artifact-region overlay.

**Sample gallery: 50 AI-generated samples.** Under the drop area, `serve` shows a scrollable gallery of 50 AI-generated benchmark images that you can test with any model in the dropdown: 20 from Defactify (SD 2.1, SDXL, SD 3, DALL-E 3, Midjourney), 11 from Tiny-GenImage, 13 from Community Forensics and 6 from AI art (OmAlve). Filter chips narrow the gallery by dataset. Clicking a thumbnail loads that image and classifies it with the selected model and mode, like a dropped file, and a note under the gallery shows its dataset, generator and ground truth. The images are in [`static/samples/`](static/samples/) with [`samples.json`](static/samples/samples.json) (id, dataset, stratum, generator, truth), embedded in the binary and served at `GET /api/samples` and `GET /samples/<file>`. They are resized copies (at most 720 px, JPEG quality 82) of images from the Hugging Face datasets, which keep their own licenses (Tiny-GenImage and Community Forensics are CC BY-NC-SA 4.0); see [`static/samples/ATTRIBUTION.md`](static/samples/ATTRIBUTION.md).

| Dropdown label | OpenRouter model | Box |
|---|---|:---:|
| TypeSafe Jev (default) | `~typesafe/jev-latest` | ✅ |
| Perplexity Decider | `perplexity/pplx-decider-v1.2` | — |
| Cloudflare Clef | `cloudflare/clef` | — |
| Gemini Decision 2 (not in the seven-dataset whole-image table) | `google/gemini-decision-2` | — |
| Gemini Decision 1 | `google/gemini-decision-1` | — |
| Liquid D1 Ultra | `liquid/d1-ultra` | — |
| Microsoft Decision 1.1 | `microsoft/microsoft-decision-1.1` | — |
| OpenAI GPT-6 Luna (direct, only when `OPENAI_API_KEY` is set) | `gpt-6-luna` on OpenAI directly | — |

![Live UI classification — a chocolate-lab image flagged generated, red box on the most telling region](docs/showcase/img/ui-live-classification.png)

**Any model, either mode.** Here Gemini Decision 1 runs Mode 2 on a generated portrait. Flux leads at 37%, then Midjourney at 23%. The footer shows the dated snapshot that answered, the latency, the cost per call ($0.000157), and the size actually sent: the wide image was resized to 1568×466.

![Gemini Decision 1 in Mode 2 — a generated portrait attributed to Flux at 37%, then Midjourney 23%](docs/showcase/img/ui-gemini-mode2-flux.png)

**Mode 2 — 15 generator families with logos.**

![Mode 2 with generator logos](docs/showcase/img/ui-logos-mode2.png)

**Mode 2 follows Mode 1.** If Mode 1 says *authentic*, Mode 2 shows *real* with no extra API call (left). If Mode 1 says *generated*, Mode 2 names the generator (right).

| Authentic image → Mode 2 = real | Generated image → Mode 2 names a generator |
|:---:|:---:|
| ![Mode 2 gated — real](docs/showcase/img/ui-mode2-gated-real.png) | ![Mode 2 gated — generator named](docs/showcase/img/ui-mode2-gated-generator.png) |

**File metadata first, then pixels.** Before any model call, the UI reads the uploaded file's own metadata. If that names the generator, the metadata answers and no model is called ($0). If it doesn't, the pixels are classified as usual. The **Check file metadata first** checkbox (on by default) turns this off. Metadata is checked in this order, and the first field that names a generator wins:

1. a **C2PA** manifest (signer, claim generator, software agent, digital source type), with its signature checked against the bundled [C2PA trust list](config/c2pa-trust-anchors.pem);
2. the Chinese **AIGC** label;
3. **XMP/IPTC** (`Credit`, `CreatorTool`, `DigitalSourceType`);
4. **EXIF** (`Make`, `Software`);
5. **PNG text** from A1111 and ComfyUI (model and checkpoint names only, never the prompt).

The card says how much to trust the answer:

- **trusted C2PA**: the signature is intact and the signer chains to the C2PA trust list.
- **signed, signer not verified**: the signature is intact, but anyone can make one (c2patool ships a public test certificate). Treat it like a plain field.
- **unsigned**: a plain text field anyone can add, edit or strip, or a C2PA manifest whose signature or content hash is broken.

Only a **trusted** camera capture can make the metadata answer *authentic*. An unverified "camera capture" claim is shown, and the pixels decide. A capture later edited with AI reads as *generated, edited with AI*.

Captions, artist and creator names are never matched, because a photo of the aurora isn't Grok and "Flux Photography" isn't FLUX. A bare company name never counts on its own either, since a Pixel phone photo has `Make: Google`. If the metadata says "AI-made" but names no generator, Mode 2 still classifies the pixels and notes what the metadata said. Rules live in [`config/provenance.toml`](config/provenance.toml).

**Metadata present: a real ChatGPT image with its C2PA manifest.** This [ChatGPT image of a cat on a skateboard](https://github.com/contentauth/example-assets/blob/main/images/ChatGPT_Image.png) from the Content Authenticity Initiative's [example assets](https://github.com/contentauth/example-assets) (MIT) still carries its original C2PA manifest: claim generator **ChatGPT**, software agent **GPT-4o**, signer **OpenAI**. With **Check file metadata first** on, the UI reads the manifest and answers **Openai** in Mode 2 in 5 ms at $0.000000, with no model call. The signature is intact, but OpenAI's signer is not on the bundled C2PA trust list and its signing certificate has expired, so the card says **signed, signer not verified**.

![Mode 2 answered from the file's own C2PA manifest: a ChatGPT image of a cat on a skateboard, Openai, signed by OpenAI, signer not verified, no model call](docs/showcase/img/ui-chatgpt-c2pa-metadata.png)

**Example: photorealistic images with no metadata.** Two images posted on X as "Muse Image 2" generations ([post](https://x.com/chrisonss/status/2136104641221755345) and the [earlier post it quotes](https://x.com/chrisonss/status/2135716125165957139)). Neither JPEG carries EXIF, XMP or C2PA data, so with **Check file metadata first** on, the metadata step finds nothing and TypeSafe Jev classifies the pixels. In Mode 1 it flags both **generated**: 78.0% for the jungle-stream image (confidence 56%, 3 regions flagged) and 80.0% for the coastal image (confidence 60%, 1 region flagged). Both files were resized to 1176×1568 before sending.

| Jungle-stream image → generated 78.0% | Coastal image → generated 80.0% |
|:---:|:---:|
| ![Jev Mode 1 on the Muse Image 2 jungle-stream image: generated 78.0%, red boxes on the face, hands and hip](docs/showcase/img/ui-muse-image2-jungle-mode1.png) | ![Jev Mode 1 on the Muse Image 2 coastal image: generated 80.0%, red box on the raised hand and hair](docs/showcase/img/ui-muse-image2-coast-mode1.png) |

**Mode 2 on the same two images (open-set attribution).** Muse Image 2 is not one of the 15 Mode 2 options, so the models can only name the closest family they know. In the UI, Mode 2 runs only after Mode 1 says *generated*, with `real` removed, so it has to name a generator. TypeSafe Jev picks **Midjourney** for both: 39.0% for the jungle-stream image (then Flux 22.0%) and 25.0% for the coastal image (then Grok 22.0%, Flux 19.0%). Neither is a confident attribution.

| Jungle-stream image → Midjourney 39.0% | Coastal image → Midjourney 25.0% |
|:---:|:---:|
| ![Jev Mode 2 on the Muse Image 2 jungle-stream image: Midjourney 39.0%, Flux 22.0%](docs/showcase/img/ui-muse-image2-jungle-mode2.png) | ![Jev Mode 2 on the Muse Image 2 coastal image: Midjourney 25.0%, Grok 22.0%, Flux 19.0%](docs/showcase/img/ui-muse-image2-coast-mode2.png) |

The same images through the `detect --mode 2` CLI, which scores all 15 options including `real` (unlike the UI, it is not gated on Mode 1):

| model | jungle-stream image | coastal image |
|---|---|---|
| TypeSafe Jev (`jev-1.16`) | midjourney 32%, real 24%, flux 14% | real 25%, flux 18%, midjourney 16%, grok 15% |
| Gemini Decision 1 | flux 41.7%, midjourney 16.0%, real 11.3% | real 46.9%, flux 14.8%, midjourney 11.1% |
| Perplexity Decider | real 59.6%, flux 11.8%, midjourney 7.2% | real 51.9%, flux 13.8%, google 6.8% |

The probability is spread thin and the top pick changes with the model, which fits the benchmark finding that attribution is much harder than real-vs-generated detection, especially for a generator outside the option set.

This step is **UI only**. Evals and the benchmark numbers below stay pixel-only. An offline check (`gen-detect inspect-meta --dataset openfake`, no API calls) shows how much it would cover:

| dataset | files with a metadata answer | named generator agrees with label | Mode 1 agrees |
|---|---|---|---|
| OpenFake | 396 / 1,800 (22%); 8 trusted C2PA | 282 / 285 (98.9%) | 396 / 396 (100%) |
| real-vs-ai-art | 5 / 972 (0.5%) | — | 4 / 5 (one "real" file says `Software: stability.ai`) |
| Tiny-GenImage | 0 / 1,301 | — | — |

</details>

## Benchmark results

Across **seven datasets**, the six core models were scored on identical images. GPT-6 Luna was run on four of those datasets. Precision, recall, and F1 measure the positive class, `generated`.

![Operating points by dataset](docs/charts/operating-points-light.png)

F1 by dataset (best per row in bold; full precision/recall/confusion tables in [docs/RESULTS.md](docs/RESULTS.md)):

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

**Gemini Decision 1** has the best F1 on 5 of 7 sets with high recall *and* high precision. **Jev** keeps the lead on face swaps and CIFAKE, where every model is weak. **Perplexity, Clef and Liquid** are high-precision / low-recall, best when a false alarm is costly. **Microsoft** sits in the middle. **OpenAI GPT-6 Luna** (`gpt-6-luna`, run directly on OpenAI's Decisions API, see [Setup](#setup)) is scored on the four Hugging Face sets only; N/A marks the three Kaggle sets, which were not run. It is a high-precision / low-recall model: precision 0.989 on GenImage + CommunityForensics and 0.996 on Defactify, but recall 0.524 and 0.603 there. On AI art it reaches F1 0.848, close to the best models, and on face swaps it flags almost nothing (recall 0.004).

<details>
<summary>Benchmark charts and GPT-6 Luna threshold analysis</summary>

![Precision, recall and F1 by dataset](docs/charts/prf1-by-dataset-light.png)

**GPT-6 Luna ROC curves and thresholds.** At the default 0.5 verdict GPT-6 Luna looks weak on F1, but its saved per-image probabilities separate generated from real images well on three of the four sets; it is just conservative. The chart draws the full GPT-6 Luna ROC curve for each Hugging Face set (diamond = its default 0.5 verdict, ring = the threshold with the best F1). The other six models appear only as dots at their default 0.5 operating points, because only their confusion-matrix totals were saved, not per-image probabilities.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/luna-roc-dark.png">
  <img alt="Mode 1 ROC curves for GPT-6 Luna on GenImage + CommunityForensics, AI art, face swaps and Defactify, with the other six models shown as dots at their default 0.5 operating points" src="docs/charts/luna-roc-light.png">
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

A threshold here means "generated" when P(generated) is at least that value. The default verdict calls an image generated only when P(generated) is above 0.5. Curve data: [`docs/charts/results-roc-luna.json`](docs/charts/results-roc-luna.json).

</details>

### Dedicated Face-Modification Detector (`face-mod/`)

Because Mode 1 asks whether an *entire image* is AI-generated, every model underperforms on face-swap deepfakes where most of the frame is a real photograph. The standalone [`face-mod/`](face-mod/README.md) harness (`face-mod/detect_face_mod.py`) replaces the whole-image prompt with dedicated binary face-modification prompts (`direct` and `forensic`) and multi-view crops (`two_view`), benchmarked across **6 face-manipulation datasets** (`n = 5,500` balanced images, 0 API errors) and **all 7 active decision models**:

| Model | Hemg (1k) | ThinothW (1k) | FF++ (1k) | WildDF (1k) | DF40 (1k) | FFHQ (500) | **Macro AUROC** | **Macro F1@10%** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Decision 2** | **0.732** | **0.762** | 0.640 | **0.722** | 0.668 | **0.757** | **0.714** (+0.020) | **0.511** (+0.039) |
| **Microsoft Decision 1.1** | 0.720 | 0.716 | **0.686** | 0.712 | **0.724** | 0.571 | **0.688** (+0.046) | **0.445** (+0.042) |
| **Liquid D1 Ultra** | 0.597 | 0.741 | 0.651 | 0.721 | 0.595 | 0.717 | **0.670** (+0.015) | **0.407** (+0.014) |
| **GPT-6 Luna (ens.*)** | 0.727 | 0.696 | 0.606 | 0.678 | 0.570 | 0.707 | **0.664** (+0.033) | **0.435** (+0.103) |
| **Cloudflare Clef** | 0.588 | 0.678 | 0.649 | 0.653 | 0.699 | 0.673 | **0.657** (+0.024) | **0.379** (+0.032) |
| **TypeSafe Jev 1.14** | 0.566 | 0.701 | 0.651 | 0.609 | 0.688 | 0.670 | **0.647** (+0.017) | **0.379** (+0.013) |
| **Perplexity Decider v1.2** | 0.606 | 0.640 | 0.635 | 0.582 | 0.687 | 0.679 | **0.638** (+0.013) | **0.347** (+0.021) |

*Cells show Face-Mod AUROC; deltas in the macro columns are relative to Mode 1. GPT-6 Luna uses a 50/50 rank-average ensemble of `forensic` and `two_view`. The other models use the single-image Direct binary Face-Mod prompt.*

Every model improves macro AUROC and F1@FPR≤10% over Mode 1 baseline: **Gemini Decision 2** leads overall (`0.714` macro AUROC, `0.511` F1@10%, improving argmax F1 on **6/6 datasets**), **Microsoft Decision 1.1** (`~$0.017/1k`) leads on compressed multi-method benchmarks (**DF40 `0.724`**, **FF++ `0.686`**), **Liquid D1 Ultra** (`~$0.011/1k`) excels on ThinothW/WildDeepfake/FFHQ, and **Cloudflare Clef** (`0.659`) and **Perplexity Decider v1.2** (`0.619`) lead on DF40 single-frame face-reenactment. Full matrices, visual heatmap, TP/FP/FN/TN contact sheets, DF40 18-method and FF++ 5-method tables, sharpness controls, and threshold transfer are in [`face-mod/README.md`](face-mod/README.md) and [`face-mod/ERROR_ANALYSIS.md`](face-mod/ERROR_ANALYSIS.md).

**Which generator made it? (Mode 2)** Attribution is much harder than detection: no model goes above 0.43 macro-F1. The production question offers 15 generator families, but each dataset contains only 4 to 10, so we score three ways:
- **open:** all 15 offered.
- **open, re-picked:** the same answers, re-picked among the dataset's classes only, with no new API calls.
- **closed:** a re-run that offers only the dataset's classes. This is oracle knowledge that a real deployment doesn't have.

Closing the menu helps Microsoft most (up to +0.10), hurts Perplexity and Clef on Defactify, and barely changes Jev and Gemini once re-picked. ✱ = the change's 95% CI excludes zero.

On **OpenFake+**, a 2,013-image set covering 14 of the 15 families (built from [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) plus Firefly and GAN images), macro-F1 is 0.12 to 0.22, with Gemini best. Grok is the only family every model gets right, and it's because its images carry a visible "Grok" watermark.

**Option order:** asking again with the 15 options shuffled per image changes no ranking. Gemini and Microsoft return the same probabilities in any order. Jev changes 12 to 13% of its picks, against 5 to 6% when the same question is simply asked twice. Its macro-F1 moves by less than 0.02.

![Share of Mode 2 answers that change on a repeat vs under a shuffled option order](docs/charts/order-sensitivity-light.png)

Details, the research context, per-class P/R/F1 and confusion matrices are in [docs/RESULTS.md](docs/RESULTS.md#mode-2-which-generator-made-it).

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

---

## Annotated examples

<details>
<summary>Show more annotated images</summary>


Gemini and ChatGPT images correctly flagged **generated**, with a red box marking the most telling region.

| ![Synthetic ballot story](docs/showcase/img/disinfo-ballot-cnn.jpg) | ![Synthetic climate story](docs/showcase/img/disinfo-climate-cnn.jpg) |
|:---:|:---:|
| Fake CNN: ballot fraud claim — detected **generated 98%** | Fake CNN: climate task force — detected **generated 96%** |

| ![AI-generated political cartoon](docs/showcase/img/disinfo-political-cartoon.jpg) | ![AI-generated executive portrait](docs/showcase/img/disinfo-fake-portrait.jpg) |
|:---:|:---:|
| AI-generated political propaganda — detected **generated 100%** | AI-generated fake executive portrait — detected **generated 96%**, artifact box on wrist |

</details>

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

## What it does

| Mode | Question | Options |
|---|---|---|
| **Mode 1** | Generated or authentic? | `generated`, `authentic` |
| **Mode 2** | Which generator? | `real`, `midjourney`, `stable_diffusion`, `flux`, `openai`, `google`, `qwen`, `seedream`, `hunyuan`, `kling`, `grok`, `firefly`, `ideogram`, `gan`, `other_diffusion` |

In the web UI, the file's metadata is checked first (see [Web UI](#web-ui)). The rest of this section describes the model request.

For Jev, each request sends the choice question **and** a Jev Box question in a single API call. Box localises the most telling artifact region; it is shown only when the verdict is not authentic. Box is Jev-only, so every other model gets the choice question alone.

---

## Setup

Install [Rust](https://www.rust-lang.org/tools/install) and clone the repository. The browser interface and CLI use the same build.

```bash
git clone https://github.com/eforus-overseer/gen-detect.git
cd gen-detect
brew install dav1d              # AVIF decoder (Linux: apt install libdav1d-dev)
cp .env.example .env            # add OPENROUTER_API_KEY
cargo build --release           # without AVIF support: cargo build --release --no-default-features
```

| env key | required | purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | ✅ | reaches every decision model via OpenRouter's Decisions API |
| `OPENAI_API_KEY` | — | runs `gpt-6-luna` directly on OpenAI's Decisions API (`--model gpt-6-luna`) |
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

# OpenAI GPT-6 Luna directly, with OPENAI_API_KEY instead of OpenRouter (no Box)
cargo run --release -- detect photo.jpg --mode 1 --model gpt-6-luna --no-box
cargo run --release -- eval --dataset defactify --mode 2 --model openai/gpt-6-luna --no-box

# Offline: how often file metadata names the generator on a fetched dataset (no API calls)
cargo run --release -- inspect-meta --dataset openfake

# Serve with a custom model selection
cargo run --release -- serve --compare-model "perplexity/pplx-decider-v1.2,google/gemini-decision-2"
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
- The metadata check reads the original upload bytes, because resizing strips metadata. It never touches the network (no remote C2PA manifests, no OCSP), and decoded PNG text is capped at 1 MiB per field, 4 MiB and 64 chunks per file. With metadata on and no match, the model request is byte-identical to the request with it off (tested).
- WebP and AVIF uploads are decoded and re-sent as PNG, because the API takes only PNG and JPEG. AVIF decoding uses the system `dav1d` library (cargo feature `avif`, on by default).
- Cloudflare Clef rejects large resized PNGs (>~4 MB); `image_prep::compact()` retries automatically as JPEG.
- `JEV_MODEL` defaults to `~typesafe/jev-latest`; every result records the dated snapshot that served it.
- `data/`, `runs/`, `.env` are gitignored. Check each dataset's license before reusing its images.
- `serve` binds to `127.0.0.1` only.

## License

[MIT](LICENSE) for the project code. Sample images retain their [source licenses](static/samples/ATTRIBUTION.md).
