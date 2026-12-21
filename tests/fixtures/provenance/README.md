# Provenance test fixtures

Rebuilt by `make.sh` (python3, exiftool, c2patool, sips). Every file starts from a synthetic 64×64
gradient. No dataset images are used.

| file | carries |
|---|---|
| `a1111.png` | PNG tEXt `parameters` (A1111 style), `Model: sd_xl_base_1.0` |
| `comfy-flux.png` | PNG tEXt `prompt` (ComfyUI JSON), `unet_name: flux1-dev.safetensors` |
| `comfy-unknown.png` | PNG tEXt `prompt`, `ckpt_name: mystery_v3.safetensors` (no known model) |
| `comfy-kolors.png` | ComfyUI `prompt` naming Kolors via `class_type` and `inputs.model`, with a prompt-text trap ("sparkling duckling") |
| `civitai-kolors.png` | Civitai-style `generation_data` JSON: `modelFileName: kolors_fp16`, prompt text with "twinkling/sparkling" |
| `a1111-prompt-trap.png` | A1111 `parameters` whose prompt says "sparkling duckling in Imagen style" but whose model is unknown |
| `a1111-flux-vae.png` | A1111 `Model: zImage_turbo` with a FLUX VAE named later in the settings (Model must win) |
| `exif-ideogram.png` | PNG eXIf, `Make: Ideogram AI` |
| `xmp-iptc-only.png` | XMP `Iptc4xmpExt:DigitalSourceType` = trainedAlgorithmicMedia, no generator named |
| `aigc-label.png` | PNG tEXt `AIGC` label (`Label: 1`, producer is a registration code) |
| `ztxt-bomb.png` | PNG zTXt that inflates to 50 MB of zeros (must be capped) |
| `xmp-unterminated.png` | `<x:xmpmeta` with no closing tag (must be ignored) |
| `pixel-phone.jpg` | camera EXIF `Make: Google`, `Model: Pixel 9`: must NOT count as AI provenance |
| `xmp-google-composite.jpg` | XMP `Credit: Edited with Google AI` + compositeWithTrainedAlgorithmicMedia |
| `c2pa-signed-dalle.png` | C2PA signed with c2patool's test cert, `softwareAgent: DALL-E`, trainedAlgorithmicMedia |
| `c2pa-signed-capture.png` | C2PA signed with the test cert, digitalCapture (a camera capture) |
| `c2pa-tampered.png` | `c2pa-signed-dalle.png` with one pixel changed: `assertion.dataHash.mismatch` |
| `xmp-composite-only.png` | XMP DigitalSourceType = compositeWithTrainedAlgorithmicMedia only (AI edit, generator not named) |
| `ztxt-many.png` | 300 zTXt chunks that each inflate to 1 MiB (total decoded budget must hold) |
| `exif-caption.jpg` | Canon photo whose Artist / ImageDescription / creator / Credit / CreatorTool contain "Flux", "Aurora", "Gemini", "Dalles", "stability", "Imagen": must give no provenance |
| `c2pa-signed-composite.png` | C2PA (test cert), compositeWithTrainedAlgorithmicMedia, agent "Photo Editor" (no generator named) |
| `c2pa-capture-plus-ai.png` | C2PA (test cert): digitalCapture, then an Adobe Firefly composite edit in the same manifest |
| `c2patool-test-root.pem` | Root certificate of c2patool's built-in test signer, used only by tests to simulate a trusted signer |

The C2PA fixtures are signed with c2patool's public test certificate, so with the bundled C2PA trust
list they verify as "signed, signer not verified". Tests that need a trusted signer add
`c2patool-test-root.pem` as a trust anchor.
