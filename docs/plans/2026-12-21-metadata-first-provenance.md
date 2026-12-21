# Metadata-first provenance (web UI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In the web UI, answer "which model?" (and "generated?") from the uploaded file's metadata
when it names a generator, and fall back to the pixel classifier only when it doesn't.

**Architecture:** A new pure-Rust module `src/provenance.rs` reads the original upload bytes. It
uses the `c2pa` crate for signed manifests, `kamadak-exif` for EXIF, and its own parsing for PNG
text chunks and the XMP packet. It maps what it finds to a Mode 2 class using regex rules in
`config/provenance.toml`. `/api/detect` checks it first and returns a metadata verdict with no
model call, or attaches partial provenance to the normal model verdict. Evals and the CLI
`detect` command don't change.

**Tech Stack:** Rust 2021: `c2pa` 0.92 (`default-features = false`, `features = ["rust_native_crypto"]`),
`kamadak-exif` 0.6, `flate2` 1, axum 0.8. Vanilla JS in `static/index.html`. Fixtures are made with
`python3`, `exiftool` and `c2patool` 0.29.

**Spec:** `docs/specs/2026-12-20-metadata-first-provenance-design.md`

## Global Constraints

- UI only. `eval`, `detect` (CLI), `scripts/*`, `docs/RESULTS.md` and `docs/charts/*` do not change.
- When the model runs, the request it gets must be byte-identical to today's (same state, questions
  and image prep). Never add provenance to the model request.
- No network access during metadata reading. C2PA settings:
  `{"verify": {"ocsp_fetch": false, "remote_manifest_fetch": false}}`. Don't enable the crate's
  `fetch_remote_manifests` or `http_*` features.
- Read metadata from the **original upload bytes**, never the output of `image_prep::prepare`.
- **Bare company names** (Google, Adobe, OpenAI, Microsoft, ByteDance, Tencent) never mean "AI-made"
  on their own. They only map to a class through a C2PA signer whose manifest declares an AI
  digital source type, or through an AIGC label. A Pixel phone photo has `Make: Google`.
- Strength values: `signed` means a C2PA manifest whose only validation failures are in
  `TRUST_ONLY_FAILURES` = `["signingCredential.untrusted", "signingCredential.expired",
  "assertion.action.malformed"]`. Every other text field, and any manifest with another failure
  code (for example `assertion.dataHash.mismatch`), is `unsigned`.
- AI digital source types: `trainedAlgorithmicMedia` gives `generated`. `compositeWithTrainedAlgorithmicMedia`
  gives `generated` and `edited = true`. `digitalCapture` gives `authentic`, but only from a `signed` manifest.
- Repo rules: no AI attribution anywhere. **No commits until the user asks.** Each task ends with a
  checkpoint (`~/.cargo/bin/cargo test`), not a commit. `serve` binds 127.0.0.1 only.
- UI copy is fixed: card heading `From file metadata`; badges `signed C2PA` / `unsigned`;
  `served by` value `file metadata (no model call)`; toggle label `Check file metadata first`.

## Review Focus

1. **A Pixel or iPhone photo with camera EXIF (`Make: Google`, `Model: Pixel 9`) gives no hit.** It is
   classified from the pixels. Task 2 test `pixel_phone_exif_is_not_provenance`.
2. **Hostile metadata:** a 50 MB zTXt decompression bomb, or an XMP packet with no closing tag,
   returns fast with no panic and no large allocation. Task 2 test `ztxt_bomb_is_capped`.
3. **Metadata on, no hit:** the model request is byte-identical to the request with metadata off.
   Task 5 test `no_hit_sends_identical_model_request`.
4. **Signed camera capture** (`digitalCapture`): Mode 1 gives `authentic` and Mode 2 gives `real`, with no
   model call. Task 3 test `signed_capture_is_authentic`, Task 5 test `signed_capture_mode2_is_real`.
5. **Name variants** (`DALL·E` with a middle dot, `Dall-E 3`, `FLUX.1-dev`, `sd_xl_base_1.0.safetensors`,
   `Stable Diffusion XL`) map to the right class. Task 1 test `generator_rules_cover_name_variants`.

---

## File Structure

| file | role |
|---|---|
| `config/provenance.toml` | regex → Mode 2 class rules (`[[generator]]`, `[[company]]`) |
| `src/provenance.rs` | rules loader, signal extraction (PNG text / XMP / EXIF / C2PA), `inspect()` |
| `src/lib.rs` | `pub mod provenance;` |
| `src/server.rs` | `metadata` form field, short-circuit, `source` + `provenance` in the response |
| `src/main.rs` | load the rules for `serve`; `inspect-meta` dev subcommand |
| `static/index.html` | toggle, metadata card, cache key |
| `tests/provenance.rs` | unit tests over fixtures |
| `tests/server.rs` | endpoint tests (extend) |
| `tests/fixtures/provenance/make.sh` + outputs | reproducible fixture builder; the outputs are committed |
| `README.md`, `docs/showcase/README.md` | docs (Task 7) |

---

### Task 1: Dependencies, rules file, rules loader

**Files:**
- Modify: `Cargo.toml`, `src/lib.rs`
- Create: `config/provenance.toml`, `src/provenance.rs`, `tests/provenance.rs`

**Interfaces:**
- Produces:
  - `pub struct ProvenanceRules { generator: Vec<Rule>, company: Vec<Rule> }`
  - `pub fn ProvenanceRules::load(path: &Path, valid_classes: &[String]) -> anyhow::Result<Self>`.
    It errors on a bad regex, or a class not in `valid_classes`, naming the offending rule.
  - `pub fn generator_class(&self, text: &str) -> Option<&str>`: the first matching `[[generator]]` rule in file order.
  - `pub fn company_class(&self, text: &str) -> Option<&str>`: the first matching `[[company]]` rule.

- [ ] **Step 1:** Add the dependencies: `c2pa = { version = "0.92", default-features = false, features = ["rust_native_crypto"] }`,
  `kamadak-exif = "0.6"`, `flate2 = "1"`.
- [ ] **Step 2:** Write `config/provenance.toml`. Put a header comment explaining the two tables and
  the company-name rule from Global Constraints. Keep the rules in this order, because the first match wins:
  - `[[generator]]`:
    - flux `(?i)\bflux|black.?forest`
    - openai `(?i)dall.?e|chatgpt|gpt-?image|\bsora\b`
    - google `(?i)\bimagen|\bgemini|synthid|nano.?banana|google ai`
    - firefly `(?i)firefly`
    - midjourney `(?i)midjourney`
    - ideogram `(?i)ideogram`
    - grok `(?i)\bgrok|\baurora\b`
    - qwen `(?i)qwen|tongyi|wanx`
    - seedream `(?i)seedream|doubao|jimeng|dreamina`
    - hunyuan `(?i)hunyuan`
    - kling `(?i)kling|kolors`
    - stable_diffusion `(?i)stable.?diffusion|\bsdxl|sd_?xl|\bsd[_ -]?(1\.5|2|3)|stability`
  - `[[company]]`:
    - openai `(?i)^openai`
    - google `(?i)^google`
    - firefly `(?i)^adobe`
    - seedream `(?i)bytedance`
    - hunyuan `(?i)tencent`
    - kling `(?i)kuaishou`
    - qwen `(?i)alibaba`
- [ ] **Step 3: Write the failing tests** in `tests/provenance.rs`. Load with the Mode 2 option
  names from `ModesFile::load("config/modes.toml")`.
  - `generator_rules_cover_name_variants`:
    - `"DALL·E"`, `"Dall-E 3"`, `"ChatGPT"` → `openai`;
    - `"FLUX.1-dev"`, `"flux1-dev.safetensors"` → `flux`;
    - `"sd_xl_base_1.0.safetensors"`, `"Stable Diffusion XL"` → `stable_diffusion`;
    - `"Edited with Google AI"` → `google`;
    - `"Ideogram AI"` → `ideogram`;
    - `"Adobe Photoshop 26.0"` → `None`;
    - `"Google"` → `None`.
  - `company_rules_need_full_names`: `"OpenAI"` → `openai`, `"Google LLC"` → `google`, `"C2PA Test Signing Cert"` → `None`.
  - `bad_class_is_rejected`: a temp TOML with `class = "dalle"` errors, and the message contains `dalle`.
- [ ] **Step 4:** Run `~/.cargo/bin/cargo test --test provenance`. Expected: compile FAIL (no module).
- [ ] **Step 5:** Implement the loader in `src/provenance.rs`, and add `pub mod provenance;` to `src/lib.rs`.
- [ ] **Step 6:** Run `~/.cargo/bin/cargo test --test provenance`. Expected: 3 passed.

### Task 2: Fixtures and text signals (PNG text, XMP, EXIF)

**Files:**
- Create: `tests/fixtures/provenance/make.sh` and its outputs
- Modify: `src/provenance.rs`, `tests/provenance.rs`

**Interfaces:**
- Produces:
  - `pub enum Source { C2pa, AigcLabel, Xmp, Exif, PngText }`, serialized as snake_case.
  - `pub struct Signal { pub source: Source, pub field: String, pub value: String }`.
  - `pub fn text_signals(bytes: &[u8]) -> Vec<Signal>`, in the order the fields were found.
  - Field names used later:
    - PNG: `png:<keyword>` (for example `png:parameters`, `png:prompt`, `png:workflow`, `png:AIGC`).
    - XMP: `xmp:Credit`, `xmp:CreatorTool`, `xmp:creator`, `xmp:DigitalSourceType`, `xmp:AIGC`.
    - EXIF: `exif:Make`, `exif:Software`, `exif:Artist`, `exif:ImageDescription`.

- [ ] **Step 1:** Write `make.sh`. It is idempotent and writes next to itself, starting from a 64×64 gradient PNG/JPEG.
  - **PNG files**, written by an embedded `python3` chunk writer (tEXt / zTXt / iTXt / eXIf with a hand-built
    little-endian TIFF):
    - `a1111.png`: `parameters` = `"a cat\nSteps: 20, Sampler: Euler a, Model: sd_xl_base_1.0"`.
    - `comfy-flux.png`: `prompt` JSON with `{"4":{"inputs":{"unet_name":"flux1-dev.safetensors"}}}`.
    - `comfy-unknown.png`: `prompt` JSON with `ckpt_name` `"mystery_v3.safetensors"`.
    - `exif-ideogram.png`: eXIf with `Make` = `Ideogram AI`.
    - `xmp-iptc-only.png`: an iTXt `XML:com.adobe.xmp` packet with `Iptc4xmpExt:DigitalSourceType`
      = the trainedAlgorithmicMedia URI, as an attribute.
    - `aigc-label.png`: tEXt `AIGC` = `{"Label":"1","ContentProducer":"001191110108MA01TEST00000","ProduceID":"x"}`.
    - `ztxt-bomb.png`: a zTXt `comment` that decompresses to 50 MB of zeros.
    - `xmp-unterminated.png`: `<x:xmpmeta` with no closing tag.
  - **JPEG files**, written by `exiftool -overwrite_original`:
    - `pixel-phone.jpg`: `-Make=Google -Model="Pixel 9" -Software="HDR+ 1.0"`.
    - `xmp-google-composite.jpg`: `-XMP-photoshop:Credit="Edited with Google AI"` and
      `-XMP-iptcExt:DigitalSourceType=http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia`.
  - **C2PA files**, made with `c2patool <plain.png> -m <json> -o <out> -f`. No key arguments are passed, so it signs
    with its built-in test cert, issuer `C2PA Test Signing Cert`:
    - `c2pa-signed-dalle.png`: `claim_generator_info` name `"gen-detect test fixture: OpenAI DALL-E"`, and action
      `c2pa.created` with the trainedAlgorithmicMedia `digitalSourceType` and `softwareAgent.name` `"DALL-E"`.
    - `c2pa-signed-capture.png`: the same, but `digitalSourceType` digitalCapture and `softwareAgent` `"Test Camera"`.
    - `c2pa-tampered.png`: `c2pa-signed-dalle.png` with one IDAT pixel byte flipped and the chunk re-compressed.
      This gives `assertion.dataHash.mismatch`.
  - Also write a `README.md` there: one line per fixture, saying what it carries, and that the fixtures
    contain no dataset images.
- [ ] **Step 2:** Run `bash tests/fixtures/provenance/make.sh && ls tests/fixtures/provenance`. Expected: all 13 files exist,
  and `ztxt-bomb.png` is under 100 KB.
- [ ] **Step 3: Write the failing tests:**
  - `a1111_parameters_are_read`: contains a `Signal{PngText, "png:parameters", ..}` whose value contains `Model: sd_xl_base_1.0`.
  - `exif_make_is_read`: `exif-ideogram.png` contains `exif:Make` = `Ideogram AI`.
  - `xmp_attribute_and_element_forms_are_read`: `xmp-iptc-only.png` has `xmp:DigitalSourceType` ending
    `trainedAlgorithmicMedia`. `xmp-google-composite.jpg` has `xmp:Credit` = `Edited with Google AI`.
  - `pixel_phone_exif_is_not_provenance`: only checks extraction here (the Make signal exists). Task 3 asserts there's no hit.
  - `ztxt_bomb_is_capped`: `text_signals` on `ztxt-bomb.png` returns in under 1 s, and every value is ≤ 1 MiB.
  - `unterminated_xmp_is_ignored`: no `xmp:*` signals, and no panic.
- [ ] **Step 4:** Run `~/.cargo/bin/cargo test --test provenance`. Expected: the new tests FAIL.
- [ ] **Step 5:** Implement `text_signals`.
  - **PNG:** walk the chunks (stop at IEND or at a malformed length). zTXt, and compressed iTXt, are inflated with
    `flate2::read::ZlibDecoder` `.take(1 << 20)`.
  - **XMP:** find the first `<x:xmpmeta`…`</x:xmpmeta>` in the bytes (scanning at most the first 16 MiB),
    whether it sits in a PNG iTXt, a JPEG APP1, a WebP chunk or an AVIF box. For each field, read both the
    attribute form `ns:Field="v"` and the element form `<ns:Field>v</ns:Field>` (tags stripped, which also
    covers `rdf:Seq`/`rdf:li`).
  - **EXIF:** use `exif::Reader::new().read_from_container(&mut Cursor)` and take
    `display_value().to_string()` with the quotes trimmed. Any error means no EXIF signals.
- [ ] **Step 6:** Run `~/.cargo/bin/cargo test --test provenance`. Expected: all pass.

### Task 3: C2PA reading and `inspect()`

**Files:**
- Modify: `src/provenance.rs`, `tests/provenance.rs`

**Interfaces:**
- Consumes: `ProvenanceRules` (Task 1), `text_signals`, `Signal`, `Source` (Task 2).
- Produces:
  - `pub enum Verdict { Generated, Authentic }`, serialized as snake_case.
  - `pub enum Strength { Signed, Unsigned }`, serialized as snake_case.
  - `#[derive(Serialize, Clone, Debug)] pub struct Provenance { pub class: Option<String>, pub verdict: Verdict,
    pub edited: bool, pub strength: Strength, pub source: Source, pub evidence: Vec<String> }`
  - `pub fn inspect(bytes: &[u8], rules: &ProvenanceRules) -> Option<Provenance>`

- [ ] **Step 1: Write the failing tests:**
  - `signed_c2pa_names_generator`: on `c2pa-signed-dalle.png`, `class == Some("openai")`, `Signed`, `C2pa`, `Generated`. The
    evidence contains `C2PA Test Signing Cert`. Here the class comes from `softwareAgent` via a generator rule; the test
    signer must not match a company rule.
  - `tampered_c2pa_is_unsigned`: on `c2pa-tampered.png`, `class == Some("openai")`, `Unsigned`. One evidence line contains `dataHash.mismatch`.
  - `signed_capture_is_authentic`: on `c2pa-signed-capture.png`, `verdict == Authentic`, `class == None`, `Signed`.
  - `comfy_flux_and_unknown`: `comfy-flux.png` gives `flux`. `comfy-unknown.png` gives `other_diffusion`. Both are `Unsigned` and `PngText`.
  - `a1111_maps_model_field`: `a1111.png` gives `stable_diffusion`.
  - `exif_ideogram`: `exif-ideogram.png` gives `ideogram`, `Exif`.
  - `google_composite_is_edited`: `xmp-google-composite.jpg` gives `google`, `edited == true`, `Generated`.
  - `iptc_only_is_generated_without_class`: `xmp-iptc-only.png` gives `class == None`, `Generated`, `Xmp`.
  - `aigc_label_is_generated`: `aigc-label.png` gives `Generated`, `AigcLabel`, `class == None` (the producer is a code, not a name).
  - `pixel_phone_exif_is_not_provenance`: `inspect(pixel-phone.jpg) == None`.
  - `plain_image_has_no_provenance`: a fresh `image`-encoded PNG gives `None`.
- [ ] **Step 2:** Run `~/.cargo/bin/cargo test --test provenance`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement `read_c2pa(bytes) -> Option<C2paFinding>` (private).
  - Construct the reader with `c2pa::Reader::from_context(Context::new().with_settings(<no-network JSON>)?)`
    `.with_stream(<mime from image::guess_format, else "image/png">, Cursor::new(bytes))`. An `Err` means no C2PA.
  - Collect from the active manifest: the failure codes (from `validation_results().active_manifest().failure()`),
    `signature_info().issuer` / `.common_name`, the `claim_generator()` and `claim_generator_info[].name`, and from the
    `c2pa.actions*` assertions every `softwareAgent` (string or `.name`) and `digitalSourceType`.
  - `signed` = every failure code is in `TRUST_ONLY_FAILURES`.
- [ ] **Step 4:** Implement `inspect`. Take the first rule below that decides; evidence lines are short, human-readable
  `"<field>: <value>"` strings, with values truncated to 120 chars.
  1. **C2PA present:**
     - The class comes from generator rules over the claim generator names and software agents; failing that,
       from company rules over the issuer and common name, but only when the source type is AI.
     - The verdict and `edited` come from the digital source type. A capture source type only counts when signed.
     - If no class and no source type were found, skip the manifest.
     - Add an evidence line `C2PA signer: <issuer> (<cn>)`. When unsigned, add `C2PA signature broken: <codes>`.
  2. **AIGC label** (`png:AIGC` / `xmp:AIGC` containing `"Label":"1"`): generated. The class comes from company or
     generator rules over the whole JSON value.
  3. **XMP:** generator rules over Credit, CreatorTool and creator. The DigitalSourceType gives generated or edited.
     It's a hit when there's a class or an AI source type.
  4. **EXIF:** generator rules only, over Make, Software, Artist and ImageDescription. A hit needs a class.
  5. **PNG text:**
     - `parameters` containing `Steps:` uses generator rules over the `Model:` value, defaulting to `stable_diffusion`.
     - `prompt` or `workflow` that parses as JSON uses generator rules over every `ckpt_name`, `unet_name` and
       `model_name` string value, defaulting to `other_diffusion`.
     - Any other keyword uses generator rules over its value, and needs a class.

  Text-field hits (rules 2–5) are always `Unsigned`, and their verdict is `Generated`.
- [ ] **Step 5:** Run `~/.cargo/bin/cargo test --test provenance`. Expected: all pass.

### Task 4: `inspect-meta` dev subcommand, plus the OpenFake check

**Files:**
- Modify: `src/main.rs`

**Interfaces:**
- Consumes: `inspect`, `ProvenanceRules::load`.
- Produces: CLI `gen-detect inspect-meta --dataset <key> [--limit N]`. It reads `<data_dir>/<key>/manifest.jsonl`
  (the fields `id`, `path`, `mode1`, `mode2`) and opens each file relative to `<data_dir>/<key>/`.

- [ ] **Step 1:** Implement it. Print a markdown report:
  - the number of files;
  - hits (count and %);
  - a per-`source` × `strength` count;
  - Mode 2 agreement (hits with a class whose class equals `mode2`, out of hits with a class);
  - Mode 1 agreement (`verdict` vs `mode1`);
  - up to 10 disagreements as `id | metadata class | label | evidence[0]`.

  There are no API calls.
- [ ] **Step 2:** Run `./target/release/gen-detect inspect-meta --dataset openfake` after `~/.cargo/bin/cargo build --release`.
  Expected: about 13% hits (the scan found 228 of 1,800 with generator strings). Save the report for the summary.
  If Mode 2 agreement is under 90%, look at the disagreements and fix the rules in `config/provenance.toml` (the rules
  only, not the labels), then re-run.
- [ ] **Step 3:** Run `./target/release/gen-detect inspect-meta --dataset tiny-genimage`. Expected: 0 hits.
- [ ] **Checkpoint:** `~/.cargo/bin/cargo test` passes.

### Task 5: Server — the `metadata` field and the short-circuit

**Files:**
- Modify: `src/server.rs`, `src/main.rs` (serve wiring), `tests/server.rs`

**Interfaces:**
- Consumes: `inspect`, `Provenance`, `Verdict`, `ProvenanceRules`.
- Produces:
  - `AppState { pub models: Vec<ModelChoice>, pub provenance: Arc<ProvenanceRules> }`. Update `router()` (it loads
    `config/provenance.toml` with the Mode 2 names from `config/modes.toml`), `main.rs` serve (uses `cli.config_dir`),
    and every test construction site.
  - `DetectResponse` gets `pub source: &'static str` (`"model"` | `"metadata"`) and
    `#[serde(skip_serializing_if = "Option::is_none")] pub provenance: Option<Provenance>`.
  - Form field `metadata`: `"0"` turns it off; anything else, including absent, means on.

- [ ] **Step 1: Write the failing tests** in `tests/server.rs`. Extend the multipart helper with optional extra fields.
  Load fixture bytes with `include_bytes!`.
  - `metadata_hit_skips_model_call`: mode 2 + `c2pa-signed-dalle.png`. The wiremock mock has `.expect(0)`. The response
    has `source == "metadata"`, `verdict == "openai"`, `model == "file metadata"`, `cost == 0.0`, empty `probabilities`,
    and `provenance.strength == "signed"`.
  - `metadata_off_calls_model`: the same file with `metadata=0`. The mock is called once, and `source == "model"`.
  - `mode1_hit_is_generated`: mode 1 + `exif-ideogram.png` gives `verdict == "generated"`, `is_negative == false`, `source == "metadata"`.
  - `signed_capture_mode2_is_real`: mode 2 + `c2pa-signed-capture.png` with no `exclude` gives `verdict == "real"`, with no model call.
    With `exclude=real`, the model is called.
  - `class_unknown_falls_back_with_provenance`: mode 2 + `xmp-iptc-only.png` calls the model once, with `source == "model"`
    and `provenance.verdict == "generated"`.
  - `no_hit_sends_identical_model_request`: run the same plain PNG with `metadata=1` and with `metadata=0`. The two
    request bodies received by wiremock are byte-equal.
  - `garbage_image_is_422` stays as it is (prepare still runs first and still rejects).
- [ ] **Step 2:** Run `~/.cargo/bin/cargo test --test server`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement it in `detect`.
  - Run `image_prep::prepare` and, when metadata is on, `provenance::inspect` on the same original bytes, both inside
    the existing `spawn_blocking`. Prepare runs first, so its errors still give a 422 and the `sent_*` fields stay real.
  - **Decision:**
    - Mode 1 with any provenance: a metadata verdict of `generated` or `authentic`.
    - Mode 2 with `class: Some(c)`, where `c` is not in `exclude`: verdict `c`.
    - Mode 2 with `Authentic`, where `real` is not excluded: verdict `real`.
    - Otherwise: the existing model path, plus `provenance` when there is some.
  - **The metadata `Detection`:**
    - `confidence: None`, `probabilities: {}`, `artifact_box: None`, `box_confidence: None`, `show_box: false`;
    - `is_negative` = the verdict is `authentic` or `real`;
    - `model: "file metadata"`, `cost: Some(0.0)`, `latency_ms` = inspect time.
  - No extra-box call on the metadata path. The log line uses the label `metadata`.
- [ ] **Step 4:** Run `~/.cargo/bin/cargo test`. Expected: everything passes.

### Task 6: UI — toggle, card, cache key

**Files:**
- Modify: `static/index.html`

**Interfaces:**
- Consumes: the response fields `source`, `provenance{class, verdict, edited, strength, source, evidence}` (Task 5).

- [ ] **Step 1:** Add a checkbox `#metaFirst` labelled `Check file metadata first`, checked by default, under the model picker.
  - `classify()` appends `metadata` = `"1"`/`"0"`.
  - The cache key becomes `${model}|${m}|${meta}`.
  - Changing the toggle re-renders from the cache, or re-runs when there's no cached result (same pattern as `#modelSel.onchange`).
- [ ] **Step 2:** In `render`, when `j.source === "metadata"`:
  - Show the heading `From file metadata`, then the verdict with `classMark`.
  - Show the badge `signed C2PA` (for `strength === "signed"`) or `unsigned`, and the note `edited with AI` when `edited`.
  - Show the `evidence` as a `<ul>`.
  - Leave out the confidence line and the bars.
  - The `served by` value is `file metadata (no model call)`.

  When `j.source === "model" && j.provenance`, add one muted line above the verdict:
  `File metadata marks this as AI-made (<source>) but names no generator — classified from pixels.`

  The Mode 1 → Mode 2 gate code stays as it is. When the derived "real" comes from a metadata Mode 1, use the text
  `Signed C2PA camera capture: no generator to attribute (no model call).`
- [ ] **Step 3:** Verify with `cargo build --release`, then `serve --port 8091 --no-open` (port 8080 is held by another
  process). Use Playwright to upload `c2pa-signed-dalle.png` in Mode 2. Expected: the card shows `openai`, `signed C2PA`, and
  `served by file metadata (no model call)`. Uncheck the toggle. Expected: a model verdict with bars. Upload
  `xmp-iptc-only.png`. Expected: the muted fallback line plus model bars. Save a screenshot to
  `docs/showcase/img/ui-metadata-c2pa.png`.

### Task 7: Docs

**Files:**
- Modify: `README.md` (the Web UI section, the "What it does" section and the Notes), `docs/showcase/README.md`

- [ ] **Step 1:** Write the README "Metadata first" paragraph:
  - the order of signals, signed vs unsigned, and the company-name rule;
  - that the toggle and evals stay pixel-only;
  - the OpenFake coverage and agreement numbers from Task 4.

  Embed `ui-metadata-c2pa.png` in the README and add an entry for it to `docs/showcase/README.md`.
- [ ] **Step 2:** Run `~/.cargo/bin/cargo test`, then restart `serve` and do one live AVIF + Gemini 2 call to show
  nothing regressed. Expected: both work.
