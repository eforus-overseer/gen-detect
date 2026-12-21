# Metadata-first provenance in the web UI — design

Date: 2026-12-20. Status: proposed.

## Intent

When an uploaded file says which generator made it (a signed C2PA manifest, an IPTC/XMP credit, EXIF
`Make`, ComfyUI/A1111 PNG text, the Chinese AIGC label), the UI answers **"which model?"** from that
metadata and makes no model call. It looks at the pixels only when the metadata names no generator.
The UI always says where the answer came from and how much to trust it.

## Goals

- Mode 2: a generator named in the metadata becomes the verdict, shown with its evidence and a
  strength badge (**signed** for a valid C2PA manifest, **unsigned** for any plain text field).
- Mode 1: any AI-provenance hit gives "generated (from metadata)". A signed C2PA *camera capture*
  (`digitalCapture`) gives "authentic (from metadata)".
- A "Check file metadata first" toggle, on by default. Off means the current pixel-only path, unchanged.

## Non-goals and anti-goals

- **Evals, the CLI `detect` command and the published numbers stay pixel-only.** The user chose UI-only.
- No change to the eval-identical verdict request. When the model runs, it gets exactly the same
  request bytes as today.
- Metadata is never called proof. It can be forged (unsigned fields) or stripped (screenshots,
  re-uploads). When it's missing, the UI falls back to the pixels without comment.
- No network access while reading metadata: no remote C2PA manifest fetches, no OCSP.
- Unsigned camera EXIF (`Make: Canon`) is not treated as evidence that a photo is real.

## Approaches considered

1. **In-process Rust (picked).** The `c2pa` crate (`rust_native_crypto`, default features off) checks
   signed manifests. `kamadak-exif` reads EXIF. PNG text chunks and the XMP packet are parsed
   directly. One binary, unit-testable, offline. Cost: a heavier clean build.
2. Shell out to `exiftool` + `c2patool`. Broadest tag coverage, but two runtime dependencies,
   about 150 ms per spawn, and hard to test.
3. Light Rust with no C2PA signature check. Smallest build, but it can't tell a signed OpenAI
   manifest from a forged string.

## Design

- **New module `src/provenance.rs`:** `inspect(bytes) -> Option<Provenance>`. It runs on the
  **original upload bytes, before `image_prep`**, because re-encoding strips metadata.
  `Provenance { class: Option<String>, generated: bool, edited: bool, strength: Signed|Unsigned,
  source, evidence: Vec<String> }`. `class` is one of the 15 Mode 2 options, or `None`, meaning
  "AI-made, generator unknown".
- **Signals, strongest first** (the first one that names a generator wins):
  1. Signed C2PA: issuer / signer common name / `claim_generator(_info)` / `softwareAgent` in the
     actions. A manifest that fails validation drops to unsigned, and the UI says so.
  2. The AIGC label (TC260 XMP `AIGC` / `ContentProducer`): ByteDance → `seedream`,
     Kuaishou → `kling`, Tencent → `hunyuan`, Alibaba → `qwen`.
  3. XMP/IPTC: `Credit`, `CreatorTool`, `Creator`, `DigitalSourceType`.
  4. EXIF `Make` / `Software` / `Artist` / `ImageDescription`.
  5. PNG text: A1111 `parameters` (`Model:` field), ComfyUI `prompt`/`workflow` (checkpoint and
     UNet names) → `flux` or `stable_diffusion`, otherwise `other_diffusion`.

  A `DigitalSourceType` of `trainedAlgorithmicMedia` with no generator gives `generated, class None`.
  `compositeWith…` sets `edited`.
- **Mapping rules** live in **`config/provenance.toml`** as regex → class, the same style as the
  `datasets.toml` relabel rules, so they can be tuned without code changes.
- **Server (`/api/detect`):** new form field `metadata` (default `1`).
  - On a Mode 2 hit with a class, or any Mode 1 hit, it returns a `Detection` with
    `model: "file metadata"`, `cost: 0`, empty `probabilities`, `confidence: None`, plus a new
    `source: "metadata"` and the `provenance` object. No API call is made.
  - Otherwise it runs the current path, with `source: "model"`. If metadata found something but
    couldn't answer (generated, class unknown), that partial provenance still goes in the response.
- **UI:**
  - A metadata verdict shows a "From file metadata" card: the verdict and logo, a
    signed/unsigned badge, and the evidence lines. There are no probability bars, and "served by"
    reads "file metadata (no model call)".
  - The Mode 1 → Mode 2 gate stays as it is. A metadata "generated" sends Mode 2 down the
    generator path.
  - The toggle is part of the result cache key.
- **Check on OpenFake (offline, free):** a dev subcommand `gen-detect inspect-meta --dataset <key>`
  reports coverage (the share of files with a hit) and agreement with the manifest's `mode2` label.
  The results go in chat and in a short README note, not in RESULTS.md.

## Left to the builder

- The exact `Provenance` JSON field names and the card's CSS.
- How to make a small signed C2PA test fixture (the c2pa sample test certs). Dataset images are
  never committed.
- Size limits for metadata parsing on untrusted input. Keep within the existing decode limits.

## Amendments (2026-12-21, during implementation and review)

- **Three trust levels instead of signed/unsigned:** `trusted` (intact C2PA signature from a
  signer on the bundled C2PA trust list, `config/c2pa-trust-anchors.pem`), `untrusted` (intact
  signature, signer on no list; anyone can mint one), and `unsigned`. Only a trusted camera capture
  may make the metadata answer "authentic". An untrusted capture claim is attached as partial
  provenance while the pixels decide.
- **A capture with an AI edit in the same manifest** is generated + edited, not authentic.
- **No default classes from tool-only text.** A1111 or ComfyUI text that names no recognised model
  gives "generated, generator not named" (Mode 2 falls back to the pixels), replacing the
  `stable_diffusion` / `other_diffusion` defaults. On OpenFake those defaults were wrong in about 45
  of 70 disagreements.
- **Free-text fields are not matched:** EXIF `ImageDescription` and `Artist`, XMP `dc:creator`, and
  PNG prompt text. Generator names come from tool and credit fields, model/checkpoint keys and
  settings. Product-name rules need product context (for example "Aurora HDR" is a photo app).
- **PNG text budget:** at most 64 text chunks and 4 MiB decoded per file.
