//! Metadata-first provenance for the web UI: read what an uploaded file says about where it came
//! from (signed C2PA, AIGC label, XMP/IPTC, EXIF, PNG text) before asking a model about its pixels.
//! UI only — evals and the CLI never call this, so the benchmark stays pixel-only.

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::Deserialize;
use std::path::Path;

/// One regex → Mode 2 class rule from `config/provenance.toml`.
#[derive(Debug, Clone)]
pub struct Rule {
    pattern: Regex,
    class: String,
}

/// `[[generator]]` rules (AI product names, any field) and `[[company]]` rules (bare company
/// names, only for an AI-declaring C2PA signer or an AIGC label). First match in file order wins.
#[derive(Debug, Clone)]
pub struct ProvenanceRules {
    generator: Vec<Rule>,
    company: Vec<Rule>,
    /// PEM trust anchors for C2PA signers (e.g. the bundled C2PA trust list). None = trust nobody.
    trust_anchors: Option<String>,
}

#[derive(Deserialize)]
struct RawRule {
    pattern: String,
    class: String,
}

#[derive(Deserialize)]
struct RawRules {
    #[serde(default)]
    generator: Vec<RawRule>,
    #[serde(default)]
    company: Vec<RawRule>,
}

fn compile(table: &str, raw: Vec<RawRule>, valid: &[String]) -> Result<Vec<Rule>> {
    raw.into_iter()
        .enumerate()
        .map(|(i, r)| {
            if !valid.contains(&r.class) {
                bail!(
                    "[[{table}]] rule {} (`{}`): class `{}` is not a Mode 2 option",
                    i + 1,
                    r.pattern,
                    r.class
                );
            }
            let pattern = Regex::new(&r.pattern).with_context(|| {
                format!("[[{table}]] rule {}: bad regex `{}`", i + 1, r.pattern)
            })?;
            Ok(Rule {
                pattern,
                class: r.class,
            })
        })
        .collect()
}

fn first<'a>(rules: &'a [Rule], text: &str) -> Option<&'a str> {
    rules
        .iter()
        .find(|r| r.pattern.is_match(text))
        .map(|r| r.class.as_str())
}

impl ProvenanceRules {
    pub fn load(path: &Path, valid_classes: &[String]) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let raw: RawRules =
            toml::from_str(&text).with_context(|| format!("invalid {}", path.display()))?;
        Ok(Self {
            trust_anchors: None,
            generator: compile("generator", raw.generator, valid_classes)
                .with_context(|| format!("invalid {}", path.display()))?,
            company: compile("company", raw.company, valid_classes)
                .with_context(|| format!("invalid {}", path.display()))?,
        })
    }

    /// `<config_dir>/provenance.toml` plus, when present, the C2PA trust list
    /// `<config_dir>/c2pa-trust-anchors.pem` (without it no C2PA signer is trusted).
    pub fn load_config(config_dir: &Path, valid_classes: &[String]) -> Result<Self> {
        let rules = Self::load(&config_dir.join("provenance.toml"), valid_classes)?;
        let anchors = config_dir.join("c2pa-trust-anchors.pem");
        Ok(match std::fs::read_to_string(&anchors) {
            Ok(pem) => rules.with_trust_anchors(pem),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => rules,
            Err(e) => return Err(e).with_context(|| format!("read {}", anchors.display())),
        })
    }

    /// Trust these PEM root certificates when validating C2PA signers. Empty text = trust nobody.
    pub fn with_trust_anchors(mut self, pem: String) -> Self {
        self.trust_anchors = (!pem.trim().is_empty()).then_some(pem);
        self
    }

    pub fn generator_class(&self, text: &str) -> Option<&str> {
        first(&self.generator, text)
    }

    pub fn company_class(&self, text: &str) -> Option<&str> {
        first(&self.company, text)
    }
}

// ---------------------------------------------------------------------------------------------
// Text signals: PNG text chunks, the XMP packet, EXIF.

/// Where a signal was found. Serialized snake_case for the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    C2pa,
    AigcLabel,
    Xmp,
    Exif,
    PngText,
}

/// One metadata field. `field` is `png:<keyword>`, `xmp:<Name>` or `exif:<Tag>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signal {
    pub source: Source,
    pub field: String,
    pub value: String,
}

/// Hard cap on any single decoded metadata value (zTXt/iTXt bombs, giant tEXt).
const MAX_VALUE: usize = 1 << 20;
/// XMP packets are searched for in this prefix of the file only.
const XMP_SCAN: usize = 16 << 20;
const XMP_KEYWORD: &str = "XML:com.adobe.xmp";
const XMP_FIELDS: [&str; 5] = [
    "Credit",
    "CreatorTool",
    "creator",
    "DigitalSourceType",
    "AIGC",
];
const EXIF_TAGS: [(exif::Tag, &str); 4] = [
    (exif::Tag::Make, "Make"),
    (exif::Tag::Software, "Software"),
    (exif::Tag::Artist, "Artist"),
    (exif::Tag::ImageDescription, "ImageDescription"),
];

fn capped(mut s: String) -> String {
    if s.len() > MAX_VALUE {
        let mut cut = MAX_VALUE;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
    }
    s
}

/// Inflate at most `limit` bytes of a zlib stream (zTXt / compressed iTXt).
fn inflate(data: &[u8], limit: usize) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(data)
        .take(limit as u64)
        .read_to_end(&mut out)
        .ok()?;
    Some(out)
}

fn latin1(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}

/// All PNG text chunks together may decode to at most this much, and at most this many are read:
/// many small zTXt chunks would otherwise add up to a decompression bomb.
const PNG_TEXT_BUDGET: usize = 4 << 20;
const MAX_TEXT_CHUNKS: usize = 64;

/// Walk PNG chunks; returns (keyword, text) for tEXt / zTXt / iTXt. Stops at IEND, a bad length,
/// `MAX_TEXT_CHUNKS` text chunks, or once `PNG_TEXT_BUDGET` decoded bytes are used up.
fn png_texts(bytes: &[u8]) -> Vec<(String, String)> {
    const SIG: &[u8] = b"\x89PNG\r\n\x1a\n";
    let mut out = Vec::new();
    if !bytes.starts_with(SIG) {
        return out;
    }
    let mut i = SIG.len();
    let mut budget = PNG_TEXT_BUDGET;
    while i + 8 <= bytes.len() && out.len() < MAX_TEXT_CHUNKS && budget > 0 {
        let len = u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        let ty = &bytes[i + 4..i + 8];
        let start = i + 8;
        let Some(end) = start.checked_add(len).filter(|&e| e <= bytes.len()) else {
            break;
        };
        let data = &bytes[start..end];
        let nul = data.iter().position(|&c| c == 0);
        let limit = budget.min(MAX_VALUE);
        let text = match (ty, nul) {
            (b"IEND", _) => break,
            // tEXt / zTXt are Latin-1; iTXt is UTF-8.
            (b"tEXt", Some(k)) => Some((k, latin1(&data[k + 1..(k + 1 + limit).min(data.len())]))),
            (b"zTXt", Some(k)) if data.len() > k + 2 => {
                inflate(&data[k + 2..], limit).map(|t| (k, latin1(&t)))
            }
            (b"iTXt", Some(k)) if data.len() > k + 3 => {
                let compressed = data[k + 1] == 1;
                // skip language tag and translated keyword (two NUL-terminated strings)
                let rest = &data[k + 3..];
                let text = rest.iter().position(|&c| c == 0).and_then(|a| {
                    let r = &rest[a + 1..];
                    r.iter().position(|&c| c == 0).map(|b| &r[b + 1..])
                });
                text.and_then(|t| {
                    let raw = if compressed {
                        inflate(t, limit)?
                    } else {
                        t[..t.len().min(limit)].to_vec()
                    };
                    Some((k, String::from_utf8_lossy(&raw).into_owned()))
                })
            }
            _ => None,
        };
        if let Some((k, t)) = text {
            let t = capped(t);
            budget = budget.saturating_sub(t.len());
            out.push((latin1(&data[..k]), t));
        }
        i = end + 4; // + CRC
    }
    out
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// The first complete `<x:xmpmeta …>…</x:xmpmeta>` packet in the file prefix, if any.
fn xmp_packet(bytes: &[u8]) -> Option<String> {
    let hay = &bytes[..bytes.len().min(XMP_SCAN)];
    let start = find(hay, b"<x:xmpmeta")?;
    let end_tag = b"</x:xmpmeta>";
    let end = find(&hay[start..], end_tag)? + start + end_tag.len();
    Some(capped(
        String::from_utf8_lossy(&hay[start..end]).into_owned(),
    ))
}

fn xml_text(s: &str) -> String {
    let tags = Regex::new(r"<[^>]+>").unwrap();
    let no_tags = tags.replace_all(s, " ");
    no_tags
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// `ns:Field="v"`, `<ns:Field rdf:resource="v"/>` and `<ns:Field>v</ns:Field>` (tags stripped).
fn xmp_fields(packet: &str) -> Vec<Signal> {
    let mut out = Vec::new();
    for name in XMP_FIELDS {
        // XMP writers use either quote style (exiftool writes '…').
        let q = r#"(?:"([^"]*)"|'([^']*)')"#;
        let attr = Regex::new(&format!(r"[\w-]+:{name}={q}")).unwrap();
        let resource = Regex::new(&format!(r"<[\w-]+:{name}\b[^>]*rdf:resource={q}")).unwrap();
        let elem = Regex::new(&format!(
            r"(?s)<[\w-]+:{name}(?:\s[^>]*[^/])?>(.*?)</[\w-]+:{name}>"
        ))
        .unwrap();
        let value = attr
            .captures(packet)
            .or_else(|| resource.captures(packet))
            .or_else(|| elem.captures(packet))
            .and_then(|c| c.get(1).or_else(|| c.get(2)).map(|m| xml_text(m.as_str())))
            .filter(|v| !v.is_empty());
        if let Some(value) = value {
            out.push(Signal {
                source: Source::Xmp,
                field: format!("xmp:{name}"),
                value,
            });
        }
    }
    out
}

fn exif_fields(bytes: &[u8]) -> Vec<Signal> {
    let Ok(ex) = exif::Reader::new().read_from_container(&mut std::io::Cursor::new(bytes)) else {
        return Vec::new();
    };
    EXIF_TAGS
        .iter()
        .filter_map(|&(tag, name)| {
            let f = ex.get_field(tag, exif::In::PRIMARY)?;
            let value = match &f.value {
                exif::Value::Ascii(parts) => parts
                    .iter()
                    .map(|p| String::from_utf8_lossy(p).trim().to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
                _ => f.display_value().to_string(),
            };
            let value = capped(value.trim_matches('"').trim().to_string());
            (!value.is_empty()).then(|| Signal {
                source: Source::Exif,
                field: format!("exif:{name}"),
                value,
            })
        })
        .collect()
}

/// Every provenance-relevant text field in the file: PNG text, then XMP, then EXIF.
pub fn text_signals(bytes: &[u8]) -> Vec<Signal> {
    let mut out = Vec::new();
    let mut xmp = None;
    for (k, v) in png_texts(bytes) {
        if k == XMP_KEYWORD {
            xmp.get_or_insert(v); // handled by the XMP parser (may be compressed iTXt)
        } else {
            out.push(Signal {
                source: Source::PngText,
                field: format!("png:{k}"),
                value: v,
            });
        }
    }
    if let Some(packet) = xmp
        .filter(|p| p.contains("</x:xmpmeta>"))
        .or_else(|| xmp_packet(bytes))
    {
        out.extend(xmp_fields(&packet));
    }
    out.extend(exif_fields(bytes));
    out
}

// ---------------------------------------------------------------------------------------------
// C2PA + inspect()

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Generated,
    Authentic,
}

/// How far a provenance claim can be trusted. Only `Trusted` may assert "authentic".
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Strength {
    /// Intact C2PA signature from a signer on the configured trust list.
    Trusted,
    /// Intact C2PA signature, but the signer is on no configured trust list: anyone can make one
    /// (c2patool ships a public test certificate), so it proves integrity, not who made the file.
    Untrusted,
    /// A plain metadata field, or a C2PA manifest whose signature or content hash is broken.
    Unsigned,
}

/// What the file's metadata says about its origin.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Provenance {
    /// A Mode 2 option name, or None = "AI-made, generator not named".
    pub class: Option<String>,
    pub verdict: Verdict,
    /// Edited with AI (`compositeWithTrainedAlgorithmicMedia`) rather than fully generated.
    pub edited: bool,
    pub strength: Strength,
    pub source: Source,
    pub evidence: Vec<String>,
}

/// Validation failures that say nothing about tampering: no local trust list, an expired signing
/// cert, or a structural nit in the actions list. Any other failure code = signature broken.
pub const TRUST_ONLY_FAILURES: [&str; 3] = [
    "signingCredential.untrusted",
    "signingCredential.expired",
    "assertion.action.malformed",
];
/// C2PA reader settings: never touch the network; trust only the given anchors.
fn c2pa_settings(anchors: Option<&str>) -> String {
    let mut s =
        serde_json::json!({"verify": {"ocsp_fetch": false, "remote_manifest_fetch": false}});
    if let Some(pem) = anchors {
        s["trust"] = serde_json::json!({ "trust_anchors": pem });
    }
    s.to_string()
}
const EVIDENCE_MAX: usize = 120;

fn short(s: &str) -> String {
    let s = s.trim();
    if s.chars().count() <= EVIDENCE_MAX {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(EVIDENCE_MAX).collect::<String>())
    }
}

struct C2paFinding {
    strength: Strength,
    failures: Vec<String>,
    issuer: Option<String>,
    common_name: Option<String>,
    generators: Vec<String>,
    source_types: Vec<String>,
}

fn read_c2pa(bytes: &[u8], anchors: Option<&str>) -> Option<C2paFinding> {
    let mime = image::guess_format(bytes)
        .map(|f| f.to_mime_type())
        .unwrap_or("image/png");
    // Untrusted input into a large parser: never let a panic take the request down.
    let reader = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ctx = c2pa::Context::new()
            .with_settings(c2pa_settings(anchors).as_str())
            .ok()?;
        c2pa::Reader::from_context(ctx)
            .with_stream(mime, std::io::Cursor::new(bytes))
            .ok()
    }))
    .ok()??;
    let m = reader.active_manifest()?;
    let failures: Vec<String> = reader
        .validation_results()
        .and_then(|v| v.active_manifest())
        .map(|a| a.failure().iter().map(|f| f.code().to_string()).collect())
        .unwrap_or_default();
    let intact = failures
        .iter()
        .all(|c| TRUST_ONLY_FAILURES.contains(&c.as_str()));
    let strength = if !intact {
        Strength::Unsigned
    } else if reader.validation_state() == c2pa::ValidationState::Trusted {
        Strength::Trusted
    } else {
        Strength::Untrusted
    };
    let si = m.signature_info();
    let mut generators: Vec<String> = m.claim_generator().map(String::from).into_iter().collect();
    if let Some(info) = &m.claim_generator_info {
        generators.extend(info.iter().map(|g| g.name.clone()));
    }
    let mut source_types = Vec::new();
    for a in m
        .assertions()
        .iter()
        .filter(|a| a.label().contains("c2pa.actions"))
    {
        let Ok(v) = a.value() else { continue };
        for act in v["actions"].as_array().into_iter().flatten() {
            match &act["softwareAgent"] {
                serde_json::Value::String(s) => generators.push(s.clone()),
                o => {
                    if let Some(n) = o["name"].as_str() {
                        generators.push(n.to_string())
                    }
                }
            }
            if let Some(d) = act["digitalSourceType"].as_str() {
                source_types.push(d.to_string());
            }
        }
    }
    Some(C2paFinding {
        strength,
        failures,
        issuer: si.and_then(|s| s.issuer.clone()),
        common_name: si.and_then(|s| s.common_name.clone()),
        generators,
        source_types,
    })
}

// IPTC digital source type URIs; compared case-insensitively ("compositeWithTrained…" has a capital T).
fn is_ai_type(t: &str) -> bool {
    t.to_ascii_lowercase().contains("trainedalgorithmicmedia")
}
fn is_edited_type(t: &str) -> bool {
    t.to_ascii_lowercase()
        .contains("compositewithtrainedalgorithmicmedia")
}
fn is_capture_type(t: &str) -> bool {
    t.ends_with("digitalCapture")
}

fn hit(
    class: Option<&str>,
    edited: bool,
    strength: Strength,
    source: Source,
    evidence: Vec<String>,
) -> Provenance {
    Provenance {
        class: class.map(String::from),
        verdict: Verdict::Generated,
        edited,
        strength,
        source,
        evidence,
    }
}

fn c2pa_tier(f: &C2paFinding, rules: &ProvenanceRules) -> Option<Provenance> {
    let ai = f.source_types.iter().any(|t| is_ai_type(t));
    let edited = f.source_types.iter().any(|t| is_edited_type(t));
    // A capture later edited with AI is an AI edit, not an authentic capture.
    let capture = !ai && f.source_types.iter().any(|t| is_capture_type(t));
    let mut ev = vec![short(&format!(
        "C2PA signer: {} ({})",
        f.issuer.as_deref().unwrap_or("unknown issuer"),
        f.common_name.as_deref().unwrap_or("no common name")
    ))];
    if !f.generators.is_empty() {
        ev.push(short(&format!(
            "C2PA generator: {}",
            f.generators.join(", ")
        )));
    }
    if let Some(t) = f.source_types.first() {
        ev.push(short(&format!(
            "C2PA digitalSourceType: {}",
            t.rsplit('/').next().unwrap_or(t)
        )));
    }
    if f.strength == Strength::Untrusted {
        ev.push("C2PA signer is not on the trust list (signature intact)".into());
    }
    if f.failures.iter().any(|c| c == "signingCredential.expired") {
        ev.push("C2PA signing certificate expired".into());
    }
    if f.strength == Strength::Unsigned {
        let broken: Vec<&str> = f
            .failures
            .iter()
            .map(String::as_str)
            .filter(|c| !TRUST_ONLY_FAILURES.contains(c))
            .collect();
        ev.push(short(&format!(
            "C2PA signature broken: {}",
            broken.join(", ")
        )));
    }
    let strength = f.strength;
    if capture {
        return Some(Provenance {
            class: None,
            verdict: Verdict::Authentic,
            edited: false,
            strength,
            source: Source::C2pa,
            evidence: ev,
        });
    }
    let class = f
        .generators
        .iter()
        .find_map(|g| rules.generator_class(g))
        .or_else(|| {
            ai.then(|| {
                [&f.issuer, &f.common_name]
                    .into_iter()
                    .flatten()
                    .find_map(|n| rules.company_class(n))
            })
            .flatten()
        });
    (class.is_some() || ai).then(|| hit(class, edited, strength, Source::C2pa, ev))
}

fn aigc_tier(sigs: &[Signal], rules: &ProvenanceRules) -> Option<Provenance> {
    let label = Regex::new(r#""Label"\s*:\s*"?1"#).unwrap();
    let s = sigs
        .iter()
        .find(|s| (s.field == "png:AIGC" || s.field == "xmp:AIGC") && label.is_match(&s.value))?;
    let class = rules
        .company_class(&s.value)
        .or_else(|| rules.generator_class(&s.value));
    Some(hit(
        class,
        false,
        Strength::Unsigned,
        Source::AigcLabel,
        vec![short(&format!("AIGC label: {}", s.value))],
    ))
}

fn xmp_tier(sigs: &[Signal], rules: &ProvenanceRules) -> Option<Provenance> {
    let named = sigs
        .iter()
        // Tool / credit-line fields only; dc:creator is a person's name (free text).
        .filter(|s| matches!(s.field.as_str(), "xmp:Credit" | "xmp:CreatorTool"))
        .find_map(|s| rules.generator_class(&s.value).map(|c| (c, s)));
    let dst = sigs.iter().find(|s| s.field == "xmp:DigitalSourceType");
    let ai = dst.is_some_and(|d| is_ai_type(&d.value));
    if named.is_none() && !ai {
        return None;
    }
    let mut ev = Vec::new();
    if let Some((_, s)) = named {
        ev.push(short(&format!("{}: {}", s.field, s.value)));
    }
    if let Some(d) = dst.filter(|_| ai) {
        ev.push(short(&format!(
            "{}: {}",
            d.field,
            d.value.rsplit('/').next().unwrap_or(&d.value)
        )));
    }
    let edited = dst.is_some_and(|d| is_edited_type(&d.value));
    Some(hit(
        named.map(|(c, _)| c),
        edited,
        Strength::Unsigned,
        Source::Xmp,
        ev,
    ))
}

fn exif_tier(sigs: &[Signal], rules: &ProvenanceRules) -> Option<Provenance> {
    // Tool fields only. ImageDescription / Artist are free text (captions, names): a caption
    // "Aurora borealis" or "Flux Photography Studio" is not provenance.
    let (class, s) = sigs
        .iter()
        .filter(|s| s.field == "exif:Make" || s.field == "exif:Software")
        .find_map(|s| rules.generator_class(&s.value).map(|c| (c, s)))?;
    Some(hit(
        Some(class),
        false,
        Strength::Unsigned,
        Source::Exif,
        vec![short(&format!("{}: {}", s.field, s.value))],
    ))
}

/// Model identifiers anywhere in a generation-settings JSON (ComfyUI graph, Civitai
/// `generation_data`): string values of keys containing `model` / `ckpt` / `unet`, plus node
/// `class_type`s. Prompt text is never collected — "sparkling" must not read as "kling".
fn json_models(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, x) in m {
                let k = k.to_ascii_lowercase();
                let is_model_key = k == "class_type"
                    || k.contains("model")
                    || k.contains("ckpt")
                    || k.contains("unet");
                if is_model_key {
                    if let Some(s) = x.as_str() {
                        out.push(s.to_string());
                    }
                }
                json_models(x, out);
            }
        }
        serde_json::Value::Array(a) => a.iter().for_each(|x| json_models(x, out)),
        _ => {}
    }
}

/// PNG text keywords whose whole value may be matched (short tool/credit fields, not prompts).
const PNG_FREE_TEXT_KEYS: [&str; 3] = ["png:Software", "png:Source", "png:Author"];

/// One PNG text field → (class, evidence), or None when it says nothing about provenance.
fn png_field(s: &Signal, rules: &ProvenanceRules) -> Option<(Option<String>, String)> {
    if s.field == "png:parameters" && s.value.contains("Steps:") {
        // A1111: prompt lines, then "Steps: …, Sampler: …, Model: …". Match the settings only.
        let settings = &s.value[s.value.find("Steps:").unwrap_or(0)..];
        let model = Regex::new(r"Model:\s*([^,\n]+)")
            .unwrap()
            .captures(settings)
            .map(|c| c[1].trim().to_string());
        // The Model field names the checkpoint; other settings (Sampler, VAE) only as a fallback.
        let class = model
            .as_deref()
            .and_then(|m| rules.generator_class(m))
            .or_else(|| rules.generator_class(settings))
            .map(String::from);
        let ev = format!(
            "png:parameters (A1111): Model: {}",
            model.as_deref().unwrap_or("not given")
        );
        return Some((class, ev));
    }
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s.value) {
        if !v.is_object() && !v.is_array() {
            return None;
        }
        let mut models = Vec::new();
        json_models(&v, &mut models);
        let class = models
            .iter()
            .find_map(|m| rules.generator_class(m))
            .map(String::from);
        let is_comfy = s.field == "png:prompt" || s.field == "png:workflow";
        if class.is_none() && !is_comfy {
            return None; // arbitrary JSON with no model name: not evidence of anything
        }
        let shown = if models.is_empty() {
            "no model name".to_string()
        } else {
            models.join(", ")
        };
        let kind = if is_comfy { " (ComfyUI)" } else { "" };
        return Some((class, format!("{}{kind}: {shown}", s.field)));
    }
    if PNG_FREE_TEXT_KEYS.contains(&s.field.as_str()) {
        let c = rules.generator_class(&s.value)?;
        return Some((Some(c.to_string()), format!("{}: {}", s.field, s.value)));
    }
    None
}

fn png_tier(sigs: &[Signal], rules: &ProvenanceRules) -> Option<Provenance> {
    // A1111 / ComfyUI text proves a local diffusion pipeline made it (generated), but only a
    // recognised model name says which family; no default guess. Prefer a field that names one.
    let found: Vec<(Option<String>, String)> = sigs
        .iter()
        .filter(|s| s.source == Source::PngText && s.field != "png:AIGC")
        .filter_map(|s| png_field(s, rules))
        .collect();
    let (class, ev) = found
        .iter()
        .find(|(c, _)| c.is_some())
        .or_else(|| found.first())?;
    Some(hit(
        class.as_deref(),
        false,
        Strength::Unsigned,
        Source::PngText,
        vec![short(ev)],
    ))
}

/// Read the ORIGINAL upload bytes (never `image_prep` output — re-encoding strips metadata).
/// Tiers, strongest first: C2PA, AIGC label, XMP/IPTC, EXIF, PNG text. A signed camera capture
/// wins outright; otherwise the first tier that names a generator wins (keeping evidence and the
/// "edited" flag from stronger tiers that only said "AI-made"); otherwise the first hit.
pub fn inspect(bytes: &[u8], rules: &ProvenanceRules) -> Option<Provenance> {
    let sigs = text_signals(bytes);
    let c2pa = read_c2pa(bytes, rules.trust_anchors.as_deref()).and_then(|f| c2pa_tier(&f, rules));
    // Only a TRUSTED capture wins outright. An untrusted one (anyone can sign) is just a claim.
    if let Some(p) = c2pa
        .as_ref()
        .filter(|p| p.verdict == Verdict::Authentic && p.strength == Strength::Trusted)
    {
        return Some(p.clone());
    }
    let tiers: Vec<Provenance> = [
        c2pa,
        aigc_tier(&sigs, rules),
        xmp_tier(&sigs, rules),
        exif_tier(&sigs, rules),
        png_tier(&sigs, rules),
    ]
    .into_iter()
    .flatten()
    .collect();
    // A tier that names the generator wins; else an "AI-made" claim beats an untrusted capture
    // claim (forging "real" is the evasion to guard against); else the first hit.
    let pick = tiers
        .iter()
        .position(|t| t.class.is_some())
        .or_else(|| tiers.iter().position(|t| t.verdict == Verdict::Generated))
        .unwrap_or(0);
    let mut out = tiers.get(pick)?.clone();
    for t in &tiers[..pick] {
        out.edited |= t.edited;
        let mut ev = t.evidence.clone();
        ev.extend(out.evidence);
        out.evidence = ev;
    }
    Some(out)
}

// ---------------------------------------------------------------------------------------------
// Offline coverage check (dev command `inspect-meta`): how often metadata answers on a fetched
// dataset, and how often it agrees with the dataset's labels. No API calls.

fn pct(n: usize, d: usize) -> String {
    if d == 0 {
        format!("{n}/0")
    } else {
        format!("{n}/{d} ({:.1}%)", 100.0 * n as f64 / d as f64)
    }
}

pub fn coverage_report(
    dataset_dir: &Path,
    rules: &ProvenanceRules,
    limit: Option<usize>,
) -> Result<String> {
    use std::collections::BTreeMap;
    let rows = crate::fetch::load_manifest(dataset_dir)?;
    let rows = &rows[..limit.unwrap_or(rows.len()).min(rows.len())];
    let (mut hits, mut m2_n, mut m2_ok, mut m1_n, mut m1_ok) = (0, 0, 0, 0, 0);
    let mut by_source: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_class: BTreeMap<String, usize> = BTreeMap::new();
    let mut disagree = Vec::new();
    for r in rows {
        let bytes =
            std::fs::read(dataset_dir.join(&r.path)).with_context(|| format!("read {}", r.path))?;
        let Some(p) = inspect(&bytes, rules) else {
            continue;
        };
        hits += 1;
        *by_source
            .entry(format!("{} / {}", tag(&p.source), tag(&p.strength)))
            .or_default() += 1;
        *by_class
            .entry(p.class.clone().unwrap_or_else(|| "(not named)".into()))
            .or_default() += 1;
        if let Some(truth) = &r.mode1 {
            m1_n += 1;
            let said = if p.verdict == Verdict::Authentic {
                "authentic"
            } else {
                "generated"
            };
            m1_ok += usize::from(said == truth);
        }
        if let (Some(c), Some(truth)) = (&p.class, &r.mode2) {
            m2_n += 1;
            if c == truth {
                m2_ok += 1;
            } else {
                disagree.push(format!(
                    "| {} | {c} | {truth} | {} |",
                    r.id,
                    p.evidence
                        .first()
                        .map(String::as_str)
                        .unwrap_or("")
                        .replace('|', "/")
                ));
            }
        }
    }
    let mut out = String::new();
    out.push_str(&format!(
        "### Metadata coverage: {}\n\n",
        dataset_dir.display()
    ));
    out.push_str("| metric | value |\n|---|---|\n");
    out.push_str(&format!("| files | {} |\n", rows.len()));
    let share = 100.0 * hits as f64 / rows.len().max(1) as f64;
    out.push_str(&format!("| hits | {hits} ({share:.1}%) |\n"));
    out.push_str(&format!("| Mode 2 agreement | {} |\n", pct(m2_ok, m2_n)));
    out.push_str(&format!("| Mode 1 agreement | {} |\n", pct(m1_ok, m1_n)));
    out.push_str("\n| source / strength | hits |\n|---|---|\n");
    for (k, v) in &by_source {
        out.push_str(&format!("| {k} | {v} |\n"));
    }
    out.push_str("\n| metadata class | hits |\n|---|---|\n");
    for (k, v) in &by_class {
        out.push_str(&format!("| {k} | {v} |\n"));
    }
    if !disagree.is_empty() {
        out.push_str(&format!(
            "\nMode 2 disagreements (first 10 of {}):\n\n| id | metadata | label | evidence |\n|---|---|---|---|\n",
            disagree.len()
        ));
        for d in disagree.iter().take(10) {
            out.push_str(d);
            out.push('\n');
        }
    }
    Ok(out)
}

/// snake_case name of a serde unit enum (Source, Strength), for report labels.
fn tag<T: serde::Serialize>(v: &T) -> String {
    serde_json::to_value(v)
        .ok()
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_default()
}
