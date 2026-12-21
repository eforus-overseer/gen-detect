use gen_detect::config::{Mode, ModesFile};
use gen_detect::provenance::{
    inspect, text_signals, Provenance, ProvenanceRules, Signal, Source, Strength, Verdict,
};
use std::path::Path;

fn mode2_names() -> Vec<String> {
    ModesFile::load(Path::new("config/modes.toml"))
        .unwrap()
        .get(Mode::Generator)
        .option_names()
}

fn rules() -> ProvenanceRules {
    ProvenanceRules::load(Path::new("config/provenance.toml"), &mode2_names()).unwrap()
}

#[test]
fn generator_rules_cover_name_variants() {
    let r = rules();
    let cases = [
        ("DALL·E", Some("openai")),
        ("Dall-E 3", Some("openai")),
        ("ChatGPT", Some("openai")),
        ("FLUX.1-dev", Some("flux")),
        ("flux1-dev.safetensors", Some("flux")),
        ("sd_xl_base_1.0.safetensors", Some("stable_diffusion")),
        ("Stable Diffusion XL", Some("stable_diffusion")),
        ("Edited with Google AI", Some("google")),
        ("Ideogram AI", Some("ideogram")),
        ("Adobe Photoshop 26.0", None),
        ("Google", None),
        // real-photo captions, credits and tools
        ("Aurora borealis over Tromso", None),
        ("Aurora HDR 2019", None),
        ("financial stability", None),
        ("Gemini constellation", None),
        ("Gemini Observatory", None),
        ("The Dalles, Oregon", None),
        ("Jazz image of the week", None),
        ("Flux Photography Studio", None),
        ("Imagen: Reuters", None),
        ("Gemini 2.5 Flash Image", Some("google")),
        ("flux.2-klein-9b", Some("flux")),
        ("stability.ai", Some("stable_diffusion")),
        ("z_image_turbo_bf16", Some("qwen")),
        // free-text captions must not trip substring matches
        ("receiving musk duck duckling", None),
        ("trained on ImageNet", None),
        ("a firefly on a leaf at dusk", None),
        ("Adobe Firefly Image 3", Some("firefly")),
        ("Kling AI", Some("kling")),
        ("Imagen 4", Some("google")),
        ("kolors_fp16", Some("kling")),
        ("KolorsCheckpointLoaderSimple", Some("kling")),
    ];
    for (text, want) in cases {
        assert_eq!(r.generator_class(text), want, "{text}");
    }
}

#[test]
fn company_rules_need_full_names() {
    let r = rules();
    assert_eq!(r.company_class("OpenAI"), Some("openai"));
    assert_eq!(r.company_class("Google LLC"), Some("google"));
    assert_eq!(r.company_class("C2PA Test Signing Cert"), None);
}

#[test]
fn bad_class_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("p.toml");
    std::fs::write(&p, "[[generator]]\npattern = 'dall'\nclass = \"dalle\"\n").unwrap();
    let err = ProvenanceRules::load(&p, &mode2_names()).unwrap_err();
    assert!(format!("{err:#}").contains("dalle"), "{err:#}");
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/fixtures/provenance/{name}")).unwrap()
}

fn field<'a>(sigs: &'a [Signal], name: &str) -> Option<&'a Signal> {
    sigs.iter().find(|s| s.field == name)
}

#[test]
fn a1111_parameters_are_read() {
    let sigs = text_signals(&fixture("a1111.png"));
    let s = field(&sigs, "png:parameters").expect("png:parameters");
    assert_eq!(s.source, Source::PngText);
    assert!(s.value.contains("Model: sd_xl_base_1.0"), "{}", s.value);
}

#[test]
fn exif_make_is_read() {
    let sigs = text_signals(&fixture("exif-ideogram.png"));
    let s = field(&sigs, "exif:Make").expect("exif:Make");
    assert_eq!(s.source, Source::Exif);
    assert_eq!(s.value, "Ideogram AI");
}

#[test]
fn xmp_attribute_and_element_forms_are_read() {
    let sigs = text_signals(&fixture("xmp-iptc-only.png"));
    let s = field(&sigs, "xmp:DigitalSourceType").expect("attribute form");
    assert_eq!(s.source, Source::Xmp);
    assert!(s.value.ends_with("trainedAlgorithmicMedia"), "{}", s.value);

    let sigs = text_signals(&fixture("xmp-google-composite.jpg"));
    assert_eq!(
        field(&sigs, "xmp:Credit").expect("element form").value,
        "Edited with Google AI"
    );
    assert!(field(&sigs, "xmp:DigitalSourceType")
        .unwrap()
        .value
        .ends_with("compositeWithTrainedAlgorithmicMedia"));
}

#[test]
fn pixel_phone_exif_is_extracted() {
    // Extraction only; inspect() must still report no provenance (see pixel_phone_exif_is_not_provenance).
    let sigs = text_signals(&fixture("pixel-phone.jpg"));
    assert_eq!(field(&sigs, "exif:Make").unwrap().value, "Google");
}

#[test]
fn ztxt_bomb_is_capped() {
    let t0 = std::time::Instant::now();
    let sigs = text_signals(&fixture("ztxt-bomb.png"));
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(1),
        "{:?}",
        t0.elapsed()
    );
    assert!(sigs.iter().all(|s| s.value.len() <= 1 << 20));
}

#[test]
fn unterminated_xmp_is_ignored() {
    let sigs = text_signals(&fixture("xmp-unterminated.png"));
    assert!(
        sigs.iter().all(|s| !s.field.starts_with("xmp:")),
        "{sigs:?}"
    );
}

fn prov(name: &str) -> Option<Provenance> {
    inspect(&fixture(name), &rules())
}

#[test]
fn signed_c2pa_names_generator() {
    let p = prov("c2pa-signed-dalle.png").expect("hit");
    assert_eq!(p.class.as_deref(), Some("openai"));
    assert_eq!(p.strength, Strength::Untrusted); // c2patool's public test cert is on no trust list
    assert_eq!(p.source, Source::C2pa);
    assert_eq!(p.verdict, Verdict::Generated);
    assert!(
        p.evidence
            .iter()
            .any(|e| e.contains("C2PA Test Signing Cert")),
        "{:?}",
        p.evidence
    );
}

#[test]
fn tampered_c2pa_is_unsigned() {
    let p = prov("c2pa-tampered.png").expect("hit");
    assert_eq!(p.class.as_deref(), Some("openai"));
    assert_eq!(p.strength, Strength::Unsigned);
    assert!(
        p.evidence.iter().any(|e| e.contains("dataHash.mismatch")),
        "{:?}",
        p.evidence
    );
}

#[test]
fn untrusted_capture_claims_authentic_but_untrusted() {
    // Anyone can sign with c2patool's public test cert, so this capture claim must not be trusted.
    let p = prov("c2pa-signed-capture.png").expect("hit");
    assert_eq!(p.verdict, Verdict::Authentic);
    assert_eq!(p.class, None);
    assert_eq!(p.strength, Strength::Untrusted);
}

fn trusted_rules() -> ProvenanceRules {
    let root = std::fs::read_to_string("tests/fixtures/provenance/c2patool-test-root.pem").unwrap();
    rules().with_trust_anchors(root)
}

#[test]
fn trusted_capture_is_authentic() {
    let p = inspect(&fixture("c2pa-signed-capture.png"), &trusted_rules()).expect("hit");
    assert_eq!(p.verdict, Verdict::Authentic);
    assert_eq!(p.strength, Strength::Trusted);
}

#[test]
fn bundled_trust_list_loads() {
    let pem = std::fs::read_to_string("config/c2pa-trust-anchors.pem").unwrap();
    assert!(pem.matches("BEGIN CERTIFICATE").count() >= 10);
    // A real trust list doesn't make the public test cert trusted.
    let p = inspect(
        &fixture("c2pa-signed-capture.png"),
        &rules().with_trust_anchors(pem),
    )
    .unwrap();
    assert_eq!(p.strength, Strength::Untrusted);
}

#[test]
fn composite_source_type_is_ai_edit() {
    for f in ["xmp-composite-only.png", "c2pa-signed-composite.png"] {
        let p = prov(f).expect(f);
        assert_eq!(p.verdict, Verdict::Generated, "{f}");
        assert!(p.edited, "{f}");
        assert_eq!(p.class, None, "{f}");
    }
}

#[test]
fn capture_with_ai_edit_is_generated() {
    let p = inspect(&fixture("c2pa-capture-plus-ai.png"), &trusted_rules()).expect("hit");
    assert_eq!(p.verdict, Verdict::Generated);
    assert!(p.edited);
    assert_eq!(p.class.as_deref(), Some("firefly"));
}

#[test]
fn captions_and_credits_are_not_provenance() {
    let p = prov("exif-caption.jpg");
    assert!(p.is_none(), "{p:?}");
}

#[test]
fn many_text_chunks_share_one_budget() {
    let t0 = std::time::Instant::now();
    let sigs = text_signals(&fixture("ztxt-many.png"));
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(1),
        "{:?}",
        t0.elapsed()
    );
    let total: usize = sigs.iter().map(|s| s.value.len()).sum();
    assert!(total <= 4 << 20, "{total} bytes decoded");
    assert!(sigs.len() <= 64, "{} signals", sigs.len());
}

#[test]
fn comfy_flux_and_unknown() {
    // A known model name gives its class; an unknown one is "AI-made, generator not named"
    // (no default guess), so Mode 2 falls back to the pixels.
    for (f, want) in [
        ("comfy-flux.png", Some("flux")),
        ("comfy-unknown.png", None),
    ] {
        let p = prov(f).expect(f);
        assert_eq!(p.class.as_deref(), want, "{f}");
        assert_eq!(p.verdict, Verdict::Generated, "{f}");
        assert_eq!(p.strength, Strength::Unsigned);
        assert_eq!(p.source, Source::PngText);
    }
}

#[test]
fn a1111_maps_model_field() {
    assert_eq!(
        prov("a1111.png").unwrap().class.as_deref(),
        Some("stable_diffusion")
    );
}

#[test]
fn exif_ideogram() {
    let p = prov("exif-ideogram.png").unwrap();
    assert_eq!(p.class.as_deref(), Some("ideogram"));
    assert_eq!(p.source, Source::Exif);
}

#[test]
fn google_composite_is_edited() {
    let p = prov("xmp-google-composite.jpg").unwrap();
    assert_eq!(p.class.as_deref(), Some("google"));
    assert!(p.edited);
    assert_eq!(p.verdict, Verdict::Generated);
}

#[test]
fn iptc_only_is_generated_without_class() {
    let p = prov("xmp-iptc-only.png").unwrap();
    assert_eq!(p.class, None);
    assert_eq!(p.verdict, Verdict::Generated);
    assert_eq!(p.source, Source::Xmp);
}

#[test]
fn aigc_label_is_generated() {
    let p = prov("aigc-label.png").unwrap();
    assert_eq!(p.verdict, Verdict::Generated);
    assert_eq!(p.source, Source::AigcLabel);
    assert_eq!(p.class, None);
}

#[test]
fn pixel_phone_exif_is_not_provenance() {
    assert!(prov("pixel-phone.jpg").is_none());
}

#[test]
fn plain_image_has_no_provenance() {
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([10, 20, 30]));
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    assert!(inspect(&png, &rules()).is_none());
}

#[test]
fn coverage_report_counts_hits_and_agreement() {
    use gen_detect::provenance::coverage_report;
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("images")).unwrap();
    let plain = {
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([1, 2, 3]));
        let mut b = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png)
            .unwrap();
        b
    };
    let rows = [
        (
            "a",
            "exif-ideogram.png",
            fixture("exif-ideogram.png"),
            "generated",
            "ideogram",
        ),
        (
            "b",
            "c2pa-signed-dalle.png",
            fixture("c2pa-signed-dalle.png"),
            "generated",
            "flux",
        ),
        ("c", "plain.png", plain, "authentic", "real"),
    ];
    let mut manifest = String::new();
    for (id, name, bytes, m1, m2) in rows {
        std::fs::write(dir.path().join("images").join(name), bytes).unwrap();
        manifest.push_str(&format!(
            r#"{{"id":"{id}","path":"images/{name}","width":64,"height":64,"stratum":"s","fields":{{}},"mode1":"{m1}","mode2":"{m2}","box_truth":null}}"#
        ));
        manifest.push('\n');
    }
    std::fs::write(dir.path().join("manifest.jsonl"), manifest).unwrap();

    let report = coverage_report(dir.path(), &rules(), None).unwrap();
    assert!(report.contains("| files | 3 |"), "{report}");
    assert!(report.contains("| hits | 2 (66.7%) |"), "{report}");
    assert!(
        report.contains("| Mode 2 agreement | 1/2 (50.0%) |"),
        "{report}"
    );
    assert!(
        report.contains("| Mode 1 agreement | 2/2 (100.0%) |"),
        "{report}"
    );
    assert!(report.contains("| b | openai | flux |"), "{report}");
}

#[test]
fn model_keys_are_read_and_prompt_text_is_ignored() {
    // Model names come from model/checkpoint keys and settings, never from the prompt text.
    assert_eq!(
        prov("comfy-kolors.png").unwrap().class.as_deref(),
        Some("kling")
    );
    assert_eq!(
        prov("civitai-kolors.png").unwrap().class.as_deref(),
        Some("kling")
    );
    let p = prov("a1111-prompt-trap.png").unwrap();
    assert_eq!(p.class, None, "{:?}", p.evidence);
    assert_eq!(p.verdict, Verdict::Generated);
}

#[test]
fn a1111_model_field_beats_other_settings() {
    assert_eq!(
        prov("a1111-flux-vae.png").unwrap().class.as_deref(),
        Some("qwen")
    );
}
