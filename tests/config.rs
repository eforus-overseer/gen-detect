use gen_detect::config::{Mode, ModesFile, Settings};
use std::path::Path;

#[test]
fn shipped_modes_file_loads_and_validates() {
    let m = ModesFile::load(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/config/modes.toml"
    )))
    .unwrap();
    let names: Vec<_> = m
        .get(Mode::Generator)
        .options
        .iter()
        .map(|o| o.name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "real",
            "midjourney",
            "stable_diffusion",
            "flux",
            "openai",
            "google",
            "qwen",
            "seedream",
            "hunyuan",
            "kling",
            "grok",
            "firefly",
            "ideogram",
            "gan",
            "other_diffusion"
        ]
    );
    assert_eq!(m.get(Mode::Binary).negative, "authentic");
    assert!(m.box_instructions.contains("AI generation"));
}

/// A valid modes file; tests swap one piece to make it invalid.
const VALID: &str = r#"
state_caption = "c"
box_instructions = "b"
[mode1]
title = "t"
instructions = "i"
negative = "authentic"
[[mode1.options]]
name = "generated"
description = "d"
[[mode1.options]]
name = "authentic"
description = "d"
[mode2]
title = "t"
instructions = "i"
negative = "real"
[[mode2.options]]
name = "real"
description = "d"
[[mode2.options]]
name = "gan"
description = "d"
"#;

fn parse_err(text: &str) -> String {
    format!("{:#}", ModesFile::parse(text).unwrap_err())
}

#[test]
fn valid_template_parses() {
    ModesFile::parse(VALID).unwrap();
}

#[test]
fn negative_must_be_one_of_the_options() {
    let bad = VALID.replace(r#"negative = "authentic""#, r#"negative = "nope""#);
    let err = parse_err(&bad);
    assert!(err.contains("nope"), "{err}");
}

#[test]
fn duplicate_option_name_rejected() {
    let bad = VALID.replace(r#"name = "gan""#, r#"name = "real""#);
    let err = parse_err(&bad);
    assert!(err.contains("duplicate") && err.contains("real"), "{err}");
}

#[test]
fn single_option_mode_rejected() {
    let bad = VALID.replace(
        "[[mode2.options]]\nname = \"gan\"\ndescription = \"d\"\n",
        "",
    );
    let err = parse_err(&bad);
    assert!(err.contains("at least 2 options"), "{err}");
}

#[test]
fn bad_option_name_rejected() {
    let bad = VALID.replace(r#"name = "gan""#, r#"name = "Not Valid""#);
    let err = parse_err(&bad);
    assert!(err.contains("Not Valid"), "{err}");
}

#[test]
fn unknown_key_rejected() {
    let bad = VALID.replace("[mode2]\n", "[mode2]\ncolour = \"x\"\n");
    let err = parse_err(&bad);
    assert!(err.contains("colour"), "{err}");
}

#[test]
fn empty_text_rejected() {
    let bad = VALID.replace(r#"box_instructions = "b""#, r#"box_instructions = "  ""#);
    assert!(parse_err(&bad).contains("box_instructions"));
}

#[test]
fn settings_debug_redacts_api_key() {
    let s = Settings {
        api_key: "sk-secret".into(),
        model: "m".into(),
        base_url: "u".into(),
        provider: gen_detect::jev::Provider::OpenRouter,
    };
    let dbg = format!("{s:?}");
    assert!(!dbg.contains("sk-secret"), "{dbg}");
    assert!(dbg.contains("<redacted>"), "{dbg}");
}

#[test]
fn mode_parse_and_number() {
    assert_eq!(Mode::parse("1"), Some(Mode::Binary));
    assert_eq!(Mode::parse("generator"), Some(Mode::Generator));
    assert_eq!(Mode::parse("3"), None);
    assert_eq!(Mode::Generator.number(), 2);
}
