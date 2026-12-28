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
    assert_eq!(Mode::parse("3"), Some(Mode::FaceMod));
    assert_eq!(Mode::parse("face_mod"), Some(Mode::FaceMod));
    assert_eq!(Mode::parse("face-mod"), Some(Mode::FaceMod));
    assert_eq!(Mode::parse("4"), None);
    assert_eq!(Mode::Generator.number(), 2);
    assert_eq!(Mode::FaceMod.number(), 3);
    assert_eq!(
        serde_json::to_string(&Mode::FaceMod).unwrap(),
        r#""face_mod""#
    );
    assert_eq!(serde_json::to_string(&Mode::Binary).unwrap(), r#""binary""#);
}

/// Mode 3 uses the verified Direct binary Face-Mod prompt from face-mod/detect_face_mod.py.
#[test]
fn shipped_mode3_is_the_verified_face_mod_prompt() {
    let m = ModesFile::load(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/config/modes.toml"
    )))
    .unwrap();
    assert!(m.mode3.is_some(), "config/modes.toml should define [mode3]");
    let f = m.get(Mode::FaceMod);
    assert_eq!(
        f.instructions,
        "Is this a deepfake image, meaning at least one person's face was swapped, replaced, or altered by deepfake or AI face manipulation? Or is it a real, unaltered photograph of real people? Answer deepfake even if most of the picture looks like a normal photo."
    );
    assert_eq!(f.negative, "real");
    assert_eq!(f.option_names(), ["real", "deepfake"]);
    assert_eq!(
        f.options[0].description,
        "A real, unaltered photograph: every face is the person's own face as captured by the camera."
    );
    assert_eq!(
        f.options[1].description,
        "A deepfake: at least one face was swapped, replaced, or altered by deepfake or AI face manipulation."
    );
    assert_eq!(m.state_caption, "Image under review:");
}

/// A modes.toml without [mode3] still loads and falls back to the built-in Face-Mod prompt.
#[test]
fn missing_mode3_falls_back_to_builtin_prompt() {
    let m = ModesFile::parse(VALID).unwrap();
    assert!(m.mode3.is_none());
    let f = m.get(Mode::FaceMod);
    assert_eq!(f.negative, "real");
    assert_eq!(f.option_names(), ["real", "deepfake"]);
    assert!(f.instructions.starts_with("Is this a deepfake image"));
}

#[test]
fn invalid_mode3_is_rejected() {
    let bad = format!(
        "{VALID}\n[mode3]\ntitle = \"t\"\ninstructions = \"i\"\nnegative = \"nope\"\n[[mode3.options]]\nname = \"real\"\ndescription = \"d\"\n[[mode3.options]]\nname = \"deepfake\"\ndescription = \"d\"\n"
    );
    let err = parse_err(&bad);
    assert!(err.contains("mode3.negative"), "{err}");
}
