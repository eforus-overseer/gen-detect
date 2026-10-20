use jev_gen_detect::config::{Mode, ModesFile};
use std::path::Path;

#[test]
fn shipped_modes_file_loads_and_validates() {
    let m = ModesFile::load(Path::new("config/modes.toml")).unwrap();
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
            "dalle",
            "gan",
            "other_diffusion"
        ]
    );
    assert_eq!(m.get(Mode::Binary).negative, "authentic");
    assert!(m.box_instructions.contains("AI generation"));
}

#[test]
fn negative_must_be_one_of_the_options() {
    let bad = r#"
state_caption = "c"
box_instructions = "b"
[mode1]
title = "t"
instructions = "i"
negative = "nope"
[[mode1.options]]
name = "generated"
description = "d"
[mode2]
title = "t"
instructions = "i"
negative = "real"
[[mode2.options]]
name = "real"
description = "d"
"#;
    let err = format!("{:#}", ModesFile::parse(bad).unwrap_err());
    assert!(err.contains("nope"), "{err}");
}

#[test]
fn mode_parse_and_number() {
    assert_eq!(Mode::parse("1"), Some(Mode::Binary));
    assert_eq!(Mode::parse("generator"), Some(Mode::Generator));
    assert_eq!(Mode::parse("3"), None);
    assert_eq!(Mode::Generator.number(), 2);
}
