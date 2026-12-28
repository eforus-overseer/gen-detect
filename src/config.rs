use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Mode 1: generated vs authentic
    #[value(name = "1", alias = "binary")]
    Binary,
    /// Mode 2: generator attribution
    #[value(name = "2", alias = "generator")]
    Generator,
    /// Mode 3: face swap / face modification (deepfake) vs a real, unaltered photograph
    #[value(name = "3", alias = "face_mod", alias = "face-mod")]
    #[serde(rename = "face_mod")]
    FaceMod,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "1" | "binary" => Some(Mode::Binary),
            "2" | "generator" => Some(Mode::Generator),
            "3" | "face_mod" | "face-mod" | "facemod" => Some(Mode::FaceMod),
            _ => None,
        }
    }

    pub fn number(self) -> u8 {
        match self {
            Mode::Binary => 1,
            Mode::Generator => 2,
            Mode::FaceMod => 3,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeOption {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeConfig {
    pub title: String,
    pub instructions: String,
    /// The "not generated" option; the box is hidden when this is the verdict.
    pub negative: String,
    pub options: Vec<ModeOption>,
}

impl ModeConfig {
    pub fn option_names(&self) -> Vec<String> {
        self.options.iter().map(|o| o.name.clone()).collect()
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModesFile {
    pub state_caption: String,
    pub box_instructions: String,
    pub mode1: ModeConfig,
    pub mode2: ModeConfig,
    /// Mode 3 (face swap / face modification). Optional so older modes.toml files still load;
    /// when absent, the built-in verified Face-Mod prompt is used.
    #[serde(default)]
    pub mode3: Option<ModeConfig>,
}

impl ModesFile {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let m: ModesFile = toml::from_str(text)?;
        if m.state_caption.trim().is_empty() {
            bail!("state_caption is empty");
        }
        if m.box_instructions.trim().is_empty() {
            bail!("box_instructions is empty");
        }
        let name_re = Regex::new(r"^[a-z0-9_]+$").expect("static regex");
        let mut to_check = vec![("mode1", &m.mode1), ("mode2", &m.mode2)];
        if let Some(m3) = &m.mode3 {
            to_check.push(("mode3", m3));
        }
        for (label, mode) in to_check {
            if mode.instructions.trim().is_empty() {
                bail!("{label}.instructions is empty");
            }
            if mode.options.len() < 2 {
                bail!("{label} needs at least 2 options");
            }
            let mut seen = HashSet::new();
            for o in &mode.options {
                if !name_re.is_match(&o.name) {
                    bail!("{label} option name `{}` must match ^[a-z0-9_]+$", o.name);
                }
                if !seen.insert(o.name.as_str()) {
                    bail!("{label} has duplicate option name `{}`", o.name);
                }
                if o.description.trim().is_empty() {
                    bail!("{label} option `{}` has an empty description", o.name);
                }
            }
            if !mode.options.iter().any(|o| o.name == mode.negative) {
                bail!(
                    "{label}.negative = `{}` is not one of its options",
                    mode.negative
                );
            }
        }
        Ok(m)
    }

    pub fn get(&self, mode: Mode) -> &ModeConfig {
        match mode {
            Mode::Binary => &self.mode1,
            Mode::Generator => &self.mode2,
            Mode::FaceMod => self.mode3.as_ref().unwrap_or(&DEFAULT_FACE_MOD),
        }
    }
}

/// Built-in Mode 3 prompt: the verified Direct binary Face-Mod prompt from
/// `face-mod/detect_face_mod.py` (`DIRECT_INSTRUCTIONS` / `DIRECT_STATES["binary"]`).
pub static DEFAULT_FACE_MOD: std::sync::LazyLock<ModeConfig> = std::sync::LazyLock::new(|| {
    ModeConfig {
        title: "Face swap / modification".into(),
        instructions: "Is this a deepfake image, meaning at least one person's face was swapped, replaced, or altered by deepfake or AI face manipulation? Or is it a real, unaltered photograph of real people? Answer deepfake even if most of the picture looks like a normal photo.".into(),
        negative: "real".into(),
        options: vec![
            ModeOption {
                name: "real".into(),
                description: "A real, unaltered photograph: every face is the person's own face as captured by the camera.".into(),
            },
            ModeOption {
                name: "deepfake".into(),
                description: "A deepfake: at least one face was swapped, replaced, or altered by deepfake or AI face manipulation.".into(),
            },
        ],
    }
});

/// Runtime settings from the environment (`.env` is loaded by main).
#[derive(Clone)]
pub struct Settings {
    pub api_key: String,
    pub model: String,
    pub base_url: String,
    /// Which Decisions API `base_url` belongs to.
    pub provider: crate::jev::Provider,
}

impl std::fmt::Debug for Settings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Settings")
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("provider", &self.provider)
            .finish()
    }
}

impl Settings {
    /// Settings for `model` (a `--model` override, else `JEV_MODEL`, else the Jev default).
    /// Direct OpenAI ids (`gpt-6-luna`, `openai/gpt-6-luna`, `openai-direct/gpt-6-luna`) use
    /// `OPENAI_API_KEY` and OpenAI's own Decisions API; everything else uses OpenRouter.
    pub fn from_env_for(model_override: Option<String>) -> Result<Self> {
        let env_or = |k: &str, d: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| d.to_string())
        };
        let model =
            model_override.unwrap_or_else(|| env_or("JEV_MODEL", crate::jev::DEFAULT_MODEL));
        if crate::jev::is_openai_direct_model(&model) {
            let api_key = std::env::var("OPENAI_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty())
                .context("OPENAI_API_KEY is not set (needed for gpt-6-luna on OpenAI's direct Decisions API)")?;
            return Ok(Settings {
                api_key: api_key.trim().to_string(),
                model: crate::jev::OPENAI_MODEL.to_string(),
                base_url: env_or("OPENAI_BASE_URL", crate::jev::OPENAI_BASE_URL),
                provider: crate::jev::Provider::OpenAi,
            });
        }
        let mut s = Self::from_env()?;
        s.model = model;
        Ok(s)
    }

    /// True when `OPENAI_API_KEY` is set (non-empty).
    pub fn openai_key_present() -> bool {
        std::env::var("OPENAI_API_KEY").is_ok_and(|k| !k.trim().is_empty())
    }

    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
            .context("OPENROUTER_API_KEY is not set (copy .env.example to .env and fill it in)")?;
        let env_or = |k: &str, d: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| d.to_string())
        };
        Ok(Settings {
            api_key: api_key.trim().to_string(),
            model: env_or("JEV_MODEL", crate::jev::DEFAULT_MODEL),
            base_url: env_or("OPENROUTER_BASE_URL", crate::jev::DEFAULT_BASE_URL),
            provider: crate::jev::Provider::OpenRouter,
        })
    }
}
