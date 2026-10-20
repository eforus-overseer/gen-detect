use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Mode 1: generated vs authentic
    #[value(name = "1")]
    Binary,
    /// Mode 2: generator attribution
    #[value(name = "2")]
    Generator,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "1" | "binary" => Some(Mode::Binary),
            "2" | "generator" => Some(Mode::Generator),
            _ => None,
        }
    }

    pub fn number(self) -> u8 {
        match self {
            Mode::Binary => 1,
            Mode::Generator => 2,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModeOption {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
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
pub struct ModesFile {
    pub state_caption: String,
    pub box_instructions: String,
    pub mode1: ModeConfig,
    pub mode2: ModeConfig,
}

impl ModesFile {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let m: ModesFile = toml::from_str(text)?;
        for (label, mode) in [("mode1", &m.mode1), ("mode2", &m.mode2)] {
            if mode.options.is_empty() {
                bail!("{label} has no options");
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
        }
    }
}

/// Runtime settings from the environment (`.env` is loaded by main).
#[derive(Debug, Clone)]
pub struct Settings {
    pub api_key: String,
    pub model: String,
    pub base_url: String,
}

impl Settings {
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
            .context("OPENROUTER_API_KEY is not set (copy .env.example to .env and fill it in)")?;
        let env_or = |k: &str, d: &str| {
            std::env::var(k)
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| d.to_string())
        };
        Ok(Settings {
            api_key,
            model: env_or("JEV_MODEL", crate::jev::DEFAULT_MODEL),
            base_url: env_or("OPENROUTER_BASE_URL", crate::jev::DEFAULT_BASE_URL),
        })
    }
}
