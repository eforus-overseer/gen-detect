use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use jev_gen_detect::config::{Mode, ModesFile, Settings};
use jev_gen_detect::detector::Detector;
use jev_gen_detect::image_prep;
use jev_gen_detect::jev::JevClient;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "jev-gen-detect",
    version,
    about = "AI-generated image detection with TypeSafe Jev Image + Jev Box"
)]
struct Cli {
    /// Directory holding modes.toml and datasets.toml
    #[arg(long, global = true, default_value = "config")]
    config_dir: PathBuf,
    /// Where `fetch` stores dataset samples
    #[arg(long, global = true, default_value = "data")]
    data_dir: PathBuf,
    /// Where `eval` stores runs
    #[arg(long, global = true, default_value = "runs")]
    runs_dir: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Classify one image and print the detection as JSON
    Detect {
        image: PathBuf,
        #[arg(long, value_enum, default_value = "1")]
        mode: Mode,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Detect { image, mode } => {
            let detector = build_detector(&cli.config_dir)?;
            let bytes =
                std::fs::read(&image).with_context(|| format!("read {}", image.display()))?;
            let prepared = image_prep::prepare(&bytes)?;
            let (detection, _raw) = detector.detect(&prepared, mode).await?;
            println!("{}", serde_json::to_string_pretty(&detection)?);
        }
    }
    Ok(())
}

fn build_detector(config_dir: &Path) -> Result<Detector> {
    let settings = Settings::from_env()?;
    let modes = ModesFile::load(&config_dir.join("modes.toml"))?;
    Ok(Detector::new(
        JevClient::new(settings.base_url, settings.api_key, settings.model),
        modes,
    ))
}
