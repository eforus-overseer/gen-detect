use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use gen_detect::config::{Mode, ModesFile, Settings};
use gen_detect::datasets::DatasetsFile;
use gen_detect::detector::Detector;
use gen_detect::eval::{self, EvalArgs};
use gen_detect::fetch::{self, FetchParams};
use gen_detect::image_prep;
use gen_detect::jev::{self, JevClient};
use gen_detect::provenance::{self, ProvenanceRules};
use gen_detect::report;
use gen_detect::server;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "gen-detect",
    version,
    about = "AI-generated image detection with decision models (Jev, Perplexity Decider, Cloudflare Clef, Gemini Decision 1 and 2, Liquid D1 Ultra, Microsoft Decision 1.1)"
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
        /// Override the model id (e.g. perplexity/pplx-decider-v1.2 for a comparison)
        #[arg(long)]
        model: Option<String>,
        /// Skip the Jev Box question (required for non-Jev decision models, which don't support box)
        #[arg(long)]
        no_box: bool,
    },
    /// Download a dataset sample from Hugging Face into --data-dir
    Fetch {
        #[arg(long)]
        dataset: String,
        /// Images per stratum (e.g. per generator)
        #[arg(long, default_value_t = 50)]
        per_class: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        /// Probability of keeping an eligible row (spreads the sample across each shard)
        #[arg(long, default_value_t = 0.25)]
        keep_prob: f64,
        /// Override the dataset's max_shards from datasets.toml
        #[arg(long)]
        max_shards: Option<usize>,
        #[arg(long)]
        overwrite: bool,
    },
    /// Run the detector over a fetched dataset sample (resumable)
    Eval {
        #[arg(long)]
        dataset: String,
        #[arg(long, value_enum, default_value = "1")]
        mode: Mode,
        /// Only process the first N pending rows (cheap smoke test)
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 8)]
        concurrency: usize,
        /// Resume or extend an existing run
        #[arg(long)]
        run_id: Option<String>,
        /// Move existing results aside and start the run over
        #[arg(long)]
        overwrite: bool,
        /// Override the model id (e.g. perplexity/pplx-decider-v1.2)
        #[arg(long)]
        model: Option<String>,
        /// Skip the Box question (non-Jev decision models reject it)
        #[arg(long)]
        no_box: bool,
        /// Offer only these choice options, comma-separated (closed set, e.g. the classes the
        /// dataset contains). Default: every option in modes.toml.
        #[arg(long, value_delimiter = ',')]
        options: Vec<String>,
        /// Offer the options in a random order per image, from this seed and the image id
        /// (option-order permutation test). Default: modes.toml order.
        #[arg(long)]
        shuffle_options: Option<u64>,
    },
    /// Re-render report.md / report.json for a run (no API calls)
    Report {
        #[arg(long)]
        run_id: String,
    },
    /// Offline: how often file metadata names the generator on a fetched dataset, and whether it
    /// agrees with the dataset's labels (the UI's "Check file metadata first" step). No API calls.
    InspectMeta {
        #[arg(long)]
        dataset: String,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Local web UI on 127.0.0.1 (opens your browser automatically)
    Serve {
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Don't auto-open the browser on startup
        #[arg(long)]
        no_open: bool,
        /// Comma-separated extra models for the dropdown (default: every non-Jev model we support)
        #[arg(
            long,
            default_value = "perplexity/pplx-decider-v1.2,cloudflare/clef,google/gemini-decision-2,google/gemini-decision-1,liquid/d1-ultra,microsoft/microsoft-decision-1.1"
        )]
        compare_model: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Detect {
            image,
            mode,
            model,
            no_box,
        } => {
            let detector = build_detector(&cli.config_dir, model)?;
            let bytes =
                std::fs::read(&image).with_context(|| format!("read {}", image.display()))?;
            let prepared = image_prep::prepare(&bytes)?;
            let (detection, _raw) = detector.detect_opts(&prepared, mode, &[], !no_box).await?;
            println!("{}", serde_json::to_string_pretty(&detection)?);
        }
        Cmd::Fetch {
            dataset,
            per_class,
            seed,
            keep_prob,
            max_shards,
            overwrite,
        } => {
            let ds = DatasetsFile::load(&cli.config_dir.join("datasets.toml"))?;
            let spec = ds.get(&dataset)?;
            let params = FetchParams {
                dataset: dataset.clone(),
                repo: spec.repo.clone(),
                per_class,
                seed,
                keep_prob,
                max_shards: max_shards.unwrap_or(spec.max_shards),
            };
            fetch::fetch(spec, params, &cli.data_dir, overwrite).await?;
        }
        Cmd::Eval {
            dataset,
            mode,
            limit,
            concurrency,
            run_id,
            overwrite,
            model,
            no_box,
            options,
            shuffle_options,
        } => {
            let detector = Arc::new(build_detector(&cli.config_dir, model)?);
            let args = EvalArgs {
                dataset,
                mode,
                limit,
                concurrency,
                run_id,
                overwrite,
                data_dir: cli.data_dir,
                runs_dir: cli.runs_dir,
                no_box,
                options,
                shuffle_seed: shuffle_options,
            };
            let run_dir = eval::run(detector, args).await?;
            println!("{}", std::fs::read_to_string(run_dir.join("report.md"))?);
        }
        Cmd::Report { run_id } => {
            let modes = ModesFile::load(&cli.config_dir.join("modes.toml"))?;
            let run_dir = cli.runs_dir.join(run_id);
            report::write(&run_dir, &modes)?;
            println!("{}", std::fs::read_to_string(run_dir.join("report.md"))?);
        }
        Cmd::InspectMeta { dataset, limit } => {
            let rules = load_provenance(&cli.config_dir)?;
            let dir = cli.data_dir.join(&dataset);
            print!("{}", provenance::coverage_report(&dir, &rules, limit)?);
        }
        Cmd::Serve {
            port,
            no_open,
            compare_model,
        } => {
            // Default: Jev (with Box). Optional comparison model in the UI dropdown (choice only).
            let mut models = vec![server::ModelChoice {
                label: "TypeSafe Jev".into(),
                supports_box: true,
                detector: Arc::new(build_detector(&cli.config_dir, None)?),
            }];
            for spec in compare_model
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let label = match spec {
                    s if s.starts_with("perplexity/") => "Perplexity Decider",
                    s if s.starts_with("cloudflare/") => "Cloudflare Clef",
                    s if s.starts_with("google/gemini-decision-2") => "Gemini Decision 2",
                    s if s.starts_with("google/gemini-decision-1") => "Gemini Decision 1",
                    s if s.starts_with("liquid/") => "Liquid D1 Ultra",
                    s if s.starts_with("microsoft/") => "Microsoft Decision 1.1",
                    s if jev::is_openai_direct_model(s) => "OpenAI GPT-6 Luna (direct)",
                    s => s.split('/').next_back().unwrap_or(s),
                };
                models.push(server::ModelChoice {
                    label: label.into(),
                    supports_box: false,
                    detector: Arc::new(build_detector(&cli.config_dir, Some(spec.to_string()))?),
                });
            }
            if Settings::openai_key_present()
                && !compare_model
                    .split(',')
                    .any(|s| jev::is_openai_direct_model(s.trim()))
            {
                models.push(server::ModelChoice {
                    label: "OpenAI GPT-6 Luna (direct)".into(),
                    supports_box: false,
                    detector: Arc::new(build_detector(
                        &cli.config_dir,
                        Some(jev::OPENAI_MODEL.to_string()),
                    )?),
                });
            }
            let provenance = Arc::new(load_provenance(&cli.config_dir)?);
            server::serve(server::AppState { models, provenance }, port, !no_open).await?;
        }
    }
    Ok(())
}

/// `config/provenance.toml` (+ the bundled C2PA trust list), validated against the Mode 2 options.
fn load_provenance(config_dir: &Path) -> Result<ProvenanceRules> {
    let modes = ModesFile::load(&config_dir.join("modes.toml"))?;
    ProvenanceRules::load_config(config_dir, &modes.get(Mode::Generator).option_names())
}

fn build_detector(config_dir: &Path, model_override: Option<String>) -> Result<Detector> {
    let settings = Settings::from_env_for(model_override)?;
    let modes = ModesFile::load(&config_dir.join("modes.toml"))?;
    let client = if settings.provider == jev::Provider::OpenAi {
        JevClient::new_openai(settings.base_url, settings.api_key)
    } else {
        JevClient::new(settings.base_url, settings.api_key, settings.model)
    };
    Ok(Detector::new(client, modes))
}
