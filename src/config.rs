use std::{env, path::PathBuf, time::Duration};

use anyhow::{Context, Result, bail};

#[derive(Clone, Debug)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub model_repo: String,
    pub revision: String,
    pub device: String,
    pub dtype: String,
    pub threads: usize,
    pub preprocess_threads: usize,
    pub max_concurrent: usize,
    pub max_pending_bytes: usize,
    pub head_cache_bytes: u64,
    pub state_cache_bytes: u64,
    pub max_batch_rows: usize,
    pub max_batch_tokens: usize,
    pub max_attention_cells: usize,
    pub max_token_budget: usize,
    pub batch_wait: Duration,
    pub target_batch_ms: u64,
    pub cache_entries: usize,
    pub cache_ttl: Duration,
    pub body_timeout: Duration,
    pub request_timeout: Duration,
    pub strict: bool,
    #[cfg(feature = "cuda")]
    pub gpu_memory_mb: usize,
    #[cfg(feature = "cuda")]
    pub gpu_device: usize,
    #[cfg(feature = "cuda")]
    pub gpu_tf32: bool,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let device = text("LAYA_DEVICE", "cpu");
        if !matches!(device.as_str(), "cpu" | "cuda") {
            bail!("LAYA_DEVICE must be cpu or cuda");
        }
        let dtype = text("LAYA_DTYPE", if device == "cuda" { "fp16" } else { "fp32" });
        if !matches!(dtype.as_str(), "fp32" | "fp16") || (device == "cpu" && dtype == "fp16") {
            bail!("LAYA_DTYPE must be fp32 on CPU; CUDA supports fp32 or fp16");
        }
        let cores = std::thread::available_parallelism().map_or(4, usize::from);
        let gpu = device == "cuda";
        let cfg = Self {
            host: text("LAYA_HOST", "0.0.0.0"),
            port: number("LAYA_PORT", 8000, 1, 65535)? as u16,
            api_key: env::var("LAYA_API_KEY").ok().filter(|s| !s.is_empty()),
            model_dir: env::var_os("LAYA_MODEL_DIR")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            model_repo: text("LAYA_MODEL_REPO", "onnx-community/laya-multilingual-ONNX"),
            revision: text("LAYA_REVISION", "main"),
            device,
            dtype,
            // On GPU, ORT CPU threads only handle a few host-side ops; more would just spin.
            threads: number(
                "LAYA_THREADS",
                if gpu {
                    2
                } else {
                    cores.saturating_sub(3).max(1)
                },
                1,
                1024,
            )?,
            preprocess_threads: number("LAYA_PREPROCESS_THREADS", 2, 1, 64)?,
            max_concurrent: number("LAYA_MAX_CONCURRENT", 64, 1, 4096)?,
            // Covers bodies and compact i64 state/head token storage, not expanded rows.
            max_pending_bytes: number(
                "LAYA_MAX_PENDING_BYTES",
                64 * 1024 * 1024,
                1024 * 1024,
                1024 * 1024 * 1024,
            )?,
            head_cache_bytes: number(
                "LAYA_HEAD_CACHE_BYTES",
                8 * 1024 * 1024,
                1,
                1024 * 1024 * 1024,
            )? as u64,
            // GPUs are fastest with large batches; CPUs gain little past a few rows.
            state_cache_bytes: number("LAYA_STATE_CACHE_BYTES", 1_048_576, 0, 67_108_864)? as u64,
            max_batch_rows: number("LAYA_MAX_BATCH_ROWS", if gpu { 128 } else { 64 }, 1, 256)?,
            max_batch_tokens: number(
                "LAYA_MAX_BATCH_TOKENS",
                if gpu { 65_536 } else { 16_384 },
                1024,
                1_048_576,
            )?,
            max_attention_cells: number(
                "LAYA_MAX_ATTENTION_CELLS",
                if gpu { 33_554_432 } else { 4_194_304 },
                1024,
                1_073_741_824,
            )?,
            max_token_budget: number("LAYA_MAX_TOKEN_BUDGET", 1024, 8, 8192)?,
            batch_wait: Duration::from_millis(number("LAYA_BATCH_WAIT_MS", 3, 0, 100)? as u64),
            // One model run should not hold the device longer than this.
            target_batch_ms: number(
                "LAYA_TARGET_BATCH_MS",
                if gpu { 150 } else { 400 },
                10,
                60_000,
            )? as u64,
            cache_entries: number("LAYA_CACHE_ENTRIES", 4096, 0, 1_000_000)?,
            cache_ttl: Duration::from_secs(number("LAYA_CACHE_TTL_SECONDS", 30, 0, 86_400)? as u64),
            body_timeout: Duration::from_millis(number(
                "LAYA_BODY_READ_TIMEOUT_MS",
                10_000,
                1,
                300_000,
            )? as u64),
            request_timeout: Duration::from_millis(number(
                "LAYA_REQUEST_TIMEOUT_MS",
                60_000,
                1,
                3_600_000,
            )? as u64),
            strict: boolean("LAYA_JEV_STRICT", false)?,
            #[cfg(feature = "cuda")]
            gpu_memory_mb: number("LAYA_GPU_MEMORY_MB", 6144, 128, 1_048_576)?,
            #[cfg(feature = "cuda")]
            gpu_device: number("LAYA_GPU_DEVICE", 0, 0, 64)?,
            #[cfg(feature = "cuda")]
            gpu_tf32: boolean("LAYA_GPU_TF32", true)?,
        };
        if cfg.max_batch_tokens < cfg.max_token_budget {
            bail!("LAYA_MAX_BATCH_TOKENS must cover one LAYA_MAX_TOKEN_BUDGET row");
        }
        if cfg.max_attention_cells < cfg.max_token_budget * cfg.max_token_budget {
            bail!("LAYA_MAX_ATTENTION_CELLS must cover one LAYA_MAX_TOKEN_BUDGET squared row");
        }
        Ok(cfg)
    }
}

fn text(name: &str, default: &str) -> String {
    env::var(name)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default.into())
}

fn number(name: &str, default: usize, min: usize, max: usize) -> Result<usize> {
    let raw = text(name, &default.to_string());
    let n = raw
        .parse::<usize>()
        .with_context(|| format!("{name} must be an integer"))?;
    if !(min..=max).contains(&n) {
        bail!("{name} must be in [{min}, {max}]");
    }
    Ok(n)
}

fn boolean(name: &str, default: bool) -> Result<bool> {
    match text(name, if default { "1" } else { "0" })
        .trim()
        .to_lowercase()
        .as_str()
    {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("{name} must be a boolean"),
    }
}
