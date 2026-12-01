use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use hf_hub::{Repo, RepoType, api::sync::ApiBuilder};
use ort::{
    session::{RunOptions, Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};
use serde::Deserialize;

use crate::{
    config::Config,
    encoding::EncodedRow,
    protocol::{Kind, temp_bucket},
    scheduler::Speed,
};

#[derive(Debug, Deserialize)]
struct ModelConfig {
    laya: Calibration,
}
#[derive(Debug, Deserialize)]
pub struct Calibration {
    pub max_len: usize,
    pub head_max_len: usize,
    pub temperature: [f64; 3],
    #[serde(default)]
    pub temperature_by_options: std::collections::HashMap<String, f64>,
}
impl Calibration {
    pub fn temperature(&self, kind: Kind, k: usize) -> f64 {
        let t = self
            .temperature_by_options
            .get(&temp_bucket(kind, k))
            .copied()
            .unwrap_or(self.temperature[kind.index()]);
        if t.is_finite() {
            t.clamp(0.5, 5.0)
        } else {
            1.0
        }
    }
}

pub fn artifacts(cfg: &Config) -> Result<PathBuf> {
    if let Some(dir) = &cfg.model_dir {
        return Ok(dir.clone());
    }
    let mut builder = ApiBuilder::from_env().with_progress(true);
    if let Ok(cache) = std::env::var("HF_HUB_CACHE") {
        builder = builder.with_cache_dir(cache.into());
    }
    let api = builder.build()?;
    let branch = api.repo(Repo::with_revision(
        cfg.model_repo.clone(),
        RepoType::Model,
        cfg.revision.clone(),
    ));
    // Resolve a moving branch once. All companion files must come from the SAME
    // snapshot even if the Hub branch advances while large weights download.
    let revision = branch.info()?.sha;
    let repo = api.repo(Repo::with_revision(
        cfg.model_repo.clone(),
        RepoType::Model,
        revision,
    ));
    let stem = if cfg.dtype == "fp16" {
        "model_fp16"
    } else {
        "model"
    };
    let config = repo.get("config.json")?;
    for file in [
        "tokenizer.json".into(),
        "tokenizer_config.json".into(),
        format!("onnx/{stem}.onnx"),
        format!("onnx/{stem}.onnx_data"),
    ] {
        tracing::info!(
            file,
            "fetching model artifact (cached on subsequent starts)"
        );
        repo.get(&file)?;
    }
    let snapshot = config.parent().context("model cache directory")?;
    // HF snapshots use symlinks to blobs on Linux. Recent ORT external-data
    // validation can reject those paths. Present real hardlinks (copy fallback)
    // without duplicating large weights when cache and runtime share a volume.
    let name = snapshot
        .file_name()
        .context("snapshot name")?
        .to_string_lossy();
    let runtime = snapshot
        .parent()
        .context("snapshot parent")?
        .join(format!("{name}-laya-runtime"));
    for file in [
        "config.json".into(),
        "tokenizer.json".into(),
        "tokenizer_config.json".into(),
        format!("onnx/{stem}.onnx"),
        format!("onnx/{stem}.onnx_data"),
    ] {
        let dest = runtime.join(&file);
        std::fs::create_dir_all(dest.parent().context("artifact parent")?)?;
        if !dest.exists() {
            let source = snapshot.join(&file).canonicalize()?;
            if let Err(error) = std::fs::hard_link(&source, &dest)
                && error.kind() != std::io::ErrorKind::AlreadyExists
            {
                // Publish a complete copy atomically, never a partial companion file.
                let temporary = dest.with_extension(format!("partial-{}", std::process::id()));
                std::fs::copy(&source, &temporary)?;
                std::fs::rename(&temporary, &dest)?;
            }
        }
    }
    Ok(runtime)
}

pub fn calibration(dir: &std::path::Path) -> Result<Calibration> {
    let c: ModelConfig = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    if c.laya.max_len == 0 || c.laya.head_max_len == 0 {
        bail!("invalid model token budgets");
    }
    Ok(c.laya)
}

/// Input buffers reused across batches, so steady traffic does not allocate per batch.
#[derive(Default)]
struct Buffers {
    ids: Vec<i64>,
    att: Vec<i64>,
    pos: Vec<i64>,
    mask: Vec<bool>,
    qtype: Vec<i64>,
}

pub struct Engine {
    session: Session,
    pub pad_id: i64,
    buffers: Buffers,
    shrink: Option<RunOptions>,
    token_table: Option<crate::token_table::TokenTable>,
    /// Pad sequence length up to a multiple of this. On GPU, a few fixed shapes let
    /// cuDNN/cuBLAS reuse tuned kernels instead of selecting new ones for every length.
    align: usize,
}
impl Engine {
    pub fn load(cfg: &Config, dir: &std::path::Path, pad_id: i64) -> Result<Self> {
        let env = ort::init().with_name("laya-servers").build()?;
        let mut builder = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(ort::Error::<()>::from)?
            .with_intra_threads(cfg.threads)
            .map_err(ort::Error::<()>::from)?
            .with_inter_threads(1)
            .map_err(ort::Error::<()>::from)?
            .with_parallel_execution(false)
            .map_err(ort::Error::<()>::from)?
            // Shapes change every batch, so static memory plans would only waste RAM.
            .with_memory_pattern(false)
            .map_err(ort::Error::<()>::from)?;
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut shrink = None;
        if cfg.device == "cuda" {
            #[cfg(feature = "cuda")]
            {
                builder = builder
                    // Weights go straight to the device instead of through the growing arena.
                    .with_device_allocated_initializers()
                    .map_err(ort::Error::<()>::from)?
                    .with_execution_providers([ort::ep::CUDA::default()
                        .with_device_id(cfg.gpu_device as i32)
                        .with_memory_limit(cfg.gpu_memory_mb * 1024 * 1024)
                        .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                        // TF32 tensor cores for fp32 matmuls on Ampere+; no effect on fp16.
                        .with_tf32(cfg.gpu_tf32)
                        // Faster fused attention/LayerNorm kernels for this transformer.
                        .with_skip_layer_norm_strict_mode(false)
                        .with_attention_backend(ort::ep::cuda::AttentionBackend::all())
                        .build()
                        .error_on_failure()])
                    .map_err(ort::Error::<()>::from)?;
                // Release activation memory back to the driver when traffic stops.
                let mut options = RunOptions::new()?;
                options.set(
                    "memory.enable_memory_arena_shrinkage",
                    format!("gpu:{}", cfg.gpu_device),
                )?;
                shrink = Some(options);
            }
            #[cfg(not(feature = "cuda"))]
            bail!("LAYA_DEVICE=cuda requires a binary built with --features cuda");
        } else {
            // A CPU arena never returns memory; plain allocations let RAM drop after a burst.
            builder = builder
                .with_execution_providers([ort::ep::CPU::default()
                    .with_arena_allocator(false)
                    .build()])
                .map_err(ort::Error::<()>::from)?;
        }
        let stem = if cfg.dtype == "fp16" {
            "model_fp16"
        } else {
            "model"
        };
        let source = dir.join("onnx").join(format!("{stem}.onnx"));
        let compact = cfg.device == "cuda"
            && cfg.dtype == "fp16"
            && cfg.model_repo == "onnx-community/laya-multilingual-ONNX"
            && crate::token_table::supported(&source)?;
        let (graph, token_table) = if compact {
            (
                crate::token_table::prepare(&source)?,
                Some(crate::token_table::TokenTable::open(&source)?),
            )
        } else {
            (source, None)
        };
        let session = builder.commit_from_file(graph)?;
        let expected = [
            "input_ids",
            "attention_mask",
            "marker_pos",
            "marker_mask",
            "qtype",
        ];
        if session.inputs().len() != expected.len() + usize::from(compact)
            || (compact
                && !session
                    .inputs()
                    .iter()
                    .any(|o| o.name() == crate::token_table::INPUT))
            || expected
                .iter()
                .any(|n| !session.inputs().iter().any(|o| o.name() == *n))
        {
            bail!("model does not have the five expected Laya inputs");
        }
        for name in ["logits", "act_logits"] {
            if !session.outputs().iter().any(|o| o.name() == name) {
                bail!("model missing output {name}");
            }
        }
        Ok(Self {
            session,
            pad_id,
            buffers: Buffers::default(),
            shrink,
            token_table,
            align: if cfg.device == "cuda" { 64 } else { 1 },
        })
    }

    /// Padded sequence length actually sent to the model.
    pub fn padded(&self, length: usize) -> usize {
        length.div_ceil(self.align) * self.align
    }

    /// Time a small and a larger run of the same row so the scheduler can size batches
    /// for this device. Fits `ms = overhead + units × ms_per_unit`.
    pub fn calibrate(&mut self, row: &EncodedRow, large: usize) -> Result<Speed> {
        let width = self.padded(row.ids.len());
        let mut time = |n: usize| -> Result<f64> {
            let rows: Vec<EncodedRow> = (0..n).map(|_| row.clone()).collect();
            self.infer(&rows, false)?;
            let mut best = f64::INFINITY;
            for _ in 0..2 {
                let started = std::time::Instant::now();
                self.infer(&rows, false)?;
                best = best.min(started.elapsed().as_secs_f64() * 1000.0);
            }
            Ok(best)
        };
        let small = time(1)?;
        let big = time(large.max(2))?;
        let unit = crate::scheduler::cost_units(1, width);
        let ms_per_unit = ((big - small) / (unit * (large.max(2) - 1) as f64)).max(1e-6);
        Ok(Speed {
            overhead_ms: (small - unit * ms_per_unit).max(0.0),
            ms_per_unit,
        })
    }

    /// Run the largest batch the limits allow once at startup, so a too-small
    /// `LAYA_GPU_MEMORY_MB` fails at boot instead of on the first busy minute.
    pub fn check_largest(&mut self, row: &EncodedRow, rows: usize) -> Result<()> {
        let rows: Vec<EncodedRow> = (0..rows).map(|_| row.clone()).collect();
        self.infer(&rows, true).map(|_| ())
    }

    /// `release_memory` returns device-arena memory after this run (used when idle).
    pub fn infer(
        &mut self,
        rows: &[EncodedRow],
        release_memory: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let b = rows.len();
        // Extra padding is masked out by attention_mask, so results do not change.
        let s = self.padded(rows.iter().map(|r| r.ids.len()).max().unwrap());
        // Exported action head uses TopK(2), including single-option questions.
        let k = rows.iter().map(|r| r.markers.len()).max().unwrap().max(2);
        let buf = &mut self.buffers;
        buf.ids.clear();
        buf.ids.resize(b * s, self.pad_id);
        buf.att.clear();
        buf.att.resize(b * s, 0);
        buf.pos.clear();
        buf.pos.resize(b * k, 0);
        buf.mask.clear();
        buf.mask.resize(b * k, false);
        buf.qtype.clear();
        for (i, row) in rows.iter().enumerate() {
            buf.ids[i * s..i * s + row.ids.len()].copy_from_slice(&row.ids);
            buf.att[i * s..i * s + row.ids.len()].fill(1);
            buf.pos[i * k..i * k + row.markers.len()].copy_from_slice(&row.markers);
            buf.mask[i * k..i * k + row.markers.len()].fill(true);
            buf.qtype.push(row.qtype);
        }
        let compact_rows = match self.token_table.as_mut() {
            Some(table) => Some(table.gather(&mut buf.ids)?),
            None => None,
        };
        let mut inputs = ort::inputs![
            "input_ids"=>TensorRef::from_array_view(([b,s],&buf.ids[..]))?,
            "attention_mask"=>TensorRef::from_array_view(([b,s],&buf.att[..]))?,
            "marker_pos"=>TensorRef::from_array_view(([b,k],&buf.pos[..]))?,
            "marker_mask"=>TensorRef::from_array_view(([b,k],&buf.mask[..]))?,
            "qtype"=>TensorRef::from_array_view(([b],&buf.qtype[..]))?,
        ];
        if let Some(compact_rows) = compact_rows {
            inputs.push((
                crate::token_table::INPUT.into(),
                TensorRef::from_array_view((
                    [
                        compact_rows.len() / crate::token_table::WIDTH,
                        crate::token_table::WIDTH,
                    ],
                    compact_rows,
                ))?
                .into(),
            ));
        }
        let out = match self.shrink.as_ref().filter(|_| release_memory) {
            Some(options) => self.session.run_with_options(inputs, options)?,
            None => self.session.run(inputs)?,
        };
        if release_memory && let Some(table) = self.token_table.as_mut() {
            table.trim();
        }
        let (ls, logits) = out["logits"].try_extract_tensor::<f32>()?;
        let (acs, acts) = out["act_logits"].try_extract_tensor::<f32>()?;
        if ls[..] != [b as i64, k as i64] || acs[..] != [b as i64, 2] {
            bail!("unexpected Laya output dimensions");
        }
        Ok(rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                (
                    logits[i * k..i * k + row.markers.len()].to_vec(),
                    acts[i * 2..i * 2 + 2].to_vec(),
                )
            })
            .collect())
    }
}
