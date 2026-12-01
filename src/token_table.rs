//! Compact the pinned FP16 vocabulary lookup without copying the external table.
use anyhow::{Context, Result, anyhow, ensure};
use half::f16;
use memmap2::{Mmap, MmapOptions};
use onnx_protobuf::{GraphProto, Message, ModelProto};
use std::{
    collections::{HashMap, hash_map::Entry},
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

pub const WIDTH: usize = 768;
const VOCAB: usize = 256_000;
const BYTES: usize = VOCAB * WIDTH * 2;
pub const INPUT: &str = "laya_compact_token_rows_v1";
const WEIGHT: &str = "model.encoder.embeddings.tok_embeddings.weight";

/// Only rewrite the known exporter. Another checkpoint (including a future HF
/// revision) still runs through its original graph, with its original inputs.
pub fn supported(source: &Path) -> Result<bool> {
    if source.metadata()?.len() != 3_572_287 {
        return Ok(false);
    }
    let hash = ring::digest::digest(&ring::digest::SHA256, &std::fs::read(source)?);
    let hex: String = hash.as_ref().iter().map(|b| format!("{b:02x}")).collect();
    Ok(hex == "81f641e21289ddb2cd8ac774c1cddebfdb0fa7e4b183e49ad476d2faee46d98a")
}

pub fn prepare(source: &Path) -> Result<PathBuf> {
    let dir = source.parent().context("ONNX directory")?;
    let meta = source.metadata()?;
    let modified = meta.modified()?.duration_since(UNIX_EPOCH)?.as_nanos();
    let result = dir.join(format!(
        "model_fp16.compact-v1-{}-{modified}.onnx",
        meta.len()
    ));
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("model_fp16.compact-v1.lock"))?;
    lock.lock()?;
    if result.is_file() {
        return Ok(result);
    }
    let mut model = ModelProto::parse_from_reader(&mut BufReader::new(File::open(source)?))
        .context("parse ONNX")?;
    detach(model.graph.as_mut().context("missing graph")?)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    {
        let mut writer = BufWriter::new(tmp.as_file_mut());
        model.write_to_writer(&mut writer)?;
        writer.flush()?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist(&result)?;
    Ok(result)
}

fn detach(g: &mut GraphProto) -> Result<()> {
    ensure!(
        !g.input.iter().any(|v| v.name == INPUT) && !g.initializer.iter().any(|v| v.name == INPUT),
        "compact input name collision"
    );
    let mut count = 0;
    for n in &mut g.node {
        if n.input.iter().any(|s| s == WEIGHT) {
            ensure!(
                n.domain.is_empty()
                    && n.op_type == "Gather"
                    && n.input == [WEIGHT, "input_ids"]
                    && n.attribute.iter().all(|a| a.name == "axis" && a.i == 0),
                "unsupported token lookup"
            );
            n.input[0] = INPUT.into();
            count += 1;
        } else if n.input.iter().any(|s| s == "input_ids") {
            ensure!(
                n.domain.is_empty() && n.op_type == "Shape",
                "absolute token IDs have another consumer"
            );
        }
    }
    ensure!(count == 1, "expected exactly one token lookup");
    let indexes: Vec<_> = g
        .initializer
        .iter()
        .enumerate()
        .filter(|(_, t)| t.name == WEIGHT)
        .map(|(i, _)| i)
        .collect();
    ensure!(indexes.len() == 1, "expected one token initializer");
    let weight = g.initializer.remove(indexes[0]);
    ensure!(
        weight.data_type == 10
            && weight.dims == [VOCAB as i64, WIDTH as i64]
            && weight.raw_data.is_empty(),
        "unsupported token table"
    );
    let attr = |key: &str| -> Result<&str> {
        let values: Vec<_> = weight
            .external_data
            .iter()
            .filter(|v| v.key == key)
            .collect();
        ensure!(values.len() == 1, "missing or duplicate external {key}");
        Ok(&values[0].value)
    };
    ensure!(
        attr("location")? == "model_fp16.onnx_data"
            && attr("offset")? == "0"
            && attr("length")? == BYTES.to_string(),
        "unsupported external token table location"
    );
    let mut input = g
        .input
        .iter()
        .find(|v| v.name == "input_ids")
        .context("missing input_ids")?
        .clone();
    input.name = INPUT.into();
    let ty = input
        .type_
        .as_mut()
        .context("missing input type")?
        .mut_tensor_type();
    ensure!(ty.elem_type == 7, "unexpected input_ids type");
    ty.elem_type = 10;
    let dims = &mut ty.shape.as_mut().context("missing input shape")?.dim;
    ensure!(dims.len() == 2, "unexpected input_ids rank");
    dims[0].set_dim_param("laya_unique_tokens".into());
    dims[1].set_dim_value(WIDTH as i64);
    g.input.push(input);
    g.value_info.retain(|v| v.name != WEIGHT);
    Ok(())
}

pub struct TokenTable {
    mapping: Mmap,
    staging: Vec<f16>,
    indices: HashMap<i64, i64>,
}
impl TokenTable {
    pub fn open(source: &Path) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "ONNX weights require little endian"
        );
        let file = File::open(source.with_file_name("model_fp16.onnx_data"))?;
        ensure!(
            file.metadata()?.len() >= BYTES as u64,
            "truncated external weights"
        );
        // The checkpoint external data must remain immutable for the lifetime of the engine.
        let mapping = unsafe { MmapOptions::new().len(BYTES).map(&file) }?;
        #[cfg(target_os = "linux")]
        mapping.advise(memmap2::Advice::Random)?;
        Ok(Self {
            mapping,
            staging: Vec::new(),
            indices: HashMap::new(),
        })
    }
    pub fn gather(&mut self, ids: &mut [i64]) -> Result<&[f16]> {
        let all: &[f16] = bytemuck::try_cast_slice(&self.mapping)
            .map_err(|_| anyhow!("unaligned token table"))?;
        self.indices.clear();
        self.staging.clear();
        for id in ids {
            let original = usize::try_from(*id).context("negative token ID")?;
            ensure!(original < VOCAB, "token ID outside vocabulary");
            *id = match self.indices.entry(*id) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let index = (self.staging.len() / WIDTH) as i64;
                    self.staging
                        .extend_from_slice(&all[original * WIDTH..(original + 1) * WIDTH]);
                    *e.insert(index)
                }
            };
        }
        Ok(&self.staging)
    }
    pub fn trim(&mut self) {
        if self.staging.capacity() * size_of::<f16>() > 512 * 1024 {
            self.staging = Vec::new();
            self.indices = HashMap::new();
            #[cfg(target_os = "linux")]
            // SAFETY: immutable weights, read-only mapping with exclusive Rust access here.
            if let Err(error) = unsafe {
                self.mapping
                    .unchecked_advise(memmap2::UncheckedAdvice::DontNeed)
            } {
                tracing::debug!(%error,"could not release vocabulary mapping pages");
            }
            crate::host_memory::trim();
        }
    }
}
