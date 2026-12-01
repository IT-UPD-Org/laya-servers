//! Native Hugging Face tokenization and the original Laya sequential input layout.
use std::{collections::HashSet, path::Path, sync::Arc};

use anyhow::{Result, anyhow, bail};
use moka::sync::Cache;
use ring::digest::{SHA256, digest};
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::protocol::{Question, render_text};
use crate::state_tokens::{StateCache, StateTokens, TOKENIZER_SHA256};

pub struct Encoder {
    tok: Tokenizer,
    states: StateCache,
    bos: i64,
    sep: i64,
    mask: i64,
    pad: i64,
    mask_text: String,
    heads: Cache<String, Arc<Head>>,
}

#[derive(Debug)]
struct Head {
    ids: Vec<i64>,
    markers: Vec<i64>,
    qtype: i64,
    distinct: usize,
    per_option: Option<usize>,
}

impl Encoder {
    pub fn load(
        model_dir: &Path,
        cache_bytes: u64,
        state_cache_bytes: u64,
        ttl: std::time::Duration,
    ) -> Result<Self> {
        let bytes = std::fs::read(model_dir.join("tokenizer.json"))?;
        let sha: String = digest(&SHA256, &bytes)
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let mut tok = Tokenizer::from_bytes(&bytes).map_err(|e| anyhow!(e))?;
        drop(bytes);
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!(e))?;
        let cfg: Value =
            serde_json::from_slice(&std::fs::read(model_dir.join("tokenizer_config.json"))?)?;
        let special = |key: &str| -> Result<(String, i64)> {
            let text = cfg[key]
                .as_str()
                .ok_or_else(|| anyhow!("missing tokenizer {key}"))?
                .to_owned();
            let id = tok
                .token_to_id(&text)
                .ok_or_else(|| anyhow!("tokenizer missing {text}"))?;
            Ok((text, i64::from(id)))
        };
        // The encoder config's cls_token_id is NOT the tokenizer's <bos> id.
        let (_, bos) = special("cls_token")?;
        let (_, sep) = special("sep_token")?;
        let (mask_text, mask) = special("mask_token")?;
        let (_, pad) = special("pad_token")?;
        let states = StateCache::new(
            sha == TOKENIZER_SHA256 && mask_text == "<mask>",
            state_cache_bytes,
            ttl,
        )?;
        let heads = Cache::builder()
            .max_capacity(cache_bytes)
            .weigher(|key: &String, head: &Arc<Head>| {
                (key.len() + head.ids.len() * 8 + head.markers.len() * 8 + 128)
                    .min(u32::MAX as usize) as u32
            })
            .build();
        Ok(Self {
            tok,
            states,
            bos,
            sep,
            mask,
            pad,
            mask_text,
            heads,
        })
    }

    pub fn pad_id(&self) -> i64 {
        self.pad
    }

    pub fn state_cache_hits(&self) -> u64 {
        self.states.hits()
    }

    fn head(&self, q: &Question, budget: usize) -> Result<Arc<Head>> {
        let key = serde_json::to_string(&(
            q.kind.as_str(),
            &q.instructions,
            &q.options,
            &q.option_order,
            budget,
        ))?;
        if let Some(head) = self.heads.get(&key) {
            return Ok(head);
        }
        let ins = format!(
            "{} question: {}",
            q.kind.as_str(),
            q.instructions.replace(&self.mask_text, " ")
        );
        let instruction = self
            .tok
            .encode(ins.as_str(), false)
            .map_err(|e| anyhow!(e))?;
        let mut opts = Vec::with_capacity(q.options.len());
        for &i in &q.option_order {
            let text = format!(" {}", q.options[i].replace(&self.mask_text, " "));
            let encoded = self
                .tok
                .encode_fast(text.as_str(), false)
                .map_err(|e| anyhow!(e))?;
            let mut ids = vec![self.mask];
            // No special tokens or stride: the old second tokenizer retained exactly
            // the first 48 ids. One shared vocabulary suffices for both paths.
            ids.extend(encoded.get_ids().iter().take(48).map(|id| i64::from(*id)));
            opts.push(ids);
        }
        let (ids, markers, distinct, per_option) = assemble_head(
            instruction
                .get_ids()
                .iter()
                .map(|id| i64::from(*id))
                .collect(),
            opts,
            budget,
            self.bos,
            self.sep,
        );
        let head = Arc::new(Head {
            ids,
            markers,
            qtype: q.kind.index() as i64,
            distinct,
            per_option,
        });
        self.heads.insert(key, head.clone());
        Ok(head)
    }

    pub fn prepare(
        &self,
        states: &[Value],
        questions: &[Question],
        max_len: usize,
        head_max_len: usize,
    ) -> Result<EncodedRequest> {
        let heads = questions
            .iter()
            .map(|q| self.head(q, head_max_len))
            .collect::<Result<Vec<_>>>()?;
        for (head, q) in heads.iter().zip(questions) {
            if head.markers.iter().any(|p| *p as usize >= max_len) {
                bail!(
                    "question {:?}: not all option markers fit in max_len={max_len}; lower head_max_len or use fewer options",
                    q.id
                );
            }
        }
        let mut encoded_states = Vec::with_capacity(states.len());
        let keep = heads
            .iter()
            .map(|h| max_len.saturating_sub(h.ids.len() + 1))
            .max()
            .unwrap_or(0);
        for state in states {
            let text = render_text(state).replace(&self.mask_text, " ");
            encoded_states.push(
                self.states
                    .encode(&self.tok, &text, keep, state.is_array())?,
            );
        }
        Ok(EncodedRequest {
            states: encoded_states,
            heads,
            max_len,
            sep: self.sep,
        })
    }
}

fn assemble_head(
    mut instruction: Vec<i64>,
    mut opts: Vec<Vec<i64>>,
    budget: usize,
    bos: i64,
    sep: i64,
) -> (Vec<i64>, Vec<i64>, usize, Option<usize>) {
    let mut available = budget as isize - opts.iter().map(Vec::len).sum::<usize>() as isize;
    let per = if available < 16 {
        // Python floors negative division, but max(4, ...) makes it irrelevant here.
        let per = ((budget as isize - 16) / (opts.len().max(1) as isize)).max(4) as usize;
        for ids in &mut opts {
            ids.truncate(per);
        }
        available = budget as isize - opts.iter().map(Vec::len).sum::<usize>() as isize;
        Some(per)
    } else {
        None
    };
    instruction.truncate(available.max(8) as usize);
    let distinct = opts.iter().collect::<HashSet<_>>().len();
    let mut ids = vec![bos];
    ids.extend(instruction);
    ids.push(sep);
    let mut markers = Vec::with_capacity(opts.len());
    for opt in opts {
        markers.push(ids.len() as i64);
        ids.extend(opt);
    }
    ids.push(sep);
    (ids, markers, distinct, per)
}

/// Memory is O(unique state tokens + question heads), not O(states × questions × sequence).
#[derive(Debug)]
pub struct EncodedRequest {
    states: Vec<StateTokens>,
    heads: Vec<Arc<Head>>,
    max_len: usize,
    sep: i64,
}
impl EncodedRequest {
    pub fn len(&self) -> usize {
        self.states.len() * self.heads.len()
    }
    pub fn row_len(&self, index: usize) -> usize {
        let state = &self.states[index / self.heads.len()];
        let head = &self.heads[index % self.heads.len()];
        (head.ids.len()
            + state
                .ids
                .len()
                .min(self.max_len.saturating_sub(head.ids.len() + 1))
            + 1)
        .min(self.max_len)
    }
    pub fn row(&self, index: usize) -> EncodedRow {
        let state = &self.states[index / self.heads.len()];
        let head = &self.heads[index % self.heads.len()];
        let used = state
            .ids
            .len()
            .min(self.max_len.saturating_sub(head.ids.len() + 1));
        let start = if state.left {
            state.ids.len() - used
        } else {
            0
        };
        let mut ids = Vec::with_capacity(self.row_len(index));
        ids.extend(&head.ids);
        ids.extend(
            state.ids[start..start + used]
                .iter()
                .copied()
                .map(i64::from),
        );
        ids.push(self.sep);
        ids.truncate(self.max_len);
        EncodedRow {
            ids,
            markers: head.markers.clone(),
            qtype: head.qtype,
            state_tokens: state.total,
            state_tokens_dropped: state.total - used,
            options_total: head.markers.len(),
            options_distinct: head.distinct,
            tokens_per_option: head.per_option,
        }
    }
}
#[derive(Debug, Clone)]
pub struct EncodedRow {
    pub ids: Vec<i64>,
    pub markers: Vec<i64>,
    pub qtype: i64,
    pub state_tokens: usize,
    pub state_tokens_dropped: usize,
    pub options_total: usize,
    pub options_distinct: usize,
    pub tokens_per_option: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn markers_and_head_budget() {
        let (ids, marks, distinct, per) =
            assemble_head(vec![10; 30], vec![vec![4, 5, 6, 7, 8]; 4], 20, 2, 1);
        assert_eq!(per, Some(4));
        assert_eq!(marks, [10, 14, 18, 22]);
        assert_eq!(distinct, 1);
        assert_eq!(ids[0], 2);
        assert_eq!(ids.last(), Some(&1));
    }
    #[test]
    fn compact_state_truncation() {
        let head = Arc::new(Head {
            ids: vec![2, 10, 1, 4, 5, 4, 6, 1],
            markers: vec![3, 5],
            qtype: 2,
            distinct: 2,
            per_option: None,
        });
        let r = EncodedRequest {
            states: vec![StateTokens {
                ids: vec![20, 21, 22, 23, 24],
                total: 5,
                left: true,
            }],
            heads: vec![head],
            max_len: 11,
            sep: 1,
        };
        assert_eq!(r.row(0).ids, [2, 10, 1, 4, 5, 4, 6, 1, 23, 24, 1]);
        assert_eq!(r.row(0).state_tokens_dropped, 3);
        assert_eq!(r.row_len(0), 11);
    }
}
