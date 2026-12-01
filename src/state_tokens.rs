//! CPU-only reuse of unchanged portions of a decision state. The pinned BPE
//! matches newline runs as AddedTokens *before* normalization or pretokenization.
//! Thus an entire non-newline run, or an entire newline run, encodes independently.
//! Never cut inside a run. Unknown tokenizers always use their canonical full encode.
use std::{
    collections::VecDeque,
    mem::size_of_val,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use anyhow::{Result, anyhow};
use moka::sync::Cache;
use ring::{hmac, rand::SystemRandom};
use tokenizers::Tokenizer;

pub const TOKENIZER_SHA256: &str =
    "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f";
const MAX_SEGMENTS: usize = 256;

pub struct StateCache {
    segments: Cache<[u8; 32], Arc<[u32]>>,
    secret: hmac::Key,
    hits: AtomicU64,
    split_newlines: bool,
    budget_bytes: u64,
}

impl StateCache {
    pub fn new(split_newlines: bool, budget_bytes: u64, ttl: Duration) -> Result<Self> {
        let secret = hmac::Key::generate(hmac::HMAC_SHA256, &SystemRandom::new())
            .map_err(|_| anyhow!("could not initialize state token cache"))?;
        Ok(Self {
            segments: Cache::builder()
                .max_capacity(budget_bytes)
                .weigher(|_: &[u8; 32], ids: &Arc<[u32]>| {
                    (size_of_val(&**ids) + 192).min(u32::MAX as usize) as u32
                })
                .time_to_live(ttl.max(Duration::from_secs(1)))
                .build(),
            secret,
            hits: AtomicU64::new(0),
            split_newlines,
            budget_bytes: if ttl.is_zero() { 0 } else { budget_bytes },
        })
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    fn segment(&self, tok: &Tokenizer, text: &str) -> Result<Arc<[u32]>> {
        let digest = hmac::sign(&self.secret, text.as_bytes());
        let key: [u8; 32] = digest.as_ref().try_into().expect("SHA-256 digest");
        if let Some(ids) = self.segments.get(&key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(ids);
        }
        let encoding = tok.encode_fast(text, false).map_err(|e| anyhow!(e))?;
        let ids: Arc<[u32]> = Arc::from(encoding.get_ids());
        if (size_of_val(&*ids) + 192) as u64 <= self.budget_bytes / 4 {
            self.segments.insert(key, ids.clone());
        }
        Ok(ids)
    }

    pub fn encode(
        &self,
        tok: &Tokenizer,
        text: &str,
        keep: usize,
        left: bool,
    ) -> Result<StateTokens> {
        let mut saved = VecDeque::new();
        let mut total = 0;
        let mut append = |ids: &[u32]| {
            total += ids.len();
            if left {
                let used = ids.len().min(keep);
                saved.drain(..saved.len().saturating_sub(keep - used));
                saved.extend(&ids[ids.len() - used..]);
            } else {
                saved.extend(&ids[..ids.len().min(keep - saved.len())]);
            }
        };
        if self.budget_bytes == 0 {
            let enc = tok.encode_fast(text, false).map_err(|e| anyhow!(e))?;
            append(enc.get_ids());
        } else if self.split_newlines && text.lines().take(MAX_SEGMENTS + 1).count() <= MAX_SEGMENTS
        {
            let mut rest = text;
            while !rest.is_empty() {
                let newline = rest.as_bytes()[0] == b'\n';
                let len = rest
                    .bytes()
                    .position(|b| (b == b'\n') != newline)
                    .unwrap_or(rest.len());
                let (chunk, tail) = rest.split_at(len);
                append(&self.segment(tok, chunk)?);
                rest = tail;
            }
        } else {
            // Covers unknown normalization rules, and avoids cache churn for tiny lines.
            append(&self.segment(tok, text)?);
        }
        Ok(StateTokens {
            ids: Vec::from(saved),
            total,
            left,
        })
    }
}

#[derive(Debug)]
pub struct StateTokens {
    pub ids: Vec<u32>,
    pub total: usize,
    pub left: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the pinned tokenizer JSON; no model or inference"]
    fn appended_states_match_full_tokenization_and_usage() {
        let mut tok =
            Tokenizer::from_file(std::env::var_os("CACHE_TEST_TOKENIZER").unwrap()).unwrap();
        tok.with_padding(None);
        tok.with_truncation(None).unwrap();
        let cache = StateCache::new(true, 32 * 1024, Duration::from_secs(30)).unwrap();
        for prefix in [
            "",
            "Hà Nội",
            "a\u{301}",
            "\t\r",
            "<eos>",
            " \t ",
            "你好?!",
            "👩‍💻",
        ] {
            for suffix in [
                "<Tool>hello</Tool>",
                "\n\n<bos>文",
                "  <mask>\nx",
                "<Tool>bad</Tool>",
            ] {
                let text = format!("{prefix}\n{suffix}").replace("<mask>", " ");
                let full = tok.encode_fast(text.as_str(), false).unwrap();
                let ids = full.get_ids();
                for keep in [0, 1, 4, 1024] {
                    for left in [false, true] {
                        let actual = cache.encode(&tok, &text, keep, left).unwrap();
                        let n = ids.len().min(keep);
                        assert_eq!(actual.total, ids.len());
                        assert_eq!(
                            actual.ids,
                            if left {
                                &ids[ids.len() - n..]
                            } else {
                                &ids[..n]
                            }
                        );
                    }
                }
            }
        }
        assert!(cache.hits() > 0);
    }
}
