//! One ORT session owner. Oldest-first batching with a per-request share cap, an
//! adaptive per-batch time budget, duplicate-row coalescing and a short result cache.
use std::{
    collections::{HashMap, VecDeque, hash_map::RandomState},
    convert::Infallible,
    hash::{BuildHasher, Hash, Hasher},
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::{Response, header},
    response::IntoResponse,
};
use bytes::Bytes;
use serde_json::{Map, Value, json};
use tokio::sync::{OwnedSemaphorePermit, oneshot};

use crate::{
    config::Config,
    encoding::{EncodedRequest, EncodedRow},
    model::{Calibration, Engine},
    protocol::{PreparedRequest, ProtocolError, decode_answer},
};

/// Relative model cost of one forward pass: linear layers scale with tokens, attention
/// with tokens × length. The divisor was fitted to measured CPU runs at 140–600 tokens.
pub fn cost_units(rows: usize, width: usize) -> f64 {
    let w = width as f64;
    rows as f64 * w * (1.0 + w / 1024.0)
}
pub fn row_units(width: usize) -> u64 {
    cost_units(1, width).ceil() as u64
}

/// Why a request was not admitted.
pub enum Refused {
    /// The request alone needs more model time than its deadline allows.
    TooLarge,
    /// Queued work would push it past its deadline; wait about this many ms.
    Busy(f64),
}

/// In-flight distinct rows: (requests waiting on it, cost units, already handed to the model).
type InFlight = HashMap<u128, (usize, u64, bool)>;

#[derive(Default)]
pub struct Stats {
    pub ready: AtomicBool,
    pub batches: AtomicU64,
    pub rows: AtomicU64,
    pub failed_batches: AtomicU64,
    pub cache_hits: AtomicU64,
    pub coalesced: AtomicU64,
    /// Model work admitted but not yet placed in a batch, counting each distinct row once.
    pub queued_units: AtomicU64,
    ms_per_unit: AtomicU64,
    overhead_ms: AtomicU64,
    pub keys: RowKeys,
    inflight: std::sync::Mutex<InFlight>,
}
impl Stats {
    /// Admit a request's rows. A row identical to one already in flight adds no work,
    /// since the model computes it once for every request waiting on it.
    pub fn try_admit(&self, keys: &[u128], costs: &[u64], left_ms: f64) -> Result<(), Refused> {
        let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        let new_units: u64 = keys
            .iter()
            .zip(costs)
            .filter(|(key, _)| !inflight.contains_key(key) && seen.insert(**key))
            .map(|(_, cost)| *cost)
            .sum();
        if new_units > 0 {
            let own_ms = self.run_ms(new_units);
            if own_ms > left_ms {
                return Err(Refused::TooLarge);
            }
            let wait_ms = self.queued_units.load(Ordering::Acquire) as f64 * self.ms_per_unit();
            if wait_ms + own_ms > left_ms {
                return Err(Refused::Busy(wait_ms));
            }
        }
        for (key, cost) in keys.iter().zip(costs) {
            inflight.entry(*key).or_insert((0, *cost, false)).0 += 1;
        }
        self.queued_units.fetch_add(new_units, Ordering::AcqRel);
        Ok(())
    }

    /// One request no longer waits on this row (answered, coalesced, cached or abandoned).
    /// The first release also removes the row's cost from the queue estimate.
    fn release(&self, key: u128) {
        let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = inflight.get_mut(&key) {
            if !entry.2 {
                entry.2 = true;
                self.queued_units.fetch_sub(entry.1, Ordering::AcqRel);
            }
            entry.0 -= 1;
            if entry.0 == 0 {
                inflight.remove(&key);
            }
        }
    }

    /// Measured milliseconds per cost unit on this device (moving average).
    pub fn ms_per_unit(&self) -> f64 {
        f64::from_bits(self.ms_per_unit.load(Ordering::Relaxed))
    }
    fn set_ms_per_unit(&self, value: f64) {
        self.ms_per_unit.store(value.to_bits(), Ordering::Relaxed);
    }
    /// Fixed cost of one model run regardless of size (kernel launches, copies, sync).
    /// Large on GPUs, where one row costs almost as much as many.
    pub fn overhead_ms(&self) -> f64 {
        f64::from_bits(self.overhead_ms.load(Ordering::Relaxed))
    }
    /// Estimated milliseconds to run `units` of work in one model run.
    pub fn run_ms(&self, units: u64) -> f64 {
        self.overhead_ms() + units as f64 * self.ms_per_unit()
    }
}

/// Speed of this device, measured at startup: `ms = overhead_ms + units × ms_per_unit`.
#[derive(Clone, Copy, Debug)]
pub struct Speed {
    pub overhead_ms: f64,
    pub ms_per_unit: f64,
}

pub struct Work {
    pub prepared: PreparedRequest,
    pub encoded: EncodedRequest,
    pub states: usize,
    pub batch: bool,
    pub deadline: Instant,
    /// Secret-keyed hash of each row, computed once at admission (see `RowKeys`).
    pub row_keys: Vec<u128>,
    pub reply: oneshot::Sender<Result<Response<Body>, ProtocolError>>,
    // Moving these into the work prevents a timed-out HTTP caller freeing active capacity.
    pub _admission: OwnedSemaphorePermit,
    pub _memory: OwnedSemaphorePermit,
    pub _response_memory: OwnedSemaphorePermit,
}

pub struct Scheduler {
    tx: mpsc::SyncSender<Work>,
    pub stats: Arc<Stats>,
    align: usize,
}
impl Scheduler {
    pub fn start(
        engine: Engine,
        cfg: Arc<Config>,
        cal: Arc<Calibration>,
        speed: Speed,
    ) -> anyhow::Result<Self> {
        let (tx, rx) = mpsc::sync_channel(cfg.max_concurrent);
        let align = engine.padded(1);
        let stats = Arc::new(Stats::default());
        stats.set_ms_per_unit(speed.ms_per_unit);
        stats
            .overhead_ms
            .store(speed.overhead_ms.to_bits(), Ordering::Relaxed);
        stats.ready.store(true, Ordering::Release);
        // Building and serializing responses runs here, so the device is never idle
        // waiting for CPU work between model runs. Bounded: each item holds an admission permit.
        let (done_tx, done_rx) = mpsc::channel::<Pending>();
        let strict = cfg.strict;
        std::thread::Builder::new()
            .name("laya-respond".into())
            .spawn(move || {
                for pending in done_rx {
                    pending.complete(strict);
                }
            })?;
        let health = stats.clone();
        std::thread::Builder::new()
            .name("laya-inference".into())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run(engine, rx, done_tx, &cfg, &cal, &health)
                }));
                health.ready.store(false, Ordering::Release);
                if outcome.is_err() {
                    tracing::error!("inference worker panicked; readiness is disabled");
                }
            })?;
        Ok(Self { tx, stats, align })
    }
    /// Sequence length the device actually runs (GPU pads to fixed shapes).
    pub fn padded(&self, length: usize) -> usize {
        length.div_ceil(self.align) * self.align
    }
    /// `work.row_keys` must already be admitted with `stats.try_admit`.
    pub fn submit(&self, work: Work) -> Result<(), ProtocolError> {
        self.tx.try_send(work).map_err(|error| {
            let work = match error {
                mpsc::TrySendError::Full(work) | mpsc::TrySendError::Disconnected(work) => work,
            };
            for key in &work.row_keys {
                self.stats.release(*key);
            }
            ProtocolError::new(503, "inference worker is unavailable or busy")
        })
    }
}

// Keep reservations until Hyper consumes/drops the body, not merely until
// inference finishes. Hyper/socket buffers have separate limits at the proxy.
struct ReservedBody {
    data: Option<Bytes>,
    _admission: OwnedSemaphorePermit,
    _memory: OwnedSemaphorePermit,
    _response_memory: OwnedSemaphorePermit,
}
impl http_body::Body for ReservedBody {
    type Data = Bytes;
    type Error = Infallible;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Infallible>>> {
        Poll::Ready(
            self.data
                .take()
                .map(|bytes| Ok(http_body::Frame::data(bytes))),
        )
    }
    fn is_end_stream(&self) -> bool {
        self.data.is_none()
    }
    fn size_hint(&self) -> http_body::SizeHint {
        http_body::SizeHint::with_exact(self.data.as_ref().map_or(0, |b| b.len()) as u64)
    }
}

/// Per-row usage facts, kept separately so coalesced rows report their own request's numbers.
struct RowMeta {
    len: usize,
    state_tokens: usize,
    dropped: usize,
    options_total: usize,
    options_distinct: usize,
    tokens_per_option: Option<usize>,
}
impl RowMeta {
    fn of(row: &EncodedRow) -> Self {
        Self {
            len: row.ids.len(),
            state_tokens: row.state_tokens,
            dropped: row.state_tokens_dropped,
            options_total: row.options_total,
            options_distinct: row.options_distinct,
            tokens_per_option: row.tokens_per_option,
        }
    }
}

#[derive(Default)]
struct Usage {
    input: usize,
    state_tokens: usize,
    dropped: usize,
    truncated: Vec<String>,
    options: Map<String, Value>,
}

struct Pending {
    work: Work,
    next: usize,
    order: Vec<usize>,
    answers: Vec<Option<Value>>,
    usage: Vec<Usage>,
    error: Option<ProtocolError>,
    batch_rows: usize,
    batch_units: f64,
}
impl Pending {
    fn new(work: Work) -> Self {
        let answers = (0..work.encoded.len()).map(|_| None).collect();
        let usage = (0..work.states).map(|_| Usage::default()).collect();
        let mut order: Vec<usize> = (0..work.encoded.len()).collect();
        if work.prepared.sort_by_length {
            order.sort_by_key(|i| work.encoded.row_len(*i));
        }
        Self {
            work,
            next: 0,
            order,
            answers,
            usage,
            error: None,
            batch_rows: 0,
            batch_units: 0.0,
        }
    }
    /// Give up the admission of every row not yet handed out (on finish or abandon).
    fn release_rest(&mut self, stats: &Stats) {
        for &row in &self.order[self.next..] {
            stats.release(self.work.row_keys[row]);
        }
        self.next = self.order.len();
    }
    fn cancelled(&self) -> bool {
        self.work.reply.is_closed()
    }
    fn expire(&mut self, now: Instant) {
        if now >= self.work.deadline && self.error.is_none() {
            self.error = Some(ProtocolError::new(504, "request deadline exceeded"));
        }
    }
    fn eligible(&self) -> bool {
        !self.cancelled() && self.error.is_none() && self.next < self.order.len()
    }
    /// Mark the next row as handed to the model (or answered from cache).
    fn take(&mut self, stats: &Stats) -> usize {
        let row = self.order[self.next];
        self.next += 1;
        stats.release(self.work.row_keys[row]);
        row
    }
    fn record(
        &mut self,
        row: usize,
        meta: &RowMeta,
        logits: &[f32],
        act: &[f32],
        cal: &Calibration,
        strict: bool,
    ) {
        if self.error.is_some() {
            return;
        }
        let qn = self.work.prepared.questions.len();
        let q = &self.work.prepared.questions[row % qn];
        match decode_answer(
            q,
            logits,
            act,
            cal.temperature(q.kind, q.options.len()),
            self.work.prepared.min_confidence.as_ref(),
            strict,
        ) {
            Ok(answer) => {
                self.answers[row] = Some(answer);
                let u = &mut self.usage[row / qn];
                u.input += meta.len;
                u.state_tokens = meta.state_tokens;
                u.dropped = u.dropped.max(meta.dropped);
                if meta.dropped > 0 {
                    u.truncated.push(q.id.clone());
                }
                if meta.options_distinct < meta.options_total {
                    u.options.insert(
                        q.id.clone(),
                        json!({"total":meta.options_total,"distinct":meta.options_distinct,"tokens_per_option":meta.tokens_per_option}),
                    );
                }
            }
            Err(error) => self.error = Some(error),
        }
    }
    fn complete(mut self, strict: bool) {
        if self.cancelled() {
            return;
        }
        if let Some(error) = self.error {
            let _ = self.work.reply.send(Err(error));
            return;
        }
        let mut results = Vec::with_capacity(self.work.states);
        let questions = &self.work.prepared.questions;
        for (s, u) in self.usage.into_iter().enumerate() {
            let mut answers = Map::new();
            for (q, question) in questions.iter().enumerate() {
                let Some(answer) = self.answers[s * questions.len() + q].take() else {
                    let _ = self
                        .work
                        .reply
                        .send(Err(ProtocolError::new(500, "inference did not complete")));
                    return;
                };
                answers.insert(question.id.clone(), answer);
            }
            // Preserve caller question order even when forward rows were length-sorted.
            let truncated: Vec<&str> = questions
                .iter()
                .filter(|q| u.truncated.contains(&q.id))
                .map(|q| q.id.as_str())
                .collect();
            let mut usage = json!({"input_tokens":u.input,"output_tokens":0});
            if !strict {
                usage["state_tokens"] = json!(u.state_tokens);
                usage["state_tokens_dropped"] = json!(u.dropped);
                usage["truncated"] = json!(u.dropped > 0);
                usage["truncated_questions"] = json!(truncated);
                if !u.options.is_empty() {
                    usage["options"] = Value::Object(u.options);
                }
            }
            let mut result = Map::new();
            result.insert("model".into(), json!("laya-rl-agent-onnx"));
            result.insert("answers".into(), Value::Object(answers));
            result.insert("usage".into(), usage);
            results.push(Value::Object(result));
        }
        let response = if self.work.batch {
            let total: usize = results
                .iter()
                .map(|r| r["usage"]["input_tokens"].as_u64().unwrap_or(0) as usize)
                .sum();
            let mut batch = Map::new();
            batch.insert("results".into(), Value::Array(results));
            batch.insert(
                "total_usage".into(),
                json!({"input_tokens":total,"output_tokens":0}),
            );
            Value::Object(batch)
        } else {
            results.pop().unwrap()
        };
        let encoded = match serde_json::to_vec(&response) {
            Ok(bytes) => Bytes::from(bytes),
            Err(error) => {
                tracing::error!(%error, "response serialization failed");
                let _ = self.work.reply.send(Err(ProtocolError::new(
                    500,
                    "response serialization failed",
                )));
                return;
            }
        };
        let body = Body::new(ReservedBody {
            data: Some(encoded),
            _admission: self.work._admission,
            _memory: self.work._memory,
            _response_memory: self.work._response_memory,
        });
        let mut response = body.into_response();
        response
            .headers_mut()
            .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        let _ = self.work.reply.send(Ok(response));
    }
}

/// Short-lived model outputs keyed by a secret-keyed 128-bit hash of the exact row
/// (token ids, option markers, question type). Holds only logits, never text.
type Cached = (Instant, Arc<[f32]>, [f32; 2]);
struct ResultCache {
    map: HashMap<u128, Cached>,
    order: VecDeque<(u128, Instant)>,
    capacity: usize,
    ttl: Duration,
}
impl ResultCache {
    fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            capacity,
            ttl,
        }
    }
    fn get(&mut self, key: u128, now: Instant) -> Option<(Arc<[f32]>, [f32; 2])> {
        let (at, logits, act) = self.map.get(&key)?;
        if now.duration_since(*at) > self.ttl {
            return None;
        }
        Some((logits.clone(), *act))
    }
    fn insert(&mut self, key: u128, logits: Arc<[f32]>, act: [f32; 2], now: Instant) {
        if self.capacity == 0 || self.ttl.is_zero() {
            return;
        }
        // Discard expired entries *before* checking membership. An expired key
        // requested repeatedly must be able to populate a fresh hit.
        while let Some(&(old, at)) = self.order.front() {
            if now.duration_since(at) <= self.ttl {
                break;
            }
            self.order.pop_front();
            self.map.remove(&old);
        }
        if self.map.contains_key(&key) {
            return;
        }
        if self.map.len() == self.capacity
            && let Some((old, _)) = self.order.pop_front()
        {
            self.map.remove(&old);
        }
        self.map.insert(key, (now, logits, act));
        self.order.push_back((key, now));
    }
}

/// Two independently seeded hashers per process, so keys cannot be predicted or
/// collided by a caller.
pub struct RowKeys(RandomState, RandomState);
impl Default for RowKeys {
    fn default() -> Self {
        Self(RandomState::new(), RandomState::new())
    }
}
impl RowKeys {
    pub fn key(&self, row: &EncodedRow) -> u128 {
        let half = |state: &RandomState| {
            let mut h = state.build_hasher();
            row.qtype.hash(&mut h);
            row.markers.hash(&mut h);
            row.ids.hash(&mut h);
            h.finish()
        };
        (u128::from(half(&self.0)) << 64) | u128::from(half(&self.1))
    }
}

struct User {
    pending: usize,
    row: usize,
    slot: usize,
    meta: RowMeta,
}
#[derive(Default)]
struct Batch {
    rows: Vec<EncodedRow>,
    keys: Vec<u128>,
    slots: HashMap<u128, usize>,
    users: Vec<User>,
    width: usize,
}

fn fits(rows: usize, width: usize, cfg: &Config) -> bool {
    rows <= cfg.max_batch_rows
        && rows.saturating_mul(width) <= cfg.max_batch_tokens
        && rows.saturating_mul(width).saturating_mul(width) <= cfg.max_attention_cells
}

struct Ctx<'a> {
    cfg: &'a Config,
    cal: &'a Calibration,
    stats: &'a Stats,
    /// Sequence length the device actually runs (GPU pads to fixed shapes).
    pad: &'a dyn Fn(usize) -> usize,
}

/// Oldest request first. While others wait, one request may use at most half of a batch,
/// so a large batch call cannot hold the model, and a burst finishes in arrival order
/// instead of every request finishing late together. Returns true when the batch is full.
fn fill(
    pending: &mut VecDeque<Pending>,
    batch: &mut Batch,
    cache: &mut ResultCache,
    budget_units: f64,
    cx: &Ctx,
) -> bool {
    let now = Instant::now();
    let eligible = pending.iter().filter(|p| p.eligible()).count();
    let share = if eligible > 1 {
        budget_units / 2.0
    } else {
        f64::INFINITY
    };
    let mut full = false;
    for (index, p) in pending.iter_mut().enumerate() {
        p.expire(now);
        let client_cap = p.work.prepared.batch_size.map_or(usize::MAX, |states| {
            states.saturating_mul(p.work.prepared.questions.len().max(1))
        });
        while p.eligible() {
            let row_index = p.order[p.next];
            let row = p.work.encoded.row(row_index);
            let key = p.work.row_keys[row_index];
            if let Some((logits, act)) = cache.get(key, now) {
                p.take(cx.stats);
                cx.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                p.record(
                    row_index,
                    &RowMeta::of(&row),
                    &logits,
                    &act,
                    cx.cal,
                    cx.cfg.strict,
                );
                continue;
            }
            if let Some(&slot) = batch.slots.get(&key) {
                p.take(cx.stats);
                cx.stats.coalesced.fetch_add(1, Ordering::Relaxed);
                batch.users.push(User {
                    pending: index,
                    row: row_index,
                    slot,
                    meta: RowMeta::of(&row),
                });
                continue;
            }
            if p.batch_rows >= client_cap {
                break;
            }
            let length = (cx.pad)(row.ids.len());
            let width = batch.width.max(length);
            let rows = batch.rows.len() + 1;
            if !fits(rows, width, cx.cfg)
                || (!batch.rows.is_empty() && cost_units(rows, width) > budget_units)
            {
                full = true;
                break;
            }
            let own = p.batch_units + cost_units(1, length);
            if p.batch_rows > 0 && own > share {
                break;
            }
            p.take(cx.stats);
            p.batch_rows += 1;
            p.batch_units = own;
            let slot = batch.rows.len();
            batch.slots.insert(key, slot);
            batch.keys.push(key);
            batch.users.push(User {
                pending: index,
                row: row_index,
                slot,
                meta: RowMeta::of(&row),
            });
            batch.rows.push(row);
            batch.width = width;
        }
        if batch.rows.len() >= cx.cfg.max_batch_rows {
            return true;
        }
    }
    full
}

fn run(
    mut engine: Engine,
    rx: mpsc::Receiver<Work>,
    done: mpsc::Sender<Pending>,
    cfg: &Config,
    cal: &Calibration,
    stats: &Stats,
) {
    let align = engine.padded(1);
    let pad = move |length: usize| length.div_ceil(align) * align;
    let cx = Ctx {
        cfg,
        cal,
        stats,
        pad: &pad,
    };
    let mut cache = ResultCache::new(cfg.cache_entries, cfg.cache_ttl);
    let mut pending = VecDeque::<Pending>::new();
    let mut connected = true;
    loop {
        if pending.is_empty() {
            if !connected {
                break;
            }
            match rx.recv() {
                Ok(w) => pending.push_back(Pending::new(w)),
                Err(_) => break,
            }
        }
        // Size the run so it takes about `target_batch_ms` including the fixed per-run cost.
        let budget_units = (cfg.target_batch_ms as f64 - stats.overhead_ms()).max(0.0)
            / stats.ms_per_unit().max(1e-9);
        let gather_until = Instant::now() + cfg.batch_wait;
        for p in pending.iter_mut() {
            p.batch_rows = 0;
            p.batch_units = 0.0;
        }
        let mut batch = Batch::default();
        loop {
            while let Ok(w) = rx.try_recv() {
                pending.push_back(Pending::new(w));
            }
            let full = fill(&mut pending, &mut batch, &mut cache, budget_units, &cx);
            if full || batch.rows.is_empty() {
                break;
            }
            let wait = gather_until.saturating_duration_since(Instant::now());
            if wait.is_zero() || !connected {
                break;
            }
            match rx.recv_timeout(wait) {
                Ok(w) => pending.push_back(Pending::new(w)),
                Err(mpsc::RecvTimeoutError::Timeout) => break,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    connected = false;
                    break;
                }
            }
        }
        if !batch.rows.is_empty() {
            let started = Instant::now();
            // Only model weights stay resident between real forwards, including
            // when every remaining row is served from cache or cancelled.
            match engine.infer(&batch.rows, true) {
                Ok(outputs) => {
                    let ms = started.elapsed().as_secs_f64() * 1000.0;
                    let sample = (ms - stats.overhead_ms()).max(0.0)
                        / cost_units(batch.rows.len(), batch.width).max(1.0);
                    if sample.is_finite() && sample > 0.0 {
                        stats.set_ms_per_unit(0.8 * stats.ms_per_unit() + 0.2 * sample);
                    }
                    stats.batches.fetch_add(1, Ordering::Relaxed);
                    stats
                        .rows
                        .fetch_add(batch.rows.len() as u64, Ordering::Relaxed);
                    tracing::debug!(
                        rows = batch.rows.len(),
                        width = batch.width,
                        users = batch.users.len(),
                        ms = ms as u64,
                        "inference batch"
                    );
                    let now = Instant::now();
                    let outputs: Vec<(Arc<[f32]>, [f32; 2])> = outputs
                        .into_iter()
                        .map(|(logits, act)| (Arc::from(logits), [act[0], act[1]]))
                        .collect();
                    for (key, (logits, act)) in batch.keys.iter().zip(&outputs) {
                        cache.insert(*key, logits.clone(), *act, now);
                    }
                    for user in &batch.users {
                        let (logits, act) = &outputs[user.slot];
                        pending[user.pending]
                            .record(user.row, &user.meta, logits, act, cal, cfg.strict);
                    }
                }
                Err(error) => {
                    stats.failed_batches.fetch_add(1, Ordering::Relaxed);
                    tracing::error!(%error, "ONNX inference failed");
                    for user in &batch.users {
                        pending[user.pending].error =
                            Some(ProtocolError::new(500, "inference failed"));
                    }
                }
            }
        }
        // Complete finished requests, keeping arrival order. Capacity is released only here.
        let now = Instant::now();
        for _ in 0..pending.len() {
            let mut p = pending.pop_front().unwrap();
            p.expire(now);
            if p.cancelled() || p.error.is_some() || p.next == p.order.len() {
                p.release_rest(stats);
                if let Err(mpsc::SendError(p)) = done.send(p) {
                    p.complete(cfg.strict);
                }
            } else {
                pending.push_back(p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_grows_with_length() {
        assert!(cost_units(1, 1024) > 2.0 * cost_units(1, 512));
        assert_eq!(cost_units(2, 100), 2.0 * cost_units(1, 100));
        assert_eq!(row_units(1024), 2048);
    }

    #[test]
    fn cache_respects_capacity_and_ttl() {
        let start = Instant::now();
        let mut cache = ResultCache::new(2, Duration::from_secs(10));
        for key in 0..3u128 {
            cache.insert(key, Arc::from(vec![key as f32]), [0.0, 1.0], start);
        }
        assert!(cache.get(0, start).is_none(), "oldest entry evicted");
        assert_eq!(cache.get(2, start).unwrap().0[0], 2.0);
        assert!(cache.get(2, start + Duration::from_secs(11)).is_none());
        let later = start + Duration::from_secs(11);
        cache.insert(2, Arc::from([9.0_f32]), [1.0, 0.0], later);
        assert_eq!(cache.get(2, later).unwrap().0[0], 9.0);
        assert_eq!(cache.map.len(), cache.order.len());
    }

    #[test]
    fn row_key_depends_on_every_input() {
        let keys = RowKeys(RandomState::new(), RandomState::new());
        let row = |ids: Vec<i64>, markers: Vec<i64>, qtype| EncodedRow {
            ids,
            markers,
            qtype,
            state_tokens: 0,
            state_tokens_dropped: 0,
            options_total: 2,
            options_distinct: 2,
            tokens_per_option: None,
        };
        let base = keys.key(&row(vec![2, 5, 1], vec![1, 2], 2));
        assert_eq!(base, keys.key(&row(vec![2, 5, 1], vec![1, 2], 2)));
        assert_ne!(base, keys.key(&row(vec![2, 6, 1], vec![1, 2], 2)));
        assert_ne!(base, keys.key(&row(vec![2, 5, 1], vec![1, 3], 2)));
        assert_ne!(base, keys.key(&row(vec![2, 5, 1], vec![1, 2], 0)));
    }

    #[test]
    fn identical_rows_are_admitted_once_and_released() {
        let stats = Stats::default();
        stats.set_ms_per_unit(1.0);
        // Two requests asking the same row: the second adds no queued work.
        stats.try_admit(&[7, 7], &[100, 100], 1_000.0).ok().unwrap();
        stats.try_admit(&[7], &[100], 1_000.0).ok().unwrap();
        assert_eq!(stats.queued_units.load(Ordering::Relaxed), 100);
        // Work that cannot fit in the time left is refused without being counted.
        assert!(matches!(
            stats.try_admit(&[8], &[2_000], 1_000.0),
            Err(Refused::TooLarge)
        ));
        assert!(matches!(
            stats.try_admit(&[9], &[950], 1_000.0),
            Err(Refused::Busy(_))
        ));
        assert_eq!(stats.queued_units.load(Ordering::Relaxed), 100);
        // Every waiter releases its own reference; the cost leaves the queue once.
        for _ in 0..3 {
            stats.release(7);
        }
        assert_eq!(stats.queued_units.load(Ordering::Relaxed), 0);
        assert!(stats.inflight.lock().unwrap().is_empty());
    }
}
