mod config;
mod encoding;
mod host_memory;
mod model;
mod protocol;
mod scheduler;
mod state_tokens;
mod token_table;

use std::{
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::json;
use subtle::ConstantTimeEq;
use tokio::sync::{Semaphore, oneshot};

use crate::{
    config::Config,
    encoding::Encoder,
    protocol::{PreparedRequest, ProtocolError},
    scheduler::{Scheduler, Work},
};

const BODY_LIMIT: usize = 2 * 1024 * 1024;
#[derive(Clone)]
struct App {
    cfg: Arc<Config>,
    encoder: Arc<Encoder>,
    calibration: Arc<model::Calibration>,
    scheduler: Arc<Scheduler>,
    pool: Arc<rayon::ThreadPool>,
    admission: Arc<Semaphore>,
    memory: Arc<Semaphore>,
}

impl IntoResponse for ProtocolError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut response = (status, Json(json!({"detail":self.detail}))).into_response();
        if status == StatusCode::SERVICE_UNAVAILABLE {
            let seconds = self.retry_after.unwrap_or(1);
            response
                .headers_mut()
                .insert("retry-after", seconds.to_string().parse().unwrap());
        }
        if status == StatusCode::UNAUTHORIZED {
            response
                .headers_mut()
                .insert("www-authenticate", "Bearer".parse().unwrap());
        }
        response
    }
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "laya_servers=info,ort=warn".into()),
        )
        .init();
    // HF/tokenizers' internal Rayon pool is unnecessary; preprocessing has its own bounded pool.
    tokenizers::utils::parallelism::set_parallelism(false);
    let cfg = Arc::new(Config::from_env()?);
    let dir = model::artifacts(&cfg)?;
    let calibration = Arc::new(model::calibration(&dir)?);
    let encoder = Arc::new(Encoder::load(
        &dir,
        cfg.head_cache_bytes,
        cfg.state_cache_bytes,
        cfg.cache_ttl,
    )?);
    tracing::info!(device=cfg.device,dtype=cfg.dtype,threads=cfg.threads,model=%cfg.model_repo,"loading ONNX session");
    let mut engine = model::Engine::load(&cfg, &dir, encoder.pad_id())?;
    let warm = PreparedRequest::parse(
        json!({"state":"warmup","questions":{"ready":{"type":"noul","instructions":"Is the server ready?"}}}),
        false,
        calibration.max_len,
        calibration.head_max_len,
        cfg.max_token_budget,
    )?;
    let encoded = encoder.prepare(
        &warm.states,
        &warm.questions,
        warm.max_len,
        warm.head_max_len,
    )?;
    engine
        .infer(&[encoded.row(0)], false)
        .context("startup model warmup failed")?;
    // Measure this device once so batch sizes and admission match its real speed.
    let probe = PreparedRequest::parse(
        json!({"state":"warmup ".repeat(160),"questions":{"ready":{"type":"noul","instructions":"Is the server ready?"}}}),
        false,
        calibration.max_len,
        calibration.head_max_len,
        cfg.max_token_budget,
    )?;
    let probe = encoder.prepare(
        &probe.states,
        &probe.questions,
        probe.max_len,
        probe.head_max_len,
    )?;
    let probe = probe.row(0);
    let gpu = cfg.device == "cuda";
    let speed = engine
        .calibrate(&probe, if gpu { 16 } else { 2 })
        .context("startup model calibration failed")?;
    tracing::info!(
        overhead_ms = speed.overhead_ms,
        ms_per_unit = speed.ms_per_unit,
        "measured model speed"
    );
    if gpu {
        // Largest batch the scheduler can form at this probe length and time target.
        let width = engine.padded(probe.ids.len());
        let by_time = ((cfg.target_batch_ms as f64 - speed.overhead_ms).max(0.0)
            / speed.ms_per_unit
            / scheduler::cost_units(1, width)) as usize;
        let rows = by_time
            .min(cfg.max_batch_rows)
            .min(cfg.max_batch_tokens / width.max(1))
            .min(cfg.max_attention_cells / (width * width).max(1))
            .max(1);
        engine.check_largest(&probe, rows).with_context(|| {
            format!(
                "a {rows}-row batch does not fit on the GPU; raise LAYA_GPU_MEMORY_MB or lower LAYA_MAX_BATCH_ROWS"
            )
        })?;
        tracing::info!(rows, width, "largest batch fits in GPU memory");
    }
    let scheduler = Arc::new(Scheduler::start(
        engine,
        cfg.clone(),
        calibration.clone(),
        speed,
    )?);
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.preprocess_threads)
            .thread_name(|i| format!("laya-tokenize-{i}"))
            .build()?,
    );
    let state = App {
        cfg: cfg.clone(),
        encoder,
        calibration,
        scheduler,
        pool,
        admission: Arc::new(Semaphore::new(cfg.max_concurrent)),
        memory: Arc::new(Semaphore::new(cfg.max_pending_bytes)),
    };
    let admission = state.admission.clone();
    let app = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/systemone", post(single))
        .route("/v1/systemone/batch", post(batch))
        .with_state(state);
    host_memory::trim();
    let listener = tokio::net::TcpListener::bind((cfg.host.as_str(), cfg.port)).await?;
    tracing::info!(address=%listener.local_addr()?,"ready");
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            admission.close();
            tracing::info!("shutting down; draining admitted requests");
        })
        .await?;
    Ok(())
}

fn authorized(headers: &HeaderMap, cfg: &Config) -> bool {
    let Some(key) = &cfg.api_key else {
        return true;
    };
    let expected = format!("Bearer {key}");
    headers
        .get("authorization")
        .is_some_and(|h| bool::from(h.as_bytes().ct_eq(expected.as_bytes())))
}
async fn health(State(app): State<App>, headers: HeaderMap) -> Response {
    let ready = app.scheduler.stats.ready.load(Ordering::Acquire);
    if !ready {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"unavailable"})),
        )
            .into_response();
    }
    if !authorized(&headers, &app.cfg) {
        return Json(json!({"status":"ok"})).into_response();
    }
    Json(json!({"status":"ok","loaded":["multilingual"],"device":app.cfg.device,"dtype":app.cfg.dtype,
        "revision":app.cfg.revision,"model":app.cfg.model_repo,"device_is_preference":false,
        "active_requests":app.cfg.max_concurrent-app.admission.available_permits(),
        "reserved_bytes":app.cfg.max_pending_bytes-app.memory.available_permits(),
        "batches":app.scheduler.stats.batches.load(Ordering::Relaxed),"rows":app.scheduler.stats.rows.load(Ordering::Relaxed),
        "failed_batches":app.scheduler.stats.failed_batches.load(Ordering::Relaxed),
        "cache_hits":app.scheduler.stats.cache_hits.load(Ordering::Relaxed),
        "state_token_cache_hits":app.encoder.state_cache_hits(),
        "coalesced_rows":app.scheduler.stats.coalesced.load(Ordering::Relaxed),
        "queued_work_ms":(app.scheduler.stats.queued_units.load(Ordering::Relaxed) as f64*app.scheduler.stats.ms_per_unit()).round(),
        "run_overhead_ms":(app.scheduler.stats.overhead_ms()*10.0).round()/10.0})).into_response()
}
async fn ready(State(app): State<App>) -> Response {
    if app.scheduler.stats.ready.load(Ordering::Acquire) && !app.admission.is_closed() {
        Json(json!({"status":"ready"})).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"unavailable"})),
        )
            .into_response()
    }
}
async fn single(State(app): State<App>, request: Request) -> Response {
    decide(app, request, false)
        .await
        .unwrap_or_else(IntoResponse::into_response)
}
async fn batch(State(app): State<App>, request: Request) -> Response {
    decide(app, request, true)
        .await
        .unwrap_or_else(IntoResponse::into_response)
}

async fn decide(
    app: App,
    request: Request,
    batch: bool,
) -> std::result::Result<Response, ProtocolError> {
    if !authorized(request.headers(), &app.cfg) {
        return Err(ProtocolError::new(401, "invalid or missing bearer token"));
    }
    if !app.scheduler.stats.ready.load(Ordering::Acquire) {
        return Err(ProtocolError::new(503, "inference worker unavailable"));
    }
    let admission = app
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(|_| ProtocolError::new(503, "server busy, retry later"))?;
    let started = Instant::now();
    let deadline = started + app.cfg.request_timeout;
    if request
        .headers()
        .get("content-encoding")
        .is_some_and(|h| h != "identity")
    {
        return Err(ProtocolError::new(
            415,
            "compressed request bodies are not supported; set SDK compression=False",
        ));
    }
    if request
        .headers()
        .get("content-length")
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
        .is_some_and(|n| n > BODY_LIMIT)
    {
        return Err(ProtocolError::new(413, "request body too large"));
    }
    let body = tokio::time::timeout(
        app.cfg.body_timeout.min(app.cfg.request_timeout),
        to_bytes(request.into_body(), BODY_LIMIT),
    )
    .await
    .map_err(|_| ProtocolError::new(408, "request body was not received in time"))?
    .map_err(|_| ProtocolError::new(413, "request body too large or unreadable"))?;
    // Reserve before CPU work. Worst-case byte-fallback tokens are i64; allow JSON/tree/head
    // allocations too. No state/result cache. The admission gate separately bounds raw bodies.
    let reserved = body.len().saturating_mul(24).saturating_add(65_536);
    if reserved > app.cfg.max_pending_bytes {
        return Err(ProtocolError::new(
            413,
            "request exceeds the configured preprocessing memory budget",
        ));
    }
    let memory = app
        .memory
        .clone()
        .try_acquire_many_owned(reserved.min(u32::MAX as usize) as u32)
        .map_err(|_| ProtocolError::new(503, "preprocessing memory budget is busy"))?;
    let (reply, response) = oneshot::channel();
    let cfg = app.cfg.clone();
    let encoder = app.encoder.clone();
    let cal = app.calibration.clone();
    let scheduler = app.scheduler.clone();
    let response_memory = app.memory.clone();
    app.pool.spawn(move || {
        if reply.is_closed() {
            return;
        }
        let prepared = (|| -> std::result::Result<_, ProtocolError> {
            if Instant::now() >= deadline {
                return Err(ProtocolError::new(504, "request deadline exceeded"));
            }
            let value = serde_json::from_slice(&body)
                .map_err(|_| ProtocolError::new(400, "request body must be valid JSON"))?;
            let mut req = PreparedRequest::parse(
                value,
                batch,
                cal.max_len,
                cal.head_max_len,
                cfg.max_token_budget,
            )?;
            let states = req.states.len();
            // Output repeats labels/legends per state. Reserve that amplification
            // as well as compact input tokens before doing model work.
            let output_bytes = req
                .questions
                .iter()
                .map(|q| {
                    let labels = serde_json::to_vec(&q.labels).map_or(0, |v| v.len());
                    let legend = serde_json::to_vec(&q.legend).map_or(0, |v| v.len());
                    labels
                        .saturating_mul(3)
                        .saturating_add(legend)
                        .saturating_add(q.id.len())
                        .saturating_add(q.options.len() * 192 + 1024)
                })
                .sum::<usize>()
                .saturating_mul(states)
                .saturating_mul(4);
            if output_bytes > 64 * 1024 * 1024
                || reserved.saturating_add(output_bytes) > cfg.max_pending_bytes
            {
                return Err(ProtocolError::new(
                    413,
                    "estimated response exceeds the configured memory budget",
                ));
            }
            let output_permit = response_memory
                .try_acquire_many_owned(output_bytes.min(u32::MAX as usize) as u32)
                .map_err(|_| ProtocolError::new(503, "response memory budget is busy"))?;
            let encoded = encoder
                .prepare(&req.states, &req.questions, req.max_len, req.head_max_len)
                .map_err(|error| ProtocolError::new(422, error.to_string()))?;
            // Do not keep duplicate raw text once the unique tokens exist.
            req.states.clear();
            req.states.shrink_to_fit();
            // Refuse work that cannot finish before its deadline, with an honest wait time,
            // instead of accepting it and timing out after a full minute. Rows identical to
            // ones already queued are free: the model computes them once for everyone.
            let (row_keys, costs): (Vec<u128>, Vec<u64>) = (0..encoded.len())
                .map(|i| {
                    let row = encoded.row(i);
                    let cost = scheduler::row_units(scheduler.padded(row.ids.len()));
                    (scheduler.stats.keys.key(&row), cost)
                })
                .unzip();
            // Leave a margin: speed under load is slower than the idle measurement.
            let left_ms = deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
                * 1000.0
                * 0.75;
            match scheduler.stats.try_admit(&row_keys, &costs, left_ms) {
                Ok(()) => {}
                Err(scheduler::Refused::TooLarge) => {
                    return Err(ProtocolError::new(
                        413,
                        "request needs more model time than the request timeout allows; split it",
                    ));
                }
                Err(scheduler::Refused::Busy(wait_ms)) => {
                    return Err(ProtocolError::busy(
                        "server busy, retry later",
                        (wait_ms / 1000.0).ceil() as u64,
                    ));
                }
            }
            Ok((req, encoded, states, output_permit, row_keys))
        })();
        match prepared {
            Ok((prepared, encoded, states, output_permit, row_keys)) => {
                let work = Work {
                    prepared,
                    encoded,
                    states,
                    batch,
                    deadline,
                    row_keys,
                    reply,
                    _admission: admission,
                    _memory: memory,
                    _response_memory: output_permit,
                };
                // A bounded sync queue never blocks a preprocessing thread. On failure
                // the work (and its reply) is dropped, which the handler reports as 503.
                if let Err(error) = scheduler.submit(work) {
                    tracing::warn!(%error, "work rejected");
                }
            }
            Err(error) => {
                let _ = reply.send(Err(error));
            }
        }
    });
    let mut response = tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), response)
        .await
        .map_err(|_| ProtocolError::new(504, "request deadline exceeded"))?
        .map_err(|_| ProtocolError::new(503, "inference worker stopped"))??;
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    response.headers_mut().insert(
        "server-timing",
        format!("decision;dur={ms:.2}").parse().unwrap(),
    );
    response
        .headers_mut()
        .insert("x-inference-time-ms", format!("{ms:.2}").parse().unwrap());
    Ok(response)
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("SIGTERM listener");
        tokio::select! {_=tokio::signal::ctrl_c()=>{},_=terminate.recv()=>{}}
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
