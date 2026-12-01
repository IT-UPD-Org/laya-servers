# laya-servers

Rust + ONNX Runtime server for
[`onnx-community/laya-multilingual-ONNX`](https://huggingface.co/onnx-community/laya-multilingual-ONNX),
serving `POST /v1/systemone` and `POST /v1/systemone/batch` on port 8000.

## Deploy

### Dokploy (NVIDIA GPU)

1. Create an application from this repository, build type **Dockerfile**,
   Dockerfile path `Dockerfile`, no build target, no command override.
2. Environment:
   ```env
   LAYA_API_KEY=<secret>
   LAYA_REVISION=46b77bbf5642fec5f14e540570228a8cbe8ab81f
   ```
3. Mount `/AppData2/hf-cache` -> `/root/.cache/huggingface`.
4. Keep the NVIDIA runtime as the host default (the image sets
   `NVIDIA_VISIBLE_DEVICES=all`). Container port `8000`. Stop grace period ≥ 70 s.
5. Deploy. The first start downloads the model (~650 MB fp16) into the cache.
   Ready when `GET /ready` returns 200.
6. Core: `LAYA_BASE_URL=http://<app-name>:8000` with the same `LAYA_API_KEY`.

Requires an NVIDIA driver compatible with CUDA 13.

No GPU: set build target `cpu` and build arg `CARGO_FEATURES=` (empty).

### Docker

GPU:

```sh
docker build -t laya-servers .
docker run --gpus all -p 8000:8000 \
  -e LAYA_API_KEY=change-me \
  -v hf-cache:/root/.cache/huggingface \
  laya-servers
```

CPU:

```sh
docker build --target cpu --build-arg CARGO_FEATURES= -t laya-servers:cpu .
docker run -p 8000:8000 \
  -e LAYA_API_KEY=change-me \
  -v hf-cache:/root/.cache/huggingface \
  laya-servers:cpu
```

Check: `curl http://localhost:8000/ready`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LAYA_API_KEY` | unset | Require `Authorization: Bearer <key>` |
| `LAYA_HOST` / `LAYA_PORT` | `0.0.0.0` / `8000` | Listen address |
| `LAYA_MODEL_REPO` | `onnx-community/laya-multilingual-ONNX` | Hugging Face model repository |
| `LAYA_REVISION` | `main` | Model branch or commit; pin a commit in production |
| `LAYA_MODEL_DIR` | unset | Local model folder; skips downloading |
| `LAYA_DEVICE` | `cuda` (GPU image) / `cpu` | `cuda` or `cpu` |
| `LAYA_DTYPE` | `fp16` (GPU) / `fp32` (CPU) | CPU requires `fp32` |
| `HF_HOME` | `/root/.cache/huggingface` | Model cache |
| `HF_TOKEN` | unset | Hugging Face token for private models |
| `LAYA_THREADS` | `2` (GPU) / CPU count − 3 (CPU) | ONNX Runtime CPU threads |
| `LAYA_PREPROCESS_THREADS` | `2` | Tokenization threads |
| `LAYA_MAX_CONCURRENT` | `64` | Max in-flight requests; extra get 503 |
| `LAYA_MAX_PENDING_BYTES` | `67108864` | Memory budget for queued requests |
| `LAYA_HEAD_CACHE_BYTES` | `8388608` | Question cache size |
| `LAYA_STATE_CACHE_BYTES` | `1048576` | CPU token cache for repeated state segments (`0` disables). Uses `LAYA_CACHE_TTL_SECONDS`. |
| `LAYA_MAX_BATCH_ROWS` | `128` (GPU) / `64` (CPU) | Max questions per model run (1–256) |
| `LAYA_MAX_BATCH_TOKENS` | `65536` (GPU) / `16384` (CPU) | Max `rows × length` per model run |
| `LAYA_MAX_ATTENTION_CELLS` | `33554432` (GPU) / `4194304` (CPU) | Max `rows × length²` per model run |
| `LAYA_TARGET_BATCH_MS` | `150` (GPU) / `400` (CPU) | Max time one model run may take; sizes batches from the speed measured at startup |
| `LAYA_BATCH_WAIT_MS` | `3` | Wait to collect simultaneous calls into one run |
| `LAYA_CACHE_ENTRIES` | `4096` | Recent model results kept for identical questions (`0` disables) |
| `LAYA_CACHE_TTL_SECONDS` | `30` | How long a cached result is reused |
| `LAYA_MAX_TOKEN_BUDGET` | `1024` | Max `max_len` / `head_max_len` a request may set (≤ 8192) |
| `LAYA_BODY_READ_TIMEOUT_MS` | `10000` | Time allowed to upload the body |
| `LAYA_REQUEST_TIMEOUT_MS` | `60000` | Total request time limit; work that cannot finish in time gets 503 with `Retry-After` |
| `LAYA_GPU_MEMORY_MB` | `6144` | CUDA memory limit; unused memory is returned when traffic stops. Startup fails if the largest batch does not fit |
| `LAYA_GPU_DEVICE` | `0` | CUDA device index |
| `LAYA_GPU_TF32` | `true` | Use TF32 tensor cores for fp32 on Ampere and newer GPUs |
| `LAYA_JEV_STRICT` | `false` | Return only standard Jev fields |
| `RUST_LOG` | `laya_servers=info,ort=warn` | Log level |

`LAYA_MAX_TOKEN_BUDGET` must not exceed `LAYA_MAX_BATCH_TOKENS`, and its square
must not exceed `LAYA_MAX_ATTENTION_CELLS`.

## Reusing context

The pinned FP16 CUDA graph maps the 375 MiB token table from the immutable external weights on the host and transfers only the distinct rows in the current batch. The model stays preloaded and releases unused GPU arena regions after each serving pass. The pinned tokenizer can safely reuse unchanged newline-delimited portions of a growing state. The encoder is bidirectional: changed effective model inputs still run a full forward, while exact token rows can use cached logits. Authenticated `/health` exposes `state_token_cache_hits`, `cache_hits` and actual model `rows`. Caches are per process, CPU-only and do not persist conversation data.

## License

MIT © IT UPD. See `LICENSE`.
