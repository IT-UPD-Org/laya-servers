# laya-servers

Docker image that serves [Laya](https://github.com/NandhaKishorM/laya)'s System One API with the
multilingual model [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual)
(mmBERT-base, 100+ languages) on an NVIDIA GPU.

- Dependencies are managed with [uv](https://docs.astral.sh/uv/): `laya[serve]` from PyPI and
  `torch` from PyTorch's CUDA 13.0 index, pinned in `uv.lock`.
- The server is Laya's own `laya-serve`: `POST /v1/systemone`, `POST /v1/systemone/batch`,
  `GET /health`, on port 8000.
- Only `convaiinnovations/laya-multilingual` is loaded, at startup (`LAYA_EXTRA_MODELS` points the`n  `multilingual` name at that repo instead of the subfolder in Laya's combined repo).

## Run

```bash
docker build -t laya-servers .
docker run --gpus all -p 8000:8000 \
  -e LAYA_API_KEY=change-me \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  laya-servers
curl -s localhost:8000/health
```

The first start downloads the model (about 1.3 GB) into `/root/.cache/huggingface/hub`; mount that
directory so restarts reuse it.

### Dokploy

- Source: this repo, build type **Dockerfile**. No command or arguments: the image runs `laya-serve`.
- Mount: bind `/AppData2/hf-cache` → `/root/.cache/huggingface` (the cache the vLLM apps share).
- Env: `LAYA_API_KEY=<secret>`. The GPU is exposed through the image's `NVIDIA_VISIBLE_DEVICES=all`
  (Swarm services cannot reserve a GPU; Dokploy's GPU setup makes the NVIDIA runtime the default).
- Internal URL for other apps: `http://<app-name>:8000`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LAYA_API_KEY` | (none) | If set, requests need `Authorization: Bearer <key>` |
| `LAYA_DEVICE` | `cuda` | `cuda` or `cpu` (set `cpu` when the GPU is full) |
| `LAYA_MODELS` / `LAYA_DEFAULT_MODEL` | `multilingual` | Checkpoints to load / use by default |
| `LAYA_REVISION` | `main` | Hugging Face branch or commit to download; pin a commit SHA for reproducible deploys |
| `LAYA_PORT` | `8000` | Listen port |
| `HF_HOME` / `HF_HUB_CACHE` | `/root/.cache/huggingface` / `…/hub` | Model cache |

## Updating

```bash
uv lock --upgrade-package laya   # or edit the pins in pyproject.toml, then `uv lock`
```
