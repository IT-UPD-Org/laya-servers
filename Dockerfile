# Laya HTTP API (POST /v1/systemone, GET /health) with the multilingual model on CUDA.
#
# Dependencies are installed with uv from uv.lock (torch from PyTorch's CUDA 13.0 index).
# The model is downloaded from Hugging Face on first start into $HF_HUB_CACHE; mount the
# shared host cache at /root/.cache/huggingface so restarts reuse it.

FROM ghcr.io/astral-sh/uv:0.11-python3.12-trixie-slim AS build

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project


FROM python:3.12-slim-trixie AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_CACHE=/root/.cache/huggingface/hub \
    # Let the NVIDIA runtime expose the GPU: Dokploy/Swarm services cannot request one.
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    # laya-serve settings (all can be overridden at run time).
    LAYA_HOST=0.0.0.0 \
    LAYA_PORT=8000 \
    LAYA_EXTRA_MODELS='{"multilingual": "convaiinnovations/laya-multilingual"}' \
    LAYA_DEFAULT_MODEL=multilingual \
    LAYA_MODELS=multilingual \
    LAYA_DEVICE=cuda \
    LAYA_PRELOAD=1 \
    LAYA_REVISION=main

COPY --from=build /opt/venv /opt/venv

RUN mkdir -p /root/.cache/huggingface/hub

WORKDIR /root
VOLUME ["/root/.cache/huggingface"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"LAYA_PORT\", \"8000\")}/health', timeout=4)"

CMD ["laya-serve"]
