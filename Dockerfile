# Build a native Rust server. CUDA EP uses ORT's CUDA 13 distribution; CPU-only
# deployment can select --build-arg CARGO_FEATURES= and --target cpu instead.
FROM rust:1.99-slim-bookworm AS build
ARG CARGO_FEATURES=cuda
ENV ORT_CUDA_VERSION=13
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config libssl-dev cmake g++ ca-certificates && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --locked --features "$CARGO_FEATURES" && \
    mkdir /out && cp target/release/laya-servers /out/ && \
    find target/release -maxdepth 1 -name '*.so*' -exec cp -L {} /out/ \;

FROM debian:bookworm-slim AS cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 libstdc++6 curl && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /usr/local/bin/
ENV LD_LIBRARY_PATH=/usr/local/bin \
    HF_HOME=/root/.cache/huggingface \
    LAYA_DEVICE=cpu LAYA_DTYPE=fp32 \
    LAYA_HOST=0.0.0.0 LAYA_PORT=8000
WORKDIR /app
VOLUME ["/root/.cache/huggingface"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${LAYA_PORT}/ready" || exit 1
CMD ["laya-servers"]

# Default image retains this project's NVIDIA/Dokploy deployment target.
FROM nvidia/cuda:13.0.3-cudnn-runtime-ubuntu24.04 AS cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3t64 libstdc++6 curl && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /usr/local/bin/
ENV LD_LIBRARY_PATH=/usr/local/bin:/usr/local/cuda/lib64 \
    HF_HOME=/root/.cache/huggingface \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LAYA_DEVICE=cuda LAYA_DTYPE=fp16 \
    LAYA_HOST=0.0.0.0 LAYA_PORT=8000
WORKDIR /app
VOLUME ["/root/.cache/huggingface"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${LAYA_PORT}/ready" || exit 1
CMD ["laya-servers"]
