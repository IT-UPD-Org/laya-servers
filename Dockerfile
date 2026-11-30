# Build a native Rust server. CUDA EP uses ORT's CUDA 13 distribution; CPU-only
# deployment can select --build-arg CARGO_FEATURES= and --target cpu instead.
#
# ORT's prebuilt static library needs glibc >= 2.38 and libstdc++ from GCC >= 13
# (__isoc23_strtol, basic_string::_M_replace_cold), so build and run on Ubuntu 24.04
# (glibc 2.39, GCC 13), the same base as the CUDA runtime image. Debian bookworm
# (glibc 2.36, GCC 12) fails to link.
FROM ubuntu:24.04 AS build
ARG CARGO_FEATURES=cuda
ARG RUST_VERSION=1.99.1
ENV ORT_CUDA_VERSION=13 \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    DEBIAN_FRONTEND=noninteractive
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates pkg-config libssl-dev cmake g++ && rm -rf /var/lib/apt/lists/* && \
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$RUST_VERSION" && \
    rustc --version
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --locked --features "$CARGO_FEATURES" && \
    mkdir /out && cp target/release/laya-servers /out/ && \
    find target/release -maxdepth 1 -name '*.so*' -exec cp -L {} /out/ \;

FROM ubuntu:24.04 AS cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3t64 libstdc++6 curl && rm -rf /var/lib/apt/lists/*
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
