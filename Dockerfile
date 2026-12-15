# syntax=docker/dockerfile:1
# PII redactor with NVIDIA GPU support.
#
#   docker compose -f compose.yaml -f compose.gpu.yaml up --build     # NVIDIA GPU
#   docker compose up --build                                         # CPU only
#
# The PyTorch wheel brings its own CUDA runtime, so no CUDA base image is needed; the host only needs
# the NVIDIA driver and the NVIDIA Container Toolkit.
#
# Default: torch 2.14.1 + CUDA 12.6, which runs on NVIDIA driver >= 525 (e.g. 550).
# Other builds:
#   driver >= 580 (CUDA 13, newest torch):  --build-arg TORCH_VERSION=2.15.0 --build-arg TORCH_INDEX=https://pypi.org/simple
#   small CPU-only image:                   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.14-slim

ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
# gcc + libc6-dev: not needed to install anything below, but Triton (pulled in by torch/training
# deps) JIT-compiles kernels at runtime and needs a C compiler plus the libc headers to do that --
# without them, training fails first with "Failed to find C compiler", then (gcc alone, no
# libc6-dev) with "fatal error: stdlib.h: No such file or directory".
# --mount=type=cache: apt's download cache survives even when this layer has to re-run (e.g.
# because an earlier line in this file changed), instead of re-fetching packages every time.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev

COPY requirements.txt .
# torch first from the chosen index; the torch pin in requirements.txt is for the local venv only.
# Same cache-mount trick as above, this time for pip's wheel cache -- this is what actually saves
# the ~multi-GB torch re-download whenever something earlier in the Dockerfile changes.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX" \
 && grep -v '^torch==' requirements.txt > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt \
 && python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"

RUN useradd --create-home --uid 1000 app && mkdir -p /models /config && chown app /models
COPY app.py index.html trainer.html ./
COPY scripts ./scripts
USER app

# HF_HOME: model download cache (a volume, so the ~1.2 GB model is fetched once)
# NVIDIA_*: what the NVIDIA container runtime exposes when started with a GPU
ENV HOST=0.0.0.0 \
    PORT=8765 \
    DEVICE=auto \
    HF_HOME=/models \
    BLOCKLIST_FILE=/config/blocklist.txt \
    ALLOWLIST_FILE=/config/allowlist.txt \
    TRAINING_DATA_FILE=/config/training_data/examples.jsonl \
    TRAINED_MODELS_DIR=/config/trained_models \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/config', timeout=4)"
CMD ["python", "app.py"]
