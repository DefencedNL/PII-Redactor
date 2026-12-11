# PII redactor with NVIDIA GPU support.
#
#   docker compose -f compose.yaml -f compose.gpu.yaml up --build     # NVIDIA GPU
#   docker compose up --build                                         # CPU only
#
# The default PyTorch wheel from PyPI already contains the CUDA 13 runtime, so no CUDA base image is
# needed; the host only needs the NVIDIA driver (>= 580) and the NVIDIA Container Toolkit.
# Other builds via TORCH_INDEX, e.g. for an older driver or a small CPU-only image:
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.14-slim

ARG TORCH_INDEX=
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN if [ -n "$TORCH_INDEX" ]; then pip install "torch==2.15.0" --index-url "$TORCH_INDEX"; fi \
 && pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app && mkdir -p /models /config && chown app /models
COPY app.py index.html ./
COPY scripts ./scripts
USER app

# HF_HOME: model download cache (a volume, so the ~1.2 GB model is fetched once)
# NVIDIA_*: what the NVIDIA container runtime exposes when started with a GPU
ENV HOST=0.0.0.0 \
    PORT=8765 \
    DEVICE=auto \
    HF_HOME=/models \
    BLOCKLIST_FILE=/config/blocklist.txt \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/config', timeout=4)"
CMD ["python", "app.py"]
