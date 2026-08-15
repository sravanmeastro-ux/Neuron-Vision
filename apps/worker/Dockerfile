# GPU worker image. Built from apps/worker (see docker-compose.yml).
# Needs the NVIDIA container toolkit on the host (`--gpus all`).
#
#   docker compose up -d --build
#   docker build -t neuronvision-worker .

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Python 3.11 rather than the distro default: torch, onnxruntime, and
# insightface all lag on newer interpreters.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-venv \
        python3-pip \
        ffmpeg \
        git \
        curl \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

# Dependencies before source, so editing worker code does not invalidate the
# layer that took ten minutes to build. A stub package is enough for
# `pip install -e`; the real `worker/` tree is copied after.
COPY pyproject.toml ./
RUN mkdir -p worker && printf '"""pkg"""\n' > worker/__init__.py
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python3 -m pip install --no-cache-dir -e ".[gpu]"

COPY worker/ ./worker/

# Mounted at runtime, not baked in - the weights alone are 69GB+.
VOLUME ["/app/models", "/app/vendor", "/app/workspace"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# The API only. The RQ consumer is a separate process:
#   docker run ... rq worker --url $REDIS_URL neuronvision
# Run both, under a supervisor that restarts them - CUDA OOM kills the consumer
# outright and the reaper only cleans up if something brings it back.
CMD ["uvicorn", "worker.main:app", "--host", "0.0.0.0", "--port", "8000"]
