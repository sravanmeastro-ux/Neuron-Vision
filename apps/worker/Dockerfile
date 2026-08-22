# GPU worker image. Built from apps/worker (see docker-compose.yml).
# Needs the NVIDIA container toolkit on the host (`--gpus all`).
#
#   docker compose up -d --build
#   docker build -t neuronvision-worker .

# SageAttention 2 CUDA extensions need nvcc. Torch is cu130, so CUDA 13.
# sm_120 (Blackwell) requires CUDA >= 12.8. SageAttention 3 FP4 is not
# installed: it can drop quality vs SA2 INT8/FP16, which is a video-math
# change, not a speed-only kernel swap.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Python 3.11 rather than the distro default: torch, onnxruntime, and
# insightface all lag on newer interpreters.
#
# Ubuntu 22.04's python3.11 package is 3.11.0rc1, which lacks
# sys.get_int_max_str_digits. worker/sys_compat.py patches that before
# torch/diffusers import. A later image rebuild should switch this layer to
# deadsnakes 3.11 (or Ubuntu 24.04) so the shim is unnecessary.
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

# Triton (torch.compile) needs a C compiler. SageAttention's setup.py needs
# ninja. Kept off the CUDA/pip layers so a compiler install does not
# invalidate the ten-minute torch wheel.
#
# sitecustomize: same 3.11.0rc1 hole as sys_compat.py. SageAttention's
# setup.py imports torch without going through the worker package.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        python3.11-dev \
        ninja-build \
    && rm -rf /var/lib/apt/lists/* \
    && printf '%s\n' \
        'import sys' \
        'if not hasattr(sys, "get_int_max_str_digits"):' \
        '    sys.get_int_max_str_digits = lambda: 4300' \
        '    sys.set_int_max_str_digits = lambda maxdigits=None: None' \
        > /usr/lib/python3.11/sitecustomize.py

# Compile SageAttention 2 with CUDA 13 nvcc, against the torch already in
# `runtime` so the C++ ABI matches. The devel image is discarded after the
# wheel is built; the runtime image only receives the .so.
FROM nvidia/cuda:13.0.1-devel-ubuntu22.04 AS sage-build
ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST=12.0 \
    MAX_JOBS=2 \
    EXT_PARALLEL=2 \
    CUDA_HOME=/usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3.11-venv \
        python3-pip \
        git \
        ninja-build \
        gcc \
        g++ \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1
COPY --from=runtime /usr/lib/python3.11/sitecustomize.py /usr/lib/python3.11/sitecustomize.py
COPY --from=runtime /usr/local/lib/python3.11/dist-packages /usr/local/lib/python3.11/dist-packages
ARG SAGEATTENTION_REF=v2.2.0
RUN nvcc -V \
    && python3 -c "import torch; print(torch.__version__, torch.version.cuda)" \
    && git clone --depth 1 --branch "${SAGEATTENTION_REF}" \
        https://github.com/thu-ml/SageAttention.git /tmp/SageAttention \
    && python3 -m pip install --no-cache-dir packaging ninja \
    && cd /tmp/SageAttention \
    && python3 -m pip wheel . --no-build-isolation --no-deps -w /wheels \
    && rm -rf /tmp/SageAttention

FROM runtime
COPY --from=sage-build /wheels /tmp/sage-wheels
RUN python3 -m pip install --no-cache-dir --no-deps /tmp/sage-wheels/sageattention*.whl \
    && rm -rf /tmp/sage-wheels \
    && printf '%s\n' \
        'import sys' \
        '_DEFAULT_MAX_STR_DIGITS = 4300' \
        'if not hasattr(sys, "get_int_max_str_digits") or sys.get_int_max_str_digits.__name__ == "<lambda>":' \
        '    def get_int_max_str_digits() -> int:' \
        '        return _DEFAULT_MAX_STR_DIGITS' \
        '    def set_int_max_str_digits(maxdigits: int) -> None:' \
        '        return None' \
        '    sys.get_int_max_str_digits = get_int_max_str_digits' \
        '    sys.set_int_max_str_digits = set_int_max_str_digits' \
        > /usr/lib/python3.11/sitecustomize.py

COPY worker/ ./worker/
COPY scripts/ ./scripts/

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
