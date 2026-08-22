"""NeuronVision GPU worker: text/image-to-video generation pipeline.

Hugging Face is configured here, at package import, because both settings are
read by `huggingface_hub` into module constants when *it* is first imported.
Setting them later - inside a backend, say - silently has no effect, which
presents as a render that stalls on the network with the GPU idle and no disk
activity.

This is a deliberate import-time side effect. It only touches os.environ, and
it never overrides a value the operator set themselves.
"""

# Before config/backends: Ubuntu 22.04's python3.11 is 3.11.0rc1 and crashes
# PyTorch dynamo on import. See sys_compat.py.
from . import sys_compat as _sys_compat  # noqa: F401

import os

from .config import configure_hf_cache, configure_hf_offline, settings

__version__ = "0.1.0"

# Dynamo compiles Accelerate's `module.to()` offload hooks, then fp8 storage
# moves fail or the CUDA context dies (`device not ready`). Keep it off unless
# inductor compile is on — compile needs Dynamo.
if not settings().wan_compile:
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

configure_hf_cache()
configure_hf_offline(settings().hf_offline)
