"""Backend registry, keyed by the ModelKind values the database stores."""

from __future__ import annotations

from ..db import ModelKind
from .base import GenerationRequest, GenerationResult, VideoGenBackend
from .wan22 import Wan22Backend

# One engine today. The registry stays because the Protocol in base.py is what
# keeps model-specific API churn out of the orchestrator - adding a second
# backend should be a new file and one line here.
_BACKENDS: dict[ModelKind, VideoGenBackend] = {
    ModelKind.WAN22: Wan22Backend(),
}


def get_backend(model: ModelKind) -> VideoGenBackend:
    backend = _BACKENDS.get(model)
    if backend is None:
        raise ValueError(f"No backend registered for {model}")
    return backend


__all__ = [
    "GenerationRequest",
    "GenerationResult",
    "VideoGenBackend",
    "get_backend",
]
