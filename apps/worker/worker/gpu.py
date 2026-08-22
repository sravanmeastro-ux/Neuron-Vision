"""GPU residency management.

The box has one card. Wan2.2's 14B checkpoint alone claims essentially all 80GB,
so nothing may assume two models can be resident at once. This module enforces
an LRU-of-1: loading a model evicts whatever else was loaded, and a process-wide
lock guarantees only one stage touches the GPU at a time.

Reloading a 69GB checkpoint costs tens of seconds. That is the deliberate price
of never OOM-ing halfway through a paid render.
"""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable
from typing import Any

import structlog

log = structlog.get_logger(__name__)

# Held for the whole duration of a GPU stage. RQ runs one worker process here,
# but the FastAPI process shares this module, so the lock also stops a health
# check from probing the device mid-render.
gpu_lock = threading.RLock()

_loaded_key: str | None = None
_loaded_model: Any = None


def _torch():
    """Import torch lazily so the API layer runs on machines without CUDA."""
    try:
        import torch

        return torch
    except ImportError:
        return None


def unload() -> None:
    """Evict the resident model and return its VRAM to the allocator."""
    global _loaded_key, _loaded_model

    with gpu_lock:
        if _loaded_model is None:
            return

        log.info("gpu_unload", model=_loaded_key)
        _loaded_model = None
        _loaded_key = None

        gc.collect()
        torch = _torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            # Releases cached blocks back to the driver, not just to torch's
            # allocator. Without this the next model can OOM despite nvidia-smi
            # showing free memory.
            torch.cuda.ipc_collect()
        # Cyclic refs inside a diffusers pipeline often survive one collect.
        # A 10s job loads a second 27B checkpoint immediately after this,
        # so a leftover cycle is the difference between RAM to spare and
        # the OOM killer.
        gc.collect()


def load(key: str, loader: Callable[[], Any]) -> Any:
    """Return the model for `key`, evicting any different model first."""
    global _loaded_key, _loaded_model

    with gpu_lock:
        if _loaded_key == key and _loaded_model is not None:
            return _loaded_model

        if _loaded_key is not None:
            log.info("gpu_evict", evicting=_loaded_key, loading=key)
            unload()

        log.info("gpu_load", model=key)
        _loaded_model = loader()
        _loaded_key = key
        return _loaded_model


def loaded_model() -> str | None:
    return _loaded_key


def memory_info() -> dict[str, Any]:
    """VRAM snapshot for the health endpoint. Never raises."""
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return {
            "available": False,
            "name": None,
            "total_memory_mb": None,
            "used_memory_mb": None,
        }

    try:
        free, total = torch.cuda.mem_get_info()
        return {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "total_memory_mb": total // (1024 * 1024),
            "used_memory_mb": (total - free) // (1024 * 1024),
        }
    except Exception as exc:  # pragma: no cover - diagnostic path only
        log.warning("gpu_memory_probe_failed", error=str(exc))
        return {
            "available": True,
            "name": None,
            "total_memory_mb": None,
            "used_memory_mb": None,
        }
