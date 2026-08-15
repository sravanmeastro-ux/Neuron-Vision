"""Shared model-loading helpers for the diffusers backends.

Every import of torch or diffusers in this module is deliberately deferred into
a function body. The FastAPI process, the test suite, and a developer laptop
all import these backends without CUDA present; only the RQ consumer that
actually renders ever needs the heavy stack installed.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import structlog

log = structlog.get_logger(__name__)


class VramProfile(str, Enum):
    """How aggressively to trade speed for memory.

    Picked from config rather than detected, because the right answer depends on
    what else shares the card, not just its capacity.
    """

    # 24-32GB consumer cards. int8 weights plus block-level group offload -
    # slow, but the difference between running and not running at all.
    CONSUMER = "consumer"
    # 80GB. Everything resident, with CPU offload as a safety margin.
    WORKSTATION = "workstation"
    # Enough VRAM to hold the model outright. Fastest; OOMs if you are wrong.
    FULL = "full"


def resolve_dimensions(
    aspect_ratio, short_edge: int, multiple_of: int
) -> tuple[int, int]:
    """Turn an aspect ratio into concrete (width, height) pixels.

    The model rejects dimensions that are not a multiple of its stride (16 for
    Wan), so the long edge is rounded rather than computed exactly. That makes
    the delivered ratio approximate: a 16:9 request at a 704px short edge
    becomes 1248x704, which is 1.77:1 rather than 1.778:1. Invisible in
    practice, and the alternative is a hard failure inside the model.
    """
    from ..db import AspectRatio

    def snap(value: float) -> int:
        return max(multiple_of, int(round(value / multiple_of)) * multiple_of)

    if aspect_ratio == AspectRatio.SQUARE:
        edge = snap(short_edge)
        return edge, edge

    long_edge = snap(short_edge * 16 / 9)
    short = snap(short_edge)

    if aspect_ratio == AspectRatio.PORTRAIT:
        return short, long_edge
    return long_edge, short


def torch_module():
    """Import torch, with an error a user can act on if it is missing."""
    try:
        import torch

        return torch
    except ImportError as exc:
        from ..errors import ModelUnavailableError

        raise ModelUnavailableError(
            "torch is not installed - run `pip install -e \".[gpu]\"` on the GPU box"
        ) from exc


def require_cuda() -> None:
    torch = torch_module()
    if not torch.cuda.is_available():
        from ..errors import ModelUnavailableError

        raise ModelUnavailableError("No CUDA device is available on this worker")


def make_generator(seed: int | None):
    """Seeded RNG so a job can be reproduced exactly from the gallery.

    Built on CPU on purpose: a CUDA generator's stream is not reproducible
    across driver versions, whereas a CPU generator is.
    """
    torch = torch_module()
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    return generator


def apply_memory_strategy(pipeline: Any, profile: VramProfile) -> None:
    """Configure offloading for an already-constructed diffusers pipeline.

    Exactly one strategy is applied. Stacking them raises - Accelerate's
    offload hooks and diffusers' own group offloading both claim the same
    modules, and combining them fails with "Cannot apply group offloading to a
    module that is already applying an alternative offloading strategy".
    """
    if profile is VramProfile.FULL:
        # Everything resident. Fastest, and needs far more than 24GB for A14B.
        pipeline.to("cuda")
        return

    if profile is VramProfile.WORKSTATION:
        # One component on the device at a time, the rest parked in system RAM.
        # A PCIe transfer per component, not per module.
        _offload(pipeline, "enable_model_cpu_offload")
        return

    # CONSUMER: the most conservative option - per-module offloading, so only
    # the layer currently executing is resident. Slowest, but it fits almost
    # anywhere.
    _offload(pipeline, "enable_sequential_cpu_offload")


def _offload(pipeline: Any, method: str) -> None:
    strategy = getattr(pipeline, method, None)
    if strategy is None:
        log.warning("offload_unsupported", method=method, fallback="to('cuda')")
        pipeline.to("cuda")
        return
    strategy()
    log.info("offload_enabled", method=method)


def apply_attention_backend(name: str) -> None:
    """Select the attention kernel diffusers dispatches to.

    Attention is the dominant cost in a video transformer, because the sequence
    is every latent token of every frame at once - a 5s 720p clip is tens of
    thousands of tokens, and the cost grows with the square of that. So the
    kernel choice moves the total more than anything else that is free.

    Set globally rather than per-call: `attention_backend` is a context manager
    intended to scope a single forward, but the pipeline runs its own loop, and
    the setting has to survive for the whole of it.
    """
    if not name:
        return
    try:
        from diffusers import set_attention_backend

        set_attention_backend(name)
    except Exception as exc:  # noqa: BLE001 - unavailable backend is not fatal
        # The default SDPA path stays in place, which is correct but slower.
        log.warning("attention_backend_unavailable", backend=name, error=str(exc))
        return
    log.info("attention_backend_set", backend=name)


def compile_transformers(pipeline: Any) -> None:
    """torch.compile the denoising transformers.

    Only the transformers: they are the modules called repeatedly with a stable
    shape, which is exactly what compilation pays off on. The VAE runs once per
    render and the text encoder once per prompt, so compiling them buys a few
    seconds and costs a few minutes.

    `mode="max-autotune-no-cudagraphs"` because CUDA graphs and the CPU offload
    hooks disagree - graphs capture the weights at their addresses at capture
    time, and offload moves them.
    """
    torch = torch_module()
    for name in ("transformer", "transformer_2"):
        module = getattr(pipeline, name, None)
        if module is None:
            continue
        try:
            compiled = torch.compile(
                module, mode="max-autotune-no-cudagraphs", fullgraph=False
            )
            setattr(pipeline, name, compiled)
        except Exception as exc:  # noqa: BLE001
            log.warning("compile_failed", component=name, error=str(exc))
            continue
        log.info("compiled", component=name)


# Quantization now lives in Wan22Backend._quantize, applied after the LoRAs are
# fused rather than during `from_pretrained`. A14B needs it to fit on 24GB at
# all, so it is no longer an optional extra worth describing in a comment.
