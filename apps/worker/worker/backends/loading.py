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


def apply_memory_strategy(
    pipeline: Any, profile: VramProfile, *, pin_dit: bool = False
) -> None:
    """Configure offloading for an already-constructed diffusers pipeline.

    Workstation normally uses Accelerate component offload. When compile /
    CUDA graphs / inference_mode wrap the DiT, pin it on CUDA instead so
    those wrappers never see `module.to()`.
    """
    if profile is VramProfile.FULL:
        pipeline.to("cuda")
        return

    if profile is VramProfile.WORKSTATION:
        if pin_dit:
            pin_dit_offload_helpers(pipeline)
        else:
            _offload(pipeline, "enable_model_cpu_offload")
        return

    _offload(pipeline, "enable_sequential_cpu_offload")


def pin_dit_offload_helpers(pipeline: Any) -> None:
    """Leave the denoising transformer(s) on CUDA; CPU-offload everything else.

    `enable_model_cpu_offload` starts with `pipeline.to("cpu")`, which moves
    torchao fp8 DiT weights and then cannot put them back. Do not call it.
    Also do not set `_all_hooks`: WanPipeline would re-enter that path at the
    end of every `__call__` via `maybe_free_model_hooks`.
    """
    device = "cuda"
    pinned: list[str] = []
    for name in ("transformer", "transformer_2"):
        module = getattr(pipeline, name, None)
        if module is None:
            continue
        module.to(device)
        pinned.append(name)

    helpers: list[str] = []
    for name in ("text_encoder", "text_encoder_2", "image_encoder", "vae"):
        module = getattr(pipeline, name, None)
        if module is None:
            continue
        _wrap_cuda_during_forward(module, device)
        helpers.append(name)

    log.info("dit_pinned_helpers_offloaded", dit=pinned, helpers=helpers)


def _wrap_cuda_during_forward(module: Any, device) -> None:
    """Run this component on GPU for one forward, then park it in RAM."""
    if getattr(module, "_nv_cuda_during_forward", False):
        return
    inner = module.forward

    def forward(*args, **kwargs):
        torch = torch_module()
        module.to(device)
        try:
            return inner(*args, **kwargs)
        finally:
            module.to("cpu")
            torch.cuda.empty_cache()

    module.forward = forward
    module._nv_cuda_during_forward = True


def wrap_dit_inference_mode(pipeline: Any) -> None:
    """inference_mode on the DiT only — not the pipeline, which still moves T5/VAE."""
    torch = torch_module()
    for name in ("transformer", "transformer_2"):
        module = getattr(pipeline, name, None)
        if module is None or getattr(module, "_nv_inference_mode", False):
            continue
        inner = module.forward

        def forward(*args, _inner=inner, **kwargs):
            with torch.inference_mode():
                return _inner(*args, **kwargs)

        module.forward = forward
        module._nv_inference_mode = True
        log.info("inference_mode_on_dit", component=name)


def _offload(pipeline: Any, method: str) -> None:
    strategy = getattr(pipeline, method, None)
    if strategy is None:
        log.warning("offload_unsupported", method=method, fallback="to('cuda')")
        pipeline.to("cuda")
        return
    strategy()
    log.info("offload_enabled", method=method)


def apply_attention_backend(name: str, pipeline: Any | None = None) -> None:
    """Select the attention kernel the transformers dispatch to.

    Attention is the dominant cost in a video transformer, because the sequence
    is every latent token of every frame at once - a 5s 720p clip is tens of
    thousands of tokens, and the cost grows with the square of that. So the
    kernel choice moves the total more than anything else that is free.

    diffusers 0.39 moved this off the package root and onto each transformer
    (`module.set_attention_backend`). Calling the old `from diffusers import
    set_attention_backend` logged a warning and silently stayed on SDPA, which
    is why 4 Lightning steps were still taking ~15 minutes on this box.
    """
    requested = (name or "").strip().lower()
    # SageAttention is compiled into the image but segfaults on this sm_120 +
    # fp8 offload stack (see scripts/ab_attention.py). Do not fall back to it.
    candidates: list[str] = []
    for backend in (requested, "_native_cudnn", "_native_flash", "native"):
        if backend and backend not in candidates:
            candidates.append(backend)

    last_error: str | None = None
    for backend in candidates:
        try:
            if _set_attention_backend(backend, pipeline):
                log.info("attention_backend_set", backend=backend, requested=requested or "auto")
                return
        except Exception as exc:  # noqa: BLE001 - unavailable backend is not fatal
            last_error = str(exc)
            log.warning("attention_backend_unavailable", backend=backend, error=last_error)

    log.warning(
        "attention_backend_fallback_sdpa",
        requested=requested or "auto",
        error=last_error,
    )


def _set_attention_backend(backend: str, pipeline: Any | None) -> bool:
    """Apply `backend` to both experts, or via the legacy global helper."""
    applied = False
    if pipeline is not None:
        for attr in ("transformer", "transformer_2"):
            module = getattr(pipeline, attr, None)
            setter = getattr(module, "set_attention_backend", None) if module is not None else None
            if setter is None:
                continue
            setter(backend)
            applied = True
        if applied:
            return True

    try:
        from diffusers import set_attention_backend as set_global
    except ImportError:
        return False
    set_global(backend)
    return True


def inductor_compile_mode(*, cuda_graphs: bool, cache: str) -> str:
    """Pick an inductor mode that does not recapture every denoise step.

    CUDA graphs pin the captured addresses. FirstBlockCache / FasterCache skip
    transformer blocks on some steps, which changes the graph, so graphs only
    run when the cache is off.
    """
    if cuda_graphs and (cache or "none").strip().lower() in ("", "none"):
        return "reduce-overhead"
    return "max-autotune-no-cudagraphs"


def compile_transformers(
    pipeline: Any,
    profile: VramProfile | None = None,
    *,
    cuda_graphs: bool = False,
    cache: str = "none",
) -> None:
    """torch.compile the denoising transformers.

    Only the transformers: they are the modules called repeatedly with a stable
    shape, which is exactly what compilation pays off on. The VAE runs once per
    render and the text encoder once per prompt, so compiling them buys a few
    seconds and costs a few minutes.

    Sequential (consumer) offload moves every layer and cannot be compiled.
    Workstation pins the DiT on CUDA (see pin_dit_offload_helpers), so the
    compiled module never goes through Accelerate `.to()`.
    """
    if profile is VramProfile.CONSUMER:
        log.info("compile_skipped_offload", profile=profile.value)
        return

    mode = inductor_compile_mode(cuda_graphs=cuda_graphs, cache=cache)
    if cuda_graphs and mode != "reduce-overhead":
        log.info("cuda_graphs_skipped_cache", cache=cache, mode=mode)

    torch = torch_module()
    for name in ("transformer", "transformer_2"):
        module = getattr(pipeline, name, None)
        if module is None:
            continue
        try:
            compiled = torch.compile(
                module,
                mode=mode,
                fullgraph=False,
                dynamic=False,
            )
            setattr(pipeline, name, compiled)
        except Exception as exc:  # noqa: BLE001
            log.warning("compile_failed", component=name, error=str(exc))
            continue
        log.info("compiled", component=name, mode=mode)


# Quantization now lives in Wan22Backend._quantize, applied after the LoRAs are
# fused rather than during `from_pretrained`. A14B needs it to fit on 24GB at
# all, so it is no longer an optional extra worth describing in a comment.
