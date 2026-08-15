"""Measure what each acceleration lever is actually worth, on this box.

    python -m scripts.bench_levers [--frames 121] [--short-edge 704] [--full]

Every number in the speed discussion comes from here rather than from a blog
post, because the answers are hardware-specific: attention backends that win on
an H100 can lose on a laptop Blackwell, and a lever worth 30% of the denoising
loop is worth almost nothing if the loop is not where the time goes.

The loop is timed with `output_type="latent"`, which returns before the VAE
runs. That separation matters: VAE decode at 121 frames is a fixed cost that no
step-count change can touch, so folding it into the per-step number would make
step reductions look better than they are.

Per-step cost is measured as a *slope* - time(n2 steps) minus time(n1 steps),
divided by the difference - so scheduler setup, text encoding and the first
call's lazy allocations all cancel out instead of being amortised into it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import time

import structlog

structlog.configure(
    processors=[structlog.processors.add_log_level, structlog.dev.ConsoleRenderer()],
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
)

PROMPT = "cinematic portrait of a woman, warm golden hour light, shallow depth of field"


def _sync(torch) -> None:
    torch.cuda.synchronize()


def _peak_gb(torch) -> float:
    return torch.cuda.max_memory_allocated() / 1024**3


@contextlib.contextmanager
def _attention_backend(name: str | None):
    """Swap diffusers' attention backend for the duration of a block.

    Silently yields without changing anything when the backend is unavailable,
    so a box without SageAttention still runs the rest of the sweep instead of
    dying halfway through a twenty-minute measurement.
    """
    if not name:
        yield True
        return
    try:
        from diffusers.models.attention_dispatch import attention_backend

        with attention_backend(name):
            yield True
        return
    except Exception as exc:  # noqa: BLE001 - any failure means "not available"
        print(f"    ! attention backend {name!r} unavailable: {exc}")
        yield False


def _time_loop(pipe, torch, *, steps, frames, width, height, guidance, backend=None):
    """Wall-clock the denoising loop only, with the VAE left out of it."""
    kwargs = dict(
        prompt=PROMPT,
        height=height,
        width=width,
        num_frames=frames,
        num_inference_steps=steps,
        guidance_scale=guidance,
        output_type="latent",
        generator=torch.Generator().manual_seed(0),
    )
    with _attention_backend(backend) as ok:
        if not ok:
            return None
        _sync(torch)
        started = time.perf_counter()
        pipe(**kwargs)
        _sync(torch)
        return time.perf_counter() - started


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=121, help="121 = 5s at 24fps")
    ap.add_argument("--short-edge", type=int, default=704)
    ap.add_argument("--low", type=int, default=2, help="steps for the low sample")
    ap.add_argument("--high", type=int, default=5, help="steps for the high sample")
    ap.add_argument("--full", action="store_true", help="also time a VAE decode")
    args = ap.parse_args()

    import torch

    from worker.backends.loading import resolve_dimensions
    from worker.backends.wan22 import Wan22Backend
    from worker.config import settings
    from worker.db import AspectRatio

    s = settings()
    width, height = resolve_dimensions(AspectRatio.LANDSCAPE, args.short_edge, 16)

    print(f"target      : {width}x{height}, {args.frames} frames "
          f"({args.frames / 24:.1f}s at 24fps)")
    print(f"config      : steps={s.wan_inference_steps} cfg={s.wan_guidance_scale} "
          f"profile={s.wan_vram_profile}")
    print()

    t0 = time.perf_counter()
    pipe = Wan22Backend()._build_pipeline("t2v")
    print(f"model load  : {time.perf_counter() - t0:.1f}s")

    results: dict[str, object] = {}

    # Warm up: first call pays for lazy CUDA context, autotuning and any
    # offload hooks moving weights across PCIe for the first time.
    print("warmup      : ...", end="", flush=True)
    _time_loop(pipe, torch, steps=1, frames=args.frames, width=width,
               height=height, guidance=s.wan_guidance_scale)
    print(" done")

    def sweep(label: str, *, guidance: float, backend: str | None = None) -> None:
        lo = _time_loop(pipe, torch, steps=args.low, frames=args.frames, width=width,
                        height=height, guidance=guidance, backend=backend)
        if lo is None:
            results[label] = None
            return
        hi = _time_loop(pipe, torch, steps=args.high, frames=args.frames, width=width,
                        height=height, guidance=guidance, backend=backend)
        per_step = (hi - lo) / (args.high - args.low)
        fixed = lo - per_step * args.low
        results[label] = {"per_step_s": round(per_step, 3), "fixed_s": round(fixed, 2)}
        print(f"  {label:<28} {per_step:6.2f} s/step   (fixed {fixed:5.1f}s)")

    print("\ndenoising loop, seconds per step:")
    sweep("baseline (cfg on)", guidance=s.wan_guidance_scale)
    sweep("cudnn attention", guidance=s.wan_guidance_scale, backend="_native_cudnn")
    sweep("sage attention", guidance=s.wan_guidance_scale, backend="sage")
    # Guidance off is not a shipping option - the distilled weights are what
    # would make it valid, and they are off - but it is the cleanest measure of
    # what the unconditional pass costs, which is what FasterCache attacks.
    sweep("cfg off (reference only)", guidance=1.0)

    # Caching gets its own pass because it cannot be swept like the others: it
    # is installed on the transformers at build time, so each setting needs the
    # pipeline rebuilt rather than a keyword changed.
    #
    # Its saving is also not uniform across the schedule - it skips more steps
    # late than early - so the two-point slope reports an average over the
    # sampled range rather than a per-step constant. That is still the right
    # number for projecting a whole render, which is what it is used for.
    print("\nwith transformer caching:")
    for label, overrides in (
        ("block cache @0.05", {"wan_cache": "block", "wan_cache_threshold": 0.05}),
        ("block cache @0.10", {"wan_cache": "block", "wan_cache_threshold": 0.10}),
        ("faster cache", {"wan_cache": "faster"}),
    ):
        for key, value in overrides.items():
            object.__setattr__(s, key, value)
        try:
            cached = Wan22Backend()._build_pipeline("t2v")
        except Exception as exc:  # noqa: BLE001
            print(f"  {label:<28} unavailable: {exc}")
            continue
        lo = _time_loop(cached, torch, steps=args.low, frames=args.frames,
                        width=width, height=height, guidance=s.wan_guidance_scale)
        hi = _time_loop(cached, torch, steps=args.high, frames=args.frames,
                        width=width, height=height, guidance=s.wan_guidance_scale)
        per_step = (hi - lo) / (args.high - args.low)
        results[label] = {"per_step_s": round(per_step, 3)}
        print(f"  {label:<28} {per_step:6.2f} s/step")
        del cached
        torch.cuda.empty_cache()
    object.__setattr__(s, "wan_cache", "none")

    print("\n  Speed only. Whether any of these is *indistinguishable* is a"
          "\n  separate question, and the one that decides whether the speed is"
          "\n  usable - run scripts/ab_quality.py for that.")

    if args.full:
        print("\nVAE decode (the fixed cost step counts cannot touch):")
        lat = pipe(
            prompt=PROMPT, height=height, width=width, num_frames=args.frames,
            num_inference_steps=1, guidance_scale=1.0, output_type="latent",
            generator=torch.Generator().manual_seed(0),
        ).frames
        _sync(torch)
        t = time.perf_counter()
        pipe.vae.decode(lat.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor
                        if hasattr(pipe.vae.config, "scaling_factor") else lat)
        _sync(torch)
        decode = time.perf_counter() - t
        results["vae_decode_s"] = round(decode, 2)
        print(f"  decode {args.frames} frames        {decode:6.1f} s")

    results["peak_vram_gb"] = round(_peak_gb(torch), 2)
    print(f"\npeak VRAM   : {results['peak_vram_gb']} GB")

    # Project the numbers onto the shipped settings so the table means something.
    base = results.get("baseline (cfg on)")
    if isinstance(base, dict):
        print("\nprojected wall clock for one 5s render:")
        for steps, label in ((s.wan_inference_steps, f"{s.wan_inference_steps} steps, cfg on"),
                             (3, "3 steps, cfg off (distilled)")):
            src = results.get("cfg off (guidance=1)") if steps == 3 else base
            if not isinstance(src, dict):
                continue
            loop = src["per_step_s"] * steps + src["fixed_s"]
            print(f"  {label:<30} {loop:6.1f}s loop"
                  + (f" + {results['vae_decode_s']}s decode" if args.full else ""))

    print("\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    sys.exit(main())
