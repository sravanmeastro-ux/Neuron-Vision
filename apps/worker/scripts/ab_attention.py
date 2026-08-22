"""A/B SageAttention 2 against cuDNN on the production FusionX pipeline.

    python -m scripts.ab_attention
    python -m scripts.ab_attention --seconds 2 --resolution SD

Speed-only gate. SageAttention 2's INT8 QK kernel is not bit-exact vs cuDNN,
so hashes may differ; SSIM decides whether the video still looks the same.
SageAttention 3 (FP4) is not in this comparison.

Stop worker-consumer first so this process owns the GPU. Do not wrap pipe()
in CUDA events: that stalls Accelerate offload.
"""

from __future__ import annotations

import os

# Dynamo compiling Accelerate's `.to()` hooks crashes fp8 CPU offload on this
# 24GB stack. Compile is already off; disable the tracer for the A/B as well.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from worker import sys_compat as _sys_compat  # noqa: F401

import structlog

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
)

from scripts.ab_quality import FRAME_SSIM_FLOOR, MEAN_SSIM_FLOOR  # noqa: E402
from scripts.bench_speed import PROMPT, SEED, _sha256_frames  # noqa: E402

# FP16 PV is the closest SageAttention 2 kernel to full-precision attention.
# Auto `sage` may pick FP8 PV on Blackwell, which is a larger numeric change.
SAGE_BACKEND = "_sage_qk_int8_pv_fp16_cuda"
CUDNN_BACKEND = "_native_cudnn"
MIN_SPEEDUP = 1.05


def _ssim(reference_frames, candidate_frames) -> dict:
    import numpy as np
    from skimage.metrics import structural_similarity

    if len(reference_frames) != len(candidate_frames):
        raise SystemExit(
            f"frame counts differ ({len(reference_frames)} vs "
            f"{len(candidate_frames)}) - not comparable"
        )

    scores: list[float] = []
    psnrs: list[float] = []
    for a, b in zip(reference_frames, candidate_frames, strict=True):
        a_np = np.asarray(a)
        b_np = np.asarray(b)
        if a_np.shape != b_np.shape:
            raise SystemExit(f"frame size differs ({a_np.shape} vs {b_np.shape})")
        a_gray = _gray(a_np)
        b_gray = _gray(b_np)
        scores.append(structural_similarity(a_gray, b_gray, data_range=1.0))
        mse = float(np.mean((a_gray - b_gray) ** 2))
        psnrs.append(100.0 if mse == 0 else float(10 * np.log10(1.0 / mse)))

    worst = int(min(range(len(scores)), key=lambda i: scores[i]))
    return {
        "frames": len(scores),
        "ssim_mean": round(float(np.mean(scores)), 4),
        "ssim_min": round(float(scores[worst]), 4),
        "worst_frame": worst,
        "psnr_mean": round(float(np.mean(psnrs)), 2),
    }


def _gray(frame) -> "object":
    import numpy as np

    arr = np.asarray(frame, dtype=np.float64)
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.ndim == 3:
        if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return arr


def _set_backend(pipe, name: str) -> None:
    from worker.backends.loading import apply_attention_backend

    apply_attention_backend(name, pipe)


def _jsonable(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "frames"}


def _denoise(pipe, torch, *, width, height, frames, steps, guidance, seed) -> dict:
    """Same `pipe(prompt=...)` call the consumer uses. No CUDA events."""
    torch.cuda.reset_peak_memory_stats()
    wall0 = time.perf_counter()
    output = pipe(
        prompt=PROMPT,
        negative_prompt=None,
        height=height,
        width=width,
        num_frames=frames,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=torch.Generator().manual_seed(seed),
    )
    torch.cuda.synchronize()
    sampling_ms = (time.perf_counter() - wall0) * 1000
    video = output.frames[0]
    frame_list = list(video)
    return {
        "sampling_ms": round(sampling_ms, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "frames_sha256": _sha256_frames(frame_list),
        "num_frames_out": len(frame_list),
        "frames": frame_list,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--resolution", choices=("SD", "HD"), default="SD")
    parser.add_argument("--out", default="/app/workspace/bench/ab_attention.json")
    args = parser.parse_args()

    import torch

    from worker.backends.loading import resolve_dimensions
    from worker.backends.wan22 import SHORT_EDGE_PX, Wan22Backend, snap_num_frames
    from worker.config import settings
    from worker.db import AspectRatio, Resolution
    from worker.gpu import load as gpu_load

    try:
        import sageattention  # noqa: F401
    except ImportError:
        print("sageattention is not installed in this image", file=sys.stderr)
        return 1

    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    s = settings()
    resolution = Resolution.SD if args.resolution == "SD" else Resolution.HD
    short_edge = SHORT_EDGE_PX[resolution]
    width, height = resolve_dimensions(AspectRatio.LANDSCAPE, short_edge, 16)
    frames = snap_num_frames(args.seconds, s.wan_max_seconds)
    steps = s.wan_inference_steps
    guidance = s.wan_guidance_scale

    header = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "sage_backend": SAGE_BACKEND,
        "cudnn_backend": CUDNN_BACKEND,
        "quantization": s.wan_quantization,
        "cache": s.wan_cache,
        "compile": s.wan_compile,
        "fusionx": s.wan_fusionx,
        "steps": steps,
        "guidance": guidance,
        "width": width,
        "height": height,
        "frames": frames,
        "seconds": args.seconds,
        "mean_ssim_floor": MEAN_SSIM_FLOOR,
        "frame_ssim_floor": FRAME_SSIM_FLOOR,
        "min_speedup": MIN_SPEEDUP,
        "torchdynamo_disable": os.environ.get("TORCHDYNAMO_DISABLE"),
    }
    print(json.dumps(header, indent=2), flush=True)

    backend = Wan22Backend()
    load0 = time.perf_counter()
    pipe = gpu_load(backend._cache_key("t2v"), lambda: backend._build_pipeline("t2v"))
    print(f"loaded in {time.perf_counter() - load0:.1f}s", flush=True)

    def run(label: str, attn: str) -> dict:
        print(f"{label} ({attn}) starting", flush=True)
        _set_backend(pipe, attn)
        row = _denoise(
            pipe,
            torch,
            width=width,
            height=height,
            frames=frames,
            steps=steps,
            guidance=guidance,
            seed=SEED,
        )
        row["attention"] = attn
        print(json.dumps(_jsonable(row), indent=2), flush=True)
        return row

    try:
        cudnn = run("cudnn", CUDNN_BACKEND)
    except Exception as exc:  # noqa: BLE001
        report = {
            **header,
            "verdict": "keep_cudnn",
            "reason": f"cudnn baseline failed: {exc}",
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        return 1

    try:
        sage = run("sage", SAGE_BACKEND)
    except Exception as exc:  # noqa: BLE001
        report = {
            **header,
            "verdict": "keep_cudnn",
            "reason": f"sage kernel failed: {exc}",
            "cudnn": _jsonable(cudnn),
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        return 1

    metrics = _ssim(cudnn["frames"], sage["frames"])
    speedup = (
        cudnn["sampling_ms"] / sage["sampling_ms"] if sage["sampling_ms"] else None
    )
    quality_ok = (
        metrics["ssim_mean"] >= MEAN_SSIM_FLOOR
        and metrics["ssim_min"] >= FRAME_SSIM_FLOOR
    )
    faster = speedup is not None and speedup >= MIN_SPEEDUP
    hashes_match = cudnn["frames_sha256"] == sage["frames_sha256"]

    if quality_ok and faster:
        verdict = "use_sage"
        reason = (
            f"sage is {speedup:.2f}x faster on denoise and SSIM "
            f"{metrics['ssim_mean']} / min {metrics['ssim_min']}"
        )
        exit_code = 0
    elif not quality_ok:
        verdict = "keep_cudnn"
        reason = (
            f"quality gate failed: SSIM mean {metrics['ssim_mean']} "
            f"min {metrics['ssim_min']} (need {MEAN_SSIM_FLOOR} / {FRAME_SSIM_FLOOR})"
        )
        exit_code = 2
    else:
        verdict = "keep_cudnn"
        reason = (
            f"sage is not faster enough ({speedup:.2f}x, need {MIN_SPEEDUP}x); "
            "cuDNN stays the default"
        )
        exit_code = 3

    report = {
        **header,
        "verdict": verdict,
        "reason": reason,
        "speedup": round(speedup, 3) if speedup else None,
        "latent_hashes_match": hashes_match,
        "quality": metrics,
        "cudnn": _jsonable(cudnn),
        "sage": _jsonable(sage),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("=" * 70, flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
