"""End-to-end speed harness for the production Wan / FusionX pipeline.

    python -m scripts.bench_speed
    python -m scripts.bench_speed --iters 3 --out /app/workspace/bench/baseline.json

Times GPU work with CUDA events (not wall-clock around async kernels).
Three iterations, median reported. The latent SHA-256 is the regression gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

import structlog

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
)

PROMPT = "cinematic portrait of a woman, warm golden hour light, shallow depth of field"
SEED = 42


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if not ordered:
        return 0.0
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _sha256_tensor(tensor) -> str:
    array = tensor.detach().float().contiguous().cpu().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _sha256_frames(frames) -> str:
    import numpy as np

    digest = hashlib.sha256()
    for frame in frames:
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(
                np.uint8
            )
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _nvml():
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml, handle
    except Exception:
        return None, None


def _sample_util(stop: threading.Event, samples: list[dict]) -> None:
    pynvml, handle = _nvml()
    while not stop.wait(0.2):
        row = {"t": time.perf_counter()}
        try:
            with open("/proc/stat") as fh:
                cpu = fh.readline().split()
            idle = float(cpu[4])
            total = sum(float(x) for x in cpu[1:8])
            row["cpu_idle"] = idle
            row["cpu_total"] = total
        except Exception:
            pass
        if handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                row["gpu_util"] = int(util.gpu)
                row["gpu_mem_util"] = int(util.memory)
            except Exception:
                pass
        samples.append(row)


def _cpu_percent(samples: list[dict]) -> float | None:
    usable = [s for s in samples if "cpu_idle" in s]
    if len(usable) < 2:
        return None
    first, last = usable[0], usable[-1]
    d_idle = last["cpu_idle"] - first["cpu_idle"]
    d_total = last["cpu_total"] - first["cpu_total"]
    if d_total <= 0:
        return None
    return round(100.0 * (1.0 - d_idle / d_total), 1)


def _gpu_percent(samples: list[dict]) -> float | None:
    vals = [s["gpu_util"] for s in samples if "gpu_util" in s]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 1)


def _cuda_ms(torch, start, end) -> float:
    torch.cuda.synchronize()
    return float(start.elapsed_time(end))


def _decode_latents(pipe, latents, torch):
    """Match WanPipeline.__call__ decode, timed separately from sampling."""
    latents = latents.to(pipe.vae.dtype)
    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean)
        .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        .to(latents.device, latents.dtype)
    )
    latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(
        1, pipe.vae.config.z_dim, 1, 1, 1
    ).to(latents.device, latents.dtype)
    latents = latents / latents_std + latents_mean
    video = pipe.vae.decode(latents, return_dict=False)[0]
    return pipe.video_processor.postprocess_video(video, output_type="np")


def _run_once(pipe, torch, *, width, height, frames, steps, guidance, seed, keep_frames=False):
    # Wall-clock around the same `pipe()` the consumer runs. CUDA events and
    # per-step synchronize() plus Accelerate offload hooks previously stalled
    # the first denoise step for tens of minutes at ~25W.
    step_times: list[float] = []
    last = {"t": None}

    def on_step(pipeline, step, timestep, callback_kwargs):
        now = time.perf_counter()
        if last["t"] is not None:
            step_times.append((now - last["t"]) * 1000)
        last["t"] = now
        print(
            f"  step {step} done in {step_times[-1]:.0f}ms"
            if step_times
            else f"  step {step} started",
            flush=True,
        )
        return callback_kwargs

    torch.cuda.reset_peak_memory_stats()
    stop = threading.Event()
    util_samples: list[dict] = []
    sampler = threading.Thread(
        target=_sample_util, args=(stop, util_samples), daemon=True
    )
    sampler.start()

    wall0 = time.perf_counter()
    prompt_embeds, negative_embeds = pipe.encode_prompt(
        prompt=PROMPT,
        negative_prompt=None,
        do_classifier_free_guidance=guidance > 1.0,
        num_videos_per_prompt=1,
    )
    torch.cuda.synchronize()
    preprocess_ms = (time.perf_counter() - wall0) * 1000
    print(
        f"  encoded prompt, peak {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
        flush=True,
    )

    sample0 = time.perf_counter()
    last["t"] = sample0
    output = pipe(
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_embeds,
        height=height,
        width=width,
        num_frames=frames,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=torch.Generator().manual_seed(seed),
        output_type="latent",
        callback_on_step_end=on_step,
        callback_on_step_end_tensor_inputs=["latents"],
    )
    torch.cuda.synchronize()
    sampling_ms = (time.perf_counter() - sample0) * 1000
    latents = output.frames if hasattr(output, "frames") else output[0]

    vae0 = time.perf_counter()
    frames_out = _decode_latents(pipe, latents, torch)
    torch.cuda.synchronize()
    vae_ms = (time.perf_counter() - vae0) * 1000
    wall = time.perf_counter() - wall0
    stop.set()
    sampler.join(timeout=1.0)

    video = frames_out[0] if isinstance(frames_out, (list, tuple)) else frames_out
    if hasattr(video, "shape") and video.ndim == 4:
        frame_list = list(video)
    else:
        frame_list = video

    result = {
        "wall_s": round(wall, 3),
        "preprocess_ms": round(preprocess_ms, 2),
        "sampling_ms": round(sampling_ms, 2),
        "vae_ms": round(vae_ms, 2),
        "per_step_ms": [round(x, 2) for x in step_times],
        "per_step_median_ms": round(_median(step_times), 2) if step_times else None,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "gpu_util_pct": _gpu_percent(util_samples),
        "cpu_util_pct": _cpu_percent(util_samples),
        "latent_sha256": _sha256_tensor(latents),
        "frames_sha256": _sha256_frames(frame_list),
        "num_frames_out": len(frame_list),
    }
    if keep_frames:
        result["frames"] = frame_list
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--resolution", choices=("SD", "HD"), default="SD")
    parser.add_argument("--out", default="/app/workspace/bench/baseline.json")
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()

    import torch

    from worker.backends.loading import resolve_dimensions
    from worker.backends.wan22 import SHORT_EDGE_PX, Wan22Backend, snap_num_frames
    from worker.config import settings
    from worker.db import AspectRatio, Resolution
    from worker.gpu import load as gpu_load

    s = settings()
    seconds = args.seconds if args.seconds is not None else s.wan_max_seconds
    resolution = Resolution.SD if args.resolution == "SD" else Resolution.HD
    short_edge = SHORT_EDGE_PX[resolution]
    width, height = resolve_dimensions(AspectRatio.LANDSCAPE, short_edge, 16)
    frames = snap_num_frames(seconds, s.wan_max_seconds)
    steps = s.wan_inference_steps
    guidance = s.wan_guidance_scale

    backend = Wan22Backend()
    print(
        json.dumps(
            {
                "label": args.label,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "arch": torch.cuda.get_arch_list(),
                "device": torch.cuda.get_device_name(0),
                "task": s.wan_task,
                "quantization": s.wan_quantization,
                "vram_profile": s.wan_vram_profile,
                "attention": s.wan_attention_backend,
                "cache": s.wan_cache,
                "compile": s.wan_compile,
                "fusionx": s.wan_fusionx,
                "steps": steps,
                "guidance": guidance,
                "flow_shift": s.wan_flow_shift,
                "width": width,
                "height": height,
                "frames": frames,
                "seconds": seconds,
            },
            indent=2,
        ),
        flush=True,
    )

    load_start = torch.cuda.Event(enable_timing=True)
    load_end = torch.cuda.Event(enable_timing=True)
    wall_load0 = time.perf_counter()
    load_start.record()
    pipe = gpu_load(backend._cache_key("t2v"), lambda: backend._build_pipeline("t2v"))
    load_end.record()
    torch.cuda.synchronize()
    load_ms = _cuda_ms(torch, load_start, load_end)
    load_wall_s = time.perf_counter() - wall_load0
    print(
        f"loaded in {load_wall_s:.1f}s wall / {load_ms:.0f}ms cuda",
        flush=True,
    )

    runs = []
    for i in range(args.iters):
        print(f"iter {i + 1}/{args.iters} starting", flush=True)
        result = _run_once(
            pipe,
            torch,
            width=width,
            height=height,
            frames=frames,
            steps=steps,
            guidance=guidance,
            seed=SEED,
        )
        result["iter"] = i + 1
        runs.append(result)
        print(json.dumps(result, indent=2), flush=True)

    numeric = [
        "wall_s",
        "preprocess_ms",
        "sampling_ms",
        "vae_ms",
        "per_step_median_ms",
        "peak_vram_gb",
        "gpu_util_pct",
        "cpu_util_pct",
    ]
    median = {
        key: _median([r[key] for r in runs if r.get(key) is not None])
        for key in numeric
    }
    hashes = {r["latent_sha256"] for r in runs}
    artifact = {
        "label": args.label,
        "load_wall_s": round(load_wall_s, 3),
        "load_cuda_ms": round(load_ms, 2),
        "settings": {
            "steps": steps,
            "guidance": guidance,
            "width": width,
            "height": height,
            "frames": frames,
            "quantization": s.wan_quantization,
            "vram_profile": s.wan_vram_profile,
            "attention": s.wan_attention_backend,
            "cache": s.wan_cache,
            "compile": s.wan_compile,
        },
        "median": {k: round(v, 3) if isinstance(v, float) else v for k, v in median.items()},
        "latent_sha256_stable": len(hashes) == 1,
        "latent_sha256": sorted(hashes),
        "frames_sha256": sorted({r["frames_sha256"] for r in runs}),
        "runs": runs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"wrote {out}", flush=True)
    print(json.dumps(artifact["median"], indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
