"""Run one generation directly, bypassing the queue.

    python -m scripts.bench_generate [image] [profile] [steps] [seconds]

Exists so the model can be exercised without a job, a database, or the queue in
the way - which is what you want when the question is "does the model work at
all" rather than "does the pipeline work". Omit the image for a text-to-video
run.

Prints peak VRAM and wall clock, the two numbers needed to pick a VRAM profile
and to replace the placeholder estimates in apps/web/lib/models.ts.
"""

from __future__ import annotations

import logging
import pathlib
import sys
import time

import structlog

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
)


def main() -> None:
    args = [a for a in sys.argv[1:]]
    image = pathlib.Path(args[0]) if args and not args[0].isdigit() else None
    rest = args[1:] if image else args

    profile = rest[0] if len(rest) > 0 else "workstation"
    steps = int(rest[1]) if len(rest) > 1 else 10
    seconds = float(rest[2]) if len(rest) > 2 else 2.0

    import torch

    from worker.backends.base import GenerationRequest
    from worker.backends.wan22 import Wan22Backend
    from worker.config import settings
    from worker.db import AspectRatio, Resolution

    s = settings()
    object.__setattr__(s, "wan_vram_profile", profile)
    object.__setattr__(s, "wan_inference_steps", steps)

    workdir = pathlib.Path("./workspace/bench")
    workdir.mkdir(parents=True, exist_ok=True)

    print(f"profile={profile} steps={steps} seconds={seconds} image={image}", flush=True)
    started = time.time()

    result = Wan22Backend().generate(
        GenerationRequest(
            job_id="bench",
            prompt="cinematic portrait, warm golden hour light",
            negative_prompt=None,
            seed=42,
            duration_seconds=seconds,
            aspect_ratio=AspectRatio.SQUARE,
            resolution=Resolution.HD,
            condition_image=image,
            workdir=workdir,
        )
    )

    elapsed = time.time() - started
    print(f"OK {elapsed:.1f}s -> {result.video_path}", flush=True)
    print(f"   {result.video_path.stat().st_size} bytes", flush=True)
    print(f"   metadata: {result.metadata}", flush=True)
    print(
        f"   peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
