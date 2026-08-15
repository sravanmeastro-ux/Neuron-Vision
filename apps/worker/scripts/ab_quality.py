"""Measure whether an accelerator actually is visually indistinguishable.

    python -m scripts.ab_quality                     # sweep the usual set
    python -m scripts.ab_quality --only cache_block  # one configuration

Every speed-up in this backend except step distillation is an approximation:
fp8 rounds the weights, a different attention kernel reorders reductions, and
the transformer cache reuses a result rather than recomputing it. Each is
*intended* to be imperceptible, and "intended" is not a measurement.

So this renders the same prompt at the same seed twice - once with every
accelerator off, which is the reference, and once with a named configuration -
and compares them frame by frame. The comparison is the point: two renders that
merely both look fine prove nothing, because diffusion output varies for
reasons that have nothing to do with the accelerator.

Acceptance is mean SSIM >= 0.98 with no single frame below 0.95. SSIM rather
than PSNR alone because PSNR is dominated by imperceptible high-frequency
noise, and it is the structural change - a face drifting, a limb moving - that
would actually be visible.

Renders are slow. Use --seconds to shorten the clip while sweeping thresholds,
then confirm the chosen setting at full length: caching error accumulates over
the schedule, so a 2s clip is an optimistic result, not a representative one.
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

# zip_longest, not zip: silently truncating would score two clips of different
# lengths as a perfect match on their overlap, which is exactly the kind of pass
# that would hide a real bug in an accelerator.
from itertools import zip_longest

import structlog

structlog.configure(
    processors=[structlog.processors.add_log_level, structlog.dev.ConsoleRenderer()],
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
)

PROMPT = (
    "a woman turning to look at the camera, city street at night, "
    "neon signs behind her, shallow depth of field"
)

# Every accelerator off. This is the reference every candidate is scored
# against, and the only configuration here that is not an approximation.
REFERENCE = {
    "wan_cache": "none",
    "wan_quantization": "none",
    "wan_attention_backend": "",
    "wan_compile": False,
    "wan_lightning": False,
}

# Each candidate is the reference plus one change, so a failure names its own
# cause. Stacking them is a separate question, asked once the parts pass.
CANDIDATES: dict[str, dict] = {
    "fp8": {"wan_quantization": "fp8"},
    "attn_cudnn": {"wan_attention_backend": "_native_cudnn"},
    "attn_sage": {"wan_attention_backend": "sage"},
    "cache_block": {"wan_cache": "block", "wan_cache_threshold": 0.05},
    "cache_block_loose": {"wan_cache": "block", "wan_cache_threshold": 0.1},
    "cache_faster": {"wan_cache": "faster"},
    # What the deployment is expected to actually run.
    "shipping": {
        "wan_quantization": "fp8",
        "wan_attention_backend": "_native_cudnn",
        "wan_cache": "block",
        "wan_cache_threshold": 0.05,
    },
}

MEAN_SSIM_FLOOR = 0.98
FRAME_SSIM_FLOOR = 0.95


def _render(name: str, overrides: dict, args) -> tuple[pathlib.Path, float]:
    """Render one clip under `overrides`, returning its path and wall clock."""
    from worker.backends.base import GenerationRequest
    from worker.backends.wan22 import Wan22Backend
    from worker.config import settings
    from worker.db import AspectRatio, Resolution
    from worker.gpu import unload

    s = settings()
    applied = {**REFERENCE, **overrides}
    for key, value in applied.items():
        object.__setattr__(s, key, value)

    # The pipeline is rebuilt per configuration - quantization and the cache
    # hook are baked into the resident model, so reusing it would score the
    # previous configuration under the new one's name.
    unload()

    workdir = pathlib.Path(f"./workspace/ab/{name}")
    workdir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    result = Wan22Backend().generate(
        GenerationRequest(
            job_id=f"ab-{name}",
            prompt=PROMPT,
            negative_prompt=None,
            seed=args.seed,
            duration_seconds=args.seconds,
            aspect_ratio=AspectRatio.LANDSCAPE,
            resolution=Resolution.HD,
            condition_image=None,
            workdir=workdir,
        )
    )
    return result.video_path, time.perf_counter() - started


def _frames(path: pathlib.Path):
    """Decode a clip to greyscale float arrays, one per frame."""
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    finally:
        capture.release()


def _compare(reference: pathlib.Path, candidate: pathlib.Path) -> dict:
    import numpy as np
    from skimage.metrics import structural_similarity

    scores: list[float] = []
    psnrs: list[float] = []
    for a, b in zip_longest(_frames(reference), _frames(candidate)):
        if a is None or b is None:
            raise SystemExit(
                "the two renders have different frame counts - they are not "
                "comparable; check num_frames and duration are identical"
            )
        if a.shape != b.shape:
            raise SystemExit(
                f"frame size differs ({a.shape} vs {b.shape}) - the two runs are "
                "not comparable, check that resolution settings match"
            )
        scores.append(structural_similarity(a, b, data_range=1.0))
        mse = float(np.mean((a - b) ** 2))
        # Identical frames have no error to report; 100 stands in for infinity.
        psnrs.append(100.0 if mse == 0 else float(10 * np.log10(1.0 / mse)))

    if not scores:
        raise SystemExit("no frames decoded - did either render produce a file?")

    worst = int(min(range(len(scores)), key=lambda i: scores[i]))
    return {
        "frames": len(scores),
        "ssim_mean": round(float(np.mean(scores)), 4),
        "ssim_min": round(float(scores[worst]), 4),
        "worst_frame": worst,
        "psnr_mean": round(float(np.mean(psnrs)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=2.0,
                    help="short while sweeping; confirm the winner at 5.0")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--only", action="append", choices=sorted(CANDIDATES),
                    help="repeatable; default runs all")
    args = ap.parse_args()

    names = args.only or list(CANDIDATES)

    print(f"reference: every accelerator off, {args.seconds}s, seed {args.seed}")
    reference, ref_seconds = _render("reference", {}, args)
    print(f"  rendered in {ref_seconds:.1f}s -> {reference}\n")

    results: dict[str, dict] = {}
    for name in names:
        print(f"{name}: rendering...", flush=True)
        try:
            candidate, seconds = _render(name, CANDIDATES[name], args)
        except Exception as exc:  # noqa: BLE001 - a backend that will not build
            # is a result, not a crash: sage may not compile, fp8 may not fit.
            print(f"  FAILED to render: {exc}\n")
            results[name] = {"error": str(exc)}
            continue

        metrics = _compare(reference, candidate)
        metrics["seconds"] = round(seconds, 1)
        metrics["speedup"] = round(ref_seconds / seconds, 2) if seconds else None
        passed = (
            metrics["ssim_mean"] >= MEAN_SSIM_FLOOR
            and metrics["ssim_min"] >= FRAME_SSIM_FLOOR
        )
        metrics["indistinguishable"] = passed
        results[name] = metrics

        print(
            f"  {'PASS' if passed else 'FAIL'}  "
            f"{metrics['speedup']}x faster  "
            f"SSIM mean {metrics['ssim_mean']} min {metrics['ssim_min']} "
            f"(frame {metrics['worst_frame']})  PSNR {metrics['psnr_mean']} dB\n"
        )

    print("=" * 70)
    print(f"acceptance: mean SSIM >= {MEAN_SSIM_FLOOR}, every frame >= {FRAME_SSIM_FLOOR}")
    print(json.dumps(results, indent=2))

    # Non-zero exit when something claimed to be imperceptible is not, so this
    # can gate a change rather than only inform one.
    failed = [n for n, m in results.items() if m.get("indistinguishable") is False]
    if failed:
        print(f"\nnot indistinguishable: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
