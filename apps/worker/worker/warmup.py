"""Pre-download model weights.

    python -m worker.warmup            # both models
    python -m worker.warmup wan22      # just one

Without this, the first job of a cold deployment downloads tens of GB *inside*
the generation stage, where it counts against `GENERATION_TIMEOUT_SECONDS` and
against the reaper's stuck-job threshold. On a slow connection that fails a job
the user paid for, for reasons that have nothing to do with their request.

Run it once after deploying, before pointing traffic at the worker.
"""

from __future__ import annotations

import logging
import sys
import time

import structlog

from .config import configure_hf_cache, configure_hf_offline, settings

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
)

log = structlog.get_logger(__name__)

def _wan_repos() -> list[tuple[str, list[str] | None]]:
    """Every repository a render can reach for, given the current task.

    Both checkpoints, not one: text-to-video and image-to-video are separate
    27B repositories, and which one a job wants is decided by whether it carried
    an image. Warming only one would leave half of all jobs downloading ~60GB
    inside the generation stage - exactly the failure this module exists to
    prevent.
    """
    from .backends.wan22 import Wan22Backend

    s = settings()
    backend = Wan22Backend()
    # Resolved through the backend so an override in .env is warmed rather than
    # the official repository it replaced - otherwise warmup downloads 235GB
    # and the first render then downloads the mirror as well.
    # dict.fromkeys rather than set(): the two modes could point at one repo,
    # and this keeps that to a single download without depending on set order.
    repos: list[tuple[str, list[str] | None]] = [
        (repo, None)
        for repo in dict.fromkeys(backend._model_id(m) for m in ("t2v", "i2v"))
    ]

    if s.wan_fusionx and s.wan_task != "a14B":
        repos.append(
            (
                s.wan_fusionx_repo,
                [s.wan_fusionx_t2v_weight, s.wan_fusionx_i2v_weight],
            )
        )
    if s.wan_lightning:
        # Only the two adapters that belong to the configured variants - the
        # repository also holds several other releases, and pulling all of them
        # wastes bandwidth on weights no render will load.
        patterns = [
            f"{s.wan_lightning_t2v_dir}/*.safetensors",
            f"{s.wan_lightning_i2v_dir}/*.safetensors",
        ]
        repos.append((s.wan_lightning_repo, patterns))
    return repos


REPOS = {
    "wan22": _wan_repos,
    # ~350MB. Small enough that skipping it looks harmless, but the render path
    # runs offline: an uncached classifier fails every image-conditioned job at
    # the moderation gate rather than downloading itself on demand.
    "moderation": lambda: [
        (
            settings().moderation_model,
            # The repo ships both safetensors and a .bin of the same weights.
            ["*.json", "*.txt", "*.safetensors"],
        )
    ],
}


def warm(name: str) -> None:
    import os

    from huggingface_hub import snapshot_download

    # Default read timeout is too tight for multi-GB shards on a residential
    # link; the download resumes, but huggingface_hub gives up after a handful
    # of timeouts and skips every remaining repo in this warmup.
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

    failures: list[tuple[str, Exception]] = []
    for repo, allow_patterns in REPOS[name]():
        log.info("warmup_start", model=name, repo=repo, allow_patterns=allow_patterns)
        started = time.monotonic()
        last_error: Exception | None = None

        # Sequential across repositories on purpose. Two concurrent downloads of
        # the *same* repo deadlock on huggingface_hub's file locks, and the
        # recovery is manual; downloading one at a time makes that impossible
        # rather than merely unlikely.
        for attempt in range(1, 6):
            try:
                path = snapshot_download(
                    repo,
                    allow_patterns=allow_patterns,
                    max_workers=4,
                )
                last_error = None
                log.info(
                    "warmup_done",
                    model=name,
                    repo=repo,
                    path=path,
                    seconds=round(time.monotonic() - started, 1),
                    attempt=attempt,
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                log.warning(
                    "warmup_retry",
                    repo=repo,
                    attempt=attempt,
                    error=str(exc),
                )
                time.sleep(min(30 * attempt, 120))

        if last_error is not None:
            log.error("warmup_repo_failed", repo=repo, error=str(last_error))
            failures.append((repo, last_error))

    if failures:
        names = ", ".join(repo for repo, _ in failures)
        raise RuntimeError(f"warmup incomplete for: {names}")


def main() -> None:
    configure_hf_cache()
    # worker/__init__.py sets offline mode for the render path; this is the one
    # command allowed to reach the Hub, so it opts back out.
    configure_hf_offline(False)
    s = settings()
    log.info("warmup_cache", models_dir=str(s.models_dir.resolve()))

    requested = sys.argv[1:] or list(REPOS)
    unknown = [name for name in requested if name not in REPOS]
    if unknown:
        raise SystemExit(f"Unknown model(s): {unknown}. Known: {list(REPOS)}")

    for name in requested:
        try:
            warm(name)
        except Exception as exc:  # noqa: BLE001 - one model failing must not
            # block the rest of the warmup.
            log.error("warmup_failed", model=name, error=str(exc))


if __name__ == "__main__":
    main()
