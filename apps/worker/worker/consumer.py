"""RQ consumer entry point.

    python -m worker.consumer

Exists instead of plain `rq worker` because RQ's default Worker forks a child
per job, and Windows has no fork(). There, SimpleWorker runs the job inside the
worker process instead.

That difference matters operationally: with SimpleWorker a segfault or CUDA
crash takes the whole consumer down rather than one job, so a supervisor that
restarts it is not optional on Windows. The reaper then fails and refunds
whatever job was in flight (see reaper.py).

Concurrency is one process by design - the box has a single GPU, and a second
consumer would only produce two renders fighting over the same VRAM.
"""

from __future__ import annotations

import logging
import os
import sys

import structlog
from rq import Queue, Worker
from rq.worker import SimpleWorker

from .config import configure_hf_cache, settings
from .queue import redis_connection

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
)

log = structlog.get_logger(__name__)


def worker_class() -> type[Worker]:
    """SimpleWorker when the GPU checkpoint must stay resident.

    RQ's default Worker forks a child per job. That is correct for a CPU
    worker and wrong here: the child loads 27B of weights, renders, then
    exits, so the next job pays the ~7 minute load again. SimpleWorker runs
    the job in this process so gpu.py's LRU actually survives.

    A CUDA crash still takes the whole consumer down. Docker restarts it;
    the reaper refunds whatever was in flight.
    """
    if settings().resident_gpu_worker:
        return SimpleWorker
    return SimpleWorker if sys.platform == "win32" else Worker


def _warmup_resident_model() -> None:
    """Load T2V before the first user job so a 5s clip can hit the 4-minute target.

    Image-to-video is left cold: most jobs are text-only, and warming both
    would just evict T2V (LRU-of-1) before anyone queued anything.
    """
    s = settings()
    if not s.wan_warmup_on_start:
        return
    log.info("gpu_warmup_start", mode="t2v")
    try:
        from .backends.wan22 import Wan22Backend
        from .gpu import load as gpu_load

        backend = Wan22Backend()
        gpu_load(backend._cache_key("t2v"), lambda: backend._build_pipeline("t2v"))
    except Exception as exc:  # noqa: BLE001 - a failed warmup must not kill the consumer
        log.warning("gpu_warmup_failed", error=str(exc))
        return
    log.info("gpu_warmup_ready", mode="t2v")


def main() -> None:
    # Set again here so a compose/env miss cannot leave Dynamo wrapping
    # Accelerate's offload hooks. Must be true before the first torch import
    # inside a job.
    if not settings().wan_compile:
        os.environ["TORCHDYNAMO_DISABLE"] = "1"

    s = settings()
    s.workspace_dir.mkdir(parents=True, exist_ok=True)
    configure_hf_cache()

    connection = redis_connection()
    queue = Queue(s.queue_name, connection=connection)
    cls = worker_class()

    log.info(
        "consumer_starting",
        queue=s.queue_name,
        worker_class=cls.__name__,
        platform=sys.platform,
        models_dir=str(s.models_dir.resolve()),
        resident=s.resident_gpu_worker,
    )

    _warmup_resident_model()

    # with_scheduler spawns a scheduler via multiprocessing. Windows uses spawn
    # rather than fork, and the Redis connection carries a thread lock that
    # cannot be pickled, so it dies at startup. The reaper promotes due retries
    # instead (see reaper.promote_scheduled_jobs).
    use_scheduler = sys.platform != "win32"

    cls([queue], connection=connection).work(
        with_scheduler=use_scheduler,
        logging_level="INFO",
    )


if __name__ == "__main__":
    main()
