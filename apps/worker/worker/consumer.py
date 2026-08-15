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
    """SimpleWorker on Windows (no fork), the forking Worker elsewhere."""
    return SimpleWorker if sys.platform == "win32" else Worker


def main() -> None:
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
    )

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
