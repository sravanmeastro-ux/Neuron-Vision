"""Orphaned-job reaper.

A single-GPU box has one failure mode that no in-process retry can cover: the
worker dies mid-render (OOM killer, driver reset, power cut). The job row is
left in GENERATING forever, its credits reserved, and the user watches a
progress bar that will never move.

The supervisor restarts the worker process; this sweep cleans up after it.
Anything whose heartbeat has gone stale gets failed and refunded.

Run periodically: `python -m worker.reaper` from cron, or the loop in main.py's
lifespan.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import structlog
from sqlalchemy import func, select

from .config import settings
from .credits import refund_credits
from .db import ErrorKind, Job, JobStatus, session_scope
from .queue import enqueue_pipeline, job_queue
from .state import mark_failed

log = structlog.get_logger(__name__)

IN_FLIGHT = (
    JobStatus.GENERATING,
    JobStatus.POST_PROCESSING,
)


def reap_stuck_jobs() -> int:
    """Fail and refund jobs whose worker died. Returns how many were reaped."""
    s = settings()
    cutoff = datetime.now(UTC) - timedelta(
        seconds=s.stuck_job_threshold_seconds
    )

    with session_scope() as session:
        # transition() sets heartbeat_at atomically with every status change,
        # so in practice an IN_FLIGHT job always has one. COALESCE is the
        # actual defense for the case it doesn't - a prior version of this
        # query required heartbeat_at IS NOT NULL, which did the opposite of
        # what its comment claimed: a job that somehow reached an IN_FLIGHT
        # status with a null heartbeat was *excluded* from the sweep and could
        # never be reaped.
        liveness = func.coalesce(Job.heartbeat_at, Job.created_at)
        stuck = list(
            session.scalars(
                select(Job).where(
                    Job.status.in_(IN_FLIGHT),
                    liveness < cutoff,
                )
            )
        )
        stuck_ids = [(job.id, job.status.value) for job in stuck]

    for job_id, status in stuck_ids:
        log.warning("reaping_stuck_job", job_id=job_id, stuck_in=status)
        mark_failed(
            job_id,
            "This render was interrupted and could not be recovered. "
            "Your credits have been returned.",
            ErrorKind.TRANSIENT,
        )
        refund_credits(job_id, "reaped: worker died mid-render")

    return len(stuck_ids)


def requeue_orphaned_jobs() -> int:
    """Re-enqueue QUEUED jobs that Redis has lost.

    Happens when the web app's enqueue call failed after committing the row, or
    when Redis was flushed. Postgres is the source of truth for what should
    run, so anything QUEUED and absent from the queue gets put back.
    """
    with session_scope() as session:
        queued = list(
            session.scalars(select(Job).where(Job.status == JobStatus.QUEUED))
        )
        # Kept alongside the ids so a requeued long render gets the same
        # scaled timeout the original enqueue gave it, rather than dropping
        # back to the single-segment default and being killed part-way.
        durations = {job.id: job.duration_seconds for job in queued}
        queued_ids = [job.id for job in queued]

    if not queued_ids:
        return 0

    registry_ids = set(job_queue().job_ids)
    # Jobs mid-retry are held in RQ's scheduled registry, not the ready queue;
    # re-enqueuing those would run them twice.
    scheduled_ids = set(job_queue().scheduled_job_registry.get_job_ids())
    started_ids = set(job_queue().started_job_registry.get_job_ids())
    known = registry_ids | scheduled_ids | started_ids

    requeued = 0
    for job_id in queued_ids:
        if job_id not in known:
            log.warning("requeueing_orphaned_job", job_id=job_id)
            enqueue_pipeline(job_id, durations.get(job_id))
            requeued += 1

    return requeued


def promote_scheduled_jobs() -> int:
    """Move retries whose backoff has elapsed onto the ready queue.

    Normally RQ's own scheduler does this, but it is started via multiprocessing
    and cannot survive Windows' spawn semantics (the Redis connection holds an
    unpicklable thread lock). Without something doing this, a job that fails
    transiently would sit in the scheduled registry forever instead of retrying.

    Harmless on platforms where the real scheduler is running: it claims due
    jobs atomically, so at worst one of the two gets there first.
    """
    import sys

    if sys.platform != "win32":
        return 0

    queue = job_queue()
    registry = queue.scheduled_job_registry
    # RQ scores this registry by Unix timestamp. Passing a datetime reaches
    # redis-py's encoder and raises DataError, which previously took down the
    # whole sweep - including the stuck-job reaping that runs alongside it.
    now = int(datetime.now(UTC).timestamp())

    promoted = 0
    for job_id in registry.get_jobs_to_schedule(now, chunk_size=50):
        try:
            job = queue.fetch_job(job_id)
            if job is None:
                registry.remove(job_id)
                continue
            registry.remove(job)
            queue.enqueue_job(job)
            promoted += 1
            log.info("promoted_scheduled_retry", job_id=job_id)
        except Exception as exc:  # noqa: BLE001 - one bad job must not stop the sweep
            log.warning("promote_failed", job_id=job_id, error=str(exc))

    return promoted


def sweep() -> dict[str, int]:
    return {
        "reaped": reap_stuck_jobs(),
        "requeued": requeue_orphaned_jobs(),
        "promoted": promote_scheduled_jobs(),
    }


def run_forever(interval_seconds: int = 120) -> None:
    log.info("reaper_started", interval_seconds=interval_seconds)
    while True:
        try:
            result = sweep()
            if result["reaped"] or result["requeued"]:
                log.info("reaper_sweep", **result)
        except Exception as exc:  # noqa: BLE001 - the reaper must never die
            log.exception("reaper_sweep_failed", error=str(exc))
        time.sleep(interval_seconds)


if __name__ == "__main__":
    run_forever()
