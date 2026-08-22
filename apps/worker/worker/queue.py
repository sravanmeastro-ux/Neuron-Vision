"""RQ queue setup.

Concurrency is deliberately one. The box has a single GPU, so a second worker
process would only produce two renders fighting over the same VRAM and OOM-ing
each other. Throughput comes from a faster model variant, not more workers.
"""

from __future__ import annotations

import math

from redis import Redis
from rq import Queue, Retry

from .config import settings

_redis: Redis | None = None
_queue: Queue | None = None


def redis_connection() -> Redis:
    global _redis
    if _redis is None:
        _redis = Redis.from_url(settings().redis_url)
    return _redis


def job_queue() -> Queue:
    global _queue
    if _queue is None:
        s = settings()
        _queue = Queue(
            s.queue_name,
            connection=redis_connection(),
            # RQ kills the job process at this ceiling. It must exceed the sum
            # of the per-stage timeouts or a legitimately slow render gets
            # reaped mid-flight.
            default_timeout=s.job_timeout_seconds,
        )
    return _queue


def timeout_for(duration_seconds: float | None) -> int:
    """Wall-clock ceiling for a render of this length.

    A fixed timeout stopped being safe the moment videos became longer than one
    pass. The model renders `wan_max_seconds` at a time, so a 30 second video is
    six renders and an hour is 720 - and RQ kills the process at its ceiling
    whether or not the work was progressing. At a flat 90 minutes every long
    render would be killed part-way: hours of GPU burned, nothing delivered, and
    the credits refunded only once the reaper noticed.

    So the budget is per segment. `generation_timeout_seconds` is what one
    render pass is allowed - it existed for exactly this and was, until now,
    never read anywhere - plus a fixed allowance for the parts that happen once
    (model load, upload, transcode) and a slack factor, because the per-segment
    figure is a projection rather than a measurement.

    Note what this produces for the long end: an hour of video is 720 sequential
    passes, and no timeout can make that quick. Segments depend on each other -
    each is conditioned on the last frame of the one before - so they cannot be
    parallelised across GPUs either. The number this returns for 3600 seconds is
    not a bug, it is the honest cost.
    """
    s = settings()
    fixed = max(0, s.job_timeout_seconds - s.generation_timeout_seconds)

    if not duration_seconds or duration_seconds <= s.wan_max_seconds:
        return s.job_timeout_seconds

    segments = math.ceil(duration_seconds / s.wan_max_seconds)
    return int(fixed + segments * s.generation_timeout_seconds * s.job_timeout_slack)


def requeue_started_job(job_id: str, duration_seconds: float | None = None) -> None:
    """Put a job back on the queue after this process's CUDA context died.

    RQ 2.11 stores started work as `job_id:execution_id` in `rq:wip:*`.
    `StartedJobRegistry.remove()` is a stub (`NotImplementedError`), and
    `requeue()` ZREMs `job.id`, which misses the composite key - that is how
    a GPU reset left the job QUEUED in Postgres and STARTED in Redis, so the
    retry never ran. Drop every execution for this job, then enqueue it.
    """
    from rq.exceptions import NoSuchJobError
    from rq.job import Job

    registry = job_queue().started_job_registry
    connection = redis_connection()
    try:
        job = Job.fetch(job_id, connection=connection)
        registry.remove_executions(job)
    except NoSuchJobError:
        pass

    leftovers = [
        f"{jid}:{eid}"
        for jid, eid in registry.get_job_and_execution_ids(cleanup=False)
        if jid == job_id
    ]
    if leftovers:
        connection.zrem(registry.key, *leftovers)

    enqueue_pipeline(job_id, duration_seconds)


def enqueue_pipeline(job_id: str, duration_seconds: float | None = None) -> str:
    """Queue a job for the GPU worker.

    The RQ job id is the database job id, which makes the queue idempotent:
    re-enqueuing a job already waiting replaces it rather than rendering twice.
    """
    s = settings()
    rq_job = job_queue().enqueue(
        "worker.pipeline.run_pipeline",
        job_id,
        job_id=job_id,
        job_timeout=timeout_for(duration_seconds),
        # Backoff between attempts gives a transient cause - a stuck allocation,
        # a storage blip - time to actually clear.
        retry=Retry(max=s.max_attempts, interval=[30, 120, 300]),
        result_ttl=3600,
        failure_ttl=86400,
    )
    return rq_job.id


def queue_depth() -> int:
    return len(job_queue())


def cancel_queued(job_id: str) -> bool:
    """Remove a job that has not started yet. Does not interrupt a live render."""
    from rq.exceptions import NoSuchJobError
    from rq.job import Job as RQJob

    try:
        rq_job = RQJob.fetch(job_id, connection=redis_connection())
    except NoSuchJobError:
        return False

    rq_job.cancel()
    return True
