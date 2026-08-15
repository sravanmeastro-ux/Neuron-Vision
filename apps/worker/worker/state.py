"""Job state transitions.

Every status change goes through here so that the `jobs` row and its
`job_events` audit trail can never disagree, and so the worker's status writes
are all in one place (the web app never writes status past QUEUED).
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog

from .db import ErrorKind, Job, JobEvent, JobStatus, session_scope
from .ids import new_cuid

log = structlog.get_logger(__name__)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def transition(
    job_id: str,
    to_status: JobStatus,
    message: str | None = None,
) -> None:
    """Move a job to a new status and append the matching event row."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            log.warning("transition_missing_job", job_id=job_id)
            return

        from_status = job.status
        job.status = to_status
        job.heartbeat_at = _utcnow()

        if to_status == JobStatus.GENERATING and job.started_at is None:
            job.started_at = _utcnow()

        if to_status in (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED):
            job.completed_at = _utcnow()

        session.add(
            JobEvent(
                id=new_cuid(),
                job_id=job_id,
                from_status=from_status,
                to_status=to_status,
                message=message,
            )
        )

    log.info(
        "job_transition",
        job_id=job_id,
        from_status=from_status.value,
        to_status=to_status.value,
        message=message,
    )


def heartbeat(job_id: str) -> None:
    """Refresh the liveness timestamp the reaper uses to spot orphaned jobs.

    Called between pipeline stages and periodically inside long ones, so a job
    that is genuinely progressing is never mistaken for one whose worker died.
    """
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is not None:
            job.heartbeat_at = _utcnow()


def mark_failed(job_id: str, message: str, kind: ErrorKind) -> None:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return
        from_status = job.status
        job.status = JobStatus.FAILED
        job.error_message = message[:2000]
        job.error_kind = kind
        job.completed_at = _utcnow()

        session.add(
            JobEvent(
                id=new_cuid(),
                job_id=job_id,
                from_status=from_status,
                to_status=JobStatus.FAILED,
                message=message[:2000],
            )
        )

    log.error("job_failed", job_id=job_id, kind=kind.value, message=message)


def increment_attempts(job_id: str) -> int:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return 0
        job.attempts += 1
        return job.attempts


TERMINAL_STATUSES = (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED)


def is_terminal(job_id: str) -> bool:
    """True when the job is already finished, however it got there.

    A missing row counts as terminal: there is nothing left to render, and
    proceeding would only fail deeper in the pipeline.
    """
    with session_scope() as session:
        job = session.get(Job, job_id)
        return job is None or job.status in TERMINAL_STATUSES
