"""FastAPI front door for the GPU worker.

Kept deliberately thin: it accepts a job id, puts it on the queue, and reports
health. All real work happens in the RQ worker process (see pipeline.py), so a
slow render never blocks this API from answering.

Not exposed to the internet - the Next.js app calls it over a private network
with a shared bearer token.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from .config import configure_hf_cache, settings
from .db import Job, JobStatus, session_scope
from .gpu import loaded_model, memory_info
from .queue import cancel_queued, enqueue_pipeline, queue_depth
from .reaper import run_forever, sweep
from .state import transition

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = settings()
    s.workspace_dir.mkdir(parents=True, exist_ok=True)
    configure_hf_cache()

    # One sweep at boot catches anything the previous process left mid-render
    # before new work starts piling on top of it.
    try:
        result = sweep()
        log.info("startup_sweep", **result)
    except Exception as exc:  # noqa: BLE001
        log.warning("startup_sweep_failed", error=str(exc))

    reaper = threading.Thread(target=run_forever, args=(120,), daemon=True)
    reaper.start()

    log.info("worker_api_started", queue=s.queue_name)
    yield


app = FastAPI(
    title="NeuronVision Worker",
    version="0.1.0",
    lifespan=lifespan,
)


async def require_token(request: Request) -> None:
    """Shared-secret auth. This service must never be publicly routable."""
    header = request.headers.get("authorization", "")
    expected = f"Bearer {settings().internal_token}"

    # Constant-time compare so a token can't be recovered by timing the failure.
    import hmac

    if not hmac.compare_digest(header, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal token",
        )


class EnqueueRequest(BaseModel):
    jobId: str = Field(min_length=1)


class EnqueueResponse(BaseModel):
    jobId: str
    queuePosition: int


@app.post(
    "/jobs",
    response_model=EnqueueResponse,
    dependencies=[Depends(require_token)],
)
async def create_job(body: EnqueueRequest) -> EnqueueResponse:
    """Accept a job the web app has already written to Postgres."""
    with session_scope() as session:
        job = session.get(Job, body.jobId)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")

        # Anything past QUEUED is already running or finished. Re-enqueuing
        # would render it a second time and charge the GPU for nothing.
        if job.status not in (JobStatus.UPLOADED, JobStatus.QUEUED):
            raise HTTPException(
                status_code=409,
                detail=f"Job is already {job.status.value}",
            )

        # Read inside the session: the timeout has to scale with the length,
        # because a long video is many render passes and RQ kills the process at
        # its ceiling regardless of whether the work was progressing.
        duration = job.duration_seconds

    position = queue_depth()
    enqueue_pipeline(body.jobId, duration)

    log.info("job_enqueued", job_id=body.jobId, queue_position=position)
    return EnqueueResponse(jobId=body.jobId, queuePosition=position)


@app.post("/jobs/{job_id}/cancel", dependencies=[Depends(require_token)])
async def cancel(job_id: str) -> dict[str, bool]:
    """Cancel a job.

    A job still in the queue is dropped outright. One already rendering is
    flagged instead - the pipeline checks between stages and stops there, since
    killing a model mid-forward-pass tends to leave VRAM unrecoverable without
    a process restart.
    """
    removed = cancel_queued(job_id)

    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status in (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED):
            raise HTTPException(status_code=409, detail="Job already finished")

    transition(job_id, JobStatus.CANCELLED, "Cancelled by user")

    from .credits import refund_credits

    refund_credits(job_id, "cancelled by user")

    return {"cancelled": True, "removedFromQueue": removed}


@app.get("/health")
async def health() -> dict[str, object]:
    """Liveness plus the GPU/queue state the web app surfaces to users."""
    gpu = memory_info()

    try:
        depth = queue_depth()
        redis_ok = True
    except Exception as exc:  # noqa: BLE001
        log.warning("health_queue_probe_failed", error=str(exc))
        depth = -1
        redis_ok = False

    return {
        "status": "ok" if redis_ok else "degraded",
        "gpu": {
            "available": gpu["available"],
            "name": gpu["name"],
            "totalMemoryMb": gpu["total_memory_mb"],
            "usedMemoryMb": gpu["used_memory_mb"],
        },
        "queueDepth": depth,
        "loadedModel": loaded_model(),
    }
