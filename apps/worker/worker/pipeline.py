"""The job pipeline.

    QUEUED -> GENERATING -> POST_PROCESSING -> DONE
                  |               |
                  +---------------+--> FAILED

One function running two stages in sequence, rather than two chained queue
jobs. The stages always run together on the same box against the same scratch
directory, so splitting them would buy per-stage retry granularity at the cost
of shuttling multi-GB intermediates between queue tasks.

Credit settlement lives here too: exactly one of settle (success) or refund
(permanent failure, or transient after the last attempt) fires per job, guarded
by Job.credits_settled so a reaper racing this code cannot double-refund.
"""

from __future__ import annotations

import os
from pathlib import Path

import structlog

from .backends import GenerationRequest, get_backend
from .config import settings
from .credits import refund_credits, settle_credits
from .db import ErrorKind, JobStatus, get_asset, get_job, session_scope
from .errors import CudaContextError, PipelineError, classify
from .gpu import gpu_lock, unload
from .stages.moderation import screen_image, screen_prompt
from .stages.postprocess import cleanup_workspace, finalize, workspace_for
from .state import (
    heartbeat,
    increment_attempts,
    is_terminal,
    mark_failed,
    transition,
)
from .storage import ObjectMissingError, download

log = structlog.get_logger(__name__)


class _JobInputs:
    """Snapshot of everything the pipeline needs, read in one transaction.

    Detached from the session on purpose: a render holds the GPU for minutes,
    and keeping a database session open across that is how connection pools die.
    """

    def __init__(
        self,
        *,
        user_id: str,
        model,
        prompt: str,
        negative_prompt: str | None,
        seed: int | None,
        duration_seconds: float,
        aspect_ratio,
        resolution,
        image_key: str | None,
    ):
        self.user_id = user_id
        self.model = model
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.seed = seed
        self.duration_seconds = duration_seconds
        self.aspect_ratio = aspect_ratio
        self.resolution = resolution
        self.image_key = image_key


def _load_inputs(job_id: str) -> _JobInputs:
    with session_scope() as session:
        job = get_job(session, job_id)
        if job is None:
            raise PipelineError(f"Job {job_id} not found")

        image_key = None
        if job.reference_image_id:
            image = get_asset(session, job.reference_image_id)
            if image is None:
                from .errors import PermanentError

                raise PermanentError(
                    "Reference image missing",
                    user_message="Your uploaded image could not be found. Please try again.",
                )
            image_key = image.storage_key

        return _JobInputs(
            user_id=job.user_id,
            model=job.model,
            prompt=job.prompt,
            negative_prompt=job.negative_prompt,
            seed=job.seed,
            duration_seconds=job.duration_seconds,
            aspect_ratio=job.aspect_ratio,
            resolution=job.resolution,
            image_key=image_key,
        )


def _stage_generate(job_id: str, inputs: _JobInputs, workdir: Path):
    backend = get_backend(inputs.model)

    transition(job_id, JobStatus.GENERATING, f"Rendering with {backend.name}")

    # Fail before evicting the resident model if this one can't run at all.
    backend.preflight()

    condition_image = None
    if inputs.image_key:
        condition_image = download(inputs.image_key, workdir / "condition.jpg")

    # The image gate sits here rather than in `run_pipeline` because it needs
    # the downloaded file, and downloading is this stage's job. It still runs
    # before `gpu_lock` is taken, so a refusal never occupies the card.
    if condition_image is not None and settings().moderation_enabled:
        screen_image(condition_image, job_id=job_id)

    with gpu_lock:
        return backend.generate(
            GenerationRequest(
                job_id=job_id,
                prompt=inputs.prompt,
                negative_prompt=inputs.negative_prompt,
                seed=inputs.seed,
                duration_seconds=inputs.duration_seconds,
                aspect_ratio=inputs.aspect_ratio,
                resolution=inputs.resolution,
                condition_image=condition_image,
                workdir=workdir,
            )
        )


def run_pipeline(job_id: str) -> None:
    """Entry point enqueued onto RQ. Owns the job's whole lifecycle."""
    s = settings()
    attempt = increment_attempts(job_id)
    workdir = workspace_for(job_id)

    log.info("pipeline_start", job_id=job_id, attempt=attempt)

    try:
        # A job the reaper already failed and refunded can still be sitting in
        # RQ's retry registry; when that fires it would resurrect the row
        # (FAILED -> GENERATING) and render work nobody is paying for.
        # Postgres is the source of truth, so a terminal status ends it here.
        if is_terminal(job_id):
            log.info("pipeline_skipped_terminal_job", job_id=job_id)
            return

        inputs = _load_inputs(job_id)

        # Prompt screening is free and needs nothing downloaded, so it happens
        # at the earliest point the prompt exists. A refusal here costs the job
        # no storage round-trip and no GPU time at all.
        if s.moderation_enabled:
            screen_prompt(inputs.prompt, job_id=job_id)

        # is_terminal, not is_cancelled: a job whose row was deleted (the user
        # cancelled and then deleted it before this stage boundary) has no row
        # to be CANCELLED, so is_cancelled sees `job is None` and returns
        # False - the pipeline would sail on and burn a full GPU generation on
        # a job nobody is tracking anymore. is_terminal treats a missing row
        # as finished, same as DONE/FAILED/CANCELLED.
        if is_terminal(job_id):
            log.info("pipeline_stopped_before_start", job_id=job_id)
            return

        result = _stage_generate(job_id, inputs, workdir)
        heartbeat(job_id)

        if is_terminal(job_id):
            log.info("pipeline_stopped_after_generate", job_id=job_id)
            return

        transition(job_id, JobStatus.POST_PROCESSING, "Encoding your video")

        finalize(
            job_id=job_id,
            user_id=inputs.user_id,
            rendered_video=result.video_path,
            workdir=workdir,
        )

        settle_credits(job_id)
        transition(
            job_id,
            JobStatus.DONE,
            f"Rendered with {result.metadata.get('backend', 'unknown')}",
        )
        log.info("pipeline_done", job_id=job_id, attempt=attempt)

    except ObjectMissingError as exc:
        mark_failed(job_id, str(exc), ErrorKind.PERMANENT)
        refund_credits(job_id, "input file missing")

    except BaseException as exc:  # noqa: BLE001 - every failure must settle credits
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        error = classify(exc)
        exhausted = attempt >= s.max_attempts
        permanent = error.kind == ErrorKind.PERMANENT

        log.exception(
            "pipeline_error",
            job_id=job_id,
            attempt=attempt,
            kind=error.kind.value,
            exhausted=exhausted,
        )

        if permanent or exhausted:
            mark_failed(job_id, error.user_message, error.kind)
            refund_credits(job_id, f"{error.kind.value.lower()} failure")
        else:
            # Leave the job QUEUED and let RQ's retry re-enter this function.
            # Credits stay reserved so a retry can't be starved by the user
            # spending them elsewhere in the meantime.
            transition(
                job_id,
                JobStatus.QUEUED,
                f"Attempt {attempt} failed, retrying: {error.user_message}",
            )
            if isinstance(error, CudaContextError):
                # Same-process retry cannot recover a dead CUDA context.
                # Drop the in-flight RQ record, put the job back on the
                # queue, then die so Docker starts a clean consumer.
                log.error("cuda_context_dead_exiting", job_id=job_id)
                try:
                    unload()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    from .queue import requeue_started_job

                    requeue_started_job(job_id, inputs.duration_seconds)
                except Exception:  # noqa: BLE001
                    log.exception("cuda_context_requeue_failed", job_id=job_id)
                os._exit(1)
            raise

    finally:
        # Keep the checkpoint resident when this process will take the next
        # job (SimpleWorker). Unloading here is what made every 5s clip pay
        # a 7 minute reload even after we stopped forking.
        from .config import settings as load_settings

        if not load_settings().resident_gpu_worker:
            unload()
        cleanup_workspace(workdir)
