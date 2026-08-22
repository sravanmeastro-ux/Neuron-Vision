"""Pipeline error taxonomy.

The distinction that matters operationally is retryable vs not. A transient
failure (CUDA OOM after a leaked allocation, a storage blip) is worth another
attempt on the same box; a permanent one (a corrupt upload) will fail
identically forever and should refund immediately rather than burn three GPU
slots proving it.
"""

from __future__ import annotations

from .db import ErrorKind


class PipelineError(Exception):
    kind: ErrorKind = ErrorKind.TRANSIENT
    # Shown to the user. Keep it actionable and free of stack-trace noise.
    user_message: str = "Something went wrong while rendering your video."

    def __init__(self, message: str, user_message: str | None = None):
        super().__init__(message)
        if user_message:
            self.user_message = user_message


class PermanentError(PipelineError):
    kind = ErrorKind.PERMANENT


class TransientError(PipelineError):
    kind = ErrorKind.TRANSIENT


class InvalidMediaError(PermanentError):
    user_message = "That file could not be read. Try re-exporting it as an MP4."


class ModerationRejectedError(PermanentError):
    user_message = "This content was rejected by our safety filters."


class OutOfMemoryError(TransientError):
    user_message = "The GPU ran out of memory. We'll retry this automatically."


class CudaContextError(TransientError):
    """The CUDA context is dead. Retrying in this process cannot recover it."""

    user_message = "The GPU reset. We'll restart the renderer and try again."


class ModelUnavailableError(TransientError):
    user_message = "The render service is starting up. We'll retry this automatically."


class StageTimeoutError(TransientError):
    user_message = "This render took too long and was stopped. We'll retry it."


def is_cuda_context_dead(exc: BaseException) -> bool:
    """True when this process's CUDA context cannot run another kernel.

    `device not ready` and the caching-allocator internal assert are what a
    WDDM TDR or a previous poisoned kernel leave behind. Another attempt in the
    same process fails immediately; the consumer has to exit so Docker starts
    a clean one.
    """
    text = str(exc).lower()
    return (
        "device not ready" in text
        or "cuda unknown error" in text
        or "handles_.at(i)" in text
        or ("internal assert failed" in text and "cuda" in text)
    )


def classify(exc: BaseException) -> PipelineError:
    """Wrap an arbitrary exception in the right retry classification.

    Anything unrecognised is treated as transient: a spurious retry costs one
    GPU slot, whereas wrongly refusing to retry a real blip costs the user their
    render.
    """
    if is_cuda_context_dead(exc):
        return CudaContextError(str(exc))
    if isinstance(exc, PipelineError):
        return exc

    text = str(exc).lower()

    if "out of memory" in text or "cuda oom" in text:
        return OutOfMemoryError(str(exc))
    if "timed out" in text or "timeout" in text:
        return StageTimeoutError(str(exc))

    return TransientError(str(exc))
