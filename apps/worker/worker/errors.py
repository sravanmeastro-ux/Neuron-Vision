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


class ModelUnavailableError(TransientError):
    user_message = "The render service is starting up. We'll retry this automatically."


class StageTimeoutError(TransientError):
    user_message = "This render took too long and was stopped. We'll retry it."


def classify(exc: BaseException) -> PipelineError:
    """Wrap an arbitrary exception in the right retry classification.

    Anything unrecognised is treated as transient: a spurious retry costs one
    GPU slot, whereas wrongly refusing to retry a real blip costs the user their
    render.
    """
    if isinstance(exc, PipelineError):
        return exc

    text = str(exc).lower()

    if "out of memory" in text or "cuda oom" in text:
        return OutOfMemoryError(str(exc))
    if "timed out" in text or "timeout" in text:
        return StageTimeoutError(str(exc))

    return TransientError(str(exc))
