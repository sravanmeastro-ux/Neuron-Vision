"""The interface every video-generation model implements.

The pipeline hands over a prompt, and optionally a conditioning image, and
gets a video back. How a given model consumes that - a single conditioning
frame, text alone, plus or minus an audio bed - is entirely the backend's
business.

That boundary is the point: keeping every model-specific assumption behind this
Protocol means an upstream API change touches one file, not the orchestrator.
Only Wan 2.2 implements it today.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..db import AspectRatio, Resolution


@dataclass(frozen=True)
class GenerationRequest:
    job_id: str
    prompt: str
    negative_prompt: str | None
    seed: int | None
    # What the user asked for. Backends snap this to a length their VAE can
    # decode, so the delivered clip is usually a fraction of a second longer.
    duration_seconds: float
    aspect_ratio: AspectRatio
    resolution: Resolution
    # Optional first-frame conditioning image. None means text-to-video: the
    # backend invents the opening frame itself.
    condition_image: Path | None
    # Per-job scratch directory. Backends may write intermediates here freely;
    # the orchestrator deletes the whole tree when the job ends.
    workdir: Path


@dataclass(frozen=True)
class GenerationResult:
    video_path: Path
    # True when the model produced its own audio track, so the post-process
    # stage knows not to mux the reference clip's audio over the top of it.
    has_audio: bool
    # Free-form provenance recorded on the job's event log: checkpoint name,
    # sampler settings, resolution actually rendered.
    metadata: dict[str, str]


@runtime_checkable
class VideoGenBackend(Protocol):
    name: str

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Render a video. Raises PipelineError subclasses on failure."""
        ...

    def preflight(self) -> None:
        """Fail fast if weights or a required runtime are missing.

        Called right after the job transitions to GENERATING so a
        misconfigured box reports a clean 'service starting up' instead of
        dying deep inside a model load.
        """
        ...
