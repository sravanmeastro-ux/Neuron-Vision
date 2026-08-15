"""ffmpeg/ffprobe helpers.

Every model backend needs some subset of: probe a render, thumbnail it, and
transcode the result into a browser-playable MP4.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import structlog

from .errors import InvalidMediaError, TransientError

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class MediaInfo:
    duration_seconds: float
    width: int
    height: int
    fps: float
    has_audio: bool


def _binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise TransientError(
            f"{name} is not on PATH",
            user_message="The render service is misconfigured. We've been notified.",
        )
    return path


def _run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    log.debug("ffmpeg_exec", cmd=" ".join(cmd[:6]) + " ...")
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise TransientError(f"ffmpeg timed out after {timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        # ffmpeg puts the actual reason in the last few lines of stderr.
        tail = (exc.stderr or "").strip().splitlines()[-4:]
        raise InvalidMediaError(f"ffmpeg failed: {' | '.join(tail)}") from exc


def probe(path: Path) -> MediaInfo:
    result = _run(
        [
            _binary("ffprobe"),
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=60,
    )

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise InvalidMediaError("Could not parse media metadata") from exc

    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise InvalidMediaError("File contains no video stream")

    # r_frame_rate is a rational string like "30000/1001".
    fps = 0.0
    rate = video.get("r_frame_rate", "0/1")
    try:
        num, _, den = rate.partition("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    return MediaInfo(
        duration_seconds=float(data.get("format", {}).get("duration", 0.0)),
        width=int(video.get("width", 0)),
        height=int(video.get("height", 0)),
        fps=fps,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def transcode_for_web(
    source: Path, destination: Path, target_height: int | None = None
) -> Path:
    """Normalize a render into a widely-playable MP4, optionally upscaling it.

    yuv420p and +faststart are the two things that decide whether a clip plays
    in Safari and starts before it has fully downloaded. Model output is often
    yuv444p or has its moov atom at the end, so this pass is not optional.

    `target_height` is how 1080p is delivered. Wan 2.2 is trained at 720p and
    generating above it is out of distribution - the model starts repeating
    texture and losing temporal coherence, so a native 1080p render is both
    several times slower *and* worse. Upscaling the 720p result instead costs
    almost nothing, because this re-encode already runs and already carries a
    scale filter; only the filter's arguments change.

    Lanczos rather than the default bicubic: for the 1.5x step from 720p to
    1080p it holds edges together noticeably better, and at these frame counts
    the difference in encode time is seconds.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    if target_height and probe(source).height < target_height:
        # -2 keeps the aspect ratio and rounds the width to an even number,
        # which H.264 requires.
        scale = f"scale=-2:{target_height}:flags=lanczos"
    else:
        # H.264 requires even dimensions; model output can be odd.
        scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"

    _run(
        [
            _binary("ffmpeg"), "-y",
            "-i", str(source),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-vf", scale,
            "-movflags", "+faststart",
            "-c:a", "aac",
            "-b:a", "192k",
            str(destination),
        ],
        timeout=1200,
    )
    return destination


def make_thumbnail(video: Path, destination: Path) -> Path:
    """Grab a representative still for the gallery grid."""
    info = probe(video)
    # A tenth of the way in avoids fade-ins and black leader frames.
    at = min(max(info.duration_seconds * 0.1, 0.0), max(info.duration_seconds - 0.1, 0.0))

    destination.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            _binary("ffmpeg"), "-y",
            "-ss", str(at),
            "-i", str(video),
            "-frames:v", "1",
            "-vf", "scale=640:-2",
            "-q:v", "4",
            str(destination),
        ],
        timeout=120,
    )
    return destination
