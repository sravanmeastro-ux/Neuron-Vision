"""Post-processing: make the render playable, thumbnail it, publish it."""

from __future__ import annotations

from pathlib import Path

import structlog

from ..config import settings
from ..db import Asset, AssetKind, Job, session_scope
from ..ids import new_cuid
from ..media import make_thumbnail, probe, transcode_for_web
from ..storage import build_key, upload

log = structlog.get_logger(__name__)


def finalize(
    *,
    job_id: str,
    user_id: str,
    rendered_video: Path,
    workdir: Path,
) -> tuple[str, str]:
    """Transcode, thumbnail, upload, and attach both assets to the job.

    Returns (output_asset_id, thumbnail_asset_id).
    """
    # The upscale rides along with the transcode that has to happen anyway, so
    # delivering 1080p from a 720p render costs a filter argument rather than a
    # second pass over the video.
    web_video = transcode_for_web(
        rendered_video,
        workdir / "output.mp4",
        target_height=settings().wan_upscale_height or None,
    )
    thumbnail = make_thumbnail(web_video, workdir / "thumbnail.jpg")
    info = probe(web_video)

    video_key = build_key(user_id, "outputs", f"{job_id}.mp4")
    thumb_key = build_key(user_id, "thumbnails", f"{job_id}.jpg")

    upload(web_video, video_key, "video/mp4")
    upload(thumbnail, thumb_key, "image/jpeg")

    with session_scope() as session:
        video_asset = Asset(
            id=new_cuid(),
            user_id=user_id,
            kind=AssetKind.OUTPUT_VIDEO,
            storage_key=video_key,
            mime_type="video/mp4",
            size_bytes=web_video.stat().st_size,
            duration_seconds=info.duration_seconds,
            width=info.width,
            height=info.height,
        )
        thumb_asset = Asset(
            id=new_cuid(),
            user_id=user_id,
            kind=AssetKind.THUMBNAIL,
            storage_key=thumb_key,
            mime_type="image/jpeg",
            size_bytes=thumbnail.stat().st_size,
        )
        session.add_all([video_asset, thumb_asset])
        session.flush()

        job = session.get(Job, job_id)
        if job is not None:
            job.output_asset_id = video_asset.id
            job.thumbnail_asset_id = thumb_asset.id

        return video_asset.id, thumb_asset.id


def cleanup_workspace(workdir: Path) -> None:
    """Delete a job's scratch tree. Never raises - a full disk is a monitoring
    problem, not a reason to fail a render that already succeeded."""
    import shutil

    try:
        if workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
    except Exception as exc:  # pragma: no cover
        log.warning("workspace_cleanup_failed", workdir=str(workdir), error=str(exc))


def workspace_for(job_id: str) -> Path:
    path = settings().workspace_dir.resolve() / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path
