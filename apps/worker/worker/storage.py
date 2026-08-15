"""Object storage access for the worker.

The worker downloads job inputs to local scratch, runs the pipeline against the
local filesystem (ffmpeg and the model CLIs all want real paths), then uploads
the results back.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from .config import settings


class ObjectMissingError(Exception):
    """A referenced object is not in the bucket - a permanent, non-retryable failure."""


_client = None


def client():
    global _client
    if _client is None:
        s = settings()
        _client = boto3.client(
            "s3",
            endpoint_url=s.s3_endpoint,
            region_name=s.s3_region,
            aws_access_key_id=s.s3_access_key_id,
            aws_secret_access_key=s.s3_secret_access_key,
            config=Config(
                signature_version="s3v4",
                # Uploads are multi-hundred-MB videos over a link that may be
                # slow; the default 60s read timeout aborts them mid-transfer.
                read_timeout=600,
                connect_timeout=30,
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )
    return _client


def download(storage_key: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        client().download_file(settings().s3_bucket, storage_key, str(destination))
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchKey"):
            raise ObjectMissingError(
                f"Object {storage_key} is missing from storage"
            ) from exc
        raise
    return destination


def upload(source: Path, storage_key: str, content_type: str) -> str:
    client().upload_file(
        str(source),
        settings().s3_bucket,
        storage_key,
        ExtraArgs={"ContentType": content_type},
    )
    return storage_key


def build_key(user_id: str, scope: str, filename: str) -> str:
    """Mirrors buildKey() in apps/web/lib/storage.ts so both services agree on layout."""
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in filename)[-80:]
    return f"{user_id}/{scope}/{uuid.uuid4()}-{safe}"
