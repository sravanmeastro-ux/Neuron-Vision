"""Database access for the worker.

Mirrors apps/web/prisma/schema.prisma. The worker is the sole writer of
Job.status once a job leaves QUEUED - the web app only reads it. Any schema
change on the Prisma side must be reflected here.
"""

from __future__ import annotations

import enum
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy import (
    Enum as SAEnum,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    sessionmaker,
)

from .config import settings
from .ids import new_cuid


class Base(DeclarativeBase):
    pass


class JobStatus(str, enum.Enum):
    UPLOADED = "UPLOADED"
    QUEUED = "QUEUED"
    GENERATING = "GENERATING"
    POST_PROCESSING = "POST_PROCESSING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ModelKind(str, enum.Enum):
    WAN22 = "WAN22"


class ErrorKind(str, enum.Enum):
    TRANSIENT = "TRANSIENT"
    PERMANENT = "PERMANENT"


class AspectRatio(str, enum.Enum):
    LANDSCAPE = "LANDSCAPE"  # 16:9
    PORTRAIT = "PORTRAIT"  # 9:16
    SQUARE = "SQUARE"  # 1:1


class Resolution(str, enum.Enum):
    SD = "SD"  # 480p short edge
    HD = "HD"  # 720p short edge - the model's native training resolution


class AssetKind(str, enum.Enum):
    UPLOAD_VIDEO = "UPLOAD_VIDEO"
    UPLOAD_IMAGE = "UPLOAD_IMAGE"
    OUTPUT_VIDEO = "OUTPUT_VIDEO"
    THUMBNAIL = "THUMBNAIL"


class CreditReason(str, enum.Enum):
    PURCHASE = "PURCHASE"
    JOB_RESERVE = "JOB_RESERVE"
    JOB_REFUND = "JOB_REFUND"
    JOB_SETTLE = "JOB_SETTLE"
    GRANT = "GRANT"


def _utcnow() -> datetime:
    return datetime.now(UTC)


# Prisma maps its enums to native Postgres types with the @@map names below;
# SQLAlchemy must be told not to try to create or rename them.
def _pg_enum(python_enum: type[enum.Enum], name: str) -> SAEnum:
    return SAEnum(
        python_enum,
        name=name,
        native_enum=True,
        create_constraint=False,
        values_callable=lambda e: [m.value for m in e],
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_cuid)
    email: Mapped[str] = mapped_column(String, unique=True)
    credit_balance: Mapped[int] = mapped_column(Integer, default=0)
    # Prisma's @updatedAt is applied by its *client*, not by a database default,
    # so Postgres sees a plain NOT NULL column. These defaults must be declared
    # here or any insert from the worker violates the constraint.
    #
    # Note the asymmetry this creates: the worker's credit UPDATEs bump the
    # balance without touching updated_at, whereas the same change made through
    # Prisma would. Do not treat users.updated_at as a reliable "balance last
    # changed" signal - the credit_transactions ledger is the source of truth.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class Asset(Base):
    __tablename__ = "assets"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_cuid)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.id"))
    kind: Mapped[AssetKind] = mapped_column(_pg_enum(AssetKind, "asset_kind"))
    storage_key: Mapped[str] = mapped_column(String)
    mime_type: Mapped[str] = mapped_column(String)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_cuid)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.id"))
    status: Mapped[JobStatus] = mapped_column(_pg_enum(JobStatus, "job_status"))
    model: Mapped[ModelKind] = mapped_column(_pg_enum(ModelKind, "model_kind"))

    prompt: Mapped[str] = mapped_column(Text)
    negative_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, default=5.0)
    aspect_ratio: Mapped[AspectRatio] = mapped_column(
        _pg_enum(AspectRatio, "aspect_ratio"), default=AspectRatio.LANDSCAPE
    )
    resolution: Mapped[Resolution] = mapped_column(
        _pg_enum(Resolution, "resolution"), default=Resolution.HD
    )

    # Optional first-frame conditioning image. None means text-to-video.
    reference_image_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("assets.id"), nullable=True
    )
    output_asset_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("assets.id"), nullable=True
    )
    thumbnail_asset_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("assets.id"), nullable=True
    )

    credits_reserved: Mapped[int] = mapped_column(Integer, default=0)
    credits_settled: Mapped[bool] = mapped_column(Boolean, default=False)

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_kind: Mapped[ErrorKind | None] = mapped_column(
        _pg_enum(ErrorKind, "error_kind"), nullable=True
    )
    attempts: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class JobEvent(Base):
    __tablename__ = "job_events"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_cuid)
    job_id: Mapped[str] = mapped_column(String, ForeignKey("jobs.id"))
    from_status: Mapped[JobStatus | None] = mapped_column(
        _pg_enum(JobStatus, "job_status"), nullable=True
    )
    to_status: Mapped[JobStatus] = mapped_column(_pg_enum(JobStatus, "job_status"))
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )


class CreditTransaction(Base):
    __tablename__ = "credit_transactions"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_cuid)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.id"))
    job_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("jobs.id"), nullable=True
    )
    delta: Mapped[int] = mapped_column(Integer)
    reason: Mapped[CreditReason] = mapped_column(_pg_enum(CreditReason, "credit_reason"))
    external_ref: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )


_engine = None
_SessionLocal: sessionmaker[Session] | None = None


def engine():
    global _engine
    if _engine is None:
        _engine = create_engine(
            settings().sqlalchemy_url,
            # A GPU job can hold a session open across a multi-minute render;
            # pre-ping so a connection dropped by the DB in the meantime is
            # transparently replaced instead of raising mid-pipeline.
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
        )
    return _engine


@contextmanager
def session_scope() -> Iterator[Session]:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=engine(), expire_on_commit=False)

    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_job(session: Session, job_id: str) -> Job | None:
    return session.scalar(select(Job).where(Job.id == job_id))


def get_asset(session: Session, asset_id: str) -> Asset | None:
    return session.scalar(select(Asset).where(Asset.id == asset_id))
