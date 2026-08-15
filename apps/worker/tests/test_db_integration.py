"""Integration tests against a real Postgres.

The worker's SQLAlchemy models in worker/db.py are a hand-written mirror of
apps/web/prisma/schema.prisma. Nothing checks that they still agree — a column
added on the Prisma side is a runtime failure here, not a build error.

These tests are that check. They caught `users.updated_at` being absent from
the worker model: Prisma's `@updatedAt` is applied by its client rather than by
a database default, so Postgres has a NOT NULL column with nothing to fill it,
and every worker-side insert failed.

Skipped automatically when no database is reachable, so the unit suite still
runs on a laptop.

    npm run infra:up && cd apps/web && npm run db:push
"""

from __future__ import annotations

import pytest
from sqlalchemy import inspect, select, text

from worker.credits import refund_credits, settle_credits
from worker.db import (
    Asset,
    AssetKind,
    Base,
    CreditReason,
    CreditTransaction,
    ErrorKind,
    Job,
    JobEvent,
    JobStatus,
    ModelKind,
    User,
    engine,
    session_scope,
)
from worker.ids import new_cuid
from worker.state import heartbeat, mark_failed, transition


def _database_available() -> bool:
    try:
        with engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _database_available(),
    reason="no database reachable; run `npm run infra:up && npm run db:push`",
)


@pytest.fixture
def job_fixture():
    """A user with an uploaded reference image and one queued job. Torn down
    after. The reference image mirrors the common case (an attached image);
    tests that only care about job state don't need to touch it."""
    user_id, image_id, job_id = (new_cuid() for _ in range(3))

    with session_scope() as session:
        session.add(
            User(id=user_id, email=f"test-{user_id}@local", credit_balance=100)
        )
        session.flush()
        # The opening balance needs a ledger row behind it, or this user starts
        # life violating the invariant TestCreditLedgerInvariant checks - and a
        # fixture that models an impossible state is not worth testing against.
        session.add(
            CreditTransaction(
                id=new_cuid(),
                user_id=user_id,
                delta=100,
                reason=CreditReason.GRANT,
            )
        )
        session.flush()
        session.add(
            Asset(
                id=image_id,
                user_id=user_id,
                kind=AssetKind.UPLOAD_IMAGE,
                storage_key=f"{user_id}/uploads/f.jpg",
                mime_type="image/jpeg",
            )
        )
        session.flush()
        session.add(
            Job(
                id=job_id,
                user_id=user_id,
                status=JobStatus.QUEUED,
                model=ModelKind.WAN22,
                prompt="a test prompt",
                reference_image_id=image_id,
                credits_reserved=30,
            )
        )

    yield {"user_id": user_id, "job_id": job_id}

    with session_scope() as session:
        for statement, params in [
            ("DELETE FROM credit_transactions WHERE user_id = :u", {"u": user_id}),
            ("DELETE FROM job_events WHERE job_id = :j", {"j": job_id}),
            ("DELETE FROM jobs WHERE id = :j", {"j": job_id}),
            ("DELETE FROM assets WHERE user_id = :u", {"u": user_id}),
            ("DELETE FROM users WHERE id = :u", {"u": user_id}),
        ]:
            session.execute(text(statement), params)


class TestReaperCatchesNullHeartbeat:
    """Regression: reap_stuck_jobs() used to require `heartbeat_at IS NOT
    NULL`, which - despite a comment claiming the opposite - meant a job that
    somehow reached an IN_FLIGHT status with a null heartbeat was excluded
    from the sweep and could never be reaped. transition() always sets
    heartbeat_at in practice, so this needs a direct SQL write to force the
    scenario the query is supposed to defend against."""

    def test_in_flight_job_with_null_heartbeat_is_still_reaped(
        self, job_fixture
    ):
        from datetime import datetime, timedelta, timezone

        from worker.config import settings
        from worker.reaper import reap_stuck_jobs

        job_id, user_id = job_fixture["job_id"], job_fixture["user_id"]
        stale_created_at = datetime.now(timezone.utc) - timedelta(
            seconds=settings().stuck_job_threshold_seconds + 60
        )

        with session_scope() as session:
            session.execute(
                text(
                    "UPDATE jobs SET status = 'GENERATING', "
                    "heartbeat_at = NULL, created_at = :created "
                    "WHERE id = :j"
                ),
                {"j": job_id, "created": stale_created_at},
            )

        reaped = reap_stuck_jobs()

        with session_scope() as session:
            job = session.get(Job, job_id)
            assert job.status == JobStatus.FAILED, (
                f"expected the null-heartbeat job to be reaped, got {job.status}"
            )

        assert reaped >= 1


class TestReaperSweep:
    """The sweep runs every 2 minutes and is the only thing that recovers jobs
    orphaned by a worker crash. If any part of it raises, stuck jobs are never
    failed and their credits are never returned - so the whole sweep has to be
    exercised, not just its individual pieces."""

    def _redis_available(self) -> bool:
        try:
            from worker.queue import redis_connection

            redis_connection().ping()
            return True
        except Exception:
            return False

    def test_sweep_completes_without_raising(self):
        # Regression: promote_scheduled_jobs passed a datetime to RQ's
        # get_jobs_to_schedule, which expects a Unix timestamp. redis-py raised
        # DataError, killing every sweep - including the stuck-job reaping that
        # runs alongside it - with nothing recovering jobs as a result.
        if not self._redis_available():
            pytest.skip("redis not reachable")

        from worker.reaper import sweep

        result = sweep()
        assert set(result) == {"reaped", "requeued", "promoted"}
        assert all(isinstance(v, int) for v in result.values())

    def test_promote_scheduled_jobs_accepts_the_registry_score_type(self):
        if not self._redis_available():
            pytest.skip("redis not reachable")

        from worker.reaper import promote_scheduled_jobs

        assert isinstance(promote_scheduled_jobs(), int)


class TestSchemaParity:
    def test_orm_declares_no_column_the_database_lacks(self):
        insp = inspect(engine())
        for table_name, table in Base.metadata.tables.items():
            db_columns = {c["name"] for c in insp.get_columns(table_name)}
            orm_columns = {c.name for c in table.columns}
            assert not (orm_columns - db_columns), (
                f"{table_name}: ORM has columns Postgres does not: "
                f"{sorted(orm_columns - db_columns)}"
            )

    def test_orm_declares_every_mandatory_column(self):
        """A NOT NULL column with no server default that the ORM omits makes
        every insert from the worker fail. This is the check that caught
        users.updated_at."""
        insp = inspect(engine())
        for table_name, table in Base.metadata.tables.items():
            orm_columns = {c.name for c in table.columns}
            for column in insp.get_columns(table_name):
                if column["name"] in orm_columns:
                    continue
                mandatory = not column["nullable"] and column.get("default") is None
                assert not mandatory, (
                    f"{table_name}.{column['name']} is NOT NULL with no default "
                    f"but is missing from the worker's ORM model"
                )


class TestStateMachine:
    def test_transitions_are_recorded_with_their_history(self, job_fixture):
        job_id = job_fixture["job_id"]

        transition(job_id, JobStatus.GENERATING, "generating")
        transition(job_id, JobStatus.POST_PROCESSING, "encoding")

        with session_scope() as session:
            job = session.get(Job, job_id)
            events = list(
                session.scalars(
                    select(JobEvent)
                    .where(JobEvent.job_id == job_id)
                    .order_by(JobEvent.created_at)
                )
            )

            assert job.status == JobStatus.POST_PROCESSING
            assert events[-1].from_status == JobStatus.GENERATING
            assert events[-1].to_status == JobStatus.POST_PROCESSING

    def test_started_at_is_stamped_once_work_begins(self, job_fixture):
        job_id = job_fixture["job_id"]
        transition(job_id, JobStatus.GENERATING, "generating")

        with session_scope() as session:
            assert session.get(Job, job_id).started_at is not None

    def test_heartbeat_advances_so_the_reaper_leaves_live_jobs_alone(
        self, job_fixture
    ):
        job_id = job_fixture["job_id"]
        transition(job_id, JobStatus.GENERATING, "generating")

        with session_scope() as session:
            before = session.get(Job, job_id).heartbeat_at

        heartbeat(job_id)

        with session_scope() as session:
            assert session.get(Job, job_id).heartbeat_at >= before

    def test_failure_records_kind_and_completion_time(self, job_fixture):
        job_id = job_fixture["job_id"]
        mark_failed(job_id, "no face detected", ErrorKind.PERMANENT)

        with session_scope() as session:
            job = session.get(Job, job_id)
            assert job.status == JobStatus.FAILED
            assert job.error_kind == ErrorKind.PERMANENT
            assert job.completed_at is not None


class TestTerminalStatesAreFinal:
    """Regression: the reaper fails and refunds an orphaned job, but its RQ
    entry can still be in the retry registry. When that fired, run_pipeline
    picked the job back up and moved it FAILED -> GENERATING, rendering work
    that had already been refunded.

    A second, related incident: cancelling a job through the API sets its
    status to CANCELLED, but a user who then deletes it removes the row
    entirely. The pipeline's stage-boundary checks used is_cancelled(), which
    reads `job is not None and job.status == CANCELLED` - for a deleted row,
    `job is None`, so the check returned False and the pipeline sailed on into
    a full Wan 2.2 generation for a job nobody was tracking anymore. Observed
    live: a job cancelled and deleted mid-render still reached
    `wan22_generate_start` a minute later. Fixed by checking is_terminal()
    (which treats a missing row as terminal) at every stage boundary instead."""

    def test_is_terminal_covers_every_finished_state(self, job_fixture):
        from worker.state import is_terminal

        job_id = job_fixture["job_id"]
        assert is_terminal(job_id) is False  # QUEUED

        for status in (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED):
            transition(job_id, status, "test")
            assert is_terminal(job_id) is True, status

    def test_missing_job_counts_as_terminal(self):
        from worker.state import is_terminal

        # Nothing to render, and proceeding would only fail deeper in.
        assert is_terminal("does-not-exist") is True

    def test_deleting_a_cancelled_job_mid_render_still_reads_as_terminal(
        self, job_fixture
    ):
        """Reproduces the exact sequence observed live: cancel (sets
        CANCELLED), then delete (removes the row) while a stage boundary check
        would run next."""
        from worker.db import session_scope as scope
        from worker.state import is_terminal

        job_id = job_fixture["job_id"]
        transition(job_id, JobStatus.GENERATING, "generating")
        transition(job_id, JobStatus.CANCELLED, "cancelled by user")
        assert is_terminal(job_id) is True

        with scope() as session:
            session.execute(
                text("DELETE FROM jobs WHERE id = :j"), {"j": job_id}
            )

        # The stage-boundary check that run_pipeline makes right after this
        # point must still see the job as finished, not silently proceed.
        assert is_terminal(job_id) is True

    def test_in_flight_states_are_not_terminal(self, job_fixture):
        from worker.state import is_terminal

        job_id = job_fixture["job_id"]
        for status in (
            JobStatus.GENERATING,
            JobStatus.POST_PROCESSING,
        ):
            transition(job_id, status, "test")
            assert is_terminal(job_id) is False, status


class TestCreditLedgerInvariant:
    """`User.credit_balance` is documented in prisma/schema.prisma as a
    denormalized cache of the CreditTransaction ledger sum, with the ledger as
    the source of truth. Nothing enforced that, and on 2026-08-13 it was found
    broken: `lib/auth.ts` seeded the dev user's opening balance directly and
    never wrote the matching GRANT row, leaving the cache 1000 ahead of the
    ledger for every user ever created.

    The damage is deferred rather than immediate, which is why it survived a
    full test pass: the app only ever reads the cache, so the two never have to
    agree until something reconciles them - a Stripe audit, or a cache rebuild
    that would zero real balances.

    This runs against every user in the database, not a fixture, because the
    bug was in a row-creation path no unit test went through.
    """

    def test_every_users_balance_equals_their_ledger_sum(self):
        with session_scope() as session:
            drifted = list(
                session.execute(
                    text(
                        """
                        SELECT u.id, u.email, u.credit_balance,
                               COALESCE(SUM(t.delta), 0) AS ledger_sum
                        FROM users u
                        LEFT JOIN credit_transactions t ON t.user_id = u.id
                        GROUP BY u.id, u.email, u.credit_balance
                        HAVING u.credit_balance <> COALESCE(SUM(t.delta), 0)
                        """
                    )
                )
            )

        assert not drifted, (
            "credit_balance has drifted from the ledger for: "
            + ", ".join(
                f"{email} (cached {cached}, ledger {ledger})"
                for _id, email, cached, ledger in drifted
            )
        )


class TestCreditSettlement:
    def test_refund_returns_credits_and_writes_the_ledger(self, job_fixture):
        job_id, user_id = job_fixture["job_id"], job_fixture["user_id"]

        assert refund_credits(job_id, "test failure") is True

        with session_scope() as session:
            assert session.get(User, user_id).credit_balance == 130
            txns = list(
                session.scalars(
                    select(CreditTransaction).where(
                        CreditTransaction.job_id == job_id
                    )
                )
            )
            assert [t.reason for t in txns] == [CreditReason.JOB_REFUND]
            assert txns[0].delta == 30

    def test_second_refund_is_refused(self, job_fixture):
        """The worker and the reaper can both decide a job failed at nearly the
        same moment. credits_settled is the only thing stopping a user being
        paid twice."""
        job_id, user_id = job_fixture["job_id"], job_fixture["user_id"]

        assert refund_credits(job_id, "first") is True
        assert refund_credits(job_id, "second") is False

        with session_scope() as session:
            assert session.get(User, user_id).credit_balance == 130

    def test_refund_reason_reaches_the_user_visible_activity_log(
        self, job_fixture
    ):
        job_id = job_fixture["job_id"]
        refund_credits(job_id, "gpu exploded")

        with session_scope() as session:
            events = list(
                session.scalars(
                    select(JobEvent).where(JobEvent.job_id == job_id)
                )
            )
            assert any("gpu exploded" in (e.message or "") for e in events)

    def test_settled_job_cannot_later_be_refunded(self, job_fixture):
        """A completed job must never give credits back, however it is retried
        or reaped afterwards."""
        job_id, user_id = job_fixture["job_id"], job_fixture["user_id"]

        settle_credits(job_id)
        assert refund_credits(job_id, "too late") is False

        with session_scope() as session:
            # Still 100: the reservation happened at submission, on the web side.
            assert session.get(User, user_id).credit_balance == 100
