"""Credit settlement from the worker side.

Mirrors apps/web/lib/credits.ts. Both services must agree that
Job.credits_settled is the single guard preventing a double refund - the worker
and the reaper can both decide a job has failed at nearly the same moment.
"""

from __future__ import annotations

import structlog
from sqlalchemy import update

from .db import CreditReason, CreditTransaction, Job, JobEvent, User, session_scope
from .ids import new_cuid

log = structlog.get_logger(__name__)


def refund_credits(job_id: str, reason: str = "job failed") -> bool:
    """Return a failed job's reserved credits. Idempotent."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None or job.credits_settled or job.credits_reserved == 0:
            return False

        # Flip the guard inside the same transaction as the balance change, so
        # a concurrent refund attempt sees credits_settled already true.
        job.credits_settled = True

        session.execute(
            update(User)
            .where(User.id == job.user_id)
            .values(credit_balance=User.credit_balance + job.credits_reserved)
        )

        session.add(
            CreditTransaction(
                id=new_cuid(),
                user_id=job.user_id,
                job_id=job_id,
                delta=job.credits_reserved,
                reason=CreditReason.JOB_REFUND,
            )
        )

        # The ledger has no free-text column, so the *why* goes on the job's
        # event trail, which is what the user's activity log renders and what a
        # billing dispute would be investigated from.
        session.add(
            JobEvent(
                id=new_cuid(),
                job_id=job_id,
                from_status=job.status,
                to_status=job.status,
                message=f"Refunded {job.credits_reserved} credits ({reason})",
            )
        )

        log.info(
            "credits_refunded",
            job_id=job_id,
            amount=job.credits_reserved,
            reason=reason,
        )
        return True


def settle_credits(job_id: str) -> None:
    """Finalize a successful job's reservation.

    No balance movement: the credits left the user's balance when the job was
    reserved at submission time. This only closes the door on a later refund.
    """
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None or job.credits_settled:
            return

        job.credits_settled = True

        session.add(
            CreditTransaction(
                id=new_cuid(),
                user_id=job.user_id,
                job_id=job_id,
                delta=0,
                reason=CreditReason.JOB_SETTLE,
            )
        )

        log.info("credits_settled", job_id=job_id, amount=job.credits_reserved)
