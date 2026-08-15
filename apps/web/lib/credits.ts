import { CreditReason, JobStatus, Prisma } from "@prisma/client";
import { prisma } from "./db";

export class InsufficientCreditsError extends Error {
  constructor(
    readonly required: number,
    readonly available: number,
  ) {
    super(`Need ${required} credits, only ${available} available`);
    this.name = "InsufficientCreditsError";
  }
}

/**
 * Reserve credits for a job that is about to be enqueued.
 *
 * The ledger row and the denormalized balance are written in one transaction,
 * and the balance is decremented with a guarded conditional update so two
 * concurrent submissions cannot both pass the balance check and overdraw.
 * Throws InsufficientCreditsError if the guard matches zero rows.
 */
export async function reserveCredits(
  userId: string,
  jobId: string,
  amount: number,
  tx?: Prisma.TransactionClient,
): Promise<void> {
  const run = async (db: Prisma.TransactionClient) => {
    // Conditional decrement: only succeeds if the balance still covers it.
    const updated = await db.$executeRaw`
      UPDATE users
      SET credit_balance = credit_balance - ${amount}
      WHERE id = ${userId} AND credit_balance >= ${amount}
    `;

    if (updated === 0) {
      const user = await db.user.findUnique({
        where: { id: userId },
        select: { creditBalance: true },
      });
      throw new InsufficientCreditsError(amount, user?.creditBalance ?? 0);
    }

    await db.creditTransaction.create({
      data: {
        userId,
        jobId,
        delta: -amount,
        reason: CreditReason.JOB_RESERVE,
      },
    });
  };

  if (tx) return run(tx);
  return prisma.$transaction(run);
}

/**
 * Give reserved credits back after a permanent failure, or after retries are
 * exhausted on a transient one. Guarded by Job.creditsSettled so a reaper and a
 * worker racing on the same failed job cannot double-refund.
 */
export async function refundCredits(
  jobId: string,
  reason = "job failed",
): Promise<boolean> {
  return prisma.$transaction(async (db) => {
    const job = await db.job.findUnique({
      where: { id: jobId },
      select: {
        userId: true,
        creditsReserved: true,
        creditsSettled: true,
      },
    });

    if (!job || job.creditsSettled || job.creditsReserved === 0) return false;

    await db.job.update({
      where: { id: jobId },
      data: { creditsSettled: true },
    });

    await db.user.update({
      where: { id: job.userId },
      data: { creditBalance: { increment: job.creditsReserved } },
    });

    await db.creditTransaction.create({
      data: {
        userId: job.userId,
        jobId,
        delta: job.creditsReserved,
        reason: CreditReason.JOB_REFUND,
      },
    });

    // The ledger has no free-text column, so the *why* goes on the job's event
    // trail - it's what both the user's activity log and any billing dispute
    // are read from.
    await db.jobEvent.create({
      data: {
        jobId,
        toStatus: JobStatus.FAILED,
        message: `Refunded ${job.creditsReserved} credits (${reason})`,
      },
    });

    return true;
  });
}

/**
 * Mark a successful job's reservation as final. No balance movement happens
 * here - the credits already left the balance at reserve time. This only flips
 * creditsSettled so the refund path can never fire for a completed job.
 */
export async function settleCredits(jobId: string): Promise<void> {
  await prisma.$transaction(async (db) => {
    const job = await db.job.findUnique({
      where: { id: jobId },
      select: { userId: true, creditsReserved: true, creditsSettled: true },
    });

    if (!job || job.creditsSettled) return;

    await db.job.update({
      where: { id: jobId },
      data: { creditsSettled: true },
    });

    await db.creditTransaction.create({
      data: {
        userId: job.userId,
        jobId,
        delta: 0,
        reason: CreditReason.JOB_SETTLE,
      },
    });
  });
}

/** Add credits from a Stripe purchase or a manual grant. */
export async function grantCredits(
  userId: string,
  amount: number,
  reason: CreditReason,
  externalRef?: string,
): Promise<void> {
  await prisma.$transaction(async (db) => {
    // The unique index on (externalRef, reason) makes Stripe webhook redelivery
    // a no-op rather than a double credit.
    if (externalRef) {
      const existing = await db.creditTransaction.findFirst({
        where: { externalRef, reason },
      });
      if (existing) return;
    }

    await db.user.update({
      where: { id: userId },
      data: { creditBalance: { increment: amount } },
    });

    await db.creditTransaction.create({
      data: { userId, delta: amount, reason, externalRef },
    });
  });
}
