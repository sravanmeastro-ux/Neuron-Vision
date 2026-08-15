import { JobStatus } from "@prisma/client";
import { prisma } from "./db";
import { env } from "./env";

/**
 * Per-user render caps.
 *
 * `MAX_QUEUE_DEPTH` already exists and is a global backpressure valve: it stops
 * the queue growing past the point where the last person in line waits longer
 * than they will tolerate. It does nothing at all about *who* filled it. One
 * account submitting in a loop occupies the entire service, and on open signup
 * that is not a hypothetical - it is the first thing that happens.
 *
 * Two limits, because they stop different things:
 *
 *   - Concurrency stops one account holding several of the four queue slots at
 *     once. With one serial GPU the honest default is 1: a second job from the
 *     same person cannot start any sooner for being queued, it only pushes
 *     somebody else back.
 *   - A daily count stops one account monopolising the GPU across the whole day
 *     without ever holding more than one slot at a time.
 *
 * Both are checked server-side at submission. The UI also hides the button, but
 * that is a courtesy: the API is the boundary, and anything enforced only in the
 * client is not enforced.
 */

export type LimitDenial = {
  reason: "concurrent" | "daily";
  message: string;
  /** When the user could next submit, if that is knowable. */
  retryAt?: Date;
  limit: number;
  current: number;
};

/** Statuses that occupy the GPU or a place in the queue ahead of it. */
const IN_FLIGHT: JobStatus[] = [
  JobStatus.UPLOADED,
  JobStatus.QUEUED,
  JobStatus.GENERATING,
  JobStatus.POST_PROCESSING,
];

export async function checkUserLimits(
  userId: string,
): Promise<LimitDenial | null> {
  const maxConcurrent = env().MAX_CONCURRENT_JOBS_PER_USER;
  const maxDaily = env().MAX_JOBS_PER_DAY;

  const since = new Date(Date.now() - 24 * 60 * 60 * 1000);

  // One round trip. These run on every submission, and the submission path
  // already makes several sequential database calls before it reaches the GPU.
  const [inFlight, today, oldest] = await Promise.all([
    prisma.job.count({ where: { userId, status: { in: IN_FLIGHT } } }),
    prisma.job.count({ where: { userId, createdAt: { gte: since } } }),
    // For the retry hint: the oldest job inside the window is the one whose
    // expiry frees the next slot.
    prisma.job.findFirst({
      where: { userId, createdAt: { gte: since } },
      orderBy: { createdAt: "asc" },
      select: { createdAt: true },
    }),
  ]);

  if (inFlight >= maxConcurrent) {
    return {
      reason: "concurrent",
      message:
        maxConcurrent === 1
          ? "You already have a render in progress. It has to finish before you can start another - there is one GPU, so queueing a second would not make it start any sooner."
          : `You already have ${inFlight} renders in progress, which is the limit of ${maxConcurrent}.`,
      limit: maxConcurrent,
      current: inFlight,
    };
  }

  if (today >= maxDaily) {
    // A rolling window, not a calendar day: a midnight reset invites everyone
    // to queue at midnight, which on a single GPU is the worst possible shape
    // for the load.
    const retryAt = oldest
      ? new Date(oldest.createdAt.getTime() + 24 * 60 * 60 * 1000)
      : undefined;

    return {
      reason: "daily",
      message: `You have started ${today} renders in the last 24 hours, which is the daily limit of ${maxDaily}. This is a single-GPU service and the cap is what keeps the queue usable for everyone.`,
      retryAt,
      limit: maxDaily,
      current: today,
    };
  }

  return null;
}
