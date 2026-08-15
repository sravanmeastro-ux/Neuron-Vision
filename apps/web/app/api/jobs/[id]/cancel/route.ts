import { NextResponse } from "next/server";
import { JobStatus } from "@prisma/client";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import {
  cancelJob,
  WorkerResponseError,
  WorkerUnavailableError,
} from "@/lib/workerClient";

export const dynamic = "force-dynamic";

/**
 * Cancel a job and return its credits.
 *
 * The worker owns the actual cancellation: a queued job is dropped outright,
 * while one already rendering is flagged and stops at the next stage boundary
 * (killing a model mid-forward-pass tends to leave VRAM unrecoverable without
 * a process restart).
 *
 * If the worker is unreachable we still cancel locally rather than leaving the
 * user stuck watching a job nothing will ever run - the reaper reconciles any
 * render that was genuinely in flight.
 */
export async function POST(
  _request: Request,
  { params }: { params: Promise<{ id: string }> },
) {
  const { id } = await params;
  const user = await currentUser();

  const job = await prisma.job.findFirst({
    where: { id, userId: user.id },
    select: { id: true, status: true },
  });

  if (!job) {
    return NextResponse.json({ error: "Job not found" }, { status: 404 });
  }

  const finished: JobStatus[] = [
    JobStatus.DONE,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
  ];
  if (finished.includes(job.status)) {
    return NextResponse.json(
      { error: `This job has already ${job.status.toLowerCase()}.` },
      { status: 409 },
    );
  }

  try {
    await cancelJob(job.id);
    return NextResponse.json({ cancelled: true });
  } catch (err) {
    if (err instanceof WorkerResponseError) {
      // The worker was reached and rejected the request - most likely it
      // raced this route's own status check and the job reached DONE/FAILED
      // in between. Report the job's *current* real state rather than
      // clobbering it: overwriting a genuine DONE/FAILED back to CANCELLED
      // was the actual bug here, discovered by a live race during testing.
      const current = await prisma.job.findUnique({
        where: { id: job.id },
        select: { status: true },
      });

      if (current && finished.includes(current.status)) {
        return NextResponse.json(
          {
            error: `This job has already ${current.status.toLowerCase()}.`,
          },
          { status: 409 },
        );
      }

      // Worker says not found / some other rejection we don't have a more
      // specific story for - surface it rather than guessing.
      return NextResponse.json(
        { error: err.message || "The render service rejected the cancel request." },
        { status: 502 },
      );
    }

    if (!(err instanceof WorkerUnavailableError)) throw err;

    // Genuinely unreachable: cancel locally rather than leaving the user
    // stuck watching a job nothing will ever run. If it turns out to have
    // still been rendering, the reaper reconciles it once the worker returns.
    const { refundCredits } = await import("@/lib/credits");

    await prisma.job.update({
      where: { id: job.id },
      data: {
        status: JobStatus.CANCELLED,
        completedAt: new Date(),
        events: {
          create: {
            fromStatus: job.status,
            toStatus: JobStatus.CANCELLED,
            message: "Cancelled by user (render service unreachable)",
          },
        },
      },
    });
    await refundCredits(job.id, "cancelled by user");

    return NextResponse.json({ cancelled: true, workerUnreachable: true });
  }
}
