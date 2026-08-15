import { NextResponse } from "next/server";
import { JobStatus } from "@prisma/client";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { modelSpec } from "@/lib/models";
import { deleteObject, presignDownload } from "@/lib/storage";

/**
 * Polled by the job status page every few seconds while a job is in flight.
 *
 * Deliberately not a WebSocket: jobs take minutes and transition maybe five
 * times total, so polling is cheaper to operate and survives worker restarts
 * without reconnection logic.
 */
export const dynamic = "force-dynamic";

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ id: string }> },
) {
  const { id } = await params;
  const user = await currentUser();

  const job = await prisma.job.findFirst({
    where: { id, userId: user.id },
    include: {
      outputAsset: true,
      thumbnailAsset: true,
      events: { orderBy: { createdAt: "asc" } },
    },
  });

  if (!job) {
    return NextResponse.json({ error: "Job not found" }, { status: 404 });
  }

  // Only presign once the object actually exists, otherwise the client gets a
  // URL that 404s mid-render.
  const [videoUrl, thumbnailUrl] = await Promise.all([
    job.outputAsset ? presignDownload(job.outputAsset.storageKey) : null,
    job.thumbnailAsset ? presignDownload(job.thumbnailAsset.storageKey) : null,
  ]);

  // Queue position is computed on read rather than stored, so it stays correct
  // as jobs ahead of this one finish without needing a fan-out update.
  let queuePosition: number | null = null;
  let estimatedWaitSeconds: number | null = null;

  if (job.status === JobStatus.QUEUED) {
    queuePosition = await prisma.job.count({
      where: {
        status: JobStatus.QUEUED,
        createdAt: { lt: job.createdAt },
      },
    });
    estimatedWaitSeconds =
      (queuePosition + 1) * modelSpec(job.model).estimatedRuntimeSeconds;
  }

  return NextResponse.json({
    id: job.id,
    status: job.status,
    model: job.model,
    prompt: job.prompt,
    errorMessage: job.errorMessage,
    errorKind: job.errorKind,
    attempts: job.attempts,
    createdAt: job.createdAt,
    startedAt: job.startedAt,
    completedAt: job.completedAt,
    queuePosition,
    estimatedWaitSeconds,
    videoUrl,
    thumbnailUrl,
    hasAudio: modelSpec(job.model).supportsAudio,
    events: job.events.map((e) => ({
      toStatus: e.toStatus,
      message: e.message,
      createdAt: e.createdAt,
    })),
  });
}

/**
 * Delete a job and every object it produced.
 *
 * Storage is cleared before the row, because the row holds the only pointers to
 * those keys - losing it first would orphan the objects in the bucket forever.
 * Uploads are left alone: another job may still reference the same source clip.
 */
export async function DELETE(
  _request: Request,
  { params }: { params: Promise<{ id: string }> },
) {
  const { id } = await params;
  const user = await currentUser();

  const job = await prisma.job.findFirst({
    where: { id, userId: user.id },
    include: { outputAsset: true, thumbnailAsset: true },
  });

  if (!job) {
    return NextResponse.json({ error: "Job not found" }, { status: 404 });
  }

  const running: JobStatus[] = [
    JobStatus.QUEUED,
    JobStatus.GENERATING,
    JobStatus.POST_PROCESSING,
  ];
  if (running.includes(job.status)) {
    return NextResponse.json(
      { error: "Cancel this job before deleting it." },
      { status: 409 },
    );
  }

  const assets = [job.outputAsset, job.thumbnailAsset].filter(
    (a): a is NonNullable<typeof a> => a !== null,
  );

  // A storage object that fails to delete is a cost leak, not a correctness
  // problem, so it must not block removing the row the user asked to remove.
  await Promise.allSettled(assets.map((a) => deleteObject(a.storageKey)));

  await prisma.$transaction([
    // Null the FKs first; jobs.output_asset_id etc. reference these rows.
    prisma.job.update({
      where: { id: job.id },
      data: {
        outputAssetId: null,
        thumbnailAssetId: null,
      },
    }),
    prisma.asset.deleteMany({ where: { id: { in: assets.map((a) => a.id) } } }),
    prisma.job.delete({ where: { id: job.id } }),
  ]);

  return NextResponse.json({ deleted: true });
}
