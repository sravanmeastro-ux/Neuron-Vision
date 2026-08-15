import { notFound } from "next/navigation";
import { JobStatusView } from "@/components/JobStatus";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { modelSpec } from "@/lib/models";
import { presignDownload } from "@/lib/storage";
import { JobStatus } from "@prisma/client";

export const dynamic = "force-dynamic";

export default async function JobPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const user = await currentUser();

  const job = await prisma.job.findFirst({
    where: { id, userId: user.id },
    include: {
      outputAsset: true,
      events: { orderBy: { createdAt: "asc" } },
    },
  });

  if (!job) notFound();

  // Server-render the first frame of state so the page is useful before the
  // client-side poll loop has run even once.
  const videoUrl = job.outputAsset
    ? await presignDownload(job.outputAsset.storageKey)
    : null;

  let queuePosition: number | null = null;
  let estimatedWaitSeconds: number | null = null;

  if (job.status === JobStatus.QUEUED) {
    queuePosition = await prisma.job.count({
      where: { status: JobStatus.QUEUED, createdAt: { lt: job.createdAt } },
    });
    estimatedWaitSeconds =
      (queuePosition + 1) * modelSpec(job.model).estimatedRuntimeSeconds;
  }

  return (
    <main className="mx-auto max-w-3xl px-6 py-12">
      <header className="mb-8">
        <h1 className="text-3xl font-semibold tracking-tight">
          {modelSpec(job.model).name}
        </h1>
        <p className="mt-1 font-mono text-xs text-[var(--muted)]">{job.id}</p>
      </header>

      <JobStatusView
        initial={{
          id: job.id,
          status: job.status,
          model: job.model,
          prompt: job.prompt,
          errorMessage: job.errorMessage,
          attempts: job.attempts,
          queuePosition,
          estimatedWaitSeconds,
          videoUrl,
          hasAudio: modelSpec(job.model).supportsAudio,
          events: job.events.map((e) => ({
            toStatus: e.toStatus,
            message: e.message,
            createdAt: e.createdAt.toISOString(),
          })),
        }}
      />
    </main>
  );
}
