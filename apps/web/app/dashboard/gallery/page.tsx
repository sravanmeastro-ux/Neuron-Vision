import { GalleryJobCard } from "@/components/GalleryJobCard";
import { ButtonLink } from "@/components/ui/Button";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { modelSpec } from "@/lib/models";
import { presignDownload } from "@/lib/storage";
import { formatRelativeTime, STATUS_COPY } from "@/lib/utils";

export const dynamic = "force-dynamic";

export default async function GalleryPage() {
  const user = await currentUser();

  const jobs = await prisma.job.findMany({
    where: { userId: user.id },
    orderBy: { createdAt: "desc" },
    take: 60,
    include: { thumbnailAsset: true },
  });

  // Presign in one pass so the grid doesn't await sequentially per card.
  const thumbnails = await Promise.all(
    jobs.map((job) =>
      job.thumbnailAsset
        ? presignDownload(job.thumbnailAsset.storageKey)
        : Promise.resolve(null),
    ),
  );

  if (jobs.length === 0) {
    return (
      <main className="mx-auto max-w-6xl px-6 py-12">
        <div className="grid place-items-center rounded-2xl border border-dashed border-[var(--border-bright)] py-24 text-center">
          <h1 className="text-xl font-semibold">Nothing here yet</h1>
          <p className="mt-2 max-w-sm text-sm text-[var(--muted)]">
            Your generated videos will appear here once you create your first
            one.
          </p>
          <ButtonLink href="/dashboard/new" className="mt-6">
            Create a video
          </ButtonLink>
        </div>
      </main>
    );
  }

  return (
    <main className="mx-auto max-w-6xl px-6 py-12">
      <header className="mb-10 flex items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">Gallery</h1>
          <p className="mt-2 text-sm text-[var(--muted)]">
            {jobs.length} {jobs.length === 1 ? "video" : "videos"}
          </p>
        </div>
        <ButtonLink href="/dashboard/new">New video</ButtonLink>
      </header>

      <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
        {jobs.map((job, i) => {
          const copy = STATUS_COPY[job.status];
          const spec = modelSpec(job.model);

          return (
            <GalleryJobCard
              key={job.id}
              id={job.id}
              prompt={job.prompt}
              modelName={spec.name}
              accent={spec.accent}
              relativeTime={formatRelativeTime(job.createdAt)}
              statusLabel={copy.label}
              thumbnail={thumbnails[i]}
              failed={job.status === "FAILED" || job.status === "CANCELLED"}
              canStop={!copy.terminal}
            />
          );
        })}
      </div>
    </main>
  );
}
