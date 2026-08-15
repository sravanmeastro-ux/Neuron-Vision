import Link from "next/link";
import { ButtonLink } from "@/components/ui/Button";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { modelSpec } from "@/lib/models";
import { presignDownload } from "@/lib/storage";
import { cn, formatRelativeTime, STATUS_COPY } from "@/lib/utils";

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
          const thumbnail = thumbnails[i];
          const failed = job.status === "FAILED" || job.status === "CANCELLED";

          return (
            <Link
              key={job.id}
              href={`/dashboard/jobs/${job.id}`}
              className="group overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--surface)] transition-all hover:border-[var(--border-bright)]"
            >
              <div className="relative aspect-video overflow-hidden bg-black">
                {thumbnail ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={thumbnail}
                    alt=""
                    className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-105"
                  />
                ) : (
                  <div
                    className={cn(
                      "grid h-full place-items-center text-xs",
                      failed ? "text-red-400" : "text-[var(--muted)]",
                    )}
                  >
                    {copy.label}
                  </div>
                )}

                {!copy.terminal && (
                  <div className="absolute inset-x-0 bottom-0 h-0.5 animate-shimmer bg-[linear-gradient(90deg,transparent,#22d3ee,transparent)]" />
                )}
              </div>

              <div className="p-4">
                <p className="line-clamp-2 text-sm leading-snug">
                  {job.prompt}
                </p>
                <div className="mt-3 flex items-center justify-between font-mono text-[11px] text-[var(--muted)]">
                  <span style={{ color: spec.accent }}>{spec.name}</span>
                  <span>{formatRelativeTime(job.createdAt)}</span>
                </div>
              </div>
            </Link>
          );
        })}
      </div>
    </main>
  );
}
