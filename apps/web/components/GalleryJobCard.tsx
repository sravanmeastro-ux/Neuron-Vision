"use client";

import { useState, type MouseEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { cn } from "@/lib/utils";

interface GalleryJobCardProps {
  id: string;
  prompt: string;
  modelName: string;
  accent: string;
  relativeTime: string;
  statusLabel: string;
  thumbnail: string | null;
  failed: boolean;
  canStop: boolean;
}

export function GalleryJobCard({
  id,
  prompt,
  modelName,
  accent,
  relativeTime,
  statusLabel,
  thumbnail,
  failed,
  canStop,
}: GalleryJobCardProps) {
  const router = useRouter();
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function stopRender(event: MouseEvent<HTMLButtonElement>) {
    event.preventDefault();
    event.stopPropagation();
    if (stopping) return;

    setStopping(true);
    setError(null);
    try {
      const res = await fetch(`/api/jobs/${id}/cancel`, { method: "POST" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error ?? "Could not stop this render");
      }
      router.refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not stop this render");
      setStopping(false);
    }
  }

  return (
    <article className="group relative overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--surface)] transition-all hover:border-[var(--border-bright)]">
      <Link href={`/dashboard/jobs/${id}`} className="block">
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
              {statusLabel}
            </div>
          )}

          {canStop && (
            <div className="absolute inset-x-0 bottom-0 h-0.5 animate-shimmer bg-[linear-gradient(90deg,transparent,#22d3ee,transparent)]" />
          )}
        </div>

        <div className="p-4">
          <p className="line-clamp-2 text-sm leading-snug">{prompt}</p>
          <div className="mt-3 flex items-center justify-between font-mono text-[11px] text-[var(--muted)]">
            <span style={{ color: accent }}>{modelName}</span>
            <span>{relativeTime}</span>
          </div>
          {error && (
            <p className="mt-2 text-[11px] leading-snug text-red-400">{error}</p>
          )}
        </div>
      </Link>

      {canStop && (
        <button
          type="button"
          onClick={stopRender}
          disabled={stopping}
          className="absolute top-2.5 right-2.5 z-10 inline-flex h-8 items-center rounded-lg border border-red-500/40 bg-black/70 px-2.5 text-xs font-medium text-red-200 backdrop-blur-sm transition-colors hover:bg-red-500/20 disabled:opacity-50"
        >
          {stopping ? "Stopping…" : "Stop"}
        </button>
      )}
    </article>
  );
}
