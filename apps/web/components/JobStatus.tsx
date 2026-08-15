"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import type { JobStatus as JobStatusEnum } from "@prisma/client";
import { Button, ButtonLink } from "./ui/Button";
import { cn, formatDuration, STATUS_COPY } from "@/lib/utils";

interface JobState {
  id: string;
  status: JobStatusEnum;
  model: string;
  prompt: string;
  errorMessage: string | null;
  attempts: number;
  queuePosition: number | null;
  estimatedWaitSeconds: number | null;
  videoUrl: string | null;
  hasAudio: boolean;
  events: { toStatus: JobStatusEnum; message: string | null; createdAt: string }[];
}

const STAGES: JobStatusEnum[] = [
  "QUEUED",
  "GENERATING",
  "POST_PROCESSING",
  "DONE",
];

export function JobStatusView({ initial }: { initial: JobState }) {
  const router = useRouter();
  const [job, setJob] = useState(initial);
  const [pollError, setPollError] = useState(false);
  const [busy, setBusy] = useState<"cancel" | "delete" | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const terminal = STATUS_COPY[job.status].terminal;

  async function cancel() {
    setBusy("cancel");
    setActionError(null);
    try {
      const res = await fetch(`/api/jobs/${job.id}/cancel`, { method: "POST" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error ?? "Could not cancel this job");
      }

      // job state is a useState seeded from the server-rendered `initial` prop,
      // so it does not pick up router.refresh()'s new server data - props only
      // affect state on mount. Without an explicit re-fetch here, the button
      // re-enables immediately (busy -> null below) while the visible status
      // stays stale for up to one poll tick (3s), and a second click in that
      // window hits the "already cancelled" 409 for an action that already
      // succeeded. Pull the fresh row directly instead of waiting on the poll.
      const freshRes = await fetch(`/api/jobs/${job.id}`, { cache: "no-store" });
      if (freshRes.ok) setJob(await freshRes.json());
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Cancel failed");
    } finally {
      setBusy(null);
    }
  }

  async function remove() {
    // Two-step confirm rather than window.confirm, which is blocked in some
    // embedded browsers and looks nothing like the rest of the app.
    if (!confirmDelete) {
      setConfirmDelete(true);
      setTimeout(() => setConfirmDelete(false), 4000);
      return;
    }

    setBusy("delete");
    setActionError(null);
    try {
      const res = await fetch(`/api/jobs/${job.id}`, { method: "DELETE" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error ?? "Could not delete this job");
      }
      router.push("/dashboard/gallery");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Delete failed");
      setBusy(null);
    }
  }

  useEffect(() => {
    if (terminal) return;

    let cancelled = false;
    // Back off after repeated failures instead of hammering a worker that is
    // already struggling.
    let consecutiveErrors = 0;

    const tick = async () => {
      try {
        const res = await fetch(`/api/jobs/${job.id}`, { cache: "no-store" });
        if (!res.ok) throw new Error(String(res.status));
        const next = (await res.json()) as JobState;
        if (cancelled) return;
        consecutiveErrors = 0;
        setPollError(false);
        setJob(next);
      } catch {
        if (cancelled) return;
        consecutiveErrors += 1;
        if (consecutiveErrors >= 3) setPollError(true);
      }
    };

    const interval = setInterval(tick, 3000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [job.id, terminal]);

  const copy = STATUS_COPY[job.status];
  const currentIndex = STAGES.indexOf(job.status);
  const failed = job.status === "FAILED" || job.status === "CANCELLED";

  return (
    <div className="space-y-8">
      {job.videoUrl ? (
        <div className="overflow-hidden rounded-2xl border border-[var(--border-bright)] bg-black">
          <video
            src={job.videoUrl}
            controls
            autoPlay
            loop
            muted={!job.hasAudio}
            playsInline
            className="aspect-video w-full"
          />
        </div>
      ) : (
        <div
          className={cn(
            "relative grid aspect-video w-full place-items-center overflow-hidden rounded-2xl border bg-[var(--surface)]",
            failed ? "border-red-500/30" : "border-[var(--border-bright)]",
          )}
        >
          {!failed && (
            <div className="absolute inset-0 animate-shimmer bg-[linear-gradient(110deg,transparent_35%,rgba(34,211,238,0.06)_50%,transparent_65%)]" />
          )}

          <div className="relative text-center">
            <p
              className={cn(
                "text-lg font-medium",
                failed && "text-red-400",
              )}
            >
              {copy.label}
            </p>
            <p className="mt-1 text-sm text-[var(--muted)]">
              {failed ? (job.errorMessage ?? copy.detail) : copy.detail}
            </p>

            {job.queuePosition !== null && job.queuePosition > 0 && (
              <p className="mt-3 font-mono text-xs text-[var(--muted)]">
                {job.queuePosition} ahead of you
                {job.estimatedWaitSeconds
                  ? ` · about ${formatDuration(job.estimatedWaitSeconds)}`
                  : ""}
              </p>
            )}

            {job.attempts > 1 && !failed && (
              <p className="mt-2 font-mono text-xs text-amber-400/80">
                retry {job.attempts}
              </p>
            )}
          </div>
        </div>
      )}

      {!failed && (
        <div>
          <div className="h-1 overflow-hidden rounded-full bg-[var(--border)]">
            <div
              className="h-full bg-gradient-to-r from-cyan-400 to-violet-400 transition-all duration-700 ease-out"
              style={{ width: `${copy.progress}%` }}
            />
          </div>

          <ol className="mt-4 flex justify-between gap-2 text-center">
            {STAGES.map((stage, i) => {
              const done = currentIndex > i;
              const active = currentIndex === i;
              return (
                <li key={stage} className="flex-1">
                  <div
                    className={cn(
                      "mx-auto h-2 w-2 rounded-full transition-colors",
                      done && "bg-cyan-400",
                      active && "bg-violet-400 ring-4 ring-violet-400/20",
                      !done && !active && "bg-[var(--border-bright)]",
                    )}
                  />
                  <span
                    className={cn(
                      "mt-2 block text-[11px]",
                      active
                        ? "text-[var(--foreground)]"
                        : "text-[var(--muted)]",
                    )}
                  >
                    {STATUS_COPY[stage].label}
                  </span>
                </li>
              );
            })}
          </ol>
        </div>
      )}

      {pollError && (
        <p className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-300">
          Lost contact with the server. Your job is still running — this page
          will reconnect automatically.
        </p>
      )}

      <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6">
        <h2 className="text-sm font-semibold">Prompt</h2>
        <p className="mt-2 text-sm leading-relaxed text-[var(--muted)]">
          {job.prompt}
        </p>
      </div>

      <details className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6">
        <summary className="cursor-pointer text-sm font-semibold">
          Activity log
        </summary>
        <ol className="mt-4 space-y-2 font-mono text-xs">
          {job.events.map((event, i) => (
            <li key={i} className="flex gap-3 text-[var(--muted)]">
              <span className="shrink-0 tabular-nums">
                {new Date(event.createdAt).toLocaleTimeString()}
              </span>
              <span className="text-[var(--foreground)]">{event.toStatus}</span>
              {event.message && <span>{event.message}</span>}
            </li>
          ))}
        </ol>
      </details>

      <div className="flex flex-wrap items-center gap-3">
        {job.videoUrl && (
          <a
            href={job.videoUrl}
            download={`neuronvision-${job.id}.mp4`}
            className="inline-flex h-10 items-center rounded-xl bg-gradient-to-r from-cyan-400 to-violet-400 px-4 text-sm font-semibold text-[#05060a]"
          >
            Download
          </a>
        )}

        {terminal && (
          <ButtonLink
            href={`/dashboard/new?from=${job.id}`}
            variant="secondary"
          >
            Generate again
          </ButtonLink>
        )}

        {!terminal && (
          <Button
            variant="secondary"
            onClick={cancel}
            disabled={busy !== null}
          >
            {busy === "cancel" ? "Cancelling…" : "Cancel"}
          </Button>
        )}

        <ButtonLink href="/dashboard/new" variant="ghost">
          Create another
        </ButtonLink>

        <Link
          href="/dashboard/gallery"
          className="inline-flex h-10 items-center rounded-xl px-4 text-sm text-[var(--muted)] transition-colors hover:text-[var(--foreground)]"
        >
          Gallery
        </Link>

        {terminal && (
          <Button
            variant="danger"
            onClick={remove}
            disabled={busy !== null}
            className="ml-auto"
          >
            {busy === "delete"
              ? "Deleting…"
              : confirmDelete
                ? "Click again to confirm"
                : "Delete"}
          </Button>
        )}
      </div>

      {actionError && (
        <p className="rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
          {actionError}
        </p>
      )}
    </div>
  );
}
