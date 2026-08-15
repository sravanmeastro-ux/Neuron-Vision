import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import { JobStatus } from "@prisma/client";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** User-facing copy for each pipeline stage, keyed off the job state machine. */
export const STATUS_COPY: Record<
  JobStatus,
  { label: string; detail: string; progress: number; terminal: boolean }
> = {
  UPLOADED: {
    label: "Preparing",
    detail: "Validating your uploads",
    progress: 5,
    terminal: false,
  },
  QUEUED: {
    label: "Queued",
    detail: "Waiting for a free GPU slot",
    progress: 15,
    terminal: false,
  },
  GENERATING: {
    label: "Generating",
    detail: "The model is rendering your video",
    progress: 60,
    terminal: false,
  },
  POST_PROCESSING: {
    label: "Finishing",
    detail: "Encoding and packaging the result",
    progress: 92,
    terminal: false,
  },
  DONE: {
    label: "Complete",
    detail: "Your video is ready",
    progress: 100,
    terminal: true,
  },
  FAILED: {
    label: "Failed",
    detail: "Something went wrong",
    progress: 100,
    terminal: true,
  },
  CANCELLED: {
    label: "Cancelled",
    detail: "This job was cancelled",
    progress: 100,
    terminal: true,
  },
};

export function formatDuration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return secs === 0 ? `${mins}m` : `${mins}m ${secs}s`;
}

/**
 * Parse a typed clip length: `4s`, `3m`, `1hr`, or a bare number of seconds.
 * Returns null when the string is not a single positive quantity.
 */
export function parseDurationInput(raw: string): number | null {
  const t = raw.trim().toLowerCase();
  if (!t) return null;
  const m = t.match(
    /^(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)?$/,
  );
  if (!m) return null;
  const n = Number(m[1]);
  if (!Number.isFinite(n) || n <= 0) return null;
  const unit = m[2] ?? "s";
  const head = unit[0];
  if (head === "h") return Math.round(n * 3600);
  if (head === "m") return Math.round(n * 60);
  return Math.round(n);
}

/** Compact form for the length field: `5s`, `3m`, `1hr`. */
export function formatDurationInput(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s >= 3600 && s % 3600 === 0) return `${s / 3600}hr`;
  if (s >= 60 && s % 60 === 0) return `${s / 60}m`;
  return `${s}s`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(1)} ${units[unit]}`;
}

export function formatRelativeTime(date: Date | string): string {
  const then = typeof date === "string" ? new Date(date) : date;
  const diffSeconds = (Date.now() - then.getTime()) / 1000;

  if (diffSeconds < 60) return "just now";
  if (diffSeconds < 3600) return `${Math.floor(diffSeconds / 60)}m ago`;
  if (diffSeconds < 86400) return `${Math.floor(diffSeconds / 3600)}h ago`;
  if (diffSeconds < 604800) return `${Math.floor(diffSeconds / 86400)}d ago`;
  return then.toLocaleDateString();
}
