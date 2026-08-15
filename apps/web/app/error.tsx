"use client";

import { useEffect } from "react";
import { Button, ButtonLink } from "@/components/ui/Button";

/**
 * Last-resort boundary for an unhandled server or render error.
 *
 * Deliberately says nothing about what went wrong. `error.message` on a server
 * component error can carry a database URL or a stack frame, and Next only
 * redacts it in production - so quoting it here leaks in development and
 * teaches nobody anything in production. The digest is what support can
 * actually correlate against the logs.
 */
export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <main className="mx-auto flex min-h-screen max-w-xl flex-col items-center justify-center px-6 text-center">
      <h1 className="text-3xl font-bold tracking-tight text-balance">
        Something went wrong
      </h1>
      <p className="mt-4 text-pretty text-[var(--muted)]">
        This is on us, not on you. Nothing you were working on has been lost,
        and no credits have been spent on a render that did not run.
      </p>

      <div className="mt-8 flex flex-wrap justify-center gap-3">
        <Button onClick={reset}>Try again</Button>
        <ButtonLink href="/dashboard/new" variant="secondary">
          Back to the dashboard
        </ButtonLink>
      </div>

      {error.digest && (
        <p className="mt-10 font-mono text-xs text-[var(--muted)]">
          Reference: {error.digest}
        </p>
      )}
    </main>
  );
}
