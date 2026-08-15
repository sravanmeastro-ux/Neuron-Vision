import type { ReactNode } from "react";
import { SiteFooter } from "@/components/site/SiteFooter";
import { SiteHeader } from "@/components/site/SiteHeader";

/**
 * Shared frame and typography for the legal documents.
 *
 * The prose styles live here rather than in each page so the three documents
 * cannot drift into looking like three different companies wrote them, and so
 * `LAST_UPDATED` is one constant - a policy page showing a stale date is worse
 * than one showing none, because the date is the part people rely on.
 */

export const LAST_UPDATED = "14 August 2026";

export function LegalPage({
  title,
  intro,
  children,
}: {
  title: string;
  intro: string;
  children: ReactNode;
}) {
  return (
    <>
      <SiteHeader signedIn={false} />

      <main className="mx-auto max-w-3xl px-6 py-20">
        <h1 className="text-4xl font-bold tracking-tight text-balance">
          {title}
        </h1>
        <p className="mt-3 text-sm text-[var(--muted)]">
          Last updated {LAST_UPDATED}
        </p>
        <p className="mt-6 text-lg leading-relaxed text-pretty text-[var(--muted)]">
          {intro}
        </p>

        <div
          className={[
            "mt-12 space-y-8",
            "[&_h2]:text-xl [&_h2]:font-semibold [&_h2]:tracking-tight [&_h2]:text-balance",
            "[&_h2]:mt-12 [&_h2]:mb-3 first:[&_h2]:mt-0",
            "[&_p]:text-sm [&_p]:leading-relaxed [&_p]:text-pretty [&_p]:text-[var(--muted)]",
            "[&_li]:text-sm [&_li]:leading-relaxed [&_li]:text-[var(--muted)]",
            "[&_ul]:mt-3 [&_ul]:space-y-2 [&_ul]:pl-5 [&_ul]:list-disc",
            "[&_strong]:font-semibold [&_strong]:text-[var(--foreground)]",
            "[&_a]:underline [&_a]:decoration-[var(--border-bright)] hover:[&_a]:text-[var(--foreground)]",
          ].join(" ")}
        >
          {children}
        </div>
      </main>

      <SiteFooter />
    </>
  );
}

/**
 * The placeholder every legal page needs and no code can fill in.
 *
 * These documents are only enforceable against a named legal entity at a real
 * address, and inventing one would be worse than leaving it obviously blank -
 * a policy naming a company that does not exist is not a policy. Rendered as a
 * visible marker so it cannot ship unnoticed.
 */
export function Placeholder({ children }: { children: ReactNode }) {
  return (
    <mark className="rounded bg-amber-400/20 px-1.5 py-0.5 font-medium text-amber-200">
      {children}
    </mark>
  );
}
