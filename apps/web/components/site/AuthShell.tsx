import Link from "next/link";
import type { ReactNode } from "react";

/**
 * Frame for the Clerk sign-in and sign-up widgets.
 *
 * Clerk's own components are left to render themselves rather than being
 * restyled element by element: their internal class names are not a public API,
 * and a login box that half-matches the site after an upgrade is worse than one
 * that is plainly a login box. What this contributes is the surround - the mark,
 * the framing copy, and a way back to the site.
 */
export function AuthShell({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: ReactNode;
}) {
  return (
    <main className="flex min-h-screen flex-col items-center justify-center px-6 py-16">
      <Link
        href="/"
        className="mb-8 flex items-center gap-2.5 transition-opacity hover:opacity-80"
      >
        <span className="grid h-9 w-9 place-items-center rounded-lg bg-gradient-to-br from-cyan-400 to-violet-400 text-sm font-bold text-[#05060a]">
          N
        </span>
        <span className="text-base font-semibold tracking-tight">
          NeuronVision
        </span>
      </Link>

      <div className="mb-8 max-w-sm text-center">
        <h1 className="text-2xl font-semibold tracking-tight text-balance">
          {title}
        </h1>
        <p className="mt-2 text-sm text-pretty text-[var(--muted)]">
          {subtitle}
        </p>
      </div>

      {children}

      <p className="mt-8 max-w-xs text-center text-xs leading-relaxed text-[var(--muted)]">
        By continuing you agree to our{" "}
        <Link href="/legal/terms" className="underline hover:text-[var(--foreground)]">
          Terms
        </Link>{" "}
        and{" "}
        <Link href="/legal/privacy" className="underline hover:text-[var(--foreground)]">
          Privacy Policy
        </Link>
        .
      </p>
    </main>
  );
}
