import Link from "next/link";
import { ButtonLink } from "@/components/ui/Button";

/**
 * Header for the public pages.
 *
 * Separate from the dashboard's own header rather than shared with it. They
 * look alike but answer to different things: this one has to work for a visitor
 * who has never signed in, and the dashboard's carries a credit balance and
 * account controls that only mean anything once there is a session. Merging
 * them produces a component whose every line is behind a conditional.
 */
export function SiteHeader({ signedIn }: { signedIn: boolean }) {
  return (
    <header className="sticky top-0 z-50 border-b border-[var(--border)] bg-[color-mix(in_srgb,var(--background)_85%,transparent)] backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
        <Link href="/" className="flex items-center gap-2.5">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br from-cyan-400 to-violet-400 text-sm font-bold text-[#05060a]">
            N
          </span>
          <span className="text-sm font-semibold tracking-tight">
            NeuronVision
          </span>
        </Link>

        <nav className="flex items-center gap-1 text-sm">
          <Link
            href="/pricing"
            className="rounded-lg px-3 py-2 text-[var(--muted)] transition-colors hover:bg-white/5 hover:text-[var(--foreground)]"
          >
            Pricing
          </Link>

          {signedIn ? (
            <ButtonLink href="/dashboard/new" size="sm" className="ml-2">
              Dashboard
            </ButtonLink>
          ) : (
            <>
              <Link
                href="/sign-in"
                className="rounded-lg px-3 py-2 text-[var(--muted)] transition-colors hover:bg-white/5 hover:text-[var(--foreground)]"
              >
                Sign in
              </Link>
              <ButtonLink href="/sign-up" size="sm" className="ml-2">
                Get started
              </ButtonLink>
            </>
          )}
        </nav>
      </div>
    </header>
  );
}
