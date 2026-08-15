import Link from "next/link";
import { UserButton } from "@clerk/nextjs";
import { AUTH_BYPASS } from "@/lib/authMode";
import { currentUser } from "@/lib/auth";

// Every page under /dashboard reads per-user rows from Postgres. Without this,
// Next tries to prerender them at build time, which both fails (no database
// during a build) and would serve one user's data to everyone if it succeeded.
export const dynamic = "force-dynamic";

export default async function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const user = await currentUser();

  return (
    <div className="min-h-screen">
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
              href="/dashboard/new"
              className="rounded-lg px-3 py-2 text-[var(--muted)] transition-colors hover:bg-white/5 hover:text-[var(--foreground)]"
            >
              Create
            </Link>
            <Link
              href="/dashboard/gallery"
              className="rounded-lg px-3 py-2 text-[var(--muted)] transition-colors hover:bg-white/5 hover:text-[var(--foreground)]"
            >
              Gallery
            </Link>
            {/* The balance doubles as the way to top up - it is the thing
                people look at when they are about to run out, so making it the
                link saves hunting for a billing page in a menu. */}
            <Link
              href="/dashboard/billing"
              className="ml-3 flex items-center gap-2 rounded-lg border border-[var(--border-bright)] bg-[var(--surface)] px-3 py-1.5 transition-colors hover:border-cyan-400/50"
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  user.creditBalance > 0 ? "bg-cyan-400" : "bg-red-400"
                }`}
              />
              <span className="font-mono text-xs tabular-nums">
                {user.creditBalance}
              </span>
              <span className="text-xs text-[var(--muted)]">credits</span>
            </Link>

            {/* Needs Clerk context, which does not exist under the local
                bypass - see lib/authMode.ts. */}
            {!AUTH_BYPASS && (
              <div className="ml-2 flex items-center">
                <UserButton
                  appearance={{ elements: { avatarBox: "h-8 w-8" } }}
                />
              </div>
            )}
          </nav>
        </div>
      </header>

      {children}
    </div>
  );
}
