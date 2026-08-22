import type { Metadata } from "next";
import { CreditReason } from "@prisma/client";
import { PlanCards, TopupCards } from "@/components/site/PlanCards";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { stripeConfigured } from "@/lib/env";
import { PLANS, TOPUPS, formatDuration, maxDurationForTier, secondsFor } from "@/lib/pricing";

export const metadata: Metadata = {
  title: "Credits",
  robots: { index: false, follow: false },
};

export const dynamic = "force-dynamic";

const REASON_LABEL: Record<CreditReason, string> = {
  PURCHASE: "Purchase",
  GRANT: "Granted",
  JOB_RESERVE: "Render started",
  JOB_REFUND: "Render failed — refunded",
  JOB_SETTLE: "Render completed",
};

export default async function BillingPage({
  searchParams,
}: {
  searchParams: Promise<{ purchase?: string }>;
}) {
  const { purchase } = await searchParams;
  const user = await currentUser();

  // The ledger, not the balance column: the balance is a denormalized cache and
  // this page is where someone comes to check it is right.
  const history = await prisma.creditTransaction.findMany({
    where: { userId: user.id },
    orderBy: { createdAt: "desc" },
    take: 25,
    select: {
      id: true,
      delta: true,
      reason: true,
      createdAt: true,
      job: { select: { id: true, prompt: true } },
    },
  });

  return (
    <main className="mx-auto max-w-5xl px-6 py-12">
      {purchase === "success" && (
        <div
          role="status"
          className="mb-8 rounded-xl border border-green-500/30 bg-green-500/10 px-4 py-3 text-sm text-green-300"
        >
          Payment received. Your credits are on the balance below — if they have
          not appeared yet, give it a few seconds and refresh.
        </div>
      )}
      {purchase === "cancelled" && (
        <div
          role="status"
          className="mb-8 rounded-xl border border-[var(--border-bright)] bg-[var(--surface)] px-4 py-3 text-sm text-[var(--muted)]"
        >
          Checkout cancelled. Nothing was charged.
        </div>
      )}

      <header>
        <h1 className="text-3xl font-bold tracking-tight">Credits</h1>
        <div className="mt-6 flex flex-wrap items-end gap-x-8 gap-y-3 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6">
          <div>
            <p className="text-xs tracking-wider text-[var(--muted)] uppercase">
              Balance
            </p>
            <p className="mt-1 font-mono text-3xl font-bold tabular-nums text-[var(--accent)]">
              {user.creditBalance.toLocaleString()}
            </p>
          </div>
          <div className="pb-1.5">
            <p className="text-xs tracking-wider text-[var(--muted)] uppercase">
              Buys
            </p>
            <p className="mt-1 text-sm">
              about {formatDuration(secondsFor(user.creditBalance))} of video
            </p>
          </div>
          <div className="pb-1.5">
            <p className="text-xs tracking-wider text-[var(--muted)] uppercase">
              Plan
            </p>
            <p className="mt-1 text-sm">
              {user.tier === "FREE" ? "Free" : user.tier.charAt(0) + user.tier.slice(1).toLowerCase()}
              <span className="text-[var(--muted)]">
                {" "}&middot; up to {formatDuration(maxDurationForTier(user.tier))} per video
              </span>
            </p>
          </div>
        </div>
      </header>

      <section className="mt-14">
        <h2 className="text-xl font-semibold tracking-tight">Plans</h2>
        <div className="mt-6">
          <PlanCards
            plans={PLANS}
            signedIn
            currentTier={user.tier}
            billingEnabled={stripeConfigured()}
          />
        </div>
      </section>

      <section className="mt-16">
        <h2 className="text-xl font-semibold tracking-tight">Top up credits</h2>
        <p className="mt-2 text-sm text-[var(--muted)]">
          One-time packs. They add to your balance and do not change your plan.
        </p>
        <div className="mt-6">
          <TopupCards
            packs={TOPUPS}
            signedIn
            billingEnabled={stripeConfigured()}
          />
        </div>
      </section>

      <section className="mt-16">
        <h2 className="text-xl font-semibold tracking-tight">History</h2>

        {history.length === 0 ? (
          <p className="mt-4 text-sm text-[var(--muted)]">
            Nothing yet.
          </p>
        ) : (
          <div className="mt-6 overflow-x-auto rounded-2xl border border-[var(--border)]">
            <table className="w-full text-sm">
              <thead className="border-b border-[var(--border)] bg-[var(--surface)] text-left">
                <tr className="text-xs tracking-wider text-[var(--muted)] uppercase">
                  <th className="px-5 py-3 font-medium">Date</th>
                  <th className="px-5 py-3 font-medium">Reason</th>
                  <th className="px-5 py-3 text-right font-medium">Change</th>
                </tr>
              </thead>
              <tbody>
                {history.map((row) => (
                  <tr
                    key={row.id}
                    className="border-b border-[var(--border)] last:border-0"
                  >
                    <td className="px-5 py-3 whitespace-nowrap text-[var(--muted)] tabular-nums">
                      {row.createdAt.toLocaleDateString("en-GB", {
                        day: "2-digit",
                        month: "short",
                        year: "numeric",
                      })}
                    </td>
                    <td className="px-5 py-3">
                      <span>{REASON_LABEL[row.reason]}</span>
                      {row.job && (
                        <span className="ml-2 text-[var(--muted)]">
                          {row.job.prompt.slice(0, 48)}
                          {row.job.prompt.length > 48 ? "…" : ""}
                        </span>
                      )}
                    </td>
                    <td
                      className={`px-5 py-3 text-right font-mono tabular-nums ${
                        row.delta > 0
                          ? "text-green-400"
                          : row.delta < 0
                            ? "text-[var(--muted)]"
                            : "text-[var(--muted)]"
                      }`}
                    >
                      {row.delta > 0 ? `+${row.delta}` : row.delta || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </main>
  );
}
