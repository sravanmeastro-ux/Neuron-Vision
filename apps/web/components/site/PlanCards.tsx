"use client";

import { useState } from "react";
import { Button, ButtonLink } from "@/components/ui/Button";
import {
  formatDuration,
  formatPrice,
  secondsFor,
  type Plan,
  type Topup,
} from "@/lib/pricing";
import { cn } from "@/lib/utils";

function useCheckout() {
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function buy(offerId: string) {
    setPending(offerId);
    setError(null);
    try {
      const res = await fetch("/api/billing/checkout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plan: offerId }),
      });
      const data = await res.json().catch(() => ({}));

      if (!res.ok || !data.url) {
        setError(data.error ?? "Could not start checkout. Please try again.");
        setPending(null);
        return;
      }
      // A full navigation, not a router push: Stripe Checkout is a different
      // origin and the client router cannot take us there. `assign` rather than
      // setting `location.href`, which the compiler's immutability rule reads
      // as mutating a value from outside the component.
      window.location.assign(data.url);
    } catch {
      setError("Could not reach the server. Check your connection.");
      setPending(null);
    }
  }

  return { pending, error, buy };
}

/**
 * The plans, as cards.
 *
 * Used by both the signed-out pricing page and the dashboard's billing page.
 * The difference is only what the button does - send a visitor to sign up, or
 * start a checkout session - so `signedIn` switches that rather than there
 * being two copies of the pricing to drift apart.
 */
export function PlanCards({
  plans,
  signedIn,
  currentTier,
  billingEnabled = true,
}: {
  plans: Plan[];
  signedIn: boolean;
  currentTier?: string;
  billingEnabled?: boolean;
}) {
  const { pending, error, buy } = useCheckout();

  return (
    <div>
      <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
        {plans.map((p) => {
          const current = currentTier === p.tier;
          return (
            <div
              key={p.id}
              className={cn(
                "relative flex flex-col rounded-2xl border bg-[var(--surface)] p-6",
                p.featured
                  ? "border-cyan-400/40 shadow-[0_0_40px_-16px_rgba(34,211,238,0.45)]"
                  : "border-[var(--border)]",
              )}
            >
              {p.featured && !current && (
                <span className="absolute -top-2.5 left-6 rounded-full bg-gradient-to-r from-cyan-400 to-violet-400 px-2.5 py-0.5 text-[10px] font-semibold tracking-wide text-[#05060a] uppercase">
                  Most chosen
                </span>
              )}
              {current && (
                <span className="absolute -top-2.5 left-6 rounded-full border border-[var(--border-bright)] bg-[var(--surface-raised)] px-2.5 py-0.5 text-[10px] font-semibold tracking-wide text-[var(--muted)] uppercase">
                  Your plan
                </span>
              )}

              <h3 className="text-sm font-semibold tracking-tight">{p.name}</h3>

              <div className="mt-4 flex items-baseline gap-1.5">
                <span className="text-3xl font-bold tracking-tight tabular-nums">
                  {formatPrice(p.amountCents, p.currency)}
                </span>
                <span className="text-xs text-[var(--muted)]">/ month</span>
              </div>

              <dl className="mt-5 space-y-2.5 border-t border-[var(--border)] pt-5 text-sm">
                <div className="flex items-baseline justify-between gap-3">
                  <dt className="text-[var(--muted)]">Credits</dt>
                  <dd className="font-mono tabular-nums text-[var(--accent)]">
                    {p.creditsPerMonth.toLocaleString()}
                    <span className="ml-1 text-xs text-[var(--muted)]">/mo</span>
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-3">
                  <dt className="text-[var(--muted)]">Max video length</dt>
                  <dd className="font-mono tabular-nums">
                    {formatDuration(p.maxDurationSeconds)}
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-3">
                  <dt className="text-[var(--muted)]">Video per month</dt>
                  <dd className="font-mono tabular-nums">
                    ~{formatDuration(secondsFor(p.creditsPerMonth))}
                  </dd>
                </div>
              </dl>

              <p className="mt-5 flex-1 text-sm text-pretty text-[var(--muted)]">
                {p.blurb}
              </p>

              <div className="mt-6">
                {!signedIn ? (
                  <ButtonLink
                    href="/sign-up"
                    variant={p.featured ? "primary" : "secondary"}
                    className="w-full"
                  >
                    Get started
                  </ButtonLink>
                ) : (
                  <Button
                    variant={p.featured ? "primary" : "secondary"}
                    className="w-full"
                    disabled={!billingEnabled || current || pending !== null}
                    onClick={() => buy(p.id)}
                  >
                    {current
                      ? "Current plan"
                      : pending === p.id
                        ? "Redirecting…"
                        : "Choose plan"}
                  </Button>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {!billingEnabled && signedIn && (
        <p className="mt-6 text-center text-sm text-[var(--muted)]">
          Card payments are temporarily unavailable. Nothing has been charged.
        </p>
      )}

      {error && (
        <p
          role="alert"
          className="mt-6 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-center text-sm text-red-300"
        >
          {error}
        </p>
      )}

      <p className="mt-8 text-center text-xs leading-relaxed text-[var(--muted)]">
        Billed monthly, cancel any time. Your first month is charged when you
        subscribe. Unused credits roll over and never expire, and credits are
        returned automatically if a render fails.
      </p>
    </div>
  );
}

/**
 * One-off credit packs. Same checkout route as plans; Stripe runs them as a
 * single payment so they cannot rewrite the monthly subscription.
 */
export function TopupCards({
  packs,
  signedIn,
  billingEnabled = true,
}: {
  packs: Topup[];
  signedIn: boolean;
  billingEnabled?: boolean;
}) {
  const { pending, error, buy } = useCheckout();

  return (
    <div>
      <div className="grid gap-5 sm:grid-cols-2">
        {packs.map((p) => (
          <div
            key={p.id}
            className={cn(
              "relative flex flex-col rounded-2xl border bg-[var(--surface)] p-6",
              p.featured
                ? "border-cyan-400/40 shadow-[0_0_40px_-16px_rgba(34,211,238,0.45)]"
                : "border-[var(--border)]",
            )}
          >
            {p.featured && (
              <span className="absolute -top-2.5 left-6 rounded-full bg-gradient-to-r from-cyan-400 to-violet-400 px-2.5 py-0.5 text-[10px] font-semibold tracking-wide text-[#05060a] uppercase">
                Best value
              </span>
            )}

            <h3 className="text-sm font-semibold tracking-tight">{p.name}</h3>

            <div className="mt-4 flex items-baseline gap-1.5">
              <span className="text-3xl font-bold tracking-tight tabular-nums">
                {formatPrice(p.amountCents, p.currency)}
              </span>
              <span className="text-xs text-[var(--muted)]">one-time</span>
            </div>

            <dl className="mt-5 space-y-2.5 border-t border-[var(--border)] pt-5 text-sm">
              <div className="flex items-baseline justify-between gap-3">
                <dt className="text-[var(--muted)]">Credits</dt>
                <dd className="font-mono tabular-nums text-[var(--accent)]">
                  {p.credits.toLocaleString()}
                </dd>
              </div>
              <div className="flex items-baseline justify-between gap-3">
                <dt className="text-[var(--muted)]">Buys about</dt>
                <dd className="font-mono tabular-nums">
                  {formatDuration(secondsFor(p.credits))} of video
                </dd>
              </div>
            </dl>

            <p className="mt-5 flex-1 text-sm text-pretty text-[var(--muted)]">
              {p.blurb}
            </p>

            <div className="mt-6">
              {!signedIn ? (
                <ButtonLink
                  href="/sign-up"
                  variant={p.featured ? "primary" : "secondary"}
                  className="w-full"
                >
                  Get started
                </ButtonLink>
              ) : (
                <Button
                  variant={p.featured ? "primary" : "secondary"}
                  className="w-full"
                  disabled={!billingEnabled || pending !== null}
                  onClick={() => buy(p.id)}
                >
                  {pending === p.id ? "Redirecting…" : "Buy credits"}
                </Button>
              )}
            </div>
          </div>
        ))}
      </div>

      {!billingEnabled && signedIn && (
        <p className="mt-6 text-center text-sm text-[var(--muted)]">
          Card payments are temporarily unavailable. Nothing has been charged.
        </p>
      )}

      {error && (
        <p
          role="alert"
          className="mt-6 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-center text-sm text-red-300"
        >
          {error}
        </p>
      )}

      <p className="mt-8 text-center text-xs leading-relaxed text-[var(--muted)]">
        Charged once. Credits are added to your balance and never expire. A
        topup does not change your plan or the longest video you can request.
      </p>
    </div>
  );
}
