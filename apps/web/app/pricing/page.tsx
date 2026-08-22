import type { Metadata } from "next";
import Link from "next/link";
import { PlanCards, TopupCards } from "@/components/site/PlanCards";
import { SiteFooter } from "@/components/site/SiteFooter";
import { SiteHeader } from "@/components/site/SiteHeader";
import { currentUserOrNull } from "@/lib/auth";
import { stripeConfigured } from "@/lib/env";
import { PLANS, SIGNUP_GRANT_DISPLAY, TOPUPS, clipsFor } from "@/lib/pricing";

export const metadata: Metadata = {
  title: "Pricing",
  description:
    "Monthly plans and one-time credit topups for NeuronVision. Unused credits never expire.",
  alternates: { canonical: "/pricing" },
};

// Reads the session to decide between "Get started" and "Buy credits".
export const dynamic = "force-dynamic";

export default async function PricingPage() {
  const user = await currentUserOrNull();

  return (
    <>
      <SiteHeader signedIn={Boolean(user)} />

      <main className="mx-auto max-w-5xl px-6 py-20">
        <div className="mx-auto max-w-2xl text-center">
          <h1 className="text-4xl font-bold tracking-tight text-balance sm:text-5xl">
Plans that scale with the work
          </h1>
          <p className="mx-auto mt-5 max-w-xl text-lg text-pretty text-[var(--muted)]">
            Monthly credits, cancel any time. Start with{" "}
            {SIGNUP_GRANT_DISPLAY} free credits — about{" "}
            {clipsFor(SIGNUP_GRANT_DISPLAY)} clips — no card required.
          </p>
        </div>

        <div className="mt-14">
          <PlanCards
            plans={PLANS}
            signedIn={Boolean(user)}
            currentTier={user?.tier}
            billingEnabled={stripeConfigured()}
          />
        </div>

        <div className="mt-20">
          <h2 className="text-center text-2xl font-semibold tracking-tight">
            Need extra credits?
          </h2>
          <p className="mx-auto mt-3 max-w-xl text-center text-pretty text-[var(--muted)]">
            One-time packs. They add to your balance and do not change your plan
            or the longest video you can make.
          </p>
          <div className="mt-10">
            <TopupCards
              packs={TOPUPS}
              signedIn={Boolean(user)}
              billingEnabled={stripeConfigured()}
            />
          </div>
        </div>

        <section className="mx-auto mt-20 max-w-2xl">
          <h2 className="text-center text-xl font-semibold tracking-tight">
            Worth knowing first
          </h2>
          <dl className="mt-8 space-y-6">
            {[
              {
                q: "How long does a render take?",
                a: "Longer than a hosted service, and it scales with length. The model renders 5 seconds at a time, so a 30 second video is six passes and an hour is 720 of them. Renders run one at a time on dedicated GPU hardware, and the dashboard shows your place in the queue. Long videos are measured in hours, not minutes.",
              },
              {
                q: "What happens if a render fails?",
                a: "The credits go back to your balance automatically. You are only charged for renders that finish.",
              },
              {
                q: "Do credits expire?",
                a: "No. Each month's credits and any topup you buy are added to your balance and unused ones roll over, so a quiet month is not lost.",
              },
              {
                q: "What is a topup?",
                a: "A one-time purchase of extra credits: 1,000 for $20, or 10,000 for $150. They do not renew, do not change your plan, and do not raise the per-video length cap.",
              },
              {
                q: "Can I cancel?",
                a: "Any time, and you keep the credits you have already paid for. Cancelling stops the next charge and returns the account to the free 5 second limit; it does not empty your balance.",
              },
              {
                q: "Who owns what I generate?",
                a: "You do. We claim no rights over your outputs. See the Terms for the detail.",
              },
            ].map((item) => (
              <div
                key={item.q}
                className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5"
              >
                <dt className="text-sm font-semibold">{item.q}</dt>
                <dd className="mt-2 text-sm leading-relaxed text-pretty text-[var(--muted)]">
                  {item.a}
                </dd>
              </div>
            ))}
          </dl>

          <p className="mt-8 text-center text-sm text-[var(--muted)]">
            Anything else, see the{" "}
            <Link href="/legal/terms" className="underline hover:text-[var(--foreground)]">
              Terms
            </Link>{" "}
            or the{" "}
            <Link
              href="/legal/acceptable-use"
              className="underline hover:text-[var(--foreground)]"
            >
              Acceptable Use Policy
            </Link>
            .
          </p>
        </section>
      </main>

      <SiteFooter />
    </>
  );
}
