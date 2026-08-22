import { UserTier } from "@prisma/client";
import { creditCostFor, DEFAULT_MODEL } from "./models";

/**
 * Plans, and what a second of video costs.
 *
 * Credits are the unit because GPU time is what is actually scarce, and the
 * ledger has been written in them since before there was a price list.
 *
 * The rate is **5 credits per second of finished video**, which falls out of
 * the model catalog rather than being written down here - `creditCostFor` has
 * always charged `creditCost / minDurationSeconds` per second, and at 10 credits
 * for a 2 second floor that is 5. A 5 second clip is 25 credits. Deriving it
 * rather than restating it is what keeps this file from disagreeing with what
 * the API actually charges, which is the kind of error people screenshot.
 */

/** Charged per second of delivered video. Derived, not declared - see above. */
export const CREDITS_PER_SECOND = creditCostFor(DEFAULT_MODEL, 10) / 10;

export interface Plan {
  /** Stable id, stored on the Stripe subscription and read back by the
   *  webhook. It must not change once a plan has ever been sold. */
  id: string;
  tier: UserTier;
  name: string;
  /** Monthly price in the smallest currency unit, which is what Stripe wants. */
  amountCents: number;
  currency: string;
  /** Granted on signup and again on every renewal. */
  creditsPerMonth: number;
  /** Longest single video this plan may request, in seconds. */
  maxDurationSeconds: number;
  blurb: string;
  featured?: boolean;
}

export const PLANS: Plan[] = [
  {
    id: "starter",
    tier: UserTier.STARTER,
    name: "Starter",
    amountCents: 1500,
    currency: "usd",
    creditsPerMonth: 1600,
    maxDurationSeconds: 30,
    blurb: "Short clips, up to 30 seconds each.",
  },
  {
    id: "creator",
    tier: UserTier.CREATOR,
    name: "Creator",
    amountCents: 5200,
    currency: "usd",
    creditsPerMonth: 5200,
    maxDurationSeconds: 120,
    blurb: "Clips up to 2 minutes each. Make as many as your credits cover — no video longer than 2 minutes.",
    featured: true,
  },
  {
    id: "studio",
    tier: UserTier.STUDIO,
    name: "Studio",
    amountCents: 20000,
    currency: "usd",
    // 20,000 rather than 16,000. At 5 credits a second a 60 minute video is
    // 18,000 credits on its own, so 16,000 could not pay for the one thing the
    // plan is sold on - and 18,000 exactly would leave nothing for a retry,
    // which matters because a long render is the most likely thing to fail.
    creditsPerMonth: 20000,
    maxDurationSeconds: 3600,
    blurb: "Long-form work, up to an hour in a single render.",
  },
];

export function plan(id: string): Plan | undefined {
  return PLANS.find((p) => p.id === id);
}

/**
 * One-off credit packs. They add to the balance and never expire; they do not
 * change the account's plan or the per-video length cap.
 */
export interface Topup {
  id: string;
  name: string;
  amountCents: number;
  currency: string;
  credits: number;
  blurb: string;
  featured?: boolean;
}

export const TOPUPS: Topup[] = [
  {
    id: "topup",
    name: "Topup",
    amountCents: 2000,
    currency: "usd",
    credits: 1000,
    blurb: "A one-time pack of 1,000 credits. Added to your balance; your plan and video length stay the same.",
  },
  {
    id: "max-topup",
    name: "Max Topup",
    amountCents: 15000,
    currency: "usd",
    credits: 10000,
    blurb: "A one-time pack of 10,000 credits. Added to your balance; your plan and video length stay the same.",
    featured: true,
  },
];

export function topup(id: string): Topup | undefined {
  return TOPUPS.find((p) => p.id === id);
}

export function planForTier(tier: UserTier): Plan | undefined {
  return PLANS.find((p) => p.tier === tier);
}

/**
 * How long a video this account may ask for.
 *
 * FREE is not in `PLANS` - it is what an account is before it has ever paid -
 * so it gets the engine's own single-pass length and nothing more. That is
 * deliberate: the free grant exists to let someone see whether the output is
 * any good, and a 5 second clip answers that question.
 */
export function maxDurationForTier(tier: UserTier): number {
  return planForTier(tier)?.maxDurationSeconds ?? FREE_MAX_DURATION_SECONDS;
}

export const FREE_MAX_DURATION_SECONDS = 5;

/** Credits a new account is granted. Mirrors SIGNUP_GRANT in lib/auth.ts. */
export const SIGNUP_GRANT_DISPLAY = 30;

/** Seconds of video a credit balance can pay for. */
export function secondsFor(credits: number): number {
  return Math.floor(credits / CREDITS_PER_SECOND);
}

/** Roughly how many 5-second clips a balance is worth. */
export function clipsFor(credits: number): number {
  return Math.floor(credits / creditCostFor(DEFAULT_MODEL, 5));
}

export function formatPrice(amountCents: number, currency = "usd"): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: currency.toUpperCase(),
    minimumFractionDigits: amountCents % 100 === 0 ? 0 : 2,
  }).format(amountCents / 100);
}

/** "1 hour", "30 seconds" - for plan cards, where "3600s" reads as a machine. */
export function formatDuration(seconds: number): string {
  if (seconds >= 3600) {
    const hours = seconds / 3600;
    return hours === 1 ? "1 hour" : `${hours} hours`;
  }
  if (seconds >= 60) {
    const minutes = Math.round(seconds / 60);
    return minutes === 1 ? "1 minute" : `${minutes} minutes`;
  }
  return `${seconds} seconds`;
}
