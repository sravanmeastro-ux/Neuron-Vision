import Stripe from "stripe";
import { env } from "./env";

let cached: Stripe | null = null;

/**
 * The Stripe client.
 *
 * Constructed lazily rather than at module scope so that importing anything
 * that transitively touches billing does not require Stripe to be configured.
 * The render path has no business failing to boot because payments are not set
 * up yet, and during local work they usually are not.
 */
export function stripe(): Stripe {
  if (cached) return cached;

  const key = env().STRIPE_SECRET_KEY;
  if (!key) {
    throw new Error(
      "Stripe is not configured. Set STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET.",
    );
  }

  cached = new Stripe(key, {
    // Pinned. Stripe rolls the default API version per account, so leaving this
    // unset means the shape of webhook payloads can change under a running
    // deployment without anything here being touched.
    apiVersion: "2026-07-29.dahlia",
    appInfo: { name: "NeuronVision", url: env().NEXT_PUBLIC_SITE_URL },
  });
  return cached;
}
