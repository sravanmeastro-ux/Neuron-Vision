import { NextResponse } from "next/server";
import type Stripe from "stripe";
import { CreditReason, UserTier } from "@prisma/client";
import { grantCredits } from "@/lib/credits";
import { prisma } from "@/lib/db";
import { env, stripeConfigured } from "@/lib/env";
import { plan, topup } from "@/lib/pricing";
import { stripe } from "@/lib/stripe";

// Signature verification needs the exact bytes Stripe signed, so this route
// must never be cached, prerendered, or have its body parsed by anything else.
export const dynamic = "force-dynamic";

/**
 * The only thing in this application that turns money into credits.
 *
 * Three properties matter, and each is a way real money gets lost:
 *
 * 1. **Authenticity.** This route is public - it has to be, Stripe has no
 *    session - so the signature check is the entire authentication. Without it
 *    anyone who learns the URL can post themselves credits. It is verified
 *    against the raw body, because any re-serialisation changes the bytes.
 *
 * 2. **Idempotency.** Stripe retries on any non-2xx and delivers duplicates
 *    even without failures. Crediting twice is the expensive direction, so
 *    every grant is keyed on a Stripe object id and the unique index on
 *    `(external_ref, reason)` makes redelivery a no-op at the database rather
 *    than in application logic that can race with itself.
 *
 * 3. **Never 500 on something that will never succeed.** A malformed or
 *    unrecognised event that errors is retried by Stripe for days. Anything we
 *    have decided not to act on returns 200.
 *
 * Subscriptions mean three events, not one. Checkout covers the first month;
 * `invoice.paid` covers every month after it, and is the one that is easy to
 * forget - miss it and every customer silently stops receiving credits from
 * their second month while still being charged.
 */
export async function POST(request: Request) {
  if (!stripeConfigured()) {
    // Configured together or not at all - see the check in lib/env.ts. Reaching
    // here means billing is off, and Stripe should not be told to retry.
    return NextResponse.json({ received: true, ignored: "not configured" });
  }

  const signature = request.headers.get("stripe-signature");
  if (!signature) {
    return NextResponse.json({ error: "Missing signature" }, { status: 400 });
  }

  const raw = await request.text();

  let event: Stripe.Event;
  try {
    event = stripe().webhooks.constructEvent(
      raw,
      signature,
      env().STRIPE_WEBHOOK_SECRET!,
    );
  } catch (err) {
    // A bad signature is not transient and must not be retried. It is either a
    // misconfigured secret or someone probing the endpoint.
    return NextResponse.json(
      { error: `Signature verification failed: ${(err as Error).message}` },
      { status: 400 },
    );
  }

  switch (event.type) {
    case "checkout.session.completed":
      return handleCheckout(event.data.object as Stripe.Checkout.Session);
    case "invoice.paid":
      return handleRenewal(event.data.object as Stripe.Invoice);
    case "customer.subscription.deleted":
      return handleCancellation(event.data.object as Stripe.Subscription);
    default:
      // Acknowledged rather than errored, so Stripe stops resending things this
      // service has no opinion about.
      return NextResponse.json({ received: true, ignored: event.type });
  }
}

/** First payment. Grants the opening month and puts the account on its plan. */
async function handleCheckout(session: Stripe.Checkout.Session) {
  // `complete` is reachable with `payment_status: "unpaid"` for asynchronous
  // methods, where the money has not actually arrived. Crediting on that is
  // crediting on an intention to pay.
  if (session.payment_status !== "paid") {
    return NextResponse.json({
      received: true,
      ignored: `payment_status=${session.payment_status}`,
    });
  }

  const userId = session.metadata?.userId;
  const pack = topup(session.metadata?.planId ?? "");
  const credits = Number(session.metadata?.credits);

  if (pack) {
    if (!userId) {
      console.error("stripe webhook: unusable topup metadata", {
        sessionId: session.id,
        metadata: session.metadata,
      });
      return NextResponse.json({ received: true, ignored: "bad metadata" });
    }

    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { id: true },
    });
    if (!user) {
      console.error("stripe webhook: paid topup for unknown user", {
        sessionId: session.id,
        userId,
      });
      return NextResponse.json({ received: true, ignored: "unknown user" });
    }

    // Catalog amount, not the metadata figure — same rule as checkout: the
    // client may only name the pack. Do not touch tier or the subscription.
    await grantCredits(user.id, pack.credits, CreditReason.PURCHASE, session.id);
    return NextResponse.json({ received: true });
  }

  const chosen = plan(session.metadata?.planId ?? "");

  if (!userId || !chosen || !Number.isInteger(credits) || credits <= 0) {
    // Not retryable: this metadata is written by our own checkout route, so its
    // absence means the session did not come from us.
    console.error("stripe webhook: unusable checkout metadata", {
      sessionId: session.id,
      metadata: session.metadata,
    });
    return NextResponse.json({ received: true, ignored: "bad metadata" });
  }

  const user = await prisma.user.findUnique({
    where: { id: userId },
    select: { id: true },
  });
  if (!user) {
    console.error("stripe webhook: paid session for unknown user", {
      sessionId: session.id,
      userId,
    });
    return NextResponse.json({ received: true, ignored: "unknown user" });
  }

  const subscriptionId =
    typeof session.subscription === "string"
      ? session.subscription
      : session.subscription?.id;

  await prisma.user.update({
    where: { id: user.id },
    data: {
      tier: chosen.tier,
      stripeSubscriptionId: subscriptionId ?? null,
    },
  });

  // The session id, not the payment intent: it is what the checkout route
  // created and what a support request will quote, and it is stable across the
  // redeliveries this is guarding against.
  await grantCredits(user.id, credits, CreditReason.PURCHASE, session.id);

  return NextResponse.json({ received: true });
}

/**
 * Every month after the first.
 *
 * Credits accumulate rather than reset: an unused balance carries forward, so
 * a quiet month is not lost. That is more generous than a resetting allowance
 * and it is a deliberate choice - the balance is already the thing that limits
 * GPU use, and expiring it would mostly punish people for the queue being busy.
 */
async function handleRenewal(invoice: Stripe.Invoice) {
  // The first invoice of a subscription is already handled by the checkout
  // event above. Crediting on both would double every opening month.
  if (invoice.billing_reason !== "subscription_cycle") {
    return NextResponse.json({
      received: true,
      ignored: `billing_reason=${invoice.billing_reason}`,
    });
  }

  // Stripe snapshots the subscription's metadata onto the invoice when it is
  // finalized, so everything needed to attribute this payment is already here.
  // Reading it rather than calling subscriptions.retrieve() removes an API call
  // from the hot path and, more usefully, removes a failure mode: a webhook
  // that has to make a network request to decide who to credit is a webhook
  // that fails when Stripe is briefly unavailable.
  const details = invoice.parent?.subscription_details;
  const subscriptionId =
    typeof details?.subscription === "string"
      ? details.subscription
      : details?.subscription?.id;

  const userId = details?.metadata?.userId;
  const chosen = plan(details?.metadata?.planId ?? "");
  const credits = Number(details?.metadata?.credits);

  if (!subscriptionId || !userId || !chosen || !Number.isInteger(credits) || credits <= 0) {
    console.error("stripe webhook: unusable renewal metadata", {
      invoiceId: invoice.id,
      subscriptionId,
      metadata: details?.metadata,
    });
    return NextResponse.json({ received: true, ignored: "bad metadata" });
  }

  const user = await prisma.user.findUnique({
    where: { id: userId },
    select: { id: true },
  });
  if (!user) {
    console.error("stripe webhook: renewal for unknown user", {
      invoiceId: invoice.id,
      userId,
    });
    return NextResponse.json({ received: true, ignored: "unknown user" });
  }

  await prisma.user.update({
    where: { id: user.id },
    data: {
      // Re-asserted on every renewal rather than only at checkout, so an
      // account that lost its tier to a failed payment and then recovered comes
      // back to the right plan without manual intervention.
      tier: chosen.tier,
      stripeSubscriptionId: subscriptionId,
      currentPeriodEnd: invoice.period_end
        ? new Date(invoice.period_end * 1000)
        : null,
    },
  });

  // Keyed on the invoice, so a month grants once however many times Stripe
  // delivers it. Credits accumulate rather than reset - an unused balance
  // carries forward, because the balance is already what limits GPU use and
  // expiring it would mostly punish people for the queue having been busy.
  await grantCredits(user.id, credits, CreditReason.PURCHASE, invoice.id);

  return NextResponse.json({ received: true });
}

/**
 * Cancellation, or a subscription Stripe has given up collecting.
 *
 * Credits already granted are left alone - they were paid for. What goes is the
 * *entitlement*: the tier drops to FREE, so the account can no longer request
 * the longer durations its old plan allowed. Without this a cancelled Studio
 * subscriber keeps the right to occupy the GPU for an hour at a time.
 */
async function handleCancellation(subscription: Stripe.Subscription) {
  const user = await prisma.user.findFirst({
    where: { stripeSubscriptionId: subscription.id },
    select: { id: true },
  });

  if (!user) {
    return NextResponse.json({ received: true, ignored: "unknown subscription" });
  }

  await prisma.user.update({
    where: { id: user.id },
    data: {
      tier: UserTier.FREE,
      stripeSubscriptionId: null,
      currentPeriodEnd: null,
    },
  });

  return NextResponse.json({ received: true });
}
