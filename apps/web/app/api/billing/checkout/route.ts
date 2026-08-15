import { NextResponse } from "next/server";
import { z } from "zod";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { env, stripeConfigured } from "@/lib/env";
import { plan } from "@/lib/pricing";
import { stripe } from "@/lib/stripe";

export const dynamic = "force-dynamic";

const schema = z.object({ plan: z.string().min(1) });

/**
 * Start a Stripe Checkout session for a plan.
 *
 * Subscription mode, so the invoice paid at checkout *is* the first month and
 * Stripe bills the same amount monthly after it. That is what makes "they have
 * bought the first month, and from the second month it renews" true with no
 * scheduling logic here at all - Stripe owns the calendar, and a renewal
 * arrives as a webhook like any other payment.
 *
 * The price is looked up from our own catalog by plan id and never taken from
 * the request. That is the whole security model of this route: a client that
 * can name an amount can name one cent, so the only thing it may send is which
 * plan it wants.
 *
 * No credits are granted here. Reaching Stripe is not the same as paying: the
 * webhook is the only thing that moves the ledger, because it is the only thing
 * that has heard from Stripe rather than from a browser.
 */
export async function POST(request: Request) {
  if (!stripeConfigured()) {
    return NextResponse.json(
      { error: "Billing is not available right now." },
      { status: 503 },
    );
  }

  const user = await currentUser();

  const parsed = schema.safeParse(await request.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid request" }, { status: 400 });
  }

  const chosen = plan(parsed.data.plan);
  if (!chosen) {
    return NextResponse.json({ error: "Unknown plan" }, { status: 404 });
  }

  // Everything from here talks to Stripe, and all of it can fail for reasons
  // that are nobody's fault and not worth a stack trace in the browser: an
  // expired key, a Stripe incident, a network blip. Wrapped so the user gets
  // "we could not start checkout" rather than an empty 500, while the real
  // cause goes to the server log where it can be acted on.
  try {
    // Reuse the Stripe customer across purchases so a user's payments sit on
    // one record - it is what makes receipts, refunds and disputes tractable.
    let customerId = user.stripeCustomerId;
    if (!customerId) {
      const customer = await stripe().customers.create({
        email: user.email,
        metadata: { userId: user.id },
      });
      customerId = customer.id;
      await prisma.user.update({
        where: { id: user.id },
        data: { stripeCustomerId: customerId },
      });
    }

    const site = env().NEXT_PUBLIC_SITE_URL;

    const session = await stripe().checkout.sessions.create({
      mode: "subscription",
      customer: customerId,
      line_items: [
        {
          quantity: 1,
          price_data: {
            currency: chosen.currency,
            unit_amount: chosen.amountCents,
            recurring: { interval: "month" },
            product_data: {
              name: `NeuronVision ${chosen.name}`,
              description: `${chosen.creditsPerMonth.toLocaleString()} credits every month`,
            },
          },
        },
      ],
      // Carried on the session for the first payment, and on the subscription
      // for every renewal after it. A renewal invoice arrives months later with
      // no session attached, so without the second copy there is nothing to
      // attribute it to - and guessing the account from the customer's email is
      // not safe, because two accounts can share one address.
      metadata: {
        userId: user.id,
        planId: chosen.id,
        credits: String(chosen.creditsPerMonth),
      },
      subscription_data: {
        metadata: {
          userId: user.id,
          planId: chosen.id,
          credits: String(chosen.creditsPerMonth),
        },
      },
      success_url: `${site}/dashboard/billing?purchase=success`,
      cancel_url: `${site}/dashboard/billing?purchase=cancelled`,
      // Stripe collects and remits sales tax/VAT where it applies. Selling
      // digital goods internationally without this is a tax liability, not a
      // feature gap.
      automatic_tax: { enabled: true },
    });

    if (!session.url) {
      return NextResponse.json(
        { error: "Could not start checkout." },
        { status: 502 },
      );
    }

    return NextResponse.json({ url: session.url });
  } catch (err) {
    // The message is not passed through: Stripe errors can quote request ids,
    // key prefixes and internal detail that has no business in a browser.
    console.error("stripe checkout failed", {
      userId: user.id,
      plan: chosen.id,
      error: err instanceof Error ? err.message : String(err),
    });
    return NextResponse.json(
      { error: "Could not start checkout. Please try again in a moment." },
      { status: 502 },
    );
  }
}
