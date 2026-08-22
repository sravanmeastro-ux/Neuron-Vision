import { NextResponse } from "next/server";
import { z } from "zod";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { env, stripeConfigured } from "@/lib/env";
import { plan, topup } from "@/lib/pricing";
import { stripe } from "@/lib/stripe";

export const dynamic = "force-dynamic";

const schema = z.object({ plan: z.string().min(1) });

/**
 * Start a Stripe Checkout session for a monthly plan or a one-off topup.
 *
 * Plans use subscription mode, so the invoice paid at checkout *is* the first
 * month and Stripe bills the same amount monthly after it. Topups use payment
 * mode: one charge, no renewal, and they must not rewrite the account's plan.
 *
 * The price is looked up from our own catalog by id and never taken from the
 * request. That is the whole security model of this route: a client that can
 * name an amount can name one cent, so the only thing it may send is which
 * offer it wants.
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
  const pack = topup(parsed.data.plan);
  if (!chosen && !pack) {
    return NextResponse.json({ error: "Unknown plan" }, { status: 404 });
  }

  const offer = chosen
    ? {
        id: chosen.id,
        name: chosen.name,
        amountCents: chosen.amountCents,
        currency: chosen.currency,
        credits: chosen.creditsPerMonth,
        kind: "subscription" as const,
      }
    : {
        id: pack!.id,
        name: pack!.name,
        amountCents: pack!.amountCents,
        currency: pack!.currency,
        credits: pack!.credits,
        kind: "topup" as const,
      };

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
    const metadata = {
      userId: user.id,
      planId: offer.id,
      credits: String(offer.credits),
      kind: offer.kind,
    };

    const session = await stripe().checkout.sessions.create(
      offer.kind === "topup"
        ? {
            mode: "payment",
            customer: customerId,
            line_items: [
              {
                quantity: 1,
                price_data: {
                  currency: offer.currency,
                  unit_amount: offer.amountCents,
                  product_data: {
                    name: `NeuronVision ${offer.name}`,
                    description: `${offer.credits.toLocaleString()} credits, one-time`,
                  },
                },
              },
            ],
            metadata,
            success_url: `${site}/dashboard/billing?purchase=success`,
            cancel_url: `${site}/dashboard/billing?purchase=cancelled`,
            automatic_tax: { enabled: true },
          }
        : {
            mode: "subscription",
            customer: customerId,
            line_items: [
              {
                quantity: 1,
                price_data: {
                  currency: offer.currency,
                  unit_amount: offer.amountCents,
                  recurring: { interval: "month" },
                  product_data: {
                    name: `NeuronVision ${offer.name}`,
                    description: `${offer.credits.toLocaleString()} credits every month`,
                  },
                },
              },
            ],
            metadata,
            subscription_data: { metadata },
            success_url: `${site}/dashboard/billing?purchase=success`,
            cancel_url: `${site}/dashboard/billing?purchase=cancelled`,
            automatic_tax: { enabled: true },
          },
    );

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
      plan: offer.id,
      error: err instanceof Error ? err.message : String(err),
    });
    return NextResponse.json(
      { error: "Could not start checkout. Please try again in a moment." },
      { status: 502 },
    );
  }
}
