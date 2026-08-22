/**
 * Exercise the Stripe webhook end to end, without a Stripe account.
 *
 *     npm run check:stripe -- <userId>
 *
 * The webhook is the only thing in the application that turns money into
 * credits, and it is unusual in being both public and unauthenticated in the
 * ordinary sense - its entire security is the signature check. That makes it
 * exactly the code that should not be trusted to a read-through.
 *
 * It can be tested honestly here because `constructEvent` verifies a signature
 * locally: no network, no Stripe account, just HMAC-SHA256 over
 * "<timestamp>.<body>" keyed by the webhook secret. So this signs payloads the
 * same way Stripe does and posts them at the running dev server, which means
 * the handler under test is the real one, reached over real HTTP, writing to
 * the real database.
 *
 * Subscriptions make this more dangerous than it was, not less. There are now
 * two events that grant credits - checkout for the opening month, invoice.paid
 * for every month after - and the way to lose money is for both to fire on the
 * same month, or for neither to fire from month two.
 */
import { createHmac } from "node:crypto";
import { PrismaClient } from "@prisma/client";

const prisma = new PrismaClient();

const BASE = process.env.SITE ?? "http://localhost:3000";
const SECRET = process.env.STRIPE_WEBHOOK_SECRET;
const userId = process.argv[2];

if (!SECRET) {
  console.error("STRIPE_WEBHOOK_SECRET is not set - load .env first.");
  process.exit(2);
}
if (!userId) {
  console.error("usage: npm run check:stripe -- <userId>");
  process.exit(2);
}

/** The signature scheme Stripe uses, so no Stripe account is needed. */
function sign(
  body: string,
  secret: string,
  timestamp = Math.floor(Date.now() / 1000),
) {
  const signature = createHmac("sha256", secret)
    .update(`${timestamp}.${body}`)
    .digest("hex");
  return `t=${timestamp},v1=${signature}`;
}

function envelope(id: string, type: string, object: unknown) {
  return JSON.stringify({
    id: `evt_${id}`,
    object: "event",
    type,
    api_version: "2026-07-29.dahlia",
    created: Math.floor(Date.now() / 1000),
    data: { object },
  });
}

/** First payment: Stripe Checkout completing in subscription or payment mode. */
function sessionEvent(opts: {
  id: string;
  credits?: number;
  user?: string;
  plan?: string;
  paymentStatus?: string;
  mode?: string;
  kind?: string;
}) {
  return envelope(opts.id, "checkout.session.completed", {
    id: `cs_test_${opts.id}`,
    object: "checkout.session",
    mode: opts.mode ?? "subscription",
    payment_status: opts.paymentStatus ?? "paid",
    status: "complete",
    subscription: opts.mode === "payment" ? null : `sub_test_${opts.id}`,
    metadata: {
      userId: opts.user ?? userId,
      planId: opts.plan ?? "creator",
      credits: String(opts.credits ?? CREATOR),
      ...(opts.kind ? { kind: opts.kind } : {}),
    },
  });
}

/**
 * A renewal. The metadata sits on `parent.subscription_details`, which is where
 * Stripe snapshots the subscription's metadata at invoice finalization.
 */
function invoiceEvent(opts: {
  id: string;
  credits?: number;
  user?: string;
  plan?: string;
  reason?: string;
}) {
  return envelope(opts.id, "invoice.paid", {
    id: `in_test_${opts.id}`,
    object: "invoice",
    billing_reason: opts.reason ?? "subscription_cycle",
    period_end: Math.floor(Date.now() / 1000) + 30 * 86400,
    parent: {
      type: "subscription_details",
      subscription_details: {
        subscription: `sub_test_${opts.id}`,
        metadata: {
          userId: opts.user ?? userId,
          planId: opts.plan ?? "creator",
          credits: String(opts.credits ?? CREATOR),
        },
      },
    },
  });
}

async function post(body: string, signature: string) {
  const res = await fetch(`${BASE}/api/webhooks/stripe`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "stripe-signature": signature,
    },
    body,
  });
  return { status: res.status, body: await res.json().catch(() => ({})) };
}

/**
 * Read state straight from Postgres rather than through an endpoint.
 *
 * The alternative - a small /api/_test/balance route - would mean shipping a
 * way to read any account's balance in order to test that credits work, and
 * test-only routes have a habit of surviving into production.
 */
async function state(): Promise<{ balance: number; tier: string }> {
  const user = await prisma.user.findUnique({
    where: { id: userId },
    select: { creditBalance: true, tier: true },
  });
  if (!user) throw new Error(`no such user: ${userId}`);
  return { balance: user.creditBalance, tier: user.tier };
}

const balance = async () => (await state()).balance;
const tier = async () => (await state()).tier;

let failed = 0;
let total = 0;
function check(name: string, ok: boolean, detail: string) {
  total += 1;
  console.log(`  ${ok ? "ok  " : "FAIL"}  ${name}`);
  if (!ok) {
    failed += 1;
    console.log(`          ${detail}`);
  }
}

/** Credits in the Creator plan and the Topup pack. Must match lib/pricing.ts. */
const CREATOR = 5200;
const TOPUP = 1000;
const MAX_TOPUP = 10000;

const unique = Date.now().toString(36);
const start = await balance();
const startTier = await tier();
console.log(`starting balance: ${start}, tier: ${startTier}\n`);

let expected = 0;

// 1. First payment credits the opening month and puts the account on its plan.
const good = sessionEvent({ id: `pay_${unique}` });
const first = await post(good, sign(good, SECRET));
expected += CREATOR;
const afterFirst = await balance();
check(
  "checkout credits the opening month",
  first.status === 200 && afterFirst === start + CREATOR,
  `status ${first.status}, balance ${start} -> ${afterFirst}`,
);
check(
  "checkout puts the account on its plan",
  (await tier()) === "CREATOR",
  `tier is ${await tier()}, expected CREATOR`,
);

// 2. Redelivery must not credit again. Stripe retries routinely.
const second = await post(good, sign(good, SECRET));
const afterSecond = await balance();
check(
  "checkout redelivery does not double-credit",
  second.status === 200 && afterSecond === afterFirst,
  `status ${second.status}, balance ${afterFirst} -> ${afterSecond}`,
);

// 3. A renewal grants the next month, accumulating on top of the balance
//    rather than replacing it.
const renewal = invoiceEvent({ id: `cycle_${unique}` });
const renewed = await post(renewal, sign(renewal, SECRET));
expected += CREATOR;
const afterRenewal = await balance();
check(
  "renewal grants another month, accumulating",
  renewed.status === 200 && afterRenewal === afterSecond + CREATOR,
  `status ${renewed.status}, balance ${afterSecond} -> ${afterRenewal}`,
);

// 4. Renewal redelivery is a no-op too.
const renewedAgain = await post(renewal, sign(renewal, SECRET));
check(
  "renewal redelivery does not double-credit",
  renewedAgain.status === 200 && (await balance()) === afterRenewal,
  `status ${renewedAgain.status}`,
);

// 5. The *first* invoice of a subscription must be ignored here, or the opening
//    month is credited twice - once by checkout and once by this.
const opening = invoiceEvent({
  id: `create_${unique}`,
  reason: "subscription_create",
});
const openingRes = await post(opening, sign(opening, SECRET));
check(
  "subscription_create invoice ignored (checkout already paid it)",
  openingRes.status === 200 && (await balance()) === afterRenewal,
  `status ${openingRes.status}, balance moved`,
);

// 6. A forged signature is refused. Without this the endpoint is a public
//    "give me credits" API.
const forged = sessionEvent({ id: `forged_${unique}`, credits: 999999 });
const bad = await post(forged, sign(forged, "whsec_wrong_secret"));
check(
  "forged signature refused",
  bad.status === 400 && (await balance()) === afterRenewal,
  `status ${bad.status}`,
);

// 7. An unsigned request is refused.
const unsignedRes = await fetch(`${BASE}/api/webhooks/stripe`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: forged,
});
check(
  "missing signature refused",
  unsignedRes.status === 400,
  `status ${unsignedRes.status}`,
);

// 8. `complete` with `payment_status: unpaid` is reachable for asynchronous
//    payment methods and means the money has not arrived.
const unpaid = sessionEvent({ id: `unpaid_${unique}`, paymentStatus: "unpaid" });
const unpaidRes = await post(unpaid, sign(unpaid, SECRET));
check(
  "unpaid session not credited",
  unpaidRes.status === 200 && (await balance()) === afterRenewal,
  `status ${unpaidRes.status}`,
);

// 9. A session naming a user we do not have must be acknowledged, not errored -
//    a non-2xx makes Stripe retry a permanently broken event for days.
const orphan = sessionEvent({ id: `orphan_${unique}`, user: "usr_nope" });
const orphanRes = await post(orphan, sign(orphan, SECRET));
check(
  "unknown user acknowledged, not retried",
  orphanRes.status === 200,
  `status ${orphanRes.status}`,
);

// 10. An unknown plan id is not creditable - the amount would be a guess.
const badPlan = sessionEvent({ id: `badplan_${unique}`, plan: "free-money" });
const badPlanRes = await post(badPlan, sign(badPlan, SECRET));
check(
  "unknown plan not credited",
  badPlanRes.status === 200 && (await balance()) === afterRenewal,
  `status ${badPlanRes.status}`,
);

// 11. A one-off topup grants catalog credits and must not rewrite the plan.
const topupPay = sessionEvent({
  id: `topup_${unique}`,
  plan: "topup",
  credits: TOPUP,
  mode: "payment",
  kind: "topup",
});
const topupRes = await post(topupPay, sign(topupPay, SECRET));
expected += TOPUP;
const afterTopup = await balance();
check(
  "topup grants 1,000 credits",
  topupRes.status === 200 && afterTopup === afterRenewal + TOPUP,
  `status ${topupRes.status}, balance ${afterRenewal} -> ${afterTopup}`,
);
check(
  "topup does not change the plan",
  (await tier()) === "CREATOR",
  `tier is ${await tier()}, expected CREATOR`,
);

const topupAgain = await post(topupPay, sign(topupPay, SECRET));
check(
  "topup redelivery does not double-credit",
  topupAgain.status === 200 && (await balance()) === afterTopup,
  `status ${topupAgain.status}`,
);

const maxPay = sessionEvent({
  id: `maxtopup_${unique}`,
  plan: "max-topup",
  credits: MAX_TOPUP,
  mode: "payment",
  kind: "topup",
});
const maxRes = await post(maxPay, sign(maxPay, SECRET));
expected += MAX_TOPUP;
const afterMax = await balance();
check(
  "max topup grants 10,000 credits",
  maxRes.status === 200 && afterMax === afterTopup + MAX_TOPUP,
  `status ${maxRes.status}, balance ${afterTopup} -> ${afterMax}`,
);
check(
  "max topup does not change the plan",
  (await tier()) === "CREATOR",
  `tier is ${await tier()}, expected CREATOR`,
);

// 12. A stale timestamp is outside Stripe's replay tolerance.
const stale = sessionEvent({ id: `stale_${unique}` });
const staleRes = await post(
  stale,
  sign(stale, SECRET, Math.floor(Date.now() / 1000) - 60 * 60),
);
check(
  "stale timestamp refused (replay window)",
  staleRes.status === 400,
  `status ${staleRes.status}`,
);

// 13. Cancellation drops the entitlement but leaves paid-for credits alone.
//     The subscription id here is the one the *renewal* wrote to the user row.
const cancelled = envelope(`cancel_${unique}`, "customer.subscription.deleted", {
  id: `sub_test_cycle_${unique}`,
  object: "subscription",
  status: "canceled",
});
const cancelRes = await post(cancelled, sign(cancelled, SECRET));
const tierAfterCancel = await tier();
const balanceAfterCancel = await balance();
check(
  "cancellation drops the tier but keeps the credits",
  cancelRes.status === 200 &&
    tierAfterCancel === "FREE" &&
    balanceAfterCancel === afterMax,
  `status ${cancelRes.status}, tier ${tierAfterCancel}, balance ${balanceAfterCancel}`,
);

const end = await balance();
console.log(`\nfinal balance: ${end}  (net +${end - start}, expected +${expected})`);
console.log(`${total - failed}/${total} webhook behaviours correct`);

await prisma.$disconnect();
process.exit(failed || end - start !== expected ? 1 : 0);
