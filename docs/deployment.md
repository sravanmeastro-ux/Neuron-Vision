# Going public

## Running it locally, with no VPS and no accounts

This is the current setup. Everything runs on `localhost` against the
`docker-compose.yml` services, with no Clerk account and no Stripe account.

```bash
docker compose up -d          # postgres 5433, redis 6380, minio 9000
cd apps/web && npm run dev
```

Two things make that possible:

**`DEV_AUTH_BYPASS="true"` in `apps/web/.env`.** The app serves one shared dev
account, exactly as it did before auth landed. This is not just a flag that
skips a session check: `clerkMiddleware()` *throws* without a publishable key
and runs on every route, so without the bypass a machine with no Clerk account
cannot serve any page at all - not even `/pricing`. Under the bypass, Clerk is
never constructed: no middleware, no `ClerkProvider`, no `UserButton`.

It is refused outside `NODE_ENV=development` - the app throws at boot rather
than starting. That is deliberate and load-bearing, because the account it
hands out has everyone's gallery and a large credit balance.

**Stripe keys are optional.** `stripeConfigured()` gates the billing UI, so with
them absent the pricing page renders and the buy buttons explain that card
payments are unavailable. Set them together or not at all; the app refuses to
boot half-configured.

### Testing Stripe locally

Two checked-in scripts, both of which exercise the real code rather than a copy:

```bash
npm run check:env                    # 10 boot-time guards
npm run check:stripe -- <userId>     # 7 webhook behaviours, needs `npm run dev`
```

`check:stripe` needs no Stripe account. `constructEvent` verifies signatures
locally - HMAC-SHA256 over `"<timestamp>.<body>"` keyed by the webhook secret -
so the script signs payloads the way Stripe does and posts them at the running
dev server. The handler under test is the real one, reached over real HTTP,
writing to the real database. It covers the things that cost money when wrong:
a valid event credits; a **redelivery does not credit twice**; a forged
signature is refused; an unpaid session is ignored; an unknown user is
acknowledged rather than retried for days; a stale timestamp is outside the
replay window.

To test the *checkout* half you need real test-mode keys, because creating a
session is a live API call:

```bash
# apps/web/.env
STRIPE_SECRET_KEY="sk_test_..."      # dashboard.stripe.com/test/apikeys
stripe listen --forward-to localhost:3000/api/webhooks/stripe   # prints whsec_
```

Card `4242 4242 4242 4242`, any future expiry. Without real keys the checkout
route returns a clean 502 and logs the cause; it does not crash.

### What is different from a real deployment

- The GPU worker still runs on this machine, with the thermal throttling
  described in `spike-findings.md` §4.
- MinIO stands in for R2. Same S3 API, `S3_FORCE_PATH_STYLE=true`.
- There is no https, so `Strict-Transport-Security` is inert.
- **Nobody else can reach it.** Stripe cannot deliver real webhooks to
  `localhost` without `stripe listen` running; a real deployment needs the
  endpoint registered in the dashboard.

---

# Deploying it

What has to be true before this serves strangers, in the order it has to be
true. Everything here is about the gap between "it runs on my laptop" and "it is
a public website taking money".

## The shape

```
  Browser
     |  https
     v
  Web tier (Next.js)  ──▶  Clerk        sessions
     |                ──▶  Stripe       payments
     |                ──▶  Postgres     jobs, credits, users   (managed)
     |                ──▶  Object store outputs + uploads      (R2/S3)
     |
     |  https + WORKER_INTERNAL_TOKEN
     v
  Worker (FastAPI + GPU)  ──▶  Redis    queue                  (managed)
                          ──▶  Postgres same database
                          ──▶  Object store same bucket
```

The web tier is stateless and can go anywhere. The worker has to sit on the GPU.
Everything else is managed.

## 1. The blocker that was there before any of this

`currentUser()` used to return one hard-coded account to every visitor, holding
1000 credits. On a public domain that is not a missing feature, it is a data
leak: one gallery, one credit balance, everybody's uploads visible to everybody.

That is now behind Clerk, and the old behaviour survives only as
`DEV_AUTH_BYPASS`, which **the app refuses to boot with outside
`NODE_ENV=development`**. Do not add it to a deployed environment; it will not
start, and that is deliberate.

## 2. Environment

`apps/web/.env.example` is the list. The ones that will stop a deploy:

| Variable | Why it matters |
|---|---|
| `CLERK_SECRET_KEY`, `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` | Without them **every page 500s, including public ones** — the Clerk middleware runs before the route does. This is fail-closed and correct, but it means a missing key is a total outage, not a degraded signup. |
| `NEXT_PUBLIC_SITE_URL` | Must be the real https origin. Stripe redirects, canonical URLs, OG tags and the sitemap all derive from it. `http://` is refused in production. |
| `STRIPE_SECRET_KEY` + `STRIPE_WEBHOOK_SECRET` | Both or neither. With only the first, checkout takes payments that no webhook ever turns into credits — people pay and receive nothing. The app refuses to boot half-configured. |
| `WORKER_INTERNAL_TOKEN` | The only thing between the public internet and the render queue. Must be ≥32 random characters in production, and identical in both services. |

These rules are enforced in `apps/web/lib/env.ts` and covered by tests, so a
misconfigured deploy fails at boot with a readable message rather than starting
and doing something worse.

## 3. Managed services

- **Postgres.** Neon, Supabase or RDS. Both the web tier and the worker connect
  to it directly — the worker is the only writer of `Job.status` once a job
  leaves `QUEUED`, so this must be one database, not one per service.
  Run `prisma migrate deploy` against it before first boot.
- **Redis.** Upstash or ElastiCache. Queue only; nothing durable lives here.
- **Object storage.** Cloudflare R2 is the cheap answer because egress is free,
  and this ships video. Set `S3_FORCE_PATH_STYLE=false` for R2. **Keep the
  bucket private** — every read already goes through a presigned URL, and making
  it public would undo that for no gain.

## 4. Stripe

1. Create the webhook endpoint pointing at
   `https://<your-domain>/api/webhooks/stripe`, subscribed to
   `checkout.session.completed`.
2. Put its signing secret in `STRIPE_WEBHOOK_SECRET`.
3. Enable Stripe Tax if you are selling internationally — `automatic_tax` is
   already switched on in the checkout session, and without the dashboard side
   configured it will error rather than silently skip tax.

The webhook is the *only* thing that grants credits. The checkout route
deliberately grants nothing: a successful redirect means the user reached
Stripe, not that they paid. Redelivery is safe — grants are keyed on the Stripe
session id and the unique index on `(external_ref, reason)` makes a duplicate a
no-op at the database.

Test it end to end before launch, with a real card in test mode:

```bash
stripe listen --forward-to localhost:3000/api/webhooks/stripe
```

## 5. The worker, on a rented GPU

The web tier reaches the worker over `WORKER_BASE_URL` with a bearer token, so
the worker needs to be addressable and nothing else about the arrangement
matters to the app.

- Provision a 24GB+ card. A14B needs fp8 weights to fit at all
  (`WAN_QUANTIZATION=fp8`), and `WAN_VRAM_PROFILE=workstation`.
- **Never expose the worker's port publicly.** Put it on a private network with
  the web tier, or behind a tunnel. `WORKER_INTERNAL_TOKEN` is authentication,
  not a substitute for not being on the open internet.
- Weights are ~235GB across both modes. Bake them into the image or attach a
  persistent volume — pulling them on every cold start is a day of downloading
  before the first render.
- Run `python -m worker.warmup` before accepting traffic. It fetches weights and
  builds the pipeline; skipping it means the first user pays for the model load
  inside their own job's timeout.

### The thing to decide before launch

Renders are minutes, not seconds, and one GPU is strictly serial. The caps are
already set for this:

| Setting | Default | What it does |
|---|---|---|
| `MAX_CONCURRENT_JOBS_PER_USER` | 1 | One account cannot hold several queue slots. On a serial GPU a second job cannot start sooner for being queued — it only pushes somebody else back. |
| `MAX_JOBS_PER_DAY` | 10 | Rolling 24 hours, not a calendar day. A midnight reset invites everyone to queue at midnight. |
| `MAX_QUEUE_DEPTH` | 4 | Global backpressure. Submissions past this get a fast "queue full" instead of an hours-long silent wait. |

Raise them when there is more than one GPU, not before. They are what stop the
first enthusiastic user consuming the entire service.

**No A14B render has ever been timed.** The figures in `apps/web/lib/models.ts`
are projections, and the only box available to measure on is thermally throttled
to about 15% of its clock (see `spike-findings.md` §4). Time one real render on
the rented GPU and set `estimatedRuntimeSeconds` from that before launch — the
queue estimate users see is derived from it.

## 6. Before you announce it

- [ ] Fill in every `[PLACEHOLDER]` in `/legal/terms`, `/legal/privacy` and
      `/legal/acceptable-use`. They are highlighted in amber on the rendered
      pages so they cannot ship unnoticed. **These documents are not
      enforceable without a named legal entity and address**, and a policy
      naming a company that does not exist is worse than no policy.
- [ ] Confirm `MODERATION_ENABLED=true` on the worker. It is the gate ahead of
      the GPU and the only automated check on uploaded images.
- [ ] Buy credits with a real card in test mode and confirm the balance moves.
- [ ] Sign up as a second user and confirm you cannot see the first user's
      gallery, jobs, or assets.
- [ ] Check `NOTICE` ships with the deployment. The Wan 2.2 weights are Apache
      2.0, which requires the attribution to travel with the work; the footer
      credit is the public half of that.
- [ ] Set up error reporting. The app has `error.tsx` with a digest reference,
      but nothing currently collects the digests.

## 7. Known gaps

Things that are deliberately not done, so nobody assumes they are:

- **No CSP `script-src`.** Doing it properly with a WebGL hero and a
  third-party auth widget needs per-request nonces; a wrong CSP either breaks
  the page or gets relaxed to `'unsafe-inline'`, which defends against nothing.
  `frame-ancestors`, `base-uri` and `form-action` are set.
- **No rate limiting on the API beyond the per-user job caps.** The upload
  presign and read endpoints are authenticated but not throttled. Put the whole
  thing behind a WAF, or add an IP-based limiter, before it is linked anywhere
  public.
- **No account deletion flow.** The Privacy Policy promises deletion on request
  and that is currently a manual database operation.
- **Landing page is now dynamic.** It reads the session to decide what the
  buttons say, so it is server-rendered per request rather than static. Cheap,
  but it is no longer a CDN-cacheable page.
