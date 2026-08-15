// Exercise the real lib/env.ts guards, not a copy of them.
//
//     npm run check:env
//
// These rules are the difference between a misconfigured deploy failing at boot
// and it serving something dangerous. A half-configured Stripe takes payments
// that no webhook ever credits. DEV_AUTH_BYPASS is allowed in a production
// Next image so the Docker test stack can boot without Clerk — every visitor
// is then the same fully-credited account, so that stack must not be public.
//
// Each case runs in this process with a fresh module instance, because env()
// memoises after the first successful parse - importing it once and mutating
// process.env afterwards would test the cache rather than the rules.

// Already a file:// URL, which is what dynamic import wants - and unlike a
// filesystem path it survives the spaces in this repository's directory name.
const ENV_MODULE = new URL("../lib/env.ts", import.meta.url).href;

const BASE: Record<string, string> = {
  DATABASE_URL: "postgresql://u:p@localhost:5433/db",
  S3_ENDPOINT: "http://localhost:9000",
  S3_BUCKET: "b",
  S3_ACCESS_KEY_ID: "k",
  S3_SECRET_ACCESS_KEY: "s",
  WORKER_BASE_URL: "http://localhost:8000",
  WORKER_INTERNAL_TOKEN: "x".repeat(40),
  CLERK_SECRET_KEY: "sk_test_x",
  NEXT_PUBLIC_SITE_URL: "https://neuronvision.app",
};

type Case = {
  name: string;
  env: Record<string, string | undefined>;
  nodeEnv: string;
  expect: "ok" | string;
};

const CASES: Case[] = [
  { name: "baseline production config", env: {}, nodeEnv: "production", expect: "ok" },
  {
    name: "dev bypass allowed in production (Docker test stack)",
    env: { DEV_AUTH_BYPASS: "true" },
    nodeEnv: "production",
    expect: "ok",
  },
  {
    name: "dev bypass allowed in development",
    env: { DEV_AUTH_BYPASS: "true", CLERK_SECRET_KEY: undefined },
    nodeEnv: "development",
    expect: "ok",
  },
  {
    name: "dev bypass in production without Clerk, http URL, short token",
    env: {
      DEV_AUTH_BYPASS: "true",
      CLERK_SECRET_KEY: undefined,
      NEXT_PUBLIC_SITE_URL: "http://localhost:3000",
      WORKER_INTERNAL_TOKEN: "dev-insecure-change-me",
    },
    nodeEnv: "production",
    expect: "ok",
  },
  {
    name: "missing Clerk key refused",
    env: { CLERK_SECRET_KEY: undefined },
    nodeEnv: "production",
    expect: "CLERK_SECRET_KEY",
  },
  {
    name: "Stripe secret without webhook secret refused",
    env: { STRIPE_SECRET_KEY: "sk_live_x" },
    nodeEnv: "production",
    expect: "must be set together",
  },
  {
    name: "Stripe webhook secret without secret key refused",
    env: { STRIPE_WEBHOOK_SECRET: "whsec_x" },
    nodeEnv: "production",
    expect: "must be set together",
  },
  {
    name: "both Stripe secrets accepted",
    env: { STRIPE_SECRET_KEY: "sk_live_x", STRIPE_WEBHOOK_SECRET: "whsec_x" },
    nodeEnv: "production",
    expect: "ok",
  },
  {
    name: "http site url refused in production",
    env: { NEXT_PUBLIC_SITE_URL: "http://neuronvision.app" },
    nodeEnv: "production",
    expect: "must be https",
  },
  {
    name: "short worker token refused in production",
    env: { WORKER_INTERNAL_TOKEN: "dev-insecure-change-me" },
    nodeEnv: "production",
    expect: "WORKER_INTERNAL_TOKEN",
  },
  {
    name: "short worker token tolerated in development",
    env: { WORKER_INTERNAL_TOKEN: "dev-insecure-change-me" },
    nodeEnv: "development",
    expect: "ok",
  },
];

let failed = 0;
let n = 0;

for (const c of CASES) {
  n += 1;
  for (const k of Object.keys(process.env)) {
    if (k in BASE || k.startsWith("STRIPE_") || k === "DEV_AUTH_BYPASS") {
      delete process.env[k];
    }
  }
  Object.assign(process.env, BASE);
  for (const [k, v] of Object.entries(c.env)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  // NODE_ENV is typed read-only by @types/node, and the guards under test read
  // it directly - which is the point, so it has to be settable here.
  (process.env as Record<string, string>).NODE_ENV = c.nodeEnv;

  // Cache-bust the module so the memoised env() does not leak between cases.
  let error: string | null = null;
  try {
    const mod = await import(`${ENV_MODULE}?case=${n}`);
    mod.env();
  } catch (err) {
    error = (err as Error).message;
  }

  const ok =
    c.expect === "ok" ? error === null : error !== null && error.includes(c.expect);

  if (!ok) {
    failed += 1;
    console.log(`  FAIL  ${c.name}`);
    console.log(
      `        expected ${c.expect === "ok" ? "no error" : `error containing ${JSON.stringify(c.expect)}`}`,
    );
    console.log(`        got      ${error ? JSON.stringify(error.split("\n")[0]) : "no error"}`);
  } else {
    console.log(`  ok    ${c.name}`);
  }
}

console.log(`\n${CASES.length - failed}/${CASES.length} env guards behave as documented`);
process.exit(failed ? 1 : 0);
