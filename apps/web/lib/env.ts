import { z } from "zod";

/**
 * Server-side environment validation. Imported by every module that touches
 * infrastructure so a missing variable fails at boot with a readable message
 * rather than as an undefined-property error deep inside an AWS SDK call.
 */
const serverSchema = z.object({
  DATABASE_URL: z.string().url(),

  S3_ENDPOINT: z.string().url(),
  // Host the browser uses for presigned URLs. Inside Compose, S3_ENDPOINT is
  // http://minio:9000, which the user's browser cannot resolve. Signing with
  // that hostname produces a player that shows controls and never plays.
  S3_PUBLIC_ENDPOINT: z.string().url().optional(),
  S3_REGION: z.string().default("auto"),
  S3_BUCKET: z.string().min(1),
  S3_ACCESS_KEY_ID: z.string().min(1),
  S3_SECRET_ACCESS_KEY: z.string().min(1),
  S3_FORCE_PATH_STYLE: z
    .string()
    .default("false")
    .transform((v) => v === "true"),

  WORKER_BASE_URL: z.string().url(),
  WORKER_INTERNAL_TOKEN: z.string().min(1),

  DEV_MODE_USER_EMAIL: z.string().email().default("dev@neuronvision.local"),

  /**
   * Fabricate a fully-credited session instead of checking Clerk.
   *
   * The most dangerous variable in this file: true means every visitor is the
   * same user with a thousand credits and everyone else's gallery. That is how
   * the app worked before auth landed, and it was fine while it only ever ran
   * on localhost.
   *
   * The Docker test stack (see docker-compose.yml) bakes this on so the image
   * can boot without Clerk keys. Do not put that stack on a public URL.
   */
  DEV_AUTH_BYPASS: z
    .string()
    .default("false")
    .transform((v) => v === "true"),

  // Clerk. Publishable key is also read client-side by the provider component,
  // which is why it carries the NEXT_PUBLIC_ prefix.
  NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY: z.string().min(1).optional(),
  CLERK_SECRET_KEY: z.string().min(1).optional(),

  // Stripe. Optional so the app still boots for local render work with billing
  // switched off; `stripeConfigured()` is what the billing routes check.
  STRIPE_SECRET_KEY: z.string().min(1).optional(),
  STRIPE_WEBHOOK_SECRET: z.string().min(1).optional(),

  /** Absolute origin, for Stripe redirects, OG tags, sitemap and canonicals. */
  NEXT_PUBLIC_SITE_URL: z.string().url().default("http://localhost:3000"),

  /** Credits a new account is granted. See SIGNUP_GRANT in lib/auth.ts. */
  SIGNUP_GRANT_CREDITS: z.coerce.number().int().nonnegative().optional(),

  // A 5s clip takes ~15 minutes on one serial GPU, so 4 waiting jobs is
  // already an hour for the last person in line.
  MAX_QUEUE_DEPTH: z.coerce.number().int().positive().default(4),

  // Per-user caps. The queue depth above is a global backpressure valve and
  // does nothing to stop one account filling it repeatedly; these are what stop
  // a single user consuming the whole GPU on an open signup.
  MAX_JOBS_PER_DAY: z.coerce.number().int().positive().default(10),
  MAX_CONCURRENT_JOBS_PER_USER: z.coerce.number().int().positive().default(1),
});

export type ServerEnv = z.infer<typeof serverSchema>;

let cached: ServerEnv | null = null;

export function env(): ServerEnv {
  if (cached) return cached;

  const parsed = serverSchema.safeParse(process.env);
  if (!parsed.success) {
    const issues = parsed.error.issues
      .map((i) => `  - ${i.path.join(".")}: ${i.message}`)
      .join("\n");
    throw new Error(
      // .env, not .env.local: the Prisma CLI only reads .env, and Next.js
      // reads both, so .env is the one file that satisfies both tools.
      `Invalid server environment. Copy .env.example to .env and fill in:\n${issues}`,
    );
  }

  // Cross-field rules. These are not shape checks - they are the difference
  // between a misconfigured deploy failing at boot and it serving something
  // dangerous, so they throw rather than warn.
  const e = parsed.data;
  const problems: string[] = [];

  if (!e.DEV_AUTH_BYPASS && !e.CLERK_SECRET_KEY) {
    problems.push(
      "CLERK_SECRET_KEY is required. Without it nobody can sign in, and there " +
        "is no longer a shared fallback account to fall back to.",
    );
  }

  // Half-configured Stripe is worse than none: checkout would create sessions
  // that no webhook ever credits, so people would pay and receive nothing.
  if (Boolean(e.STRIPE_SECRET_KEY) !== Boolean(e.STRIPE_WEBHOOK_SECRET)) {
    problems.push(
      "STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET must be set together. With " +
        "only the secret key, checkout takes payments that no webhook ever " +
        "turns into credits.",
    );
  }

  // Public-production hardness. Skipped under DEV_AUTH_BYPASS: that flag is
  // how the Docker test stack (and local `npm run dev`) run without Clerk or
  // HTTPS. The bypass itself is the warning — every visitor is one account.
  if (process.env.NODE_ENV === "production" && !e.DEV_AUTH_BYPASS) {
    if (e.NEXT_PUBLIC_SITE_URL.startsWith("http://")) {
      problems.push(
        `NEXT_PUBLIC_SITE_URL must be https in production (got ${e.NEXT_PUBLIC_SITE_URL}).`,
      );
    }
    if (e.WORKER_INTERNAL_TOKEN.length < 32) {
      problems.push(
        "WORKER_INTERNAL_TOKEN is too short for production. It is the only " +
          "thing standing between the public internet and the render queue - " +
          "use at least 32 random characters.",
      );
    }
  }

  if (problems.length) {
    throw new Error(
      `Unsafe server environment:\n${problems.map((p) => `  - ${p}`).join("\n")}`,
    );
  }

  cached = e;
  return cached;
}

/** Whether checkout should be offered at all. */
export function stripeConfigured(): boolean {
  return Boolean(env().STRIPE_SECRET_KEY && env().STRIPE_WEBHOOK_SECRET);
}
