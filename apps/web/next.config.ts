import path from "node:path";
import { fileURLToPath } from "node:url";
import type { NextConfig } from "next";

/**
 * Security headers.
 *
 * Everything here is a header a browser enforces on our behalf, which makes it
 * some of the cheapest security available - but only if it is actually correct,
 * so each one says what it is defending against.
 *
 * The notable omission is a Content-Security-Policy with a script-src. Doing
 * that properly on an app with a WebGL hero and a third-party auth widget needs
 * per-request nonces threaded through the document, and a CSP that is wrong is
 * worse than none: it either breaks the page or gets relaxed to
 * 'unsafe-inline', which defends against nothing while looking like it does.
 * What is here instead are the directives that are unambiguous.
 */
const SECURITY_HEADERS = [
  {
    // Clickjacking. The app has destructive controls (cancel a render, buy
    // credits) that must never be invisibly framed on someone else's page.
    key: "X-Frame-Options",
    value: "DENY",
  },
  {
    // Same, in the modern form, plus a base-uri lock so an injected <base> tag
    // cannot silently repoint every relative URL on the page.
    key: "Content-Security-Policy",
    value: [
      "frame-ancestors 'none'",
      "base-uri 'self'",
      "form-action 'self'",
      // Blocks a plain http:// subresource from downgrading the page.
      "upgrade-insecure-requests",
    ].join("; "),
  },
  {
    // Stops browsers second-guessing our content types, which is how an
    // uploaded file gets treated as a script.
    key: "X-Content-Type-Options",
    value: "nosniff",
  },
  {
    // Send the full URL to ourselves, only the origin to third parties. Job
    // pages carry ids in the path, and those should not leak in a Referer.
    key: "Referrer-Policy",
    value: "strict-origin-when-cross-origin",
  },
  {
    // Nothing here needs a camera, a microphone or a location, so refuse them
    // outright rather than relying on a permission prompt.
    key: "Permissions-Policy",
    value: "camera=(), microphone=(), geolocation=(), interest-cohort=()",
  },
  {
    // Two years, subdomains included, and preload-eligible. Only ever sent over
    // https, so this is inert in local development.
    key: "Strict-Transport-Security",
    value: "max-age=63072000; includeSubDomains; preload",
  },
];

const repoRoot = path.join(path.dirname(fileURLToPath(import.meta.url)), "../..");

const nextConfig: NextConfig = {
  // Emit a self-contained server (.next/standalone) with only the production
  // deps it actually traced, so the Docker runtime image doesn't need
  // node_modules or npm at all. See apps/web/Dockerfile.
  output: "standalone",
  // apps/web is an npm workspace; without this, Next may treat apps/web as the
  // tracing root and omit hoisted packages (and Prisma's query engine).
  outputFileTracingRoot: repoRoot,
  outputFileTracingIncludes: {
    "/": [
      "./node_modules/.prisma/**/*",
      "./node_modules/@prisma/client/**/*",
      "../../node_modules/.prisma/**/*",
      "../../node_modules/@prisma/client/**/*",
    ],
  },

  // Do not advertise the framework and version to anyone scanning for known
  // Next.js vulnerabilities.
  poweredByHeader: false,

  async headers() {
    return [
      { source: "/:path*", headers: SECURITY_HEADERS },
      {
        // Generated media is immutable and served through signed URLs, but the
        // API responses about it are per-user and must never touch a shared
        // cache - a CDN caching /api/jobs would serve one account's gallery to
        // the next visitor.
        source: "/api/:path*",
        headers: [
          {
            key: "Cache-Control",
            value: "no-store, no-cache, must-revalidate, private",
          },
        ],
      },
    ];
  },
};

export default nextConfig;
