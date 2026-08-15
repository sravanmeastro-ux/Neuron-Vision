import { clerkMiddleware, createRouteMatcher } from "@clerk/nextjs/server";
import { NextResponse } from "next/server";
import { AUTH_BYPASS } from "@/lib/authMode";

/**
 * Route protection.
 *
 * Written as a deny-by-default list: everything under /dashboard and every API
 * route is protected, and the handful of things a signed-out visitor must be
 * able to reach are enumerated as exceptions. The opposite arrangement - naming
 * the protected routes - fails open, so the day someone adds a route and
 * forgets to list it, it is public.
 */

/** Reachable signed out. Everything else requires a session. */
const isPublic = createRouteMatcher([
  "/",
  "/sign-in(.*)",
  "/sign-up(.*)",
  "/legal/(.*)",
  "/pricing",
  // Stripe posts here with its own signature, not a user session. It must stay
  // public or every payment silently fails to credit - and it is not an
  // authentication hole, because the handler verifies the signature itself and
  // rejects anything it cannot attribute to Stripe.
  "/api/webhooks/(.*)",
  // Crawlers.
  "/robots.txt",
  "/sitemap.xml",
  "/opengraph-image(.*)",
]);

const protect = clerkMiddleware(async (auth, request) => {
  if (isPublic(request)) return;

  const { userId } = await auth();
  if (userId) return;

  // API routes get a 401 they can act on. Redirecting them would hand fetch()
  // a 200 full of sign-in HTML, which parses as a confusing JSON error rather
  // than as "you are signed out".
  if (request.nextUrl.pathname.startsWith("/api/")) {
    return NextResponse.json({ error: "Not signed in" }, { status: 401 });
  }

  return (await auth()).redirectToSignIn({ returnBackUrl: request.url });
});

/**
 * Local development without a Clerk account.
 *
 * `clerkMiddleware()` throws when there is no publishable key, and it runs on
 * every matched route - so a missing key does not degrade sign-in, it takes the
 * whole site down, including pages that have nothing to do with auth. That is
 * the right behaviour for a deployment (fail closed, loudly) and useless on a
 * machine with no Clerk account, where it means the app cannot be run at all.
 *
 * So under the bypass Clerk is never constructed and every request passes
 * through. `currentUserOrNull` then hands out the single dev account, which is
 * exactly how the app worked before auth landed.
 */
export default AUTH_BYPASS ? () => undefined : protect;

export const config = {
  matcher: [
    // Everything except Next internals and static files, which is the standard
    // Clerk matcher; static assets do not need a session check and running one
    // on each of them is a needless cost on every page load.
    "/((?!_next|[^?]*\\.(?:html?|css|js(?!on)|jpe?g|webp|png|gif|svg|ttf|woff2?|ico|csv|docx?|xlsx?|zip|webmanifest)).*)",
    "/(api|trpc)(.*)",
  ],
};
