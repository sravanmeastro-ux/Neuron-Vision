import type { MetadataRoute } from "next";

/**
 * Crawler rules.
 *
 * The private surfaces are disallowed by path rather than left to the noindex
 * meta tags on the pages themselves. A crawler has to fetch a page to see a
 * meta tag, and these paths either require a session (so it would index a
 * sign-in redirect) or are per-user (so there is nothing stable to index).
 */
export default function robots(): MetadataRoute.Robots {
  const site = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";

  return {
    rules: {
      userAgent: "*",
      allow: "/",
      disallow: ["/dashboard/", "/api/", "/sign-in", "/sign-up"],
    },
    sitemap: `${site}/sitemap.xml`,
    host: site,
  };
}
