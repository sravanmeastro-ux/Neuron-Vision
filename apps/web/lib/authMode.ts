/**
 * Whether Clerk is wired up at all.
 *
 * Its own module, with no imports, because three different runtimes need the
 * answer: the edge middleware, the React tree deciding whether to mount
 * `ClerkProvider`, and the node code that reads the session. Importing `env()`
 * for this would drag zod's validation into the edge bundle and, worse, would
 * make the React components depend on a server-only module.
 *
 * `DEV_AUTH_BYPASS` is the escape hatch for running without a Clerk account
 * (local `npm run dev`, and the Docker test stack). Next inlines `NODE_ENV` at
 * `next build`, so this flag must not also require `NODE_ENV === "development"`
 * or a production image would compile Clerk on forever. Do not put a bypass
 * stack on a public URL: every visitor is the same fully-credited account.
 */
export const AUTH_BYPASS = process.env.DEV_AUTH_BYPASS === "true";
