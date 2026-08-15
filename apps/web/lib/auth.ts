import { headers } from "next/headers";
import { auth, currentUser as clerkUser } from "@clerk/nextjs/server";
import { CreditReason, Prisma, type User } from "@prisma/client";
import { prisma } from "./db";
import { env } from "./env";

/**
 * Credits a new account starts with.
 *
 * Deliberately small. This is the free tier on a service where one render
 * occupies the only GPU for several minutes, so the grant is sized to be enough
 * to try the product properly and not enough to be worth farming with throwaway
 * addresses. `SIGNUP_GRANT_CREDITS` overrides it without a deploy.
 */
const SIGNUP_GRANT = 30;

export class NotAuthenticatedError extends Error {
  constructor() {
    super("Not signed in");
    this.name = "NotAuthenticatedError";
  }
}

/**
 * The signed-in user, as a row in our own database.
 *
 * Clerk owns identity - email, password, OAuth, sessions, verification - and
 * this owns everything the product actually runs on: credits, jobs, assets.
 * The join between them is `User.authId`, and this function is the only place
 * the two meet. That was the design from the start (the Phase 1 stand-in
 * promised "swapping this for Clerk means replacing the body of currentUser()
 * only"), and it held: no call site changed.
 *
 * Keeping it that narrow matters for more than tidiness. Every downstream query
 * scopes by our `user.id`, never by a Clerk subject, so a future move off Clerk
 * rewrites one function instead of every route - and, more immediately, there is
 * exactly one place to be sure the row is provisioned before anything tries to
 * charge it.
 */
export async function currentUser(): Promise<User> {
  const user = await currentUserOrNull();
  if (!user) throw new NotAuthenticatedError();
  return user;
}

/**
 * As `currentUser`, but null when signed out rather than throwing.
 *
 * For the pages that are meaningful to a visitor who has not signed up - the
 * landing page needs to know whether to say "Start generating" or "Dashboard",
 * and must not 500 for the anonymous majority.
 */
export async function currentUserOrNull(): Promise<User | null> {
  // The local / Docker-test escape hatch, and the one thing here worth being
  // careful about.
  //
  // It exists so the pipeline can be exercised without a Clerk account, which
  // is how the worker and the render path were built. Every visitor is the same
  // fully-credited account, so this stack must not be public. `env()` still
  // requires Clerk when the flag is off.
  if (env().DEV_AUTH_BYPASS) return devUser();

  const { userId } = await auth();
  if (!userId) return null;

  const existing = await prisma.user.findUnique({ where: { authId: userId } });
  if (existing) return existing;

  return provision(userId);
}

/**
 * Create our row for a Clerk user on their first authenticated request.
 *
 * Done here rather than in a `user.created` webhook on purpose. A webhook is
 * asynchronous, so it races the redirect back from sign-up: the user lands on
 * the dashboard, we have no row for them yet, and the page either errors or
 * shows an empty account that fills in a moment later. Provisioning on first
 * touch means the row exists before anything can read it, by construction.
 */
async function provision(authId: string): Promise<User> {
  const clerk = await clerkUser();
  const email = clerk?.primaryEmailAddress?.emailAddress;
  if (!email) {
    // Clerk is configured to require a verified email, so this means the
    // session is mid-flow rather than that the account has none.
    throw new NotAuthenticatedError();
  }

  const grant = env().SIGNUP_GRANT_CREDITS ?? SIGNUP_GRANT;

  try {
    return await prisma.user.create({
      data: {
        authId,
        email,
        creditBalance: grant,
        // The opening balance needs a ledger row of its own. `creditBalance` is
        // documented as a denormalized cache of the ledger sum, so seeding the
        // column alone breaks that invariant from the moment the user exists,
        // and every later audit reads the account as `grant` in debt. Nested so
        // it lands in the same implicit transaction as the user row; a grant
        // written afterwards could be lost to a crash in between.
        transactions: {
          create: { delta: grant, reason: CreditReason.GRANT },
        },
      },
    });
  } catch (err) {
    // Two concurrent first requests - the dashboard layout and the page it
    // wraps both call this - can both miss the lookup above and both insert.
    // Prisma's upsert does not close the window either (with an empty `update`
    // it does not compile to an atomic ON CONFLICT), so the loser re-reads the
    // winner's row.
    //
    // The conflict can land on `authId` or on `email`: the second happens when
    // somebody signs up again with an address that already has an account from
    // a previous provider, and it must not create a second row holding a second
    // credit balance. Adopting the existing row by authId is the correct
    // outcome for both.
    const conflict =
      err instanceof Prisma.PrismaClientKnownRequestError && err.code === "P2002";
    if (!conflict) throw err;

    const byAuth = await prisma.user.findUnique({ where: { authId } });
    if (byAuth) return byAuth;

    const byEmail = await prisma.user.findUnique({ where: { email } });
    if (byEmail && byEmail.authId === null) {
      // A pre-existing row from before auth landed. Claim it rather than
      // orphaning its credits and history behind a new empty account.
      return prisma.user.update({
        where: { id: byEmail.id },
        data: { authId },
      });
    }
    throw err;
  }
}

/** The local-development stand-in. Never reachable in production - see above. */
async function devUser(): Promise<User> {
  const email = env().DEV_MODE_USER_EMAIL;
  const existing = await prisma.user.findUnique({ where: { email } });
  if (existing) return existing;

  try {
    return await prisma.user.create({
      data: {
        email,
        creditBalance: 1000,
        tier: "STUDIO",
        transactions: { create: { delta: 1000, reason: CreditReason.GRANT } },
      },
    });
  } catch (err) {
    const raced =
      err instanceof Prisma.PrismaClientKnownRequestError && err.code === "P2002";
    if (raced) {
      const winner = await prisma.user.findUnique({ where: { email } });
      if (winner) return winner;
    }
    throw err;
  }
}

/** Recorded on every job for abuse investigation. */
export async function requestIp(): Promise<string | null> {
  const h = await headers();
  const forwarded = h.get("x-forwarded-for");
  if (forwarded) return forwarded.split(",")[0].trim();
  return h.get("x-real-ip");
}
