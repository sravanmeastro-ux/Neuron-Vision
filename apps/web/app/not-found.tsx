import type { Metadata } from "next";
import { ButtonLink } from "@/components/ui/Button";
import { SiteFooter } from "@/components/site/SiteFooter";
import { SiteHeader } from "@/components/site/SiteHeader";

export const metadata: Metadata = {
  title: "Page not found",
  robots: { index: false, follow: false },
};

export default function NotFound() {
  return (
    <>
      <SiteHeader signedIn={false} />
      <main className="mx-auto flex min-h-[60vh] max-w-xl flex-col items-center justify-center px-6 text-center">
        <p className="font-mono text-sm tracking-widest text-[var(--accent)]">
          404
        </p>
        <h1 className="mt-4 text-3xl font-bold tracking-tight text-balance">
          That page does not exist
        </h1>
        <p className="mt-4 text-pretty text-[var(--muted)]">
          The link may be out of date, or the render you are looking for may
          belong to a different account.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <ButtonLink href="/">Back to home</ButtonLink>
          <ButtonLink href="/dashboard/gallery" variant="secondary">
            Your gallery
          </ButtonLink>
        </div>
      </main>
      <SiteFooter />
    </>
  );
}
