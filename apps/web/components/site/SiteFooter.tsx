import Link from "next/link";

/**
 * Footer for the public pages.
 *
 * Carries the three things a public site is expected to have somewhere
 * reachable from every page - terms, privacy, and how to reach a human - plus
 * the engine attribution.
 *
 * The attribution is not decoration. ANT-1 runs on Wan 2.2 weights published
 * under Apache 2.0, which requires the notice to travel with the work; the
 * product name is ours, the weights are not, and saying so plainly in public is
 * both the licence condition and the honest thing.
 */

const COLUMNS: { heading: string; links: { label: string; href: string }[] }[] = [
  {
    heading: "Product",
    links: [
      { label: "Pricing", href: "/pricing" },
      { label: "Create", href: "/dashboard/new" },
      { label: "Gallery", href: "/dashboard/gallery" },
    ],
  },
  {
    heading: "Legal",
    links: [
      { label: "Terms of Service", href: "/legal/terms" },
      { label: "Privacy Policy", href: "/legal/privacy" },
      { label: "Acceptable Use", href: "/legal/acceptable-use" },
    ],
  },
];

export function SiteFooter() {
  return (
    <footer className="border-t border-[var(--border)] bg-[var(--surface)]">
      <div className="mx-auto max-w-7xl px-6 py-14">
        <div className="flex flex-col gap-10 md:flex-row md:justify-between">
          <div className="max-w-xs">
            <Link href="/" className="flex items-center gap-2.5">
              <span className="grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br from-cyan-400 to-violet-400 text-sm font-bold text-[#05060a]">
                N
              </span>
              <span className="text-sm font-semibold tracking-tight">
                NeuronVision
              </span>
            </Link>
            <p className="mt-4 text-sm leading-relaxed text-pretty text-[var(--muted)]">
              Prompt-to-video on dedicated GPUs. Describe a shot, or attach an
              image to set the opening frame.
            </p>
          </div>

          <div className="flex gap-14">
            {COLUMNS.map((col) => (
              <div key={col.heading}>
                <h2 className="text-xs font-semibold tracking-wider text-[var(--foreground)] uppercase">
                  {col.heading}
                </h2>
                <ul className="mt-4 space-y-2.5">
                  {col.links.map((link) => (
                    <li key={link.href}>
                      <Link
                        href={link.href}
                        className="text-sm text-[var(--muted)] transition-colors hover:text-[var(--foreground)]"
                      >
                        {link.label}
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>

        <div className="mt-12 flex flex-col gap-4 border-t border-[var(--border)] pt-8 text-xs text-[var(--muted)] sm:flex-row sm:items-center sm:justify-between">
          <p>
            &copy; {new Date().getFullYear()} NeuronVision. All rights reserved.
          </p>
          <p className="max-w-md text-pretty sm:text-right">
            ANT-1 runs on the open-weight Wan 2.2 checkpoints published by
            Wan-AI, used under the Apache License 2.0.
          </p>
        </div>
      </div>
    </footer>
  );
}
