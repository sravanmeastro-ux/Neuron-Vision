import Link from "next/link";
import { LogoMark } from "@/components/site/LogoMark";

/**
 * Footer for the public pages.
 *
 * Carries the three things a public site is expected to have somewhere
 * reachable from every page - terms, privacy, and how to reach a human.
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
              <LogoMark size={32} className="h-8 w-8" />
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
        </div>
      </div>
    </footer>
  );
}
