import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";
import { cn } from "@/lib/utils";

type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "sm" | "md" | "lg";

const VARIANTS: Record<Variant, string> = {
  primary:
    "bg-gradient-to-r from-cyan-400 to-violet-400 text-[#05060a] font-semibold hover:from-cyan-300 hover:to-violet-300 shadow-[0_0_24px_-6px_rgba(34,211,238,0.5)]",
  secondary:
    "bg-[var(--surface-raised)] text-[var(--foreground)] border border-[var(--border-bright)] hover:border-cyan-400/50 hover:bg-[#171b28]",
  ghost:
    "text-[var(--muted)] hover:text-[var(--foreground)] hover:bg-white/5",
  danger:
    "bg-red-500/10 text-red-300 border border-red-500/30 hover:bg-red-500/20",
};

const SIZES: Record<Size, string> = {
  sm: "h-8 px-3 text-xs rounded-lg",
  md: "h-10 px-4 text-sm rounded-xl",
  lg: "h-12 px-6 text-base rounded-xl",
};

const BASE =
  "inline-flex items-center justify-center gap-2 font-medium transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400/60 focus-visible:ring-offset-2 focus-visible:ring-offset-[#05060a] disabled:opacity-40 disabled:pointer-events-none";

interface CommonProps {
  variant?: Variant;
  size?: Size;
  children: ReactNode;
  className?: string;
}

export function Button({
  variant = "primary",
  size = "md",
  className,
  children,
  ...props
}: CommonProps & ComponentProps<"button">) {
  return (
    <button
      className={cn(BASE, VARIANTS[variant], SIZES[size], className)}
      {...props}
    >
      {children}
    </button>
  );
}

/**
 * next/link's props do not survive `ComponentProps<typeof Link>` in Next 16 -
 * it resolves to `any`, which silently erased type checking across this
 * component's entire surface (including `variant` and `size`). Declaring the
 * anchor props plus the Link-specific ones we actually use restores it.
 */
type ButtonLinkProps = CommonProps &
  Omit<ComponentProps<"a">, "href"> & {
    href: string;
    prefetch?: boolean | null;
    replace?: boolean;
    scroll?: boolean;
  };

export function ButtonLink({
  variant = "primary",
  size = "md",
  className,
  children,
  ...props
}: ButtonLinkProps) {
  return (
    <Link
      className={cn(BASE, VARIANTS[variant], SIZES[size], className)}
      {...props}
    >
      {children}
    </Link>
  );
}
