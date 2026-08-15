import type { Metadata, Viewport } from "next";
import { ClerkProvider } from "@clerk/nextjs";
import { AUTH_BYPASS } from "@/lib/authMode";
// Self-hosted font files from the `geist` package rather than
// `next/font/google`. That helper downloads from Google at build time; this
// ships the .woff2 files inside node_modules, so nothing in this project ever
// contacts a third party - at build or at runtime.
import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";
import "./globals.css";

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";

const TITLE = "NeuronVision — AI video generation";
const DESCRIPTION =
  "Describe a shot and NeuronVision renders it as video on dedicated GPUs. Attach an image to set the opening frame, or generate from text alone.";

export const metadata: Metadata = {
  // Makes every relative `alternates.canonical` and OG image URL in the app
  // resolve to an absolute one. Without it Next emits relative OG URLs, which
  // most social scrapers simply drop - the preview then falls back to a bare
  // link, which is the difference between a shared link looking like a product
  // and looking like spam.
  metadataBase: new URL(SITE_URL),
  title: {
    default: TITLE,
    // Page titles become "Pricing — NeuronVision" without each page repeating
    // the brand.
    template: "%s — NeuronVision",
  },
  description: DESCRIPTION,
  applicationName: "NeuronVision",
  alternates: { canonical: "/" },
  openGraph: {
    type: "website",
    siteName: "NeuronVision",
    title: TITLE,
    description: DESCRIPTION,
    url: SITE_URL,
  },
  twitter: {
    card: "summary_large_image",
    title: TITLE,
    description: DESCRIPTION,
  },
  robots: {
    index: true,
    follow: true,
    googleBot: { index: true, follow: true, "max-image-preview": "large" },
  },
  formatDetection: { telephone: false, address: false, email: false },
};

export const viewport: Viewport = {
  // The scene and the whole palette are dark; without this the browser chrome
  // and any overscroll area flash white against it.
  colorScheme: "dark",
  themeColor: "#05060a",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  const document = (
    <html lang="en">
      <body
        className={`${GeistSans.variable} ${GeistMono.variable} min-h-screen antialiased`}
      >
        {children}
      </body>
    </html>
  );

  // ClerkProvider throws without a publishable key, and it wraps the entire
  // tree - so on a machine with no Clerk account it is not sign-in that breaks,
  // it is every page. Under the bypass the app renders without it, which is
  // what makes local development possible at all.
  if (AUTH_BYPASS) return document;

  return (
    <ClerkProvider
      appearance={{
        // Clerk's widgets default to a light theme, which on this palette is a
        // white card dropped onto a near-black page. Only the variables are
        // set, not individual elements: those class names are internal and
        // restyling against them breaks on upgrade.
        variables: {
          colorBackground: "#0b0d14",
          colorPrimary: "#22d3ee",
          colorPrimaryForeground: "#05060a",
          colorForeground: "#e8eaf2",
          colorMutedForeground: "#8b93a7",
          colorInput: "#12151f",
          colorInputForeground: "#e8eaf2",
          colorBorder: "#2c3243",
          colorDanger: "#f87171",
          colorSuccess: "#4ade80",
          borderRadius: "0.75rem",
        },
      }}
    >
      {document}
    </ClerkProvider>
  );
}
