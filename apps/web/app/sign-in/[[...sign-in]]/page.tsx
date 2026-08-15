import type { Metadata } from "next";
import { SignIn } from "@clerk/nextjs";
import { AuthShell } from "@/components/site/AuthShell";

export const metadata: Metadata = {
  title: "Sign in",
  // Sign-in pages carry no content worth indexing and duplicate across every
  // provider path, so keep them out of the index entirely.
  robots: { index: false, follow: false },
};

export default function SignInPage() {
  return (
    <AuthShell
      title="Welcome back"
      subtitle="Sign in to pick up where your renders left off."
    >
      <SignIn />
    </AuthShell>
  );
}
