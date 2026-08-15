import type { Metadata } from "next";
import { SignUp } from "@clerk/nextjs";
import { AuthShell } from "@/components/site/AuthShell";
import { SIGNUP_GRANT_DISPLAY } from "@/lib/pricing";

export const metadata: Metadata = {
  title: "Create an account",
  robots: { index: false, follow: false },
};

export default function SignUpPage() {
  return (
    <AuthShell
      title="Create an account"
      subtitle={`Every new account starts with ${SIGNUP_GRANT_DISPLAY} free credits — enough for a few clips, no card required.`}
    >
      <SignUp />
    </AuthShell>
  );
}
