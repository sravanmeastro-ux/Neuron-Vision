import type { Metadata } from "next";
import { LegalPage, Placeholder } from "@/components/site/LegalPage";

export const metadata: Metadata = {
  title: "Privacy Policy",
  description:
    "What data NeuronVision collects, why, how long it is kept, and how to get it deleted.",
  alternates: { canonical: "/legal/privacy" },
};

export default function PrivacyPage() {
  return (
    <LegalPage
      title="Privacy Policy"
      intro="What we collect, why we collect it, who else sees it, and how to get rid of it. We collect the minimum the service needs to work."
    >
      <section>
        <h2>1. Who is responsible</h2>
        <p>
          The data controller is{" "}
          <Placeholder>[LEGAL ENTITY NAME]</Placeholder>,{" "}
          <Placeholder>[REGISTERED ADDRESS]</Placeholder>. For anything in this
          policy, including requests to access or delete your data, contact{" "}
          <Placeholder>[PRIVACY EMAIL]</Placeholder>.
        </p>
      </section>

      <section>
        <h2>2. What we collect</h2>
        <ul>
          <li>
            <strong>Account data</strong> — your email address, and
            authentication data held by our login provider. We never receive
            your password.
          </li>
          <li>
            <strong>Content you submit</strong> — prompts, negative prompts,
            settings, and any reference image you upload.
          </li>
          <li>
            <strong>Content we generate</strong> — the video clips produced for
            you, and their thumbnails.
          </li>
          <li>
            <strong>Billing data</strong> — a customer identifier and purchase
            history. Card details go directly to Stripe and never reach our
            servers.
          </li>
          <li>
            <strong>Technical data</strong> — the IP address a job was submitted
            from, but only for jobs that include an uploaded image. A
            text-only prompt has no likeness attached to it, so we do not record
            an address for one.
          </li>
        </ul>
      </section>

      <section>
        <h2>3. Why we use it, and on what basis</h2>
        <ul>
          <li>
            <strong>To run the service</strong> (performance of our contract
            with you): generating, storing and delivering your clips, and
            maintaining your credit balance.
          </li>
          <li>
            <strong>To take payment</strong> (contract): processing purchases
            and keeping an auditable record of them.
          </li>
          <li>
            <strong>To keep the service safe</strong> (legitimate interests):
            automated safety checks on uploaded images, usage limits, and
            investigating abuse. The IP address recorded against image jobs
            exists for this and nothing else.
          </li>
          <li>
            <strong>To meet legal obligations</strong>: retaining financial
            records for the period tax law requires.
          </li>
        </ul>
        <p>
          <strong>
            We do not use your prompts, uploads or outputs to train models, and
            we do not sell your data.
          </strong>
        </p>
      </section>

      <section>
        <h2>4. Who else sees it</h2>
        <p>
          Only the processors the service runs on: our authentication provider,
          our payment processor (Stripe), our hosting and database providers, and
          our object storage provider. Each handles data on our instructions
          under a data processing agreement.
        </p>
        <p>
          Generation happens on GPU hardware we control. Your prompts and images
          are not sent to any third-party model API.
        </p>
      </section>

      <section>
        <h2>5. How long we keep it</h2>
        <ul>
          <li>
            <strong>Account data</strong> — while your account exists, then
            deleted within 30 days of closure.
          </li>
          <li>
            <strong>Prompts, uploads and outputs</strong> — until you delete
            them, or until your account is closed.
          </li>
          <li>
            <strong>Financial records</strong> — as long as tax law requires,
            typically 6–7 years, even after account closure.
          </li>
          <li>
            <strong>Abuse-related records</strong> — up to 12 months.
          </li>
        </ul>
      </section>

      <section>
        <h2>6. Your rights</h2>
        <p>
          Depending on where you live, you have the right to access your data,
          correct it, delete it, export it, object to processing, or complain to
          your data protection authority. Email us and we will respond within 30
          days.
        </p>
        <p>
          Deleting your account removes your clips and uploads. This cannot be
          undone — download anything you want to keep first.
        </p>
      </section>

      <section>
        <h2>7. Cookies</h2>
        <p>
          We use strictly necessary cookies only: a session cookie so you stay
          signed in, and cookies our payment processor sets during checkout. We
          do not use advertising or cross-site tracking cookies, which is why
          there is no cookie banner.
        </p>
      </section>

      <section>
        <h2>8. Security and transfers</h2>
        <p>
          Data is encrypted in transit. Stored videos and images are private by
          default and served through short-lived signed links rather than public
          URLs. Access to production data is limited to those who need it.
        </p>
        <p>
          Some of our providers operate outside your country. Where data is
          transferred, it is covered by standard contractual clauses or an
          equivalent safeguard.
        </p>
      </section>

      <section>
        <h2>9. Children</h2>
        <p>
          The service is not for under-18s and we do not knowingly collect their
          data. If you believe a child has an account, contact us and we will
          delete it.
        </p>
      </section>
    </LegalPage>
  );
}
