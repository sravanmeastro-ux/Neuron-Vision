import type { Metadata } from "next";
import Link from "next/link";
import { LegalPage, Placeholder } from "@/components/site/LegalPage";

export const metadata: Metadata = {
  title: "Terms of Service",
  description: "The terms you agree to when you use NeuronVision.",
  alternates: { canonical: "/legal/terms" },
};

export default function TermsPage() {
  return (
    <LegalPage
      title="Terms of Service"
      intro="These terms govern your use of NeuronVision. They are written to be read, not to be impenetrable — if something here is unclear, ask us before you agree to it."
    >
      <section>
        <h2>1. Who we are</h2>
        <p>
          NeuronVision (&ldquo;we&rdquo;, &ldquo;us&rdquo;) is operated by{" "}
          <Placeholder>[LEGAL ENTITY NAME]</Placeholder>, registered at{" "}
          <Placeholder>[REGISTERED ADDRESS]</Placeholder>. You can reach us at{" "}
          <Placeholder>[SUPPORT EMAIL]</Placeholder>.
        </p>
      </section>

      <section>
        <h2>2. The service</h2>
        <p>
          NeuronVision generates short video clips from a text prompt, and
          optionally from a reference image you supply. Generation runs on our
          GPU hardware and takes time — typically several minutes per clip, and
          longer when other people are ahead of you in the queue.
        </p>
        <p>
          <strong>We do not guarantee availability, speed, or output quality.</strong>{" "}
          Generative models are probabilistic: the same prompt does not produce
          the same result twice, and no prompt is guaranteed to produce a usable
          result at all. Credits pay for GPU time, not for a specific outcome.
        </p>
      </section>

      <section>
        <h2>3. Your account</h2>
        <p>
          You need an account to generate anything. You must be at least 18
          years old, provide accurate information, and keep your login secure.
          You are responsible for everything done through your account.
        </p>
        <p>
          One person, one account. Creating additional accounts to obtain extra
          free credits or to work around usage limits is a breach of these terms
          and we may close every account involved.
        </p>
      </section>

      <section>
        <h2>4. Credits and payment</h2>
        <ul>
          <li>
            Credits are bought as a monthly plan or as a one-off topup. Monthly
            plans renew until you cancel. A topup is a single charge: it adds
            credits to your balance and does not change your plan.
          </li>
          <li>
            Credits are <strong>reserved when a render starts</strong> and spent
            when it completes. If a render fails, the credits are returned to
            your balance automatically.
          </li>
          <li>Credits do not expire and have no cash value.</li>
          <li>
            <strong>Refunds:</strong> unused credits can be refunded within 14
            days of purchase, to the original payment method, on request.
            Credits already spent on completed renders cannot be refunded, as
            the GPU time has been consumed.
          </li>
          <li>
            Prices are shown before payment. Tax is calculated at checkout where
            it applies.
          </li>
        </ul>
        <p>
          Payments are processed by Stripe. We never see or store your card
          details.
        </p>
      </section>

      <section>
        <h2>5. What you may and may not generate</h2>
        <p>
          Your use is governed by our{" "}
          <Link href="/legal/acceptable-use">Acceptable Use Policy</Link>, which
          forms part of these terms. In short: do not generate sexual content
          involving minors, do not create non-consensual intimate imagery, do not
          impersonate real people, and do not upload images you have no right to
          use.
        </p>
        <p>
          We run automated safety checks on uploaded images and may refuse or
          remove content. We may suspend or close accounts that breach the
          policy, without refund where the breach is serious.
        </p>
      </section>

      <section>
        <h2>6. Rights in your content</h2>
        <p>
          <strong>You keep ownership of what you generate.</strong> We claim no
          rights over your outputs and do not use them to train models.
        </p>
        <p>
          You grant us only the limited licence needed to run the service: to
          store, process and transmit your prompts, uploads and outputs so we can
          generate and deliver them to you, and to retain them for the periods
          described in the{" "}
          <Link href="/legal/privacy">Privacy Policy</Link>.
        </p>
        <p>
          You are responsible for having the rights to any image you upload, and
          for how you use what you generate. Outputs are not guaranteed to be
          unique, and we cannot promise that a given output does not resemble
          something that already exists.
        </p>
      </section>

      <section>
        <h2>7. The generation engine</h2>
        <p>
          Videos are produced by ANT-1, our generation engine. ANT-1 is our
          name for the service we operate; it is not a claim that we authored
          every component it uses.
        </p>
      </section>

      <section>
        <h2>8. Liability</h2>
        <p>
          The service is provided &ldquo;as is&rdquo;. To the extent the law
          allows, we are not liable for indirect or consequential loss, lost
          profits, or lost data. Where liability cannot be excluded, it is
          limited to the amount you paid us in the 12 months before the claim.
        </p>
        <p>
          Nothing here limits liability for death or personal injury caused by
          negligence, for fraud, or for anything else that cannot lawfully be
          limited. If you are a consumer, your statutory rights are unaffected.
        </p>
      </section>

      <section>
        <h2>9. Ending your use</h2>
        <p>
          You can stop using the service and request account deletion at any
          time. We may suspend or close an account that breaches these terms, or
          withdraw the service entirely — if we withdraw it, we will refund
          unused credits.
        </p>
      </section>

      <section>
        <h2>10. Changes and governing law</h2>
        <p>
          We may update these terms. Material changes will be notified by email
          or in the app before they take effect, and the date at the top of this
          page always reflects the current version.
        </p>
        <p>
          These terms are governed by the laws of{" "}
          <Placeholder>[JURISDICTION]</Placeholder>, and disputes are subject to
          the courts of that jurisdiction.
        </p>
      </section>
    </LegalPage>
  );
}
