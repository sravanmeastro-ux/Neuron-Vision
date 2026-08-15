import type { Metadata } from "next";
import { LegalPage, Placeholder } from "@/components/site/LegalPage";

export const metadata: Metadata = {
  title: "Acceptable Use Policy",
  description:
    "What may and may not be generated on NeuronVision, and what happens when the policy is breached.",
  alternates: { canonical: "/legal/acceptable-use" },
};

export default function AcceptableUsePage() {
  return (
    <LegalPage
      title="Acceptable Use Policy"
      intro="A video generator that takes photographs of real people can be used to hurt them. This policy sets out what is not allowed and what happens when it is attempted. It forms part of the Terms of Service."
    >
      <section>
        <h2>Never permitted</h2>
        <p>
          These result in immediate account closure without refund, and are
          reported to the relevant authorities where the law requires it.
        </p>
        <ul>
          <li>
            <strong>Sexual content involving minors</strong>, in any form,
            generated or uploaded, including material that stylises or ages up a
            real child.
          </li>
          <li>
            <strong>Non-consensual intimate imagery.</strong> Do not generate
            sexual or nude depictions of a real, identifiable person without
            their explicit consent.
          </li>
          <li>
            <strong>Content sexualising real people</strong> from photographs,
            whether or not they are public figures.
          </li>
          <li>
            <strong>Material depicting or promoting terrorism</strong>, mass
            violence, or the abuse of people or animals.
          </li>
        </ul>
      </section>

      <section>
        <h2>Not allowed</h2>
        <ul>
          <li>
            <strong>Impersonation and deception.</strong> Generating a real
            person saying or doing something they did not, presented as
            genuine — including political figures, and including
            &ldquo;satire&rdquo; that is not clearly labelled.
          </li>
          <li>
            <strong>Using someone&rsquo;s likeness without permission.</strong>{" "}
            Only upload a photograph of a person if it is you, or if you have
            their consent. This is why we ask you to confirm it at upload, and
            why we record the submitting address for image jobs.
          </li>
          <li>
            <strong>Fraud and manipulation</strong> — fake evidence, fake
            endorsements, scam material, or content designed to mislead about
            elections or public health.
          </li>
          <li>
            <strong>Harassment</strong> of a specific person, or content
            attacking people on the basis of a protected characteristic.
          </li>
          <li>
            <strong>Infringing material</strong> — uploading images you have no
            rights to, or deliberately reproducing a protected character,
            performance or brand.
          </li>
          <li>
            <strong>Circumventing limits</strong> — additional accounts to farm
            free credits or evade usage caps, automated submission, or attempts
            to bypass our safety checks.
          </li>
        </ul>
      </section>

      <section>
        <h2>How this is enforced</h2>
        <p>
          Uploaded images pass through an automated safety classifier before
          they reach the GPU, and submissions that fail are refused. Automated
          checks are imperfect in both directions: they refuse things they should
          not, and they miss things they should catch. They are a first filter,
          not the policy — you are responsible for what you submit regardless of
          what the filter allows.
        </p>
        <p>
          Where a submission is refused, the credits are returned to your
          balance. Where a breach is serious, we close the account and do not
          refund.
        </p>
      </section>

      <section>
        <h2>Reporting</h2>
        <p>
          If content generated here has been used against you — particularly if
          it uses your likeness — contact{" "}
          <Placeholder>[ABUSE EMAIL]</Placeholder>. Reports involving a real
          person&rsquo;s likeness are prioritised. Include as much detail as you
          can; you do not need an account to report.
        </p>
      </section>
    </LegalPage>
  );
}
