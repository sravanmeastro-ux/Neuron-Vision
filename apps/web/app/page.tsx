import type { CSSProperties } from "react";
import { HeroScene } from "@/components/three/HeroScene";
import { copyDelayMs } from "@/components/three/introTimeline";
import { ButtonLink } from "@/components/ui/Button";
import { SiteFooter } from "@/components/site/SiteFooter";
import { SiteHeader } from "@/components/site/SiteHeader";
import { currentUserOrNull } from "@/lib/auth";
import { MODEL_LIST } from "@/lib/models";
import { SIGNUP_GRANT_DISPLAY } from "@/lib/pricing";
import { cn } from "@/lib/utils";

// Reads the session to decide what the calls to action say. The hero itself is
// static; this is the only reason the page is dynamic.
export const dynamic = "force-dynamic";

const STEPS = [
  {
    n: "01",
    title: "Describe the shot",
    body: "Write a prompt for the lighting, style, and action. That's all a render needs to start.",
  },
  {
    n: "02",
    title: "Add an image — optional",
    body: "Attach a photo to set the opening frame precisely. Skip it and the model invents one from the prompt alone.",
  },
  {
    n: "03",
    title: "Tune length and framing",
    body: "Pick an aspect ratio, resolution, and clip length in seconds, then generate with ANT-1.",
  },
];

export default async function LandingPage() {
  const signedIn = Boolean(await currentUserOrNull());

  return (
    <>
      <SiteHeader signedIn={signedIn} />
      <main className="relative">
      <section className="relative flex min-h-screen flex-col items-center justify-center overflow-hidden px-6">
        <HeroScene />

        <div className="relative z-10 mx-auto max-w-4xl text-center">
          {/* Delays come from the 3D intro's timeline: the copy is scheduled to
              arrive while the face is still resolving, so the two read as one
              motion. See components/three/introTimeline.ts. */}
          <div
            className="animate-float-up intro-copy inline-flex items-center gap-2 rounded-full border border-[var(--border-bright)] bg-black/40 px-4 py-1.5 text-xs text-[var(--muted)] backdrop-blur"
            style={{ "--intro-delay": `${copyDelayMs(0)}ms` } as CSSProperties}
          >
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75 [animation:pulse-ring_2s_ease-out_infinite]" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-cyan-400" />
            </span>
            ANT-1, running locally on our own GPU
          </div>

          <h1
            className="animate-float-up intro-copy mt-8 text-5xl font-bold tracking-tight text-balance sm:text-7xl"
            style={{ "--intro-delay": `${copyDelayMs(1)}ms` } as CSSProperties}
          >
            <span className="text-gradient">Describe it.</span>
            <br />
            Watch it happen.
          </h1>

          <p
            className="animate-float-up intro-copy mx-auto mt-6 max-w-xl text-lg text-pretty text-[var(--muted)]"
            style={{ "--intro-delay": `${copyDelayMs(2)}ms` } as CSSProperties}
          >
            Write a prompt, or attach an image to set the opening frame.
            NeuronVision renders it with ANT-1 — open weights, running on
            hardware you control.
          </p>

          <div
            className="animate-float-up intro-copy mt-10 flex flex-wrap items-center justify-center gap-3"
            style={{ "--intro-delay": `${copyDelayMs(3)}ms` } as CSSProperties}
          >
            <ButtonLink href={signedIn ? "/dashboard/new" : "/sign-up"} size="lg">
              {signedIn ? "Start generating" : "Start free"}
            </ButtonLink>
            <ButtonLink
              href={signedIn ? "/dashboard/gallery" : "/pricing"}
              variant="secondary"
              size="lg"
            >
              {signedIn ? "View gallery" : "See pricing"}
            </ButtonLink>
          </div>
        </div>

        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-40 bg-gradient-to-t from-[var(--background)] to-transparent" />
      </section>

      <section className="relative z-10 mx-auto max-w-6xl px-6 py-24">
        <h2 className="text-center text-3xl font-semibold tracking-tight sm:text-4xl">
          A prompt is all it takes.
        </h2>
        <p className="mx-auto mt-3 max-w-lg text-center text-[var(--muted)]">
          The whole pipeline runs server-side on a dedicated GPU. You just wait
          for the notification.
        </p>

        <ol className="mt-14 grid gap-6 md:grid-cols-3">
          {STEPS.map((step) => (
            <li
              key={step.n}
              className="glass group relative overflow-hidden rounded-2xl p-6 transition-colors hover:border-cyan-400/40"
            >
              <div className="font-mono text-sm text-cyan-400">{step.n}</div>
              <h3 className="mt-3 text-lg font-semibold">{step.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--muted)]">
                {step.body}
              </p>
              <div className="absolute -right-8 -top-8 h-24 w-24 rounded-full bg-cyan-400/5 blur-2xl transition-opacity group-hover:bg-cyan-400/10" />
            </li>
          ))}
        </ol>
      </section>

      <section className="relative z-10 mx-auto max-w-6xl px-6 pb-32">
        <h2 className="text-center text-3xl font-semibold tracking-tight sm:text-4xl">
          The engine
        </h2>

        <div
          className={cn(
            "mt-12 grid gap-6",
            MODEL_LIST.length > 1 ? "md:grid-cols-2" : "mx-auto max-w-xl",
          )}
        >
          {MODEL_LIST.map((model) => (
            <div
              key={model.kind}
              className="glass relative overflow-hidden rounded-2xl p-8"
              style={{ borderColor: `${model.accent}33` }}
            >
              <div
                className="absolute inset-x-0 top-0 h-px"
                style={{
                  background: `linear-gradient(90deg, transparent, ${model.accent}, transparent)`,
                }}
              />

              <div className="flex items-baseline justify-between gap-4">
                <h3 className="text-2xl font-semibold">{model.name}</h3>
                <span
                  className="rounded-full px-3 py-1 text-xs font-medium"
                  style={{
                    background: `${model.accent}1a`,
                    color: model.accent,
                  }}
                >
                  {model.creditCost} credits
                </span>
              </div>

              <p className="mt-1 text-sm" style={{ color: model.accent }}>
                {model.tagline}
              </p>
              <p className="mt-4 text-sm leading-relaxed text-[var(--muted)]">
                {model.description}
              </p>

              <dl className="mt-6 grid grid-cols-2 gap-4 border-t border-[var(--border)] pt-6 text-sm">
                <div>
                  <dt className="text-xs text-[var(--muted)]">Max length</dt>
                  <dd className="mt-1 font-mono">{model.maxDurationSeconds}s</dd>
                </div>
                <div>
                  <dt className="text-xs text-[var(--muted)]">Audio</dt>
                  <dd className="mt-1 font-mono">
                    {model.supportsAudio ? "Native" : "None"}
                  </dd>
                </div>
              </dl>

              <p className="mt-4 text-xs leading-relaxed text-[var(--muted)]">
                {model.supportsImageInput
                  ? "Generates from your prompt alone, or from an attached image's first frame if you give it one."
                  : "Generates from your prompt alone."}
              </p>
            </div>
          ))}
        </div>

        <p className="mx-auto mt-12 max-w-2xl text-center text-xs leading-relaxed text-[var(--muted)]">
          If you attach an image, you must have the right to use it.
          Impersonation, harassment, and non-consensual content are prohibited
          and result in a permanent ban.
        </p>
      </section>

      <section className="relative z-10 mx-auto max-w-3xl px-6 pb-32 text-center">
        <h2 className="text-3xl font-semibold tracking-tight text-balance sm:text-4xl">
          {signedIn ? "Your next shot is waiting" : "Start with free credits"}
        </h2>
        <p className="mx-auto mt-4 max-w-lg text-pretty text-[var(--muted)]">
          {signedIn
            ? "Write a prompt and put it in the queue."
            : `New accounts get ${SIGNUP_GRANT_DISPLAY} credits, enough for a few clips. No card required, and no subscription to cancel.`}
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <ButtonLink href={signedIn ? "/dashboard/new" : "/sign-up"} size="lg">
            {signedIn ? "Create a render" : "Create an account"}
          </ButtonLink>
        </div>
      </section>
      </main>
      <SiteFooter />
    </>
  );
}
