import { CreateJobForm, type JobPreset } from "@/components/CreateJobForm";
import { currentUser } from "@/lib/auth";
import { prisma } from "@/lib/db";
import { MODEL_LIST } from "@/lib/models";
import { maxDurationForTier } from "@/lib/pricing";

export const dynamic = "force-dynamic";

/**
 * `?from=<jobId>` pre-fills the form from an earlier job, so "generate again"
 * from the gallery carries the prompt, model, seed, and framing across.
 *
 * The uploads are deliberately not carried over: the browser cannot re-populate
 * a file input from a storage key, and re-uploading is explicit about what the
 * new job will actually use.
 */
export default async function NewJobPage({
  searchParams,
}: {
  searchParams: Promise<{ from?: string }>;
}) {
  const [user, params] = await Promise.all([currentUser(), searchParams]);

  let preset: JobPreset | undefined;

  if (params.from) {
    const source = await prisma.job.findFirst({
      where: { id: params.from, userId: user.id },
      select: {
        model: true,
        prompt: true,
        negativePrompt: true,
        seed: true,
        durationSeconds: true,
        aspectRatio: true,
        resolution: true,
      },
    });

    if (source) {
      preset = {
        model: source.model,
        prompt: source.prompt,
        negativePrompt: source.negativePrompt,
        seed: source.seed,
        durationSeconds: source.durationSeconds,
        aspectRatio: source.aspectRatio,
        resolution: source.resolution,
      };
    }
  }

  return (
    <main className="mx-auto max-w-6xl px-6 py-16">
      <header className="mb-10 text-center">
        <h1 className="text-4xl font-semibold tracking-tight">
          {preset ? "Generate again" : "What will you create?"}
        </h1>
        <p className="mt-3 text-sm text-[var(--muted)]">
          {preset
            ? "Your previous settings are loaded — tweak the prompt or run it again as-is."
            : "Describe a shot, or attach an image to set the opening frame."}
        </p>
      </header>

      <CreateJobForm
        models={MODEL_LIST}
        creditBalance={user.creditBalance}
        maxDurationSeconds={maxDurationForTier(user.tier)}
        preset={preset}
      />
    </main>
  );
}
