import { NextResponse } from "next/server";
import { z } from "zod";
import {
  AspectRatio,
  AssetKind,
  JobStatus,
  ModelKind,
  Resolution,
} from "@prisma/client";
import { currentUser, requestIp } from "@/lib/auth";
import { InsufficientCreditsError, refundCredits, reserveCredits } from "@/lib/credits";
import { prisma } from "@/lib/db";
import { env } from "@/lib/env";
import { checkUserLimits } from "@/lib/limits";
import { clampDuration, creditCostFor, modelSpec } from "@/lib/models";
import { formatDuration, maxDurationForTier } from "@/lib/pricing";
import { enqueueJob, WorkerUnavailableError } from "@/lib/workerClient";

// Reads per-user rows; must never be cached or prerendered.
export const dynamic = "force-dynamic";

const createSchema = z.object({
  model: z.nativeEnum(ModelKind),
  prompt: z.string().min(3).max(2000),
  negativePrompt: z.string().max(2000).optional(),
  // Bounded to what torch.Generator accepts, so an out-of-range value fails
  // here with a readable message rather than deep inside the pipeline.
  seed: z.number().int().min(0).max(2 ** 31 - 1).optional(),
  // Up to an hour. The plan ceiling is enforced below against the
  // account's tier; this bound only keeps an absurd value out of the
  // arithmetic before that check runs.
  durationSeconds: z.number().positive().max(3600).optional(),
  aspectRatio: z.nativeEnum(AspectRatio).default(AspectRatio.LANDSCAPE),
  resolution: z.nativeEnum(Resolution).default(Resolution.HD),
  // Optional first-frame image. Omitted means text-to-video.
  referenceImageId: z.string().min(1).optional(),
  // Required only when an image is attached - a pure text prompt has no
  // likeness to affirm rights over.
  consent: z.boolean().optional(),
});

export async function POST(request: Request) {
  const user = await currentUser();
  const ip = await requestIp();

  const parsed = createSchema.safeParse(await request.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json(
      { error: "Invalid request", issues: parsed.error.issues },
      { status: 400 },
    );
  }

  const body = parsed.data;
  const spec = modelSpec(body.model);

  // Clamp rather than reject: the client already constrains the slider to this
  // model's range, so an out-of-range value here means a model switch raced the
  // submit, and silently honouring the nearest legal length beats a 400.
  const duration = clampDuration(
    body.model,
    body.durationSeconds ?? spec.defaultDurationSeconds,
  );

  // The plan's ceiling, refused rather than clamped.
  //
  // Clamping would be the friendlier-looking option and is the wrong one here:
  // it delivers a 30 second video to someone who asked for an hour, and the
  // difference is thousands of credits. Anything that quietly gives less than
  // was asked for while charging is the failure mode this whole path exists to
  // avoid, so an over-length request is an error with the plan named in it.
  const tierMax = maxDurationForTier(user.tier);
  if (duration > tierMax) {
    return NextResponse.json(
      {
        error: `Your ${user.tier === "FREE" ? "free" : user.tier.toLowerCase()} plan renders up to ${formatDuration(tierMax)} per video. This request is ${formatDuration(duration)}.`,
        maxDurationSeconds: tierMax,
        requestedSeconds: duration,
        upgrade: true,
      },
      { status: 403 },
    );
  }

  const cost = creditCostFor(body.model, duration);

  // H3 has no negative prompt at all - drop it rather than store a value that
  // will be silently ignored and then look like a bug in the gallery.
  const negativePrompt = spec.supportsNegativePrompt
    ? body.negativePrompt
    : undefined;

  // Per-user caps first, then the global queue. Order matters for the message
  // the user gets: if they are over their own limit, telling them "the queue is
  // full, try later" is misleading - trying later will fail the same way.
  const denial = await checkUserLimits(user.id);
  if (denial) {
    return NextResponse.json(
      {
        error: denial.message,
        reason: denial.reason,
        limit: denial.limit,
        current: denial.current,
        retryAt: denial.retryAt?.toISOString(),
      },
      {
        status: 429,
        headers: denial.retryAt
          ? {
              "Retry-After": String(
                Math.max(
                  1,
                  Math.ceil((denial.retryAt.getTime() - Date.now()) / 1000),
                ),
              ),
            }
          : undefined,
      },
    );
  }

  // A single GPU means the queue is strictly serial. Rather than let users wait
  // hours behind a silent backlog, reject early once the queue is deep.
  const queueDepth = await prisma.job.count({
    where: { status: { in: [JobStatus.QUEUED, JobStatus.UPLOADED] } },
  });
  if (queueDepth >= env().MAX_QUEUE_DEPTH) {
    return NextResponse.json(
      {
        error:
          "The render queue is full right now. Please try again in a few minutes.",
        queueDepth,
      },
      { status: 503 },
    );
  }

  // Verify the reference image, if any, belongs to this user.
  let referenceImageId: string | undefined;
  if (body.referenceImageId) {
    const image = await prisma.asset.findFirst({
      where: {
        id: body.referenceImageId,
        userId: user.id,
        kind: AssetKind.UPLOAD_IMAGE,
      },
    });
    if (!image) {
      return NextResponse.json(
        { error: "Reference image not found." },
        { status: 404 },
      );
    }
    if (!body.consent) {
      return NextResponse.json(
        { error: "Confirm you have the right to use this image." },
        { status: 400 },
      );
    }
    referenceImageId = image.id;
  }

  const job = await prisma.job.create({
    data: {
      userId: user.id,
      status: JobStatus.UPLOADED,
      model: body.model,
      prompt: body.prompt,
      negativePrompt,
      seed: body.seed,
      durationSeconds: duration,
      aspectRatio: body.aspectRatio,
      resolution: body.resolution,
      referenceImageId,
      creditsReserved: cost,
      submittedIp: referenceImageId ? ip : undefined,
      consentedAt: referenceImageId ? new Date() : undefined,
      events: {
        create: { toStatus: JobStatus.UPLOADED, message: "Job created" },
      },
    },
  });

  try {
    await reserveCredits(user.id, job.id, cost);
  } catch (err) {
    await prisma.job.update({
      where: { id: job.id },
      data: {
        status: JobStatus.FAILED,
        errorKind: "PERMANENT",
        errorMessage:
          err instanceof InsufficientCreditsError
            ? err.message
            : "Could not reserve credits",
        creditsReserved: 0,
      },
    });

    if (err instanceof InsufficientCreditsError) {
      return NextResponse.json(
        {
          error: `Not enough credits. This job costs ${err.required}, you have ${err.available}.`,
          required: err.required,
          available: err.available,
        },
        { status: 402 },
      );
    }
    throw err;
  }

  await prisma.job.update({
    where: { id: job.id },
    data: {
      status: JobStatus.QUEUED,
      events: {
        create: {
          fromStatus: JobStatus.UPLOADED,
          toStatus: JobStatus.QUEUED,
          message: `Reserved ${cost} credits`,
        },
      },
    },
  });

  try {
    await enqueueJob(job.id);
  } catch (err) {
    if (err instanceof WorkerUnavailableError) {
      // The job row stays QUEUED. The worker's reaper picks up orphaned QUEUED
      // rows on its next sweep, so a worker restart recovers this without the
      // user resubmitting - but refund now and tell them plainly if it never
      // comes back is handled by the reaper's timeout, not here.
      await prisma.jobEvent.create({
        data: {
          jobId: job.id,
          toStatus: JobStatus.QUEUED,
          message: `Enqueue failed, awaiting worker recovery: ${err.message}`,
        },
      });

      return NextResponse.json(
        {
          jobId: job.id,
          warning:
            "Render service is starting up. Your job is queued and will begin shortly.",
        },
        { status: 202 },
      );
    }

    await refundCredits(job.id, "enqueue failed");
    throw err;
  }

  return NextResponse.json({ jobId: job.id }, { status: 201 });
}

export async function GET() {
  const user = await currentUser();

  const jobs = await prisma.job.findMany({
    where: { userId: user.id },
    orderBy: { createdAt: "desc" },
    take: 50,
    select: {
      id: true,
      status: true,
      model: true,
      prompt: true,
      createdAt: true,
      completedAt: true,
      errorMessage: true,
      thumbnailAsset: { select: { storageKey: true } },
    },
  });

  return NextResponse.json({ jobs });
}
