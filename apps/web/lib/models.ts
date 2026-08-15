import { AspectRatio, ModelKind, Resolution } from "@prisma/client";

/**
 * Model catalog.
 *
 * One engine today, but kept as a keyed catalog rather than inlined constants
 * so adding a second is a data change plus a worker backend, not a refactor of
 * every call site.
 *
 * Runtimes here are projections, not measurements - no A14B render has been
 * timed on this box yet. The derivation, and the earlier measurements it is
 * extrapolated from, are in docs/spike-findings.md.
 */
export interface ModelSpec {
  kind: ModelKind;
  name: string;
  tagline: string;
  description: string;
  /** Credits for a clip at `minDurationSeconds`. Longer clips scale this. */
  creditCost: number;
  minDurationSeconds: number;
  maxDurationSeconds: number;
  /** Longest the model renders in a single pass. Longer videos are built from
   *  this many seconds at a time. */
  segmentDurationSeconds: number;
  defaultDurationSeconds: number;
  maxResolution: string;
  supportsAudio: boolean;
  /** True when a reference image can seed the first frame, in addition to text. */
  supportsImageInput: boolean;
  supportsNegativePrompt: boolean;
  /** Rough wall-clock estimate for a default-length clip, for queue ETAs. */
  estimatedRuntimeSeconds: number;
  accent: string;
}

export const MODELS: Record<ModelKind, ModelSpec> = {
  // ANT-1 is the product name for the engine the worker knows as Wan 2.2 A14B.
  // Only the display strings are branded - `kind`, the Prisma enum, the queue
  // payloads and the worker backend all still say WAN22, so a job in the
  // database can still be traced to the weights that produced it. Attribution
  // for the upstream weights lives in NOTICE and docs/spike-findings.md.
  WAN22: {
    kind: "WAN22",
    name: "ANT-1",
    tagline: "Open-weight video generation",
    description:
      "Our 27B mixture-of-experts video engine, running locally on our own GPUs. Describe a shot and it generates from scratch, or attach an image to set the opening frame.",
    creditCost: 10,
    minDurationSeconds: 2,
    // What the engine can deliver in one pass, and the unit long videos are
    // built from. Not the longest video the product sells - see
    // `maxDurationForTier` and CHUNK_SECONDS in the worker.
    segmentDurationSeconds: 5,
    // The longest a paying plan may request. Delivered as ceil(n / 5) chunks,
    // each conditioned on the tail of the one before it, so the cost and the
    // wall clock both scale linearly with length: an hour is 720 renders.
    maxDurationSeconds: 3600,
    defaultDurationSeconds: 5,
    // Delivered resolution. The model renders at its native 720p and the
    // transcode that already runs upscales to 1080p - generating above 720p is
    // outside what the underlying weights were trained for.
    maxResolution: "1080p",
    supportsAudio: false,
    supportsImageInput: true,
    supportsNegativePrompt: true,
    // PROJECTED, not measured - replace once a real A14B render has been timed.
    //
    // Timing it is currently blocked on hardware rather than on code: the box's
    // GPU thermally throttles to a few hundred MHz of its 3090 MHz clock within
    // a second of load, so a render timed there measures the cooling and not the
    // model. See docs/spike-findings.md section 4.
    //
    // A14B runs 40 steps with guidance, which is 80 transformer passes. Step
    // distillation would cut that to 4, but it produces a different video and
    // is therefore off; see WAN_LIGHTNING. What is left - fp8 weights, a fused
    // attention kernel and transformer caching - is worth perhaps 3-4x against
    // an unoptimised ~50 minutes.
    //
    // Deliberately rounded up. An ETA that is early costs a user nothing; one
    // that is late looks like a stall.
    estimatedRuntimeSeconds: 960,
    accent: "#22d3ee",
  },
};

export const MODEL_LIST: ModelSpec[] = Object.values(MODELS);

export const DEFAULT_MODEL: ModelKind = "WAN22";

export function modelSpec(kind: ModelKind): ModelSpec {
  return MODELS[kind];
}

export interface AspectRatioSpec {
  value: AspectRatio;
  label: string;
  ratio: string;
}

export const ASPECT_RATIOS: AspectRatioSpec[] = [
  { value: "LANDSCAPE", label: "Landscape", ratio: "16:9" },
  { value: "PORTRAIT", label: "Portrait", ratio: "9:16" },
  { value: "SQUARE", label: "Square", ratio: "1:1" },
];

export interface ResolutionSpec {
  value: Resolution;
  label: string;
  hint: string;
}

export const RESOLUTIONS: ResolutionSpec[] = [
  { value: "SD", label: "480p", hint: "Faster render" },
  { value: "HD", label: "720p", hint: "Native quality" },
];

/**
 * PROJECTED, not measured - unlike `estimatedRuntimeSeconds`, this has no
 * timed run behind it either way.
 *
 * The one real A/B (docs/spike-findings.md, "Resolution is not the lever;
 * steps are") found 480p render *slower* than 720p on the dev box, because it
 * was thermal-throttled: a smaller frame just gets less done per clock before
 * the card throttles, so wall-clock time tracked cooling, not pixel count.
 * That box is not representative hardware (see the throttling note in
 * memory), so this factor assumes the textbook case instead - transformer
 * compute roughly tracking token count, which tracks pixel count - scaled off
 * the short-edge px ratio the worker actually renders at
 * (`SHORT_EDGE_PX` in apps/worker/worker/backends/wan22.py: 480 vs 704).
 * Replace with a measured factor once a pinned-clock A/B exists.
 */
const RESOLUTION_RUNTIME_FACTOR: Record<Resolution, number> = {
  SD: 0.6,
  HD: 1,
};

/**
 * Credits scale with clip length, since GPU time does. Priced off the model's
 * shortest clip so the advertised `creditCost` is what a minimum job costs.
 */
export function creditCostFor(
  kind: ModelKind,
  durationSeconds: number,
): number {
  const spec = modelSpec(kind);
  const clamped = clampDuration(kind, durationSeconds);
  return Math.max(
    spec.creditCost,
    Math.ceil((spec.creditCost * clamped) / spec.minDurationSeconds),
  );
}

export function clampDuration(
  kind: ModelKind,
  durationSeconds: number,
): number {
  const spec = modelSpec(kind);
  if (!Number.isFinite(durationSeconds)) return spec.defaultDurationSeconds;
  return Math.min(
    spec.maxDurationSeconds,
    Math.max(spec.minDurationSeconds, Math.round(durationSeconds)),
  );
}

/** Scales the ETA with length and resolution so a 5s 720p job doesn't quote a 2s 480p job's wait. */
export function estimatedRuntimeFor(
  kind: ModelKind,
  durationSeconds: number,
  resolution: Resolution,
): number {
  const spec = modelSpec(kind);
  const clamped = clampDuration(kind, durationSeconds);
  return Math.round(
    (spec.estimatedRuntimeSeconds * clamped * RESOLUTION_RUNTIME_FACTOR[resolution]) /
      spec.defaultDurationSeconds,
  );
}
