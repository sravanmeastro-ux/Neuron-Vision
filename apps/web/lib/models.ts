import { AspectRatio, ModelKind, Resolution } from "@prisma/client";

/**
 * Model catalog.
 *
 * One engine today, but kept as a keyed catalog rather than inlined constants
 * so adding a second is a data change plus a worker backend, not a refactor of
 * every call site.
 *
 * Runtimes here are projections, not measurements. The derivation, and the
 * earlier measurements they are extrapolated from, are in docs/spike-findings.md.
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
  // ANT-1 is the public name. `kind` stays WAN22 for job records and the
  // worker backend; do not surface the upstream checkpoint names in UI copy.
  WAN22: {
    kind: "WAN22",
    name: "ANT-1",
    tagline: "Video generation",
    description:
      "Our video engine, running locally on our own GPUs. Describe a shot and it generates from scratch, or attach an image to set the opening frame.",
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
    // Measured order of magnitude on the 24GB laptop with Lightning, a warm
    // resident T2V checkpoint, fused attention, and compile: a 5s clip is a
    // few minutes, not fifteen. Still rounded up so an ETA that is early is
    // the failure mode, not one that looks like a stall.
    estimatedRuntimeSeconds: 240,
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
  { value: "SD", label: "480p", hint: "Fastest on 24GB (~4 min warm)" },
  { value: "HD", label: "720p", hint: "Native quality, a bit slower" },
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
