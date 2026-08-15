"use client";

import { useRef, useState } from "react";
import { useRouter } from "next/navigation";
import type { AspectRatio, ModelKind, Resolution } from "@prisma/client";
import { Button } from "./ui/Button";
import {
  cn,
  formatDuration,
  formatDurationInput,
  parseDurationInput,
} from "@/lib/utils";
import {
  ASPECT_RATIOS,
  clampDuration,
  creditCostFor,
  estimatedRuntimeFor,
  RESOLUTIONS,
  type ModelSpec,
} from "@/lib/models";

export interface JobPreset {
  model: ModelKind;
  prompt: string;
  negativePrompt: string | null;
  seed: number | null;
  durationSeconds: number;
  aspectRatio: AspectRatio;
  resolution: Resolution;
}

interface PendingImage {
  assetId: string;
  previewUrl: string;
}

export function CreateJobForm({
  models,
  creditBalance,
  maxDurationSeconds,
  preset,
}: {
  models: ModelSpec[];
  creditBalance: number;
  /** Plan ceiling: 30s on Starter/Creator, 1hr on Studio. */
  maxDurationSeconds: number;
  /** Populated by "generate again" from the gallery. */
  preset?: JobPreset;
}) {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [prompt, setPrompt] = useState(preset?.prompt ?? "");
  const [negativePrompt, setNegativePrompt] = useState(
    preset?.negativePrompt ?? "",
  );
  const [model, setModel] = useState<ModelKind>(preset?.model ?? models[0].kind);
  const [requestedDuration, setRequestedDuration] = useState(() => {
    const start = preset?.durationSeconds ?? 5;
    return Math.min(start, maxDurationSeconds);
  });
  const [durationText, setDurationText] = useState(() =>
    formatDurationInput(
      Math.min(preset?.durationSeconds ?? 5, maxDurationSeconds),
    ),
  );
  const [durationHint, setDurationHint] = useState<string | null>(null);
  const [aspectRatio, setAspectRatio] = useState<AspectRatio>(
    preset?.aspectRatio ?? "LANDSCAPE",
  );
  const [resolution, setResolution] = useState<Resolution>(
    preset?.resolution ?? "HD",
  );
  const [seed, setSeed] = useState<string>(
    preset?.seed != null ? String(preset.seed) : "",
  );
  const [showAdvanced, setShowAdvanced] = useState(
    Boolean(preset?.seed != null || preset?.negativePrompt),
  );
  const [consent, setConsent] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [image, setImage] = useState<PendingImage | null>(null);
  const [imageUploading, setImageUploading] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);

  const selected = models.find((m) => m.kind === model)!;
  const multiModel = models.length > 1;

  const durationMax = Math.min(
    selected.maxDurationSeconds,
    maxDurationSeconds,
  );

  // Each model has its own length range; the plan may be stricter. Clamping
  // during render rather than in an effect avoids a second render pass, and
  // means the cost shown below is never briefly computed from an out-of-range
  // duration.
  const duration = Math.min(
    clampDuration(model, requestedDuration),
    durationMax,
  );

  function commitDuration() {
    const parsed = parseDurationInput(durationText);
    if (parsed == null) {
      setDurationText(formatDurationInput(duration));
      setDurationHint("Use a length like 4s, 3m, or 1hr.");
      return;
    }
    const min = selected.minDurationSeconds;
    let next = parsed;
    let hint: string | null = null;
    if (next > durationMax) {
      next = durationMax;
      hint = `Your plan allows up to ${formatDurationInput(durationMax)}.`;
    } else if (next < min) {
      next = min;
      hint = `Minimum length is ${formatDurationInput(min)}.`;
    }
    setRequestedDuration(next);
    setDurationText(formatDurationInput(next));
    setDurationHint(hint);
  }
  const cost = creditCostFor(model, duration);
  const affordable = creditBalance >= cost;
  const ready =
    prompt.trim().length >= 3 &&
    affordable &&
    (!image || consent) &&
    !imageUploading;

  async function uploadImage(file: File) {
    setImageError(null);
    setImageUploading(true);
    try {
      const presignRes = await fetch("/api/uploads/presign", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          kind: "image",
          filename: file.name,
          contentType: file.type,
          sizeBytes: file.size,
        }),
      });
      if (!presignRes.ok) {
        const body = await presignRes.json().catch(() => ({}));
        throw new Error(body.error ?? "Could not start upload");
      }
      const { assetId, uploadUrl } = await presignRes.json();

      const putRes = await fetch(uploadUrl, {
        method: "PUT",
        headers: { "content-type": file.type },
        body: file,
      });
      if (!putRes.ok) throw new Error("Upload failed");

      setImage({ assetId, previewUrl: URL.createObjectURL(file) });
    } catch (err) {
      setImageError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setImageUploading(false);
    }
  }

  function clearImage() {
    if (image) URL.revokeObjectURL(image.previewUrl);
    setImage(null);
    setConsent(false);
    setImageError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  async function submit() {
    if (!ready || submitting) return;
    const parsed = parseDurationInput(durationText);
    const min = selected.minDurationSeconds;
    let next = parsed ?? duration;
    if (parsed == null) {
      setDurationHint("Use a length like 4s, 3m, or 1hr.");
      setDurationText(formatDurationInput(duration));
      return;
    }
    if (next > durationMax || next < min) {
      commitDuration();
      return;
    }
    next = Math.min(clampDuration(model, next), durationMax);
    setRequestedDuration(next);
    setDurationText(formatDurationInput(next));

    setSubmitting(true);
    setError(null);

    try {
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model,
          prompt: prompt.trim(),
          negativePrompt: selected.supportsNegativePrompt
            ? negativePrompt.trim() || undefined
            : undefined,
          seed: seed.trim() ? Number(seed.trim()) : undefined,
          durationSeconds: next,
          aspectRatio,
          resolution,
          referenceImageId: image?.assetId,
          consent: image ? true : undefined,
        }),
      });

      const body = await res.json().catch(() => ({}));
      if (!res.ok && res.status !== 202) {
        throw new Error(body.error ?? "Could not start the job");
      }

      router.push(`/dashboard/jobs/${body.jobId}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
      setSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl">
      <div className="glass rounded-3xl p-2">
        <textarea
          id="prompt"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={3}
          maxLength={2000}
          placeholder="Describe a video… a lone lighthouse at dusk, waves crashing, cinematic slow pan"
          className="w-full resize-none rounded-2xl bg-transparent px-5 py-4 text-lg placeholder:text-[#4a5164] focus:outline-none"
        />

        {image && (
          <div className="mx-3 mb-2 flex items-center gap-3 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-2">
            {/* Object URL of a local file - next/image can't optimize a blob. */}
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={image.previewUrl}
              alt=""
              className="h-12 w-12 shrink-0 rounded-lg object-cover"
            />
            <span className="min-w-0 flex-1 truncate text-xs text-[var(--muted)]">
              Sets the opening frame
            </span>
            <button
              type="button"
              onClick={clearImage}
              className="shrink-0 rounded-lg px-2 py-1 text-xs text-[var(--muted)] transition-colors hover:bg-white/5 hover:text-[var(--foreground)]"
            >
              Remove
            </button>
          </div>
        )}

        <div className="flex items-center justify-between gap-2 px-3 pb-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={imageUploading}
              title="Add an image to set the opening frame"
              className="flex h-9 items-center gap-1.5 rounded-full border border-[var(--border-bright)] px-3 text-xs text-[var(--muted)] transition-colors hover:border-cyan-400/50 hover:text-[var(--foreground)] disabled:opacity-50"
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                aria-hidden
              >
                <rect x="3" y="3" width="18" height="18" rx="3" />
                <circle cx="9" cy="9" r="1.5" fill="currentColor" stroke="none" />
                <path d="M21 15l-5-5-9 9" />
              </svg>
              {imageUploading
                ? "Uploading…"
                : image
                  ? "Replace image"
                  : "Add image"}
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void uploadImage(file);
              }}
            />
            <span className="font-mono text-[11px] text-[var(--muted)]">
              {prompt.length}/2000
            </span>
          </div>

          <Button
            onClick={submit}
            disabled={!ready || submitting}
            size="md"
            className="px-6"
          >
            {submitting ? "Starting…" : "Generate"}
          </Button>
        </div>

        {imageError && (
          <p className="px-3 pb-3 text-xs text-red-400">{imageError}</p>
        )}
      </div>

      {image && (
        <label className="mt-3 flex cursor-pointer gap-3 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3 text-xs">
          <input
            type="checkbox"
            checked={consent}
            onChange={(e) => setConsent(e.target.checked)}
            className="mt-0.5 h-4 w-4 shrink-0 accent-cyan-400"
          />
          <span className="leading-relaxed text-[var(--muted)]">
            I have the right to use this image, and I will not use the result
            to impersonate, harass, or deceive.
          </span>
        </label>
      )}

      <div className="mt-6 flex flex-wrap items-center gap-2">
        {multiModel &&
          models.map((m) => {
            const active = m.kind === model;
            return (
              <button
                key={m.kind}
                type="button"
                onClick={() => setModel(m.kind)}
                aria-pressed={active}
                className={cn(
                  "flex h-9 items-center rounded-full border px-3 text-xs font-medium transition-colors",
                  active
                    ? "border-cyan-400 text-[var(--foreground)]"
                    : "border-[var(--border-bright)] text-[var(--muted)] hover:text-[var(--foreground)]",
                )}
              >
                {m.name}
              </button>
            );
          })}

        <div className="flex h-9 items-center gap-1 rounded-full border border-[var(--border-bright)] bg-[var(--surface)] p-1">
          {ASPECT_RATIOS.map((ar) => {
            const active = ar.value === aspectRatio;
            return (
              <button
                key={ar.value}
                type="button"
                onClick={() => setAspectRatio(ar.value)}
                aria-label={`${ar.label} ${ar.ratio}`}
                aria-pressed={active}
                title={ar.label}
                className={cn(
                  "flex h-7 items-center gap-1.5 rounded-full px-2.5 font-mono text-[11px] transition-colors",
                  active
                    ? "bg-[var(--surface-raised)] text-[var(--foreground)]"
                    : "text-[var(--muted)] hover:text-[var(--foreground)]",
                )}
              >
                <span
                  aria-hidden
                  className={cn(
                    "rounded-[2px] border",
                    active ? "border-cyan-400" : "border-current",
                  )}
                  style={
                    ar.value === "PORTRAIT"
                      ? { width: "10px", height: "16px" }
                      : ar.value === "SQUARE"
                        ? { width: "12px", height: "12px" }
                        : { width: "16px", height: "9px" }
                  }
                />
                {ar.ratio}
              </button>
            );
          })}
        </div>

        <div className="flex h-9 items-center gap-1 rounded-full border border-[var(--border-bright)] bg-[var(--surface)] p-1">
          {RESOLUTIONS.map((r) => {
            const active = r.value === resolution;
            return (
              <button
                key={r.value}
                type="button"
                onClick={() => setResolution(r.value)}
                aria-pressed={active}
                title={r.hint}
                className={cn(
                  "flex h-7 items-center rounded-full px-2.5 font-mono text-[11px] transition-colors",
                  active
                    ? "bg-[var(--surface-raised)] text-[var(--foreground)]"
                    : "text-[var(--muted)] hover:text-[var(--foreground)]",
                )}
              >
                {r.label}
              </button>
            );
          })}
        </div>

        <div className="flex h-9 items-center gap-2 rounded-full border border-[var(--border-bright)] bg-[var(--surface)] px-3">
          <label
            htmlFor="clip-length"
            className="font-mono text-[11px] text-[var(--muted)]"
          >
            Length
          </label>
          <input
            id="clip-length"
            type="text"
            inputMode="text"
            spellCheck={false}
            value={durationText}
            onChange={(e) => {
              setDurationText(e.target.value);
              setDurationHint(null);
            }}
            onBlur={commitDuration}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                commitDuration();
              }
            }}
            placeholder="5s"
            title={`Up to ${formatDurationInput(durationMax)} on your plan. Examples: 4s, 3m, 1hr.`}
            aria-label="Clip length. Type 4s, 3m, or 1hr."
            className="w-14 bg-transparent font-mono text-[11px] text-[var(--foreground)] placeholder:text-[#4a5164] focus:outline-none"
          />
        </div>

        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          className="flex h-9 items-center rounded-full border border-[var(--border-bright)] px-3 text-xs text-[var(--muted)] transition-colors hover:text-[var(--foreground)]"
        >
          {showAdvanced ? "Hide advanced" : "Advanced"}
        </button>
      </div>

      {durationHint && (
        <p className="mt-2 text-xs text-[var(--muted)]">{durationHint}</p>
      )}

      {showAdvanced && (
        <div className="mt-4 space-y-5 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
          {selected.supportsNegativePrompt ? (
            <div>
              <label
                htmlFor="negative"
                className="text-xs font-medium text-[var(--muted)]"
              >
                Negative prompt
              </label>
              <textarea
                id="negative"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                rows={2}
                maxLength={2000}
                placeholder="blurry, distorted, extra limbs"
                className="mt-2 w-full resize-none rounded-lg border border-[var(--border-bright)] bg-[var(--background)] px-3 py-2 text-sm placeholder:text-[#4a5164] focus:border-cyan-400/60 focus:outline-none"
              />
            </div>
          ) : (
            <p className="rounded-lg bg-[var(--background)] p-3 text-xs leading-relaxed text-[var(--muted)]">
              {selected.name} has no negative prompt — its guidance is baked
              into the model weights.
            </p>
          )}

          <div>
            <label
              htmlFor="seed"
              className="text-xs font-medium text-[var(--muted)]"
            >
              Seed
            </label>
            <div className="mt-2 flex gap-2">
              <input
                id="seed"
                value={seed}
                onChange={(e) =>
                  setSeed(e.target.value.replace(/[^0-9]/g, "").slice(0, 10))
                }
                inputMode="numeric"
                placeholder="random"
                className="h-9 flex-1 rounded-lg border border-[var(--border-bright)] bg-[var(--background)] px-3 font-mono text-sm placeholder:text-[#4a5164] focus:border-cyan-400/60 focus:outline-none"
              />
              <button
                type="button"
                onClick={() =>
                  setSeed(String(Math.floor(Math.random() * 2 ** 31)))
                }
                className="h-9 rounded-lg border border-[var(--border-bright)] px-3 text-xs text-[var(--muted)] transition-colors hover:text-[var(--foreground)]"
              >
                Randomize
              </button>
              {seed && (
                <button
                  type="button"
                  onClick={() => setSeed("")}
                  className="h-9 rounded-lg px-3 text-xs text-[var(--muted)] transition-colors hover:text-[var(--foreground)]"
                >
                  Clear
                </button>
              )}
            </div>
            <p className="mt-2 text-xs text-[var(--muted)]">
              Reuse a seed with the same inputs to reproduce a shot exactly.
            </p>
          </div>
        </div>
      )}

      <div className="mt-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[var(--border)] bg-[var(--surface)] px-5 py-4 text-sm">
        <div className="flex items-center gap-5">
          <div>
            <div className="text-[11px] text-[var(--muted)]">Cost</div>
            <div className="font-mono">{cost} credits</div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--muted)]">Balance after</div>
            <div className={cn("font-mono", !affordable && "text-red-400")}>
              {creditBalance - cost}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--muted)]">Est. render</div>
            <div className="font-mono text-xs">
              ~{formatDuration(estimatedRuntimeFor(model, duration, resolution))}
            </div>
          </div>
        </div>

        {!affordable && (
          <p className="text-xs text-red-400">
            Not enough credits — this job costs {cost}.
          </p>
        )}
      </div>

      {error && (
        <p className="mt-4 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
          {error}
        </p>
      )}
    </div>
  );
}
