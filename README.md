# NeuronVision

A prompt-first video generator, self-hosted on your own GPU. Describe a shot
and generate with **ANT-1** — open weights, running locally. Attach an image
to set the opening frame if you want one; it's optional, not required.

> **ANT-1 is the product name for Wan 2.2 A14B.** The rebrand is display strings
> only — the `WAN22` model kind, the `wan22` backend, the `WAN_*` settings and
> every job record still say Wan 2.2, so a rendered asset can always be traced
> to the weights that produced it. The rest of this document uses the internal
> name. Attribution is in [NOTICE](NOTICE).

```
Next.js web app  ──enqueue──▶  Redis + RQ  ──▶  Python GPU worker
   │                                                   │
   ├─ Postgres (Prisma)  jobs, assets, credits         ├─ Wan 2.2      generation
   ├─ S3/R2              uploads + outputs             └─ ffmpeg       post-process
   └─ Stripe (Phase 2)   billing
```

Two services, because GPU inference has to fail and restart independently of
the web tier. Postgres is the source of truth for what should run; Redis is
just the hand-off.

Wan 2.2 runs **in-process through diffusers** — no ComfyUI, no vendored model
repo, no subprocess. That is what lets the worker hold the model resident
between jobs and evict it deliberately; a subprocess would reload ~32GB of
weights on every render.

## Pipeline

```
QUEUED → GENERATING → POST_PROCESSING → DONE
```

1. **Screen** — the prompt is checked before anything is downloaded, and an
   attached image is classified on the CPU before the GPU lock is taken. A
   refusal costs no GPU time. See [Content policy](#content-policy).
2. **Generate** — the prompt goes to Wan 2.2. With an attached image, it
   conditions image-to-video on that image's first frame; without one, it
   generates text-to-video from scratch.
3. **Post-process** — transcode to a browser-playable MP4, thumbnail, upload.

Credits are reserved at submission and settled exactly once — refunded on
permanent failure or after retries are exhausted, guarded by `credits_settled`
so the worker and the reaper cannot both refund the same job.

## What Wan 2.2 does and does not do

The TI2V-5B checkpoint is a unified text+image-to-video model. An attached
image conditions the **first frame only** — the prompt drives everything after
it, not the image's own motion (there isn't any; it's a still). Without an
image, the model invents the opening frame itself from the prompt.

| | |
|---|---|
| Variant | 5B TI2V (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`) |
| Weights | ~32 GB |
| Length | 2–5s at 24fps, snapped to 4n+1 frames |
| Resolution | 480p or 720p short edge, aspect ratio chosen per job |
| Audio | none |

## Status

Running locally on a 24GB RTX PRO 5000 Blackwell. Postgres, Redis, MinIO, the
web app, the worker API, and the RQ consumer all come up, and a job submitted
through the API flows through the real state machine.

**The full pipeline works.** A job submitted through the API completed the
whole chain — upload → presign → object storage → Wan 2.2 → transcode →
thumbnail → presigned download.

Last verified end to end on **2026-08-13**: a 2s 480p job submitted through
`POST /api/jobs` ran `QUEUED → GENERATING → POST_PROCESSING → DONE` in 7m 24s,
settled its 10 credits exactly once, and produced a playable 832×480 h264 clip
plus thumbnail, both fetched back through presigned URLs.

| Stage | State |
|---|---|
| Upload → presign → object storage | working |
| Credits reserve / settle / refund | working, verified against Postgres |
| Crash recovery (reaper) | working, verified live |
| Wan 2.2 generation | working, **290s** for 2s at 40 steps |

### Measured on a 24GB RTX PRO 5000 Blackwell

| | 2s (49 frames) | 5s (121 frames) |
|---|---|---|
| Diffusion, 40 steps | ~290s | ~840s |
| Per step | ~7.3s | ~21s |
| End to end | ~6 min | ~15-17 min |

Peak VRAM ~21.7 GB of 23 GB usable, with per-component CPU offload and tiled
VAE decoding. **Local generation is slow**, and the queue is serial on one GPU
— a second queued 5s job means that user waits half an hour. Lowering
`WAN_INFERENCE_STEPS` is the main lever.

> **These are throttled numbers.** Under sustained load the laptop GPU reaches
> 89°C and the driver drops the SM clock to ~532 MHz of 3090 MHz — a sixth of
> its capability — with `sw_thermal_slowdown` active. Step time visibly climbs
> as a render proceeds. Cooling and the machine's power profile are worth more
> here than any code optimisation.

Findings — including a silent CPU fallback that cost 113x, a Hub revalidation
stall that cost 15 minutes per load, and the FaceFusion installer trap — are in
[docs/spike-findings.md](docs/spike-findings.md).

## Local setup

Needs Docker, Node 20+, and Python 3.12 (**not** 3.13+ — the ML stack lags on
new interpreters).

```bash
# infrastructure: postgres, redis, minio
npm run infra:up

# web app
cd apps/web
cp .env.example .env     # .env, not .env.local — the Prisma CLI only reads .env
npm install
npm run db:push
npm run dev              # http://localhost:3000
```

The web app runs standalone: the landing page, upload flow, and gallery all
work without a GPU. Submitting a job queues it and it stays QUEUED until a
worker connects.

```bash
# GPU worker — see apps/worker/README.md, the setup has real traps in it
cd apps/worker
cp .env.example .env
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -e ".[gpu]"

.venv/Scripts/python -m worker.warmup    # pre-download weights, once
.venv/Scripts/python -m uvicorn worker.main:app --port 8000   # API + reaper
.venv/Scripts/python -m worker.consumer                       # the GPU consumer
```

Both worker processes must run; the API alone accepts jobs nothing will execute.
Use `worker.consumer`, not `rq worker` — RQ's default worker forks per job and
Windows has no `fork()`.

Run the consumer under a process supervisor (systemd, or Docker
`restart: unless-stopped`). It is expected to die occasionally — CUDA OOM kills
the process — and the reaper only cleans up after jobs if something restarts it.

**Concurrency is one, deliberately.** One GPU means a second worker would only
produce two renders fighting over the same VRAM.

### VRAM profiles

Set `WAN_VRAM_PROFILE`:

| Profile | For | What it does |
|---|---|---|
| `consumer` | 24–32GB | sequential CPU offload + block-level group offload |
| `workstation` | 80GB | `enable_model_cpu_offload()` |
| `full` | ample | no offload, straight to the device |

`workstation` is the default, chosen from measurement: it peaked at 21.7 GB of
23 GB usable on a 24GB card. `full` additionally keeps the UMT5 text encoder
resident and does **not** fit, despite the model being "only" 5B.

Weights download through the HF cache into `MODELS_DIR`; budget ~35GB of fast
local disk (roughly double on Windows without Developer Mode, since the cache
copies rather than symlinks).

## Layout

```
apps/web/                 Next.js — UI, API, auth, billing
  app/dashboard/          create · job status · gallery
  app/api/                jobs · presign · cancel
  components/three/       React Three Fiber hero scene
  lib/                    db · storage · credits · workerClient · models
  prisma/schema.prisma    source of truth for both services

apps/worker/              Python — the GPU pipeline
  worker/pipeline.py      the orchestrator; start reading here
  worker/gpu.py           LRU-of-1 VRAM residency + lock
  worker/state.py         job state machine
  worker/reaper.py        recovers jobs orphaned by a worker crash
  worker/consumer.py      RQ entry point (SimpleWorker on Windows)
  worker/backends/        Wan 2.2, behind a Protocol so a second engine is additive
  worker/stages/          moderation · postprocess

docs/spike-findings.md    measured performance and setup traps
```

`prisma/schema.prisma` and `worker/db.py` describe the same tables in two
languages. Changing one without the other breaks the worker at runtime, not at
build time — `tests/test_db_integration.py` is the guard against that.

## Content policy

Most jobs are pure text-to-video and carry no likeness at all. When a user
attaches an image, this is not optional polish.

Shipped:

| Layer | What it does |
|---|---|
| Likeness-rights consent gate | Shown only when an image is attached |
| Per-job audit log | User, IP, timestamp, for image-conditioned jobs only |
| Prompt screening | Refuses prompts where minor-referring and sexual terms co-occur |
| Image screening | NSFW classifier over any attached image, on CPU, ahead of the GPU stage |

Both screens live in `worker/stages/moderation.py` and reject **permanently** —
the job fails immediately and refunds rather than retrying a verdict that
cannot change. They run worker-side only, deliberately: a copy of the term list
in the web app would be a second source of truth, and the one that drifts is
always the one that matters.

> **The image screen is not CSAM detection**, and must not be described as
> such anywhere. Detecting known child sexual abuse material is perceptual-hash
> matching against a maintained corpus — PhotoDNA, or Thorn's Safer — obtainable
> only under agreement, and in the US it comes attached to a mandatory NCMEC
> reporting obligation (18 U.S.C. 2258A) that this repo does not discharge. A
> classifier has never seen that corpus and returns a probability, not a match.
> What ships here buys deterrence and an audit trail.

**Still blocking a public launch:** the hash-matching service and its reporting
path, output watermarking, an admin review queue, and a jurisdiction-specific
legal review — several jurisdictions now have deepfake and likeness statutes
that apply to image-conditioned generation.

## Roadmap

- **Phase 0** — spike: validate Wan 2.2 runs on the box *(done)*
- **Phase 1** — core pipeline end to end, single user, no billing *(done,
  verified 2026-08-13)*
- **Phase 2** — moderation gate ← *here*, then Clerk auth and Stripe credits
- **Phase 3** — priority queue by tier, watermarking, observability, load testing
