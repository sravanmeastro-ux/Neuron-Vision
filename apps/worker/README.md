# NeuronVision GPU Worker

The Python service that owns the GPU. Consumes jobs from Redis, runs the
generate → post-process pipeline, and writes status back to Postgres.

## Two processes

```bash
# 1. API: accepts jobs from the web app, reports health, runs the reaper thread
.venv/Scripts/python -m uvicorn worker.main:app --host 0.0.0.0 --port 8000

# 2. Consumer: the process that actually touches the GPU. Concurrency 1.
.venv/Scripts/python -m worker.consumer
```

Both must run. The API alone accepts jobs that nothing will ever execute.

**Use `worker.consumer`, not `rq worker`.** RQ's default worker forks a child
per job and Windows has no `fork()`; the consumer selects `SimpleWorker` there
instead. It also skips RQ's `with_scheduler`, whose multiprocessing spawn
cannot pickle the Redis connection's thread lock on Windows — the reaper
promotes due retries instead (`reaper.promote_scheduled_jobs`).

One consequence of `SimpleWorker`: jobs run *inside* the consumer process, so a
CUDA crash takes the whole consumer down rather than one job. A supervisor that
restarts it is not optional. The reaper then fails and refunds whatever was in
flight.

## Setup

Python **3.12**. Not 3.13+: torch and diffusers lag on new interpreters, and
this is the first thing that will waste an afternoon.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -e ".[gpu]"   # omit [gpu] without CUDA
cp .env.example .env
```

`ffmpeg` and `ffprobe` must be on PATH.

### PyTorch must match your GPU's compute capability

Check it first — the default PyTorch wheel does not cover the newest cards:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

Blackwell reports **12.0** (`sm_120`) and needs the cu128 wheels:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Verify `sm_120` is in the arch list, not just that CUDA is "available" — a
mismatched build reports available and then fails at the first kernel launch:

```bash
python -c "import torch; print(torch.cuda.get_arch_list())"
```

The diffusers build is pinned to git main rather than a release, so recent
model support is available:

```bash
pip install git+https://github.com/huggingface/diffusers.git
```

### Pre-download the weights

```bash
.venv/Scripts/python -m worker.warmup
```

Otherwise the first job downloads tens of GB *inside* the generation stage,
where it counts against `GENERATION_TIMEOUT_SECONDS` and the reaper's stuck-job
threshold — failing a job for reasons unrelated to the request.

Run only one download at a time. Two processes pulling the same repo deadlock
on huggingface_hub's file locks: downloads sit at 0 MB/s with `.incomplete`
files and stale `.lock` files and never recover.

Renders then load **offline** (`HF_OFFLINE=true`, the default). Without it
`from_pretrained` revalidates every file against the Hub first, and on a flaky
connection that stalls indefinitely with the GPU idle — 15+ minutes instead of
~10 seconds, with nothing in the logs to explain it.

`HF_HUB_OFFLINE` and `HF_HOME` are both read by `huggingface_hub` at *its*
import time, so they are set in `worker/__init__.py`. Setting them any later
silently does nothing.

### Models

Wan 2.2 loads through diffusers and needs no cloned repo — weights
stream into the HF cache at `MODELS_DIR` on first use. Budget ~35GB of fast local disk
(roughly double on Windows without Developer Mode, since the HF cache copies
rather than symlinks).

| Model | Loaded as |
|---|---|
| Wan / FusionX | `WanPipeline` from `Wan-AI/Wan2.1-T2V-14B-Diffusers` plus the FusionX Phantom LoRA, or `WanImageToVideoPipeline` from `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` plus the same FusionX Phantom LoRA |

Nothing is vendored — both pipeline classes wrap the same checkpoint, loaded
straight through diffusers.

An attached image conditions **frame 0 only** - its own motion is never
transferred (it's a still), and the prompt drives everything after it. The UI
says so rather than implying otherwise.

## Reading order

1. `worker/pipeline.py` — the orchestrator. Everything else is called from here.
2. `worker/state.py` — the only place job status is written.
3. `worker/gpu.py` — LRU-of-1 residency and the process-wide GPU lock.
4. `worker/backends/base.py` — the seam that isolates model API churn.
5. `worker/stages/moderation.py` — the safety gate, and what it does not cover.

## Moderation

Two checks run ahead of the GPU, both raising `ModerationRejectedError`, which
is permanent — the job fails and refunds rather than retrying a verdict that
cannot change:

| Check | Cost | Runs on |
|---|---|---|
| Prompt terms | free, no model | every job |
| NSFW image classifier | ~80ms warm | jobs with an attached image |

The classifier is **deliberately on the CPU** (`device=-1`). The GPU is an
LRU-of-1, so loading a 350MB classifier onto the card would evict Wan 2.2 and
force a ~34s reload of ~32GB of weights on the very next line of the pipeline.
On CPU the check is free by comparison and the video model stays resident.

Its weights are pulled by `python -m worker.warmup moderation`. The render path
is offline, so an uncached classifier does not download on demand — it fails
every image-conditioned job at the gate.

Read the module docstring before relying on any of this. **It is not CSAM
detection**; that needs perceptual-hash matching against a maintained corpus
plus a reporting obligation, neither of which this repo implements.

Set `MODERATION_ENABLED=false` only for local work against content you own.

## VRAM

One card, LRU-of-1. Loading a model evicts the previous one; a process-wide
lock means only one stage touches the GPU at a time. Reloading tens of GB costs
real time — that is the deliberate price of never OOM-ing halfway through a
render someone paid for.

Because the model runs in-process, this policy actually does something. When
generation ran as a subprocess it was decorative.

Set `WAN_VRAM_PROFILE` in `.env`:

| Profile | For | What it does |
|---|---|---|
| `consumer` | 24–32GB | sequential CPU offload + block-level group offload (`use_stream=True`) |
| `workstation` | 80GB | `enable_model_cpu_offload()` |
| `full` | ample | straight `.to("cuda")` |

A14B does not fit in 24GB unquantized - `WAN_QUANTIZATION=fp8` is required, and
`full` will OOM regardless. Leave it on `workstation`, which keeps one expert
resident at a time.

If `torch.cuda.empty_cache()` turns out not to genuinely return memory between
model switches, the fallback is forking a subprocess per stage so process exit
does the freeing. That would be an architectural change — worth knowing early.

## Failure handling

Errors are classified transient vs permanent (`worker/errors.py`):

- **Transient** (CUDA OOM, storage blip) — retried with backoff, up to
  `MAX_ATTEMPTS`. Credits stay reserved across retries.
- **Permanent** (corrupt upload, missing asset) — fails immediately and
  refunds. Retrying would fail identically and burn three GPU slots proving it.

Anything unrecognised is treated as transient: a spurious retry costs one GPU
slot, wrongly refusing to retry costs the user their render.

The reaper (`worker/reaper.py`) sweeps every 2 minutes for jobs whose heartbeat
has gone stale — the worker died mid-render — fails them, and refunds. It also
re-enqueues QUEUED jobs missing from Redis, since Postgres is the source of
truth for what should run.

## Database

`worker/db.py` mirrors `apps/web/prisma/schema.prisma` by hand. **Changing one
without the other breaks the worker at runtime, not at import.** Prisma owns
migrations; the worker only reads and writes rows.

The worker is the sole writer of `Job.status` once a job leaves QUEUED. The web
app never writes status past that point — that is what keeps the two services
from racing.
