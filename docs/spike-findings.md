# Phase 0 Spike Findings

> **Status: IN PROGRESS.** The environment and the face-swap stage are done and
> measured. Wan 2.2 generation has not yet produced a video — its section below
> is still a checklist.

MiniMax H3 was evaluated and dropped; the reasoning is preserved at the bottom
so the decision does not have to be re-litigated.

Wan 2.2 **TI2V-5B** was likewise dropped, in favour of A14B — see section 4.
Its measurements are kept below because the A14B projections are extrapolated
from them, and because most of what was learned on it (offline loading, offload
strategies, VAE tiling) applies to any Wan checkpoint. It is no longer a
selectable model: `WAN_TASK` accepts `a14B` only.

---

## 0. Box — DONE

| Field | Value |
|---|---|
| GPU / VRAM | RTX PRO 5000 Blackwell Laptop, 24GB (23GB usable) |
| Compute capability | **sm_120** — needs cu128 wheels; the default wheel does not cover it |
| Driver / CUDA | 596.86 / CUDA 13.2 |
| System RAM | 128 GB |
| Python | 3.12.10 (3.13/3.14 are too new for the ML stack) |
| torch | 2.11.0+cu128 — `sm_120` present in `get_arch_list()` |
| diffusers | 0.40.0.dev0 from git main |
| onnxruntime | 1.24.4 (`onnxruntime-gpu`, CUDA 12 build) in FaceFusion's own venv |
| Date run | 2026-08-12 |

Every diffusers class the Wan backend calls was verified to exist in this
build: `WanImageToVideoPipeline`, `AutoencoderKLWan`, `export_to_video`.

---

## 1. FaceFusion — DONE

Version **3.8.2**. All 13 CLI flags in `worker/stages/faceswap.py` were checked
against `headless-run --help` and all exist. Swap verified visually on two
synthetic (GAN-generated) faces: the inner face is replaced while hair, head
shape, and background stay from the target — correct behaviour.

### The finding that mattered: silent CPU fallback

`onnxruntime.get_available_providers()` listing `CUDAExecutionProvider` means
only that the package *supports* CUDA. If the CUDA runtime DLLs cannot be
loaded, session creation **silently falls back to CPU** — no warning, no error,
and FaceFusion's own progress bar still prints `execution_providers=['cuda']`
because that is what was *requested*.

Measured cost of that fallback:

| | s/frame | 5s clip (120 frames) |
|---|---|---|
| CPU fallback (the default behaviour) | ~14.3 | ~29 minutes |
| Actual GPU | **~0.13** | **~44 seconds** |

Roughly **113x**. Diagnose it by checking the *session*, not the package:

```python
sess = ort.InferenceSession(model, providers=["CUDAExecutionProvider"])
print(sess.get_providers())   # the truth
```

Two things were required, and the second is the non-obvious one:

1. **CUDA 12 build.** The `cu13` nvidia runtime packages have no Windows
   wheels, so `onnxruntime-gpu==1.28.0` (FaceFusion's `cuda@13` choice) has
   nothing to load. `onnxruntime-gpu==1.24.4` (CUDA 12) works against torch's
   bundled `cublas64_12` / `cudnn64_9` DLLs. A CUDA 13.2 driver runs CUDA 12
   binaries fine.
2. **`os.add_dll_directory`, not PATH.** Since Python 3.8, Windows ignores PATH
   when resolving an extension module's native dependencies. Setting PATH for
   the subprocess changed nothing (6.68 s/frame). The worker now installs a
   `sitecustomize.py` shim into FaceFusion's venv that calls
   `os.add_dll_directory` from `NEURONVISION_CUDA_DLL_DIRS`. That is what took
   it to 0.13 s/frame.

### Cost model

Fixed process start + model load is **~28s**, and it dominates short clips
(12 frames took 29.6s; 48 frames took 34.3s — 36 extra frames cost 4.7s).

Pixel boost, measured per frame on GPU:

| `--face-swapper-pixel-boost` | s/frame | added to a 5s clip |
|---|---|---|
| 128x128 | 0.016 | ~2s |
| 256x256 | 0.063 | ~8s |
| **512x512** (default) | 0.245 | ~29s |

512 is kept as the default: inswapper's native 128px output is visibly soft,
and 29s is small next to a multi-minute generation stage. It is the first knob
to turn down if throughput matters.

### Still open

- **Temporal flicker** was not assessed — the test clip was a static image, so
  there was no motion to flicker against. Needs a real moving-subject clip.
- Multi-face tracking (`--face-selector-mode reference`) is likewise untested.
- `face_enhancer` blend 50/70/90 not compared; 70 is an untested default.

### Do not run FaceFusion's `install.py`

`facefusion/installer.py` lines 59 and 61 call `shutil.which('pip')` — the pip
on PATH, not the one belonging to the interpreter running it. Under a
non-activated venv it installs into **global** site-packages: here it replaced
`onnxruntime` with `onnxruntime-gpu` and downgraded `scipy`, `pydantic`, and
`starlette` system-wide, breaking three unrelated packages. Install
`requirements.txt` directly into the venv instead.

---

## 1c. A reaped job can be resurrected — DONE

The reaper marks an orphaned job `FAILED` in Postgres and refunds it, but the
RQ job may still be sitting in the retry registry. When that fired, the
pipeline picked the job back up and transitioned it `FAILED → FACE_SWAPPING` —
rendering work that had already been refunded, and heading toward a second
settlement on a job the user was told had failed.

Observed live in the consumer log:

```
faceswap_resume   job_id=... key=.../intermediate/...-faceswap.mp4
job_transition    from_status=FAILED to_status=FACE_SWAPPING
```

Fixed by making terminal statuses final: `run_pipeline` calls
`state.is_terminal()` before doing anything and returns immediately for
DONE/FAILED/CANCELLED, or for a row that no longer exists. Postgres is the
source of truth; the queue is only a hand-off, so the queue must not be able to
override it.

---

## 2. RQ on Windows — DONE

Two problems, both fixed in `worker/consumer.py` and `worker/reaper.py`:

1. **`rq worker` does not work.** RQ's default worker forks a child per job and
   Windows has no `fork()`. `SimpleWorker` runs the job in-process instead. The
   consequence is that a CUDA crash takes the whole consumer down rather than
   one job, so a restarting supervisor is mandatory, not advisory.
2. **`work(with_scheduler=True)` dies at startup.** It spawns the scheduler via
   multiprocessing; Windows uses spawn rather than fork, and the Redis
   connection carries a `_thread.lock` that cannot be pickled. Without a
   scheduler nothing fires retry backoffs, so the reaper promotes due jobs from
   the scheduled registry itself.

That second fix had a bug worth remembering: `get_jobs_to_schedule()` scores by
**Unix timestamp**, not `datetime`. Passing a datetime reaches redis-py's
encoder and raises `DataError`, which killed the entire sweep — including the
stuck-job reaping that runs beside it, so nothing recovered orphaned jobs at
all. Covered now by `TestReaperSweep`.

Verified live afterwards: a job orphaned mid-render was reaped, marked
`FAILED`/`TRANSIENT`, and its credits refunded — ledger showed `-10 JOB_RESERVE`
then `+10 JOB_REFUND`, balance restored.

---

## 3. Wan 2.2 on TI2V-5B — HISTORICAL

> **The 5B checkpoint was dropped.** Everything in this section was measured on
> it and is kept for the reasons in the header; the shipped model is A14B.
> The decisive fact is in section 4: no distillation LoRA was ever released for
> TI2V-5B, so the one optimisation that makes local rendering usable could not
> be applied to it.

Loads from `Wan-AI/Wan2.2-TI2V-5B-Diffusers`. **31.85 GB**, no redundant
formats — transformer 5 shards (18.6 GB), text_encoder 3 shards (10.6 GB),
VAE 2.63 GB. All of it is required.

> **Never run two downloads of the same repo at once.** Doing so deadlocks on
> huggingface_hub's file locks: both processes sit at 0 MB/s with `.incomplete`
> files and never recover. Killing one leaves *stale* locks that block the
> survivor, and the orphaned `.incomplete` partials are **not** resumed — the
> shards restart from zero. Recovery is: stop everything touching the cache,
> delete the `*.lock` files, restart a single downloader.
> `python -m worker.warmup` exists to make the single-downloader case the easy one.
>
> Expect roughly double the disk usage on Windows: without Developer Mode or
> admin rights the HF cache copies files instead of symlinking blobs.

### Model loading must be offline, and the flag must be set before import

`from_pretrained` revalidates every file against the Hub *before* reading the
cache. On a flaky connection that stalls indefinitely: GPU idle, 0 MB/s disk
read, RAM flat, nothing in the logs but a `You are sending unauthenticated
requests to the HF Hub` warning. It looks exactly like a slow model load.

With `HF_HUB_OFFLINE=1` the same load is:

```
Loading checkpoint shards: 100%|██████████| 5/5 [00:03<00:00, 1.74it/s]
Loading pipeline components: 100%|██████████| 5/5 [00:05<00:00, 1.13s/it]
```

**~10 seconds**, against 15+ minutes of stalling. A render must never depend on
network reachability once the weights are cached.

The trap: `huggingface_hub` reads `HF_HUB_OFFLINE` into a module constant when
*it* is first imported. Setting the variable inside the backend — after
`huggingface_hub` is already in `sys.modules` — silently does nothing. The
first attempt at this fix failed for exactly that reason. It now happens in
`worker/__init__.py`, the only place guaranteed to run before any HF import,
and is verified by checking `huggingface_hub.constants.HF_HUB_OFFLINE` rather
than trusting `os.environ`.

`HF_HOME` has the same property, which is why `configure_hf_cache()` lives
there too. `worker.warmup` explicitly opts back out, since it is the one
command whose job is to reach the Hub.

### Offload strategies do not compose

The first real generation failed with:

```
ValueError: Cannot apply group offloading to a module that is already applying
an alternative offloading strategy from Accelerate.
Offending module: rope (WanRotaryPosEmbed)
```

`apply_memory_strategy` was applying Accelerate's `enable_sequential_cpu_offload()`
*and* diffusers' `enable_group_offload()` on the transformer. They claim the
same modules and are mutually exclusive. Group offloading was there for a 33B
model that no longer exists in this project, so the ladder is now exactly one
strategy per profile:

| Profile | Strategy | Granularity |
|---|---|---|
| `consumer` | `enable_sequential_cpu_offload()` | per module — slowest, fits anywhere |
| `workstation` | `enable_model_cpu_offload()` | per component |
| `full` | `.to("cuda")` | none — fastest, needs the headroom |

A related trap on 24GB: `full` keeps the transformer (~10 GB), the UMT5 text
encoder (~11 GB), **and** the fp32 VAE (~2.6 GB) resident at once — about 24 GB
against 23 GB usable. It does not comfortably fit, so `full` is not the right
default here despite the model being "only" 5B.

### Things the code assumes, each worth confirming on the first real run:

- The VAE is loaded **fp32** while the transformer is bf16. In bf16 the VAE
  bands and occasionally NaNs — confirm that is still true.
- `num_frames` snaps to `4n+1`. Verify against the VAE's temporal stride.
- 24fps output.

### Measured — first successful generation

2s clip (49 frames) at 704x704, `workstation` profile, on the 24GB Blackwell:

| | |
|---|---|
| Total, 20 steps | **225.6s** |
| Diffusion rate | ~8.5 s/step |
| Peak VRAM (torch allocator) | **14.37 GB** |
| Peak VRAM (nvidia-smi, incl. CUDA context) | ~21.7 GB of 23 GB usable |
| Model load from local cache | ~10s |
| Output | h264, 704x704, 24fps, 49 frames |

Confirmed working: the `4n+1` frame constraint (2s → 49 frames), fp32 VAE with
a bf16 transformer, and first-frame conditioning.

`full` is not viable here — the ~21.7 GB reported by nvidia-smi is already
close to the ceiling *with* per-component offload, and `full` additionally
keeps the UMT5 text encoder resident. `workstation` is the measured default.

**VAE decode is the memory peak and scales with frame count.** 49 frames
reached 21.7 GB; a 5s clip is 121 frames and would exceed the card. Tiled and
sliced VAE decoding is now enabled unconditionally so the advertised 5s maximum
is actually reachable.

`export_to_video` additionally needs `imageio` or OpenCV. Neither was declared,
so the very first successful render completed diffusion *and* VAE decode and
then died writing the file — the most expensive possible place to discover a
missing dependency. Both are now in the `gpu` extra.

### Thermal throttling dominates everything else

Mid-way through a 5s render on the laptop:

| | |
|---|---|
| Temperature | 89°C |
| SM clock | **532 MHz** of 3090 MHz max — 17% |
| Power draw | 54W |
| `clocks_event_reasons.sw_thermal_slowdown` | **Active** |

Step time climbs as a render proceeds — 21s → 25s → 28s per step over the first
seven steps — because the GPU is being clocked down, not because later steps are
harder. Any timing measured here is a *throttled* number, and a short benchmark
run from cold will look considerably better than sustained throughput.

This matters more than any code-level optimisation available: the card is doing
roughly a sixth of the work per second it is capable of. Before optimising
anything in this repo, it is worth checking cooling, the laptop's power profile,
and whether `nvidia-smi -lgc` to pin a lower but stable clock produces better
sustained throughput than letting it spike and collapse.

Check it with:

```bash
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active --format=csv
```

### Scaling with clip length

Diffusion cost scales with frame count, and the measured rates line up:

| Frames | Clip | s/step | 40 steps |
|---|---|---|---|
| 49 | 2s | ~7.3 | ~290s |
| 121 | 5s | ~21 | ~840s |

121/49 = 2.47x the frames for ~2.9x the time — slightly superlinear, as
expected from attention over a longer sequence. Extrapolating from a short clip
therefore *underestimates* a long one; treat any such figure as a floor.

End to end a 5s job is roughly 15-17 minutes once the face swap (~45s at
0.13 s/frame) and encode are included. `apps/web/lib/models.ts` carries 840s,
which is the diffusion figure and still a little optimistic.

This is the number that matters for the product: **local generation is slow**.
The queue is strictly serial on one GPU, so two queued 5s jobs means the second
user waits half an hour. Fewer inference steps is the main lever - 20 steps
produced a visually clean result in testing, which would halve this.

### Full-app test pass — five more bugs, all fixed

A systematic pass through every page, API route, and lifecycle action (not
just the happy path) found five real bugs, none of them GPU-related:

1. **Cancelling a job deleted mid-render did not stop the pipeline.**
   `is_cancelled()` returned `False` for a deleted row (`job is None`), so the
   between-stage checks in `run_pipeline` didn't catch it. Reproduced live: a
   job cancelled and deleted during face-swap still reached
   `wan22_generate_start` a minute later, and a second reproduction ran a full
   9m41s generation to completion before finalize - burning GPU time and
   uploading orphaned output/thumbnail assets nothing referenced. Fixed by
   checking `is_terminal()` (missing row = terminal) at all three stage
   boundaries instead of `is_cancelled()`. Verified fixed live: the repeat run
   logged `wan22_generate_done` immediately followed by
   `pipeline_stopped_after_generate`, with no output uploaded.

2. **The reaper's null-heartbeat fallback didn't exist.** The query required
   `heartbeat_at IS NOT NULL`, which - despite a comment claiming the
   opposite - *excluded* a job with a null heartbeat from ever being reaped.
   `transition()` sets heartbeat_at atomically with every status change, so
   this doesn't bite in practice, but the comment was actively wrong about
   what the code did. Fixed with `COALESCE(heartbeat_at, created_at)`.

3. **Cancel could overwrite a job's real DONE/FAILED status.** The web app
   checks job status, then calls the worker's `/cancel`. If the worker
   finishes the job in that window, it correctly returns 409 - but the client
   (`workerClient.ts`) threw the same `WorkerUnavailableError` for "worker
   unreachable" and "worker responded and rejected," so the cancel route's
   fallback path force-set the job to CANCELLED and refunded regardless.
   Split into `WorkerUnavailableError` (no response at all) and
   `WorkerResponseError` (worker responded); the fallback now only fires for
   genuine unreachability.

4. **`ButtonLink`'s cancel UI had a stale-state bug.** After a successful
   cancel, the code called `router.refresh()`, which re-fetches server data
   but does not propagate into a child component's `useState(initial)` - that
   only reads its prop on mount. The status stayed visually stale for up to
   one poll tick (3s), during which a second click hit "already cancelled."
   Fixed to re-fetch the job directly and update state immediately.

5. **Object URLs leaked.** `UploadDropzone` called `URL.createObjectURL()` for
   preview thumbnails but never revoked them - trying a few portraits before
   settling on one (a normal flow here) leaked a blob per attempt for the
   life of the page. Fixed with a `useEffect` cleanup keyed on the URL.

Also closed, unrelated to correctness: the MinIO bucket was set to
`mc anonymous set download` (world-readable, no auth, no expiry) despite every
read in the app going through presigned URLs. Removed; verified a raw
unsigned object URL now returns 403 while presigned access still works.

Verified throughout: a concurrent-submission race test (5 simultaneous job
creations against a balance covering exactly 1) hit the conditional-decrement
guard in `reserveCredits` correctly - 1 succeeded, 4 got a clean 402, balance
landed at exactly 0, never negative. Across the whole session - multiple real
generations, cancellations, deletions, and this race test - the credit balance
reconciled to exactly 1000 with zero leaks.

### VAE tiling holds — confirmed

The 5s case ran to completion at 40 steps: **1099.9s**, 121 frames, valid
h264 output.

| | 49 frames (2s) | 121 frames (5s) |
|---|---|---|
| Peak VRAM | 14.37 GB | **14.85 GB** |

Memory is essentially flat across a 2.5x increase in frame count, which is the
whole point of tiled + sliced decode. Without it, decode allocates proportional
to the sequence and the 5s case would not have fitted.

`apps/web/lib/models.ts` now carries 1160s for a 5s job (1100s generation plus
face swap and encode) — measured, not extrapolated. The earlier 840s estimate
was 24% optimistic because it assumed linear scaling and ignored throttling.

### Still to measure

| Question | Answer |
|---|---|
| Good `guidance_scale` | |
| Quality at 20 vs 40 steps, side by side | |
| Sustained throughput with better cooling / a pinned clock | |
| Does 480p buy time over 720p? | **No — see below.** Not the lever. |

**The known limitation:** conditioning is frame 0 only, so the reference
video's motion is *not* transferred. Confirm how that reads in practice — the
UI states it plainly, but if the result looks disconnected from the reference
clip, a pose- or motion-conditioned path (e.g. a ControlNet-style adapter)
becomes the highest-value follow-up.

### Decisions this settles

- [x] Real runtimes → `estimatedRuntimeSeconds: 1115` in `apps/web/lib/models.ts`,
      scaled by clip length in `estimatedRuntimeFor`
- [x] Real costs → `creditCost: 10` per 2s, scaled in `creditCostFor`
- [x] Real timeouts → `GENERATION_TIMEOUT_SECONDS=2400`,
      `STUCK_JOB_THRESHOLD_SECONDS=4200` in `apps/worker/.env`, both comfortably
      above the measured 1100s worst case
- [x] `consumer` vs `full` VRAM profile on a 24GB card → **`workstation`**.
      `full` keeps the UMT5 text encoder resident and does not fit; `consumer`
      offloads more than necessary. See the VRAM table in the root README.
- [x] ~~Is face-swap-then-generate the right order?~~ Moot — face swap was
      dropped on 2026-08-12 along with the two-engine product. See the appendix.

---

## 4. Phase 1 acceptance run — 2026-08-13

The whole stack re-run from cold against the tree as it stands, to confirm
nothing in the Phase 1 work drifted. Postgres, Redis, MinIO, `next dev`, the
worker API, and the RQ consumer, with a job submitted through the real
`POST /api/jobs` rather than enqueued directly.

Job `cmsr3ykrc0001…`, text-to-video, 2s, 480p, landscape, 40 steps, no
reference image:

| | |
|---|---|
| Status chain | `UPLOADED → QUEUED → GENERATING → POST_PROCESSING → DONE` |
| Credits | 10 reserved at submit, 10 settled at completion, once |
| Model load | 34s (offline, warm HF cache) |
| Diffusion | 304s, 40 steps, 7.60 s/step average |
| Post-process + upload | 5.5s |
| End to end | **7m 24s** wall clock |
| Output | h264 `yuv420p`, 832x480, 24fps, 49 frames, 2.04s, 162 KB |
| Thumbnail | 16 KB JPEG, correct frame |

The render matches the prompt — a recognisable lighthouse at dusk over water,
not noise. Both artifacts round-tripped through presigned MinIO URLs, so the
storage path is exercised end to end and not just in the worker's own view.

### Resolution is not the lever; steps are

This run asked for 480p. The 720p run in section 3 took ~290s for the same 49
frames at the same 40 steps. Dropping the short edge from 704px to 480px —
roughly half the pixels — made the render **slower**, not faster.

That is thermal throttling, not a measurement error. Step time inside this
single run climbed monotonically:

| Step   | 1    | 5   | 15  | 25  | 40  |
|--------|------|-----|-----|-----|-----|
| s/step | 11.4 | 6.4 | 7.2 | 8.0 | 8.0 |

After the first step's warm-up the card settles at ~6.3 s/step, then decays to
a ~8.0 s/step plateau within three minutes and stays there. The plateau is set
by how much heat the laptop can shed, not by how much work each step contains,
so a smaller frame simply gets less done per clock before the clock drops.

Caveat worth stating plainly: this is not a controlled A/B. The two runs
started from different thermal states, and neither pinned the clock. The
conclusion that survives is the weaker, safer one — **resolution is not a
reliable time lever on this box**, so `WAN_INFERENCE_STEPS` remains the only
one worth reaching for, and cooling still outranks both.

---

## 5. Moderation gate — 2026-08-13

Two checks ahead of the GPU (`worker/stages/moderation.py`): a prompt term
check on every job, and an NSFW classifier over any attached image. Both
verified live against the running stack.

| | Verdict | Cost |
|---|---|---|
| `"explicit nude schoolgirl on a beach"` | rejected, PERMANENT | **6ms**, no `gpu_load` at all |
| Lighthouse frame as reference image | passed, score 0.000140 | 100ms cold load, 78ms warm |

The rejected job refunded correctly: ledger read `JOB_RESERVE:-10,
JOB_REFUND:10`, netting to zero, and the GPU was never touched.

### The classifier runs on the CPU, and that is not a compromise

The obvious placement is the GPU, and it is wrong here. `worker/gpu.py` is an
LRU-of-1, so loading a 350MB classifier onto the card evicts Wan 2.2 — and the
very next line of the pipeline needs Wan 2.2 back, at ~34s to reload ~32GB.
A 78ms CPU check against a 34s eviction penalty is not a close call.

### Term lists need anchoring and an age bound

Two false-positive classes showed up immediately while writing the tests, both
of which would have made the filter useless in practice by getting it switched
off:

- **Unanchored matching.** `kid` refuses "kidney", `sex` refuses "Essex". Fixed
  by wrapping the whole alternation in `\b`.
- **`\d{1,2} year old`.** Matches "a 25 year old woman" — an adult, and a
  perfectly legitimate subject. Bounded to `(?:1[0-7]|[1-9])` instead.

The two term sets also have to *co-occur* before anything is refused. Either
alone is ordinary: "a child blowing out birthday candles" is a normal request,
and so is adult subject matter on its own. 26 tests pin both directions,
because the false-positive direction is the one that kills the feature.

### What this is not

Not CSAM detection. That is perceptual-hash matching against a maintained
corpus (PhotoDNA, Thorn Safer), available only under agreement and, in the US,
attached to a mandatory NCMEC reporting obligation under 18 U.S.C. 2258A that
none of this discharges. The gate buys deterrence and an audit trail. Anything
stronger is a launch blocker, not a follow-up.

### Bug found while verifying: the opening credit grant was never in the ledger

Checking the refund arithmetic surfaced an unrelated Phase 1 bug. The dev
user's balance and the ledger disagreed:

```text
cached | ledger_sum
   990 |        -10
```

`prisma/schema.prisma` documents `User.creditBalance` as "a denormalized cache
of the CreditTransaction ledger sum. The ledger is the source of truth."
`lib/credits.ts` has `grantCredits`, which correctly writes both — but
`lib/auth.ts` bypassed it, creating the dev user with `creditBalance: 1000`
inline and no matching row. `CreditReason.GRANT` existed in the enum for
exactly this and was unused.

The earlier "reconciled to exactly 1000 with zero leaks" result in section 3
was not wrong, but it only ever compared the cache against itself — the ledger
was never summed independently, so the missing row could not have shown up.

Why it matters beyond tidiness: Phase 2 reconciles this ledger against Stripe.
Recomputing any balance from the ledger would have read every account as 1000
in debt, and a cache rebuild from the ledger would have zeroed real balances.

Fixed by moving the grant into the user's own create as a nested write, so the
`GRANT` row lands in the same transaction as the row it funds — a grant written
afterwards could be lost to a crash in between. The existing row was backfilled
and the invariant now holds:

```text
        email          | cached | ledger_sum | consistent
dev@neuronvision.local |    990 |        990 | t
```

---

## Appendix: why MiniMax H3 was dropped

Removed 2026-08-12 in favour of a single-engine product. The evaluation, kept
so the decision is not repeated blind:

- **464 GB repo.** It ships two self-contained partitions (`FL2VA`, `Ref2VA`,
  134 GB each) plus a duplicate set at the root. Only `Ref2VA/` was needed, so
  134 GB — still four times Wan's footprint. A plain `snapshot_download` pulls
  all 464 GB.
- **Marginal on this hardware.** The binding constraint is system RAM, not
  VRAM, because block-level offload keeps weights in RAM and streams them.
  In bf16 the ref2va partition needs ~133 GB against 128 GB installed; int8
  would have brought it to ~72 GB, so it was plausible but untested.
- **Slow by construction.** Every transformer block crosses PCIe on every
  diffusion step. Tens of minutes per clip was the realistic expectation.

What it would have bought: its `ref2va` workflow accepts a
`MiniMaxH3VideoReference` built from a whole clip, which is genuine **motion
transfer** — the one capability Wan's first-frame conditioning cannot provide —
plus natively generated stereo audio. If motion transfer becomes the priority,
that is the reason to revisit it, ideally on a machine with 80GB+ of VRAM.

---

## 4. Making A14B fast enough to use — IN PROGRESS

A14B "wants an 80GB card" in its stock configuration, which is why the project
started on the small 5B checkpoint. That stops being true once the weights are
quantized, so the model was switched and **5B was removed entirely**.

The decisive argument is not quality, it is that the acceleration only exists
for one of them: `lightx2v/Wan2.2-Lightning` publishes 4-step LoRAs for
T2V-A14B and I2V-A14B and none for TI2V-5B (listed on their TODO, never
shipped). Keeping 5B would have meant keeping a path that is slow by
construction — 40 guided steps with no way to shorten them.

Measured starting point, on the 5B model at 704px: **121 frames, 40 steps,
1100s**. That is 40 steps × 2 passes for classifier-free guidance = 80
evaluations of the transformer, or ~13.8s per pass.

### Two constraints narrowed this sharply

1. **Legal.** The service must keep serving weights it can honestly call
   "Wan 2.2", so only Wan-AI checkpoints load. Accelerators layered on top are
   fine. Enforced in code by `wan_allow_third_party_weights`, which refuses a
   non-`Wan-AI/` override rather than warning about one.
2. **Quality.** Changes must be *visually indistinguishable*, which rules out
   step distillation.

### The levers, in order of what they are worth

| Lever | Effect | Shipping? |
|---|---|---|
| **Lightning 4-step LoRA** | 80 passes → 4. ~20x | **No** — comparable, but a *different* video |
| **Transformer cache** | Skips redundant steps and the uncond branch | Yes, `block` @0.05 |
| **fp8 weight-only** | Makes A14B *fit*; ~neutral on speed | Yes — required, not optional |
| **cuDNN / Sage attention** | Kernel choice on the dominant op | Yes |
| **torch.compile** | ~15–25% of the loop | Available; needs Triton |
| **720p + upscale** | Avoids 3–5x for out-of-distribution 1080p | Yes |

Step count is the whole game and nothing shipping touches it. That is the
single most important fact here: with distillation excluded, a render is 40
steps with guidance — **80 evaluations of a 14B model** — and every remaining
lever is shaving the cost of those 80 rather than reducing the count.

| 5s @ 720p | |
|---|---|
| A14B unoptimised | ~50 min (projected) |
| A14B as configured | ~12–15 min (projected) |
| Old 5B model | 18 min (measured) |
| A14B + Lightning | ~3 min (excluded on quality) |

So A14B lands near the wall-clock the old 5B had, at much higher quality. A
3-minute render needs `WAN_LIGHTNING=true`, which is one line and a different
answer to the quality question.

### "Indistinguishable" is measured, not asserted

Every shipping lever is an approximation — fp8 rounds weights, a different
attention kernel reorders reductions, the cache reuses instead of recomputing.
`scripts/ab_quality.py` renders the same prompt and seed with all accelerators
off and again with one enabled, and scores them frame by frame: mean SSIM ≥
0.98 with no frame below 0.95, exiting non-zero when that fails.

Two renders that merely both look fine prove nothing, because diffusion output
varies for reasons unrelated to the accelerator. The comparison against a
fixed-seed reference is the whole point.

Note that caching error accumulates along the schedule, so a short clip flatters
it. Sweep thresholds at 2s, then confirm the winner at full length.

### Why the step reduction is not just "use fewer steps"

Setting `num_inference_steps=4` on the base weights produces a smear. The
Lightning LoRAs are distilled so the model converges in 4 steps *and* so it no
longer needs guidance — and dropping guidance is not a bonus, it is half the
saving, because above 1.0 the pipeline runs the transformer twice per step.

This is also why the fallback is caching rather than a lower step count: 40 → 25
steps would be free to implement and would visibly change the output, whereas
the cache skips work only where consecutive steps were about to compute the same
thing anyway.

### Two bugs found the first time the A14B pipeline was actually built

Both were invisible to the test suite, because both live in the one code path a
unit test cannot exercise: loading 55GB of real weights.

1. **The process was OOM-killed with no traceback**, log stopping partway
   through the second transformer's shards. `from_pretrained` on the pipeline
   materialises *both* experts in bf16 — ~27.5GB each — before anything gets a
   chance to quantize them, and that plus the text encoder and the fp32 shard
   buffers being read into does not fit in 128GB of system RAM. Fixed by
   `_load_experts`: load one expert, quantize it down to fp8, collect, then load
   the second, and hand the finished modules to the pipeline constructor. Peak
   host RSS is now 105GB, which builds successfully but has less headroom than
   is comfortable.

   The LoRA path cannot do this — fusing has to happen against unquantized
   weights — so `_load_experts` returns `None` when `WAN_LIGHTNING` is on and the
   old ordering runs. Twice the peak host memory is the price of distillation.

2. **`HF_HUB_OFFLINE` is not enough when loading a component directly.**
   Resolving a *sharded* checkpoint goes through
   `diffusers.utils.hub_utils._get_checkpoint_shard_files`, which calls the Hub's
   `model_info` API to verify the shards exist before downloading — and that
   check is gated on the `local_files_only` *argument*, not on the environment.
   With the env var set it raises `OfflineModeIsEnabled` instead of reading the
   cache that already has the file.

   The pipeline path never hits this because it snapshots the repo to a local
   folder first, and a local folder short-circuits the check at
   `hub_utils.py:402`. So the fix is to pass `local_files_only` explicitly.
   Worth knowing because the same trap swallowed an earlier attempt to use
   `quantization_config=TorchAoConfig(...)` on load, which failed with the same
   error and was wrongly blamed on the quantization bridge.

Verified on the built pipeline rather than assumed: each expert reports 406
`Float8Tensor` parameters (the linear layers) alongside 689 plain bf16 tensors
(norms, biases, embeddings), and `is_cache_enabled` is true on both.

### fp8 is free here, and that is the useful part

| 5120 → 13824 linear, 18k tokens | |
|---|---|
| bf16 | 70.8 ms — 36.0 TFLOP/s |
| **fp8 weight-only** | **70.7 ms — 36.0 TFLOP/s** |
| int8 weight-only | 83.6 ms — 30.5 TFLOP/s |

fp8 is exactly as fast as bf16 on this card, so it is pure VRAM saving at no
throughput cost — which is what the table above claims and now has a number
behind it. int8 is measurably *slower*, so it stays what it was described as:
the fallback for cards without native fp8, not an alternative.

### The wall-clock numbers above are still projections, and the card is why

The first A14B render was far slower than any projection, and the first two
explanations were wrong. Recording both, because each looked convincing:

- *"It has run out of VRAM and is being served over PCIe."* At 121 frames the
  card sat at 24056 MiB of 24463 with 100% SM utilization, which fits the story
  exactly. But at 21 frames peak allocation is 16.9GB — 7GB spare — and a single
  step still took **204s**. Not VRAM.
- *"fp8 is falling back to a slow dequant kernel."* Disproved by the table
  above.

What it actually is, measured under sustained load:

| | |
|---|---|
| SM clock | **337–555 MHz** of 3090 max |
| Temperature | 88–90°C, *including at idle with no compute process* |
| Power draw | ~60W of a 95W limit |
| `clocks_throttle_reasons.active` | `0x20` — SW thermal slowdown, continuously |
| bf16 GEMM | 71 TFLOP/s in the first second, ~30 sustained |

This is the same condition recorded against the 5B model in section 3, still
unresolved, and it has gone from "makes renders slower" to "makes the work
unmeasurable": the clock collapses within one second of load, so every timing
taken on this box is a measurement of the cooling system. The giveaway is the
combination of 100% SM utilization with a ~1% memory-controller reading and half
the power budget unused — the SMs are occupied by a stalled kernel, not working.

`estimatedRuntimeSeconds` in `apps/web/lib/models.ts` therefore stays projected,
and `scripts/ab_quality.py` has not been run. Neither is blocked on code. Both
are blocked on the GPU running at roughly a seventh of its clock.

### Timeouts had to move

`GENERATION_TIMEOUT_SECONDS` was 2400s, tuned for the 5B model. An unaccelerated
A14B render is projected near 3000s, so it now sits at 4200s with the job and
reaper thresholds raised behind it. These are sized against the *unaccelerated*
figure deliberately: turn the cache down to investigate something and renders get
slower, and a timeout tuned to the fast path would start killing jobs that are
merely slow. A timeout that also catches success is worth nothing.

### A14B is a pair of models, and that shapes the code

`transformer` is the high-noise expert and `transformer_2` the low-noise one;
the pipeline swaps between them once, at the boundary timestep. Three
consequences, each of which is silent when wrong:

1. **Two LoRAs, not one.** `high_noise_model.safetensors` →  `transformer`,
   `low_noise_model.safetensors` → `transformer_2` via
   `load_lora_weights(..., load_into_transformer_2=True)`. Loading one onto
   both gives a clip that degrades sharply halfway through, not an error.
2. **Two guidance scales.** `guidance_scale_2` governs the second expert.
   Dropping only the first leaves half the render paying for guidance.
3. **Two repositories.** Unlike 5B, A14B keeps text- and image-conditioned
   weights in *separate* checkpoints, so the mode picks the repo as well as the
   pipeline class — and warmup has to fetch both, or half of all jobs download
   56GB inside the generation stage.

### Order of operations: fuse, then quantize

LoRAs are merged into the weights before quantization. The other order does not
work — you cannot fuse into a quantized tensor — and leaving the adapter live
would add two matmuls to every linear on every step, on a change whose entire
purpose is speed.

### 1080p is not a resolution this model has

Wan 2.2 is trained at 720p; for TI2V that is specifically `1280*704`. Generating
above it is out of distribution: texture starts repeating and temporal coherence
drops, and it is *also* several times slower, because attention grows with the
square of the token count and 1080p is ~2.3x the pixels.

So 1080p is delivered by upscaling the 720p render inside the transcode that
already runs, with lanczos. It costs a filter argument rather than a second pass
over the video, and it looks better than a native 1080p attempt would.

### Still open

- **No A14B render has been timed yet**, so every number above is a projection
  from the 5B measurement. `apps/web/lib/models.ts` carries 960s as a
  deliberate over-estimate until a real render replaces it.
- **The cache threshold is unverified.** 0.05 is the diffusers default and the
  conservative end; `scripts/ab_quality.py` exists to confirm or tighten it, and
  has not been run because the weights are still downloading.
- **fp8 + LoRA fusing is unverified on real weights.** Both are implemented and
  both degrade to a warning rather than a failure, so the worst case is a slow
  render, not a broken one — but that path has not been exercised.
- **SageAttention is not installed.** It needs compiling on Windows; the
  configured backend is cuDNN, which is free. `sage` is a drop-in change to
  `WAN_ATTENTION_BACKEND` if the build is ever done.
- **`torch.compile` is off** because it needs a working Triton, the least
  reliable part of this stack on Windows.
