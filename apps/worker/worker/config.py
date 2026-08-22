"""Worker configuration, loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Infrastructure ---
    database_url: str = Field(
        default="postgresql+psycopg://neuronvision:neuronvision@localhost:5432/neuronvision"
    )
    redis_url: str = Field(default="redis://localhost:6379/0")
    queue_name: str = Field(default="neuronvision")

    # Shared secret with the Next.js app. Must match WORKER_INTERNAL_TOKEN there.
    internal_token: str = Field(default="dev-insecure-change-me")

    # --- Object storage ---
    s3_endpoint: str = Field(default="http://localhost:9000")
    s3_region: str = Field(default="auto")
    s3_bucket: str = Field(default="neuronvision")
    s3_access_key_id: str = Field(default="neuronvision")
    s3_secret_access_key: str = Field(default="neuronvision")

    # --- Filesystem ---
    # Per-job scratch space. Must be on a fast local disk with room for several
    # multi-GB intermediates; network storage here will bottleneck ffmpeg.
    workspace_dir: Path = Field(default=Path("./workspace"))
    # Hugging Face cache. Weights stream from here, so it wants fast NVMe with
    # room for ~35GB (double that on Windows without Developer Mode).
    models_dir: Path = Field(default=Path("./models"))

    # --- Pipeline behaviour ---
    # Hard ceiling per job. On a single-GPU box a hung generation blocks every
    # queued job behind it, so this is a liveness guarantee, not just a safety net.
    job_timeout_seconds: int = Field(default=5400)
    # Raised with the move to A14B and with distillation off. A 5s clip is 40
    # steps of a 14B model with guidance - 80 transformer passes - which is
    # projected near 50 minutes before acceleration and perhaps 15 after.
    #
    # These have to be sized against the *unaccelerated* figure, not the
    # expected one: if the transformer cache is turned down, or turned off to
    # investigate something, renders get slower and a timeout tuned to the fast
    # path would start killing jobs that are merely slow. A timeout exists to
    # catch a hang, and it is worth nothing if it also catches success.
    generation_timeout_seconds: int = Field(default=4200)
    max_attempts: int = Field(default=3)

    # A job whose heartbeat is older than this is presumed orphaned by a worker
    # crash and gets reaped. Must exceed job_timeout_seconds.
    stuck_job_threshold_seconds: int = Field(default=6000)

    # Headroom on the per-segment timeout budget. The per-segment figure is a
    # projection, not a measurement, and a timeout that is too tight kills work
    # that was succeeding - which on a long render means throwing away hours of
    # GPU. See queue.timeout_for.
    job_timeout_slack: float = Field(default=1.5)

    # --- Wan ---
    # fusionx-14B: Wan 2.1 14B dense transformer + FusionX LoRA (default).
    # a14B: Wan 2.2 mixture-of-experts pair, 14B active per step.
    wan_task: str = Field(default="fusionx-14B")
    # Override the checkpoint repository per mode. Empty means "use the
    # official one for the configured task".
    #
    # The official A14B repositories ship fp32 weights: 117.5GB each, and both
    # are needed because text- and image-conditioned generation are separate
    # checkpoints. That is ~235GB, which on a ~3 MB/s link is a day of
    # downloading before the first render.
    #
    # bf16 mirrors of the same weights are about half that, and cost nothing in
    # quality *here* specifically: this backend loads with `dtype=bfloat16` and
    # then quantizes to fp8, so the fp32 precision is discarded during load
    # either way. The reason this is opt-in rather than the default is
    # provenance, not precision - a mirror is a third party in the supply chain
    # for 27B of model weights, and that is the deployer's call to make.
    #
    #   WAN_MODEL_T2V=linoyts/Wan2.2-T2V-A14B-Diffusers-BF16          (64.4GB)
    #   WAN_MODEL_I2V=AbstractFramework/wan2.2-i2v-a14b-diffusers-bf16 (64.1GB)
    wan_model_t2v: str = Field(default="")
    wan_model_i2v: str = Field(default="")
    # Guard on the above. The product must keep serving something it can
    # honestly call "Wan 2.2", which means loading Wan-AI's own checkpoints;
    # accelerators layered on top of them are fine, a different publisher's
    # weights are not. An override pointing anywhere else is refused unless this
    # is set, so the requirement is enforced by the process rather than
    # remembered by whoever edits .env next.
    wan_allow_third_party_weights: bool = Field(default=False)
    # Anime-specialised experts (AIdeaLab AnimeGen) replace the two 14B
    # transformers. The VAE, tokenizer and scheduler stay on the official
    # Wan-AI Diffusers repos - that is how AnimeGen is meant to be loaded.
    wan_expert_t2v: str = Field(default="")
    wan_expert_i2v: str = Field(default="")
    # Prepended to every prompt when set. AnimeGen's own card recommends
    # "Japanese anime style, " in front of the user text.
    wan_prompt_prefix: str = Field(default="")
    # consumer = per-module offload | workstation = per-component | full = none.
    # A14B must stay on "workstation": the two experts are swapped once per
    # render at the boundary timestep, and per-component offload is what lets
    # only the active one hold VRAM.
    wan_vram_profile: str = Field(default="workstation")
    # Short edge in pixels; the long edge is derived from the job's aspect
    # ratio and snapped to a multiple of 16. 704 is the model's native 720p
    # tier (1280x704) - see wan_upscale_height for delivering 1080p.
    wan_short_edge: int = Field(default=704)
    wan_guidance_scale: float = Field(default=1.0)
    wan_inference_steps: int = Field(default=8)
    # Flow-matching shift. FusionX recommends 2.0; stock Wan 2.1 uses 3.0 at
    # 480p and 5.0 at 720p. 0 keeps the scheduler from the checkpoint.
    wan_flow_shift: float = Field(default=2.0)
    # Length of a single render pass, not the longest video the product sells.
    # The model was trained at this length and its positional encoding does not
    # extrapolate past it, so longer videos are built from this many seconds at
    # a time, each segment conditioned on the last frame of the previous one.
    wan_max_seconds: float = Field(default=5.0)

    # --- Wan 2.2 acceleration ---
    # Step distillation. By a wide margin the biggest lever available, and
    # deliberately switched off.
    #
    # The base model needs ~40 steps and classifier-free guidance, which is two
    # transformer passes per step: 80 evaluations of a 14B model per render.
    # The Lightning LoRAs converge in 4 steps *and* work at guidance 1.0,
    # removing the unconditional pass - about 20x fewer evaluations.
    #
    # It is off because it does not satisfy "visually indistinguishable". The
    # result is comparable in quality, and often preferred, but it is a
    # different video: distillation changes the trajectory, not just its
    # length. Everything else in this section is an approximation small enough
    # to measure as imperceptible; this one is not, so it is the deployer's
    # call rather than a default. Turning it on is the only route to a
    # ~3 minute render.
    wan_lightning: bool = Field(default=False)
    wan_lightning_repo: str = Field(default="lightx2v/Wan2.2-Lightning")
    # A14B is a *pair* of experts and each needs its own adapter, so these name
    # directories, not files: each holds high_noise_model.safetensors and
    # low_noise_model.safetensors.
    wan_lightning_t2v_dir: str = Field(
        default="Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1"
    )
    wan_lightning_i2v_dir: str = Field(
        default="Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
    )
    wan_distilled_steps: int = Field(default=4)

    # FusionX (vrgamedevgirl84/Wan14BT2VFusioniX) is a merge/LoRA on Wan 2.1
    # 14B that converges in 6-10 steps at CFG 1.0. Applied like Lightning:
    # fused into the transformer before quantization. The base checkpoints
    # stay Wan-AI; only the adapter is third-party.
    wan_fusionx: bool = Field(default=True)
    wan_fusionx_repo: str = Field(default="vrgamedevgirl84/Wan14BT2VFusioniX")
    wan_fusionx_t2v_weight: str = Field(
        default="FusionX_LoRa/Phantom_Wan_14B_FusionX_LoRA.safetensors"
    )
    wan_fusionx_i2v_weight: str = Field(
        default="FusionX_LoRa/Phantom_Wan_14B_FusionX_LoRA.safetensors"
    )

    # Weight quantization for the transformers and the text encoder.
    #
    # Not optional on 24GB: a 14B transformer is ~28GB in bf16. fp8 halves
    # that to ~14GB and leaves room for activations. Blackwell (sm_120) has
    # native fp8, so this is close to free; "int8" is the fallback for older
    # cards. "none" is correct only on an 80GB card.
    wan_quantization: str = Field(default="fp8")

    # Attention implementation. "" leaves torch to pick (SDPA). "_native_cudnn"
    # uses cuDNN's fused kernel, which is usually the best free win on Blackwell.
    # "_sage_qk_int8_pv_fp16_cuda" is the quality-preserving SageAttention 2
    # kernel (INT8 QK, FP16 PV), compiled in the worker image for sm_120.
    # Enable only after scripts/ab_attention.py passes SSIM and speed.
    wan_attention_backend: str = Field(default="_native_cudnn")

    # torch.compile the transformers. Worth ~10-25% of the denoising loop, paid
    # for by a one-off compile of a minute or two on the first render after
    # start-up. On workstation the DiT is pinned on CUDA so inductor does not
    # trace Accelerate `.to()` hooks. Still skipped on sequential/consumer
    # offload, where every layer moves.
    wan_compile: bool = Field(default=False)
    # CUDA graphs via inductor `reduce-overhead`. Requires compile. Captures
    # are invalid when FirstBlockCache/FasterCache skip blocks, so graphs are
    # skipped unless wan_cache is none.
    wan_cuda_graphs: bool = Field(default=False)
    # Disable autograd on the DiT forward. Off by default in config; this box
    # turns it on because the wrapper is on the transformer, not the pipeline.
    wan_inference_mode: bool = Field(default=False)

    # RQ's forking Worker reloads ~27B of weights on every job (~7 min) and
    # throws the CUDA context away when the child exits. SimpleWorker keeps the
    # checkpoint resident so a warm 5s Lightning render can finish in minutes.
    # A crash still kills the consumer; Docker restarts it and the reaper
    # refunds the in-flight job.
    resident_gpu_worker: bool = Field(default=True)
    # Load the text-to-video pipeline when the consumer starts, so the first
    # user job does not pay the 7 minute cold load. Image-to-video still loads
    # on demand (a 10s clip's second segment).
    wan_warmup_on_start: bool = Field(default=True)

    # Transformer output caching - the largest lever left once distillation is
    # ruled out, and the only one here that can become visible if pushed.
    #
    # Consecutive denoising steps produce very similar transformer outputs,
    # especially in the middle of the schedule, and the same is true of the
    # conditional and unconditional branches of guidance. Caching exploits both
    # without touching the weights, the step count or the schedule.
    #
    #   "none"   - every step computed in full.
    #   "block"  - FirstBlockCache. Runs the first transformer block and, if its
    #              output has barely moved since the last step, reuses the whole
    #              cached residual instead of running the remaining 39 blocks.
    #   "faster" - FasterCache. Also caches the *unconditional* branch, reusing
    #              it on most steps, which attacks the guidance doubling head on.
    #
    # Both are approximations. `wan_cache_threshold` is how much drift is
    # tolerated before recomputing: lower is safer and slower. Verify any change
    # with scripts/ab_quality.py rather than by eye.
    wan_cache: str = Field(default="block")
    wan_cache_threshold: float = Field(default=0.05)
    # FasterCache only: recompute the unconditional branch every Nth step.
    wan_cache_uncond_skip: int = Field(default=5)

    # VAE decode is a fixed per-render cost that no step or cache change can
    # touch, and tiling makes it slower still. Tiling was made unconditional
    # when the fp32 VAE peaked at 21.7GB of 23GB usable; with fp8 transformer
    # weights that headroom may no longer be needed. Slicing alone is cheaper
    # and cannot produce tile seams. Measure before changing - an OOM here
    # happens after the whole denoising loop has already been paid for.
    wan_vae_tiling: bool = Field(default=True)
    wan_vae_slicing: bool = Field(default=True)

    # Deliver a taller output than the model generates. Wan 2.2 is trained at
    # 720p and 1080p is outside its distribution, so 1080p is produced by
    # upscaling the 720p render during the transcode that already runs - see
    # worker/media.py. 0 disables it.
    wan_upscale_height: int = Field(default=0)

    # --- Moderation ---
    # The gate ahead of the GPU stage. Off only for local development against
    # content you control; a deployment serving anyone else must leave it on.
    moderation_enabled: bool = Field(default=True)
    # Small ViT classifier, ~350MB, two labels (normal / nsfw). Deliberately
    # runs on CPU: see worker/stages/moderation.py for why it must not touch
    # the GPU.
    moderation_model: str = Field(default="Falconsai/nsfw_image_detection")
    # Confidence above which an uploaded image is refused. Tuned conservatively
    # - a false accept on a likeness-conditioned job is far more costly than a
    # false reject, which the user can appeal by re-uploading.
    moderation_nsfw_threshold: float = Field(default=0.85)

    # Load weights from the local cache only. `worker.warmup` sets this False
    # for itself; everything else should never depend on the Hub being up.
    hf_offline: bool = Field(default=True)

    @property
    def sqlalchemy_url(self) -> str:
        """Normalize a Prisma-style URL to the psycopg3 driver SQLAlchemy needs."""
        url = self.database_url
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        # Prisma appends ?schema=public, which psycopg does not understand.
        if "?schema=" in url:
            url = url.split("?schema=")[0]
        return url


@lru_cache
def settings() -> Settings:
    return Settings()


def configure_hf_offline(offline: bool) -> None:
    """Decide whether model loading may touch the network.

    `from_pretrained` normally revalidates every file against the Hub before
    reading the cache. That turns a render into a network-dependent operation:
    on a slow or flaky link it stalls with the GPU idle and no disk activity,
    and eventually trips the stage timeout for reasons unrelated to the job.

    Weights are downloaded deliberately by `worker.warmup`, so the render path
    runs offline and fails fast on a genuine cache miss instead of hanging.
    """
    import os

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)


def configure_hf_cache() -> None:
    """Point Hugging Face downloads at `models_dir`.

    Both video models stream their weights from the HF cache, which defaults to
    ~/.cache on the system disk. That is the wrong place for 100GB+ of
    checkpoints on a box whose fast storage is mounted elsewhere.

    Idempotent, and never overrides an HF_HOME the operator set themselves.
    Must run before the first diffusers import in each process.
    """
    import os

    if os.environ.get("HF_HOME"):
        return

    models_dir = settings().models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(models_dir)
