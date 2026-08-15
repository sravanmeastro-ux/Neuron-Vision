"""Wan 2.2 backend - direct diffusers inference.

Runs the diffusers Wan pipelines in-process rather than shelling out to the
upstream repo's `generate.py`. In-process is what lets gpu.py hold the model
resident between jobs and evict it deliberately when another is needed; a
subprocess would load and free gigabytes of weights on every single render.

The model is Wan 2.2 A14B: a mixture-of-experts pair - 27B of weights, 14B
active per step, split into a high-noise and a low-noise expert that the
pipeline swaps between once mid-render. Text- and image-conditioned generation
are separate checkpoints, so the mode picks the repository as well as the
pipeline class.

It does not fit on a 24GB card unquantized; see `_quantize`.

Speed comes from three things layered on the official weights, none of which
change the model: fp8 weights, a faster attention kernel, and `_apply_cache`,
which reuses transformer output between steps that compute nearly the same
thing. `_fuse_lightning` would be worth more than all of them combined - 4
steps instead of 40 - but it is off by default, because a distilled render is
a different video rather than a faster one.

The small TI2V-5B checkpoint was supported here and has been removed - it is
the lower-quality tier and, decisively, no distillation LoRA was ever released
for it, so it could not have the one optimisation that makes this backend
usable. See docs/spike-findings.md for what was measured on it.
"""

from __future__ import annotations

import math

import structlog

from ..config import settings
from ..db import Resolution
from ..errors import ModelUnavailableError, OutOfMemoryError, TransientError
from ..gpu import load as gpu_load
from .base import GenerationRequest, GenerationResult
from .loading import (
    VramProfile,
    apply_attention_backend,
    apply_memory_strategy,
    compile_transformers,
    make_generator,
    require_cuda,
    resolve_dimensions,
    torch_module,
)

log = structlog.get_logger(__name__)

# Diffusers-format conversions of the official weights, per task and per mode.
#
# Kept as a table with one entry rather than two bare constants because the next
# Wan variant (S2V, for instance) slots in as a row here, and every call site
# already routes through it.
MODEL_IDS = {
    "a14B": {
        "t2v": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    },
}

# Weights from anyone else are refused unless explicitly allowed - see
# `wan_allow_third_party_weights`.
OFFICIAL_ORG = "Wan-AI/"

# Short edge in pixels for each user-facing resolution tier.
SHORT_EDGE_PX = {
    Resolution.SD: 480,
    Resolution.HD: 704,
}

FPS = 24
# The temporal VAE decodes 4n+1 frames.
FRAME_BASE = 4
FRAME_OFFSET = 1


def snap_num_frames(target_seconds: float, max_seconds: float) -> int:
    raw = int(round(min(target_seconds, max_seconds) * FPS))
    n = max(1, -(-(raw - FRAME_OFFSET) // FRAME_BASE))  # ceil division
    return FRAME_BASE * n + FRAME_OFFSET


class Wan22Backend:
    name = "wan2.2"

    def _model_id(self, mode: str = "t2v") -> str:
        s = settings()
        # An explicit override wins, so a deployment can point at a bf16 mirror
        # without the task table having to know every re-upload of the weights.
        override = s.wan_model_i2v if mode == "i2v" else s.wan_model_t2v
        if override:
            if not (
                override.startswith(OFFICIAL_ORG) or s.wan_allow_third_party_weights
            ):
                # Refused rather than warned. The constraint is that the service
                # keeps serving weights it can honestly call "Wan 2.2", and a
                # warning in a log is not something that survives a deployment.
                raise TransientError(
                    f"WAN_MODEL_{mode.upper()}={override!r} is not published by "
                    f"{OFFICIAL_ORG.rstrip('/')}. Set "
                    "WAN_ALLOW_THIRD_PARTY_WEIGHTS=true to override.",
                    user_message="The render engine is misconfigured on this server.",
                )
            return override

        by_mode = MODEL_IDS.get(s.wan_task)
        if by_mode is None:
            raise TransientError(
                f"Unknown WAN_TASK {s.wan_task!r}; expected one of {sorted(MODEL_IDS)}",
                user_message="The render engine is misconfigured on this server.",
            )
        return by_mode[mode]

    def _cache_key(self, mode: str) -> str:
        s = settings()
        # Quantization and the LoRAs are baked into the resident weights, so a
        # change to either has to miss the cache rather than silently serve the
        # previously built pipeline.
        return (
            f"wan22:{mode}:{s.wan_task}:{s.wan_vram_profile}"
            f":{s.wan_quantization}:{int(s.wan_lightning)}"
            # The cache is installed as a hook on the resident transformers, so
            # a threshold change has to rebuild rather than be served the
            # pipeline that was built under the old one - which matters most
            # while ab_quality.py is sweeping thresholds back to back.
            f":{s.wan_cache}:{s.wan_cache_threshold}:{s.wan_cache_uncond_skip}"
        )

    def _build_pipeline(self, mode: str):
        """Build the text-to-video or image-to-video pipeline.

        The two modes are separate checkpoints, so this always loads fresh
        rather than sharing an in-memory instance between them. gpu.py's
        LRU-of-1 would evict one for the other anyway on a 24GB card - two
        quantized 27B pipelines do not co-exist there.
        """
        from ..config import configure_hf_cache, configure_hf_offline

        configure_hf_cache()
        configure_hf_offline(settings().hf_offline)

        torch = torch_module()
        s = settings()
        profile = VramProfile(s.wan_vram_profile)
        # Per mode, not per task: A14B keeps text- and image-conditioned weights
        # in separate repositories, so passing the mode through is what stops an
        # image job silently loading the text-to-video checkpoint.
        model_id = self._model_id(mode)

        try:
            from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
        except ImportError as exc:
            raise ModelUnavailableError(
                "diffusers is not installed - run `pip install -e \".[gpu]\"`"
            ) from exc

        log.info("wan22_loading", model=model_id, mode=mode, profile=profile.value)

        # Wan's VAE stays in fp32. In bf16 it produces visible colour banding
        # and occasional NaNs in the decoded frames.
        vae = AutoencoderKLWan.from_pretrained(
            model_id, subfolder="vae", dtype=torch.float32
        )

        pipeline_cls = WanImageToVideoPipeline if mode == "i2v" else WanPipeline

        # Quantize on the way in where possible - see _load_experts for why the
        # obvious ordering runs the host out of memory.
        experts = self._load_experts(model_id, mode, torch) or {}
        pipeline = pipeline_cls.from_pretrained(
            model_id, vae=vae, dtype=torch.bfloat16, **experts
        )

        # The fallback path, taken when the LoRAs are being fused. Order matters
        # and is easy to get wrong: adapters merge into the weights *before*
        # those weights are quantized. Quantizing first would leave the LoRA
        # maths running in bf16 against an fp8 base every step, and fusing into
        # an already-quantized tensor is not supported at all. It costs roughly
        # twice the peak host memory, which is the price of distillation.
        if s.wan_lightning:
            self._fuse_lightning(pipeline, mode)
            for name in ("transformer", "transformer_2"):
                self._quantize_module(
                    getattr(pipeline, name, None), s.wan_quantization, name
                )

        self._apply_cache(pipeline)

        # VAE decode is the memory peak, and it scales with frame count: 49
        # frames at 704px already reached 21.7GB of 23GB usable. A 5s clip is
        # 121 frames and would OOM outright. Tiling decodes in spatial chunks
        # and slicing one frame at a time, which caps the peak at the cost of a
        # little throughput.
        #
        # Both are settings rather than constants now: they were fixed when the
        # transformers were bf16, and fp8 weights leave several GB spare. Tiling
        # is the expensive half and the half that can seam, so it is the one
        # worth measuring. An OOM here is costly - it lands after the entire
        # denoising loop has been paid for - so the defaults stay conservative.
        vae = getattr(pipeline, "vae", None)
        if vae is not None:
            if s.wan_vae_tiling and hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
            if s.wan_vae_slicing and hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
            log.info(
                "vae_memory_configured",
                tiling=s.wan_vae_tiling,
                slicing=s.wan_vae_slicing,
            )

        apply_memory_strategy(pipeline, profile)
        apply_attention_backend(s.wan_attention_backend)
        if s.wan_compile:
            compile_transformers(pipeline)

        log.info("wan22_loaded", model=model_id, mode=mode)
        return pipeline

    def _fuse_lightning(self, pipeline, mode: str) -> None:
        """Merge the 4-step distillation LoRAs into the transformer weights.

        A14B denoises with two experts - a high-noise one for the early steps
        and a low-noise one for the rest, swapped at the boundary timestep - and
        each was distilled separately, so each gets its own adapter. Loading one
        LoRA onto both, or onto the wrong one, produces a video that degrades
        sharply halfway through rather than an obvious error.

        They are fused rather than left as live adapters: a merged weight costs
        nothing at inference, whereas an attached adapter adds two extra matmuls
        to every linear on every step, which is a strange price to pay on a
        change whose entire purpose is speed.
        """
        s = settings()
        folder = s.wan_lightning_i2v_dir if mode == "i2v" else s.wan_lightning_t2v_dir
        experts = (
            ("high_noise_model.safetensors", False),
            ("low_noise_model.safetensors", True),
        )

        for filename, into_second in experts:
            target = "transformer_2" if into_second else "transformer"
            if into_second and not hasattr(pipeline, "transformer_2"):
                continue
            try:
                pipeline.load_lora_weights(
                    s.wan_lightning_repo,
                    weight_name=f"{folder}/{filename}",
                    adapter_name="lightning",
                    load_into_transformer_2=into_second,
                )
                pipeline.fuse_lora(adapter_names=["lightning"], lora_scale=1.0)
                pipeline.unload_lora_weights()
            except Exception as exc:  # noqa: BLE001
                # Falling back to the base model is right: it is slower, not
                # broken. Failing the render because an accelerator is missing
                # would turn a performance problem into an outage.
                log.warning(
                    "lightning_load_failed",
                    target=target,
                    weight=f"{folder}/{filename}",
                    error=str(exc),
                )
                return
            log.info("lightning_fused", target=target, weight=filename)

    def _apply_cache(self, pipeline) -> None:
        """Cache transformer output across denoising steps.

        With step distillation ruled out, this is the largest remaining lever,
        and the reason it exists is that consecutive denoising steps compute
        nearly the same thing. Late in the schedule especially, the transformer
        output barely moves between steps, and the conditional and
        unconditional branches of guidance barely differ from each other. Both
        are pure redundancy, and neither needs the weights, the step count or
        the schedule to change.

        Applied to both experts. `transformer_2` handles the back half of the
        render on its own, so caching only the first leaves most of the
        schedule uncached - and the back half is exactly where the outputs are
        most similar and the caching pays best.

        This is an approximation, and the only change in the acceleration set
        that can become visible if the threshold is pushed. scripts/ab_quality.py
        exists to keep that decision measured.
        """
        s = settings()
        mode = (s.wan_cache or "none").lower()
        if mode == "none":
            return

        try:
            if mode == "faster":
                from diffusers import FasterCacheConfig

                config = FasterCacheConfig(
                    # Skip recomputing the unconditional branch on most steps.
                    # This is the half that targets guidance directly, which is
                    # what makes it worth more than block caching here.
                    unconditional_batch_skip_range=s.wan_cache_uncond_skip,
                    # False is correct: the distilled weights are not in use, so
                    # guidance really is being computed and really can be reused.
                    is_guidance_distilled=False,
                )
            else:
                from diffusers import FirstBlockCacheConfig

                config = FirstBlockCacheConfig(threshold=s.wan_cache_threshold)
        except ImportError as exc:
            log.warning("cache_unavailable", requested=mode, error=str(exc))
            return

        for name in ("transformer", "transformer_2"):
            module = getattr(pipeline, name, None)
            if module is None or not hasattr(module, "enable_cache"):
                continue
            try:
                module.enable_cache(config)
            except Exception as exc:  # noqa: BLE001
                # A render without the cache is slow, not wrong.
                log.warning("cache_failed", component=name, error=str(exc))
                continue
            log.info("cache_enabled", component=name, mode=mode)

    def _quantize_module(self, module, mode: str, label: str) -> bool:
        """Quantize one module's weights in place.

        This is what makes A14B possible on 24GB at all rather than a tuning
        choice: a 14B expert is ~28GB in bf16, which does not fit on the card
        with room for anything else, and there are two of them.

        Weight-only, so activations stay bf16 and the numerics of the attention
        and normalisation layers are untouched - that is the version of fp8 that
        does not visibly cost quality on a diffusion transformer.
        """
        if mode == "none" or module is None:
            return False
        try:
            from torchao.quantization import (
                Float8WeightOnlyConfig,
                Int8WeightOnlyConfig,
                quantize_,
            )
        except ImportError:
            log.warning("quantization_unavailable", requested=mode)
            return False

        config = Float8WeightOnlyConfig() if mode == "fp8" else Int8WeightOnlyConfig()
        try:
            quantize_(module, config)
        except Exception as exc:  # noqa: BLE001
            log.warning("quantization_failed", component=label, error=str(exc))
            return False
        log.info("quantized", component=label, mode=mode)
        return True

    def _load_experts(self, model_id: str, mode: str, torch):
        """Load the two experts one at a time, quantizing each as it arrives.

        The obvious version - let the pipeline load everything, then quantize -
        runs the host out of memory and gets the process killed with no
        traceback. Both experts are 14B, so holding both in bf16 before
        shrinking either needs ~55GB of system RAM on top of the text encoder
        and the fp32 shard buffers being read into.

        Loading one, quantizing it down to ~14GB, and only then loading the
        second roughly halves the peak. The pipeline is handed the finished
        modules rather than loading them itself.

        Returns None when the caller must load normally - either quantization
        is off, or the LoRAs are going to be fused, which has to happen against
        unquantized weights.
        """
        s = settings()
        if s.wan_quantization == "none" or s.wan_lightning:
            return None

        import gc
        import os

        from diffusers import WanTransformer3DModel

        # HF_HUB_OFFLINE is not enough here. Loading a *component* directly goes
        # through a shard resolver that calls the Hub's model_info API to check
        # the shards exist before downloading, and that check is gated on the
        # local_files_only argument rather than on the environment - so with the
        # env var set it raises OfflineModeIsEnabled instead of reading the
        # cache. The pipeline path never hits this because it snapshots the repo
        # to a local folder first, and a local folder short-circuits the check.
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"

        experts = {}
        for name in ("transformer", "transformer_2"):
            module = WanTransformer3DModel.from_pretrained(
                model_id,
                subfolder=name,
                dtype=torch.bfloat16,
                local_files_only=offline,
            )
            self._quantize_module(module, s.wan_quantization, name)
            experts[name] = module
            # The bf16 tensors quantize_ replaced are only actually released
            # once nothing references them, and the next expert is about to ask
            # for another 28GB.
            gc.collect()
        return experts

    def preflight(self) -> None:
        require_cuda()
        self._model_id()
        try:
            import diffusers  # noqa: F401
        except ImportError as exc:
            raise ModelUnavailableError(
                "diffusers is not installed on this worker"
            ) from exc

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.preflight()
        s = settings()

        mode = "i2v" if request.condition_image else "t2v"

        image = None
        if request.condition_image:
            try:
                from diffusers.utils import load_image
            except ImportError as exc:
                raise ModelUnavailableError("diffusers is not installed") from exc

            image = load_image(str(request.condition_image))

        try:
            from diffusers.utils import export_to_video
        except ImportError as exc:
            raise ModelUnavailableError("diffusers is not installed") from exc

        requested = request.duration_seconds or s.wan_max_seconds

        # How many passes this video takes.
        #
        # The model renders `wan_max_seconds` in one go and no more - it was
        # trained at that length and the positional encoding does not
        # extrapolate. Anything longer is built from segments, each conditioned
        # on the last frame of the one before it through the image-to-video
        # path, and concatenated.
        #
        # This used to be `min(requested, max_seconds)`, which silently rendered
        # five seconds for a thirty second request while the web app charged for
        # thirty. Taking payment for video that was never generated is the worst
        # failure this file could have, so the truncation is gone: either the
        # whole length is produced, or the job fails.
        segments = max(1, math.ceil(requested / s.wan_max_seconds))
        seg_seconds = requested / segments
        num_frames = snap_num_frames(seg_seconds, s.wan_max_seconds)

        short_edge = SHORT_EDGE_PX.get(request.resolution, s.wan_short_edge)
        width, height = resolve_dimensions(
            request.aspect_ratio, short_edge, multiple_of=16
        )

        # A segmented render needs the image-to-video pipeline from the second
        # segment onward, whatever the job started as. Loading both would put
        # two 27B mixtures in memory, so the text-to-video pipeline is only used
        # when the whole video is a single segment with no conditioning image.
        if segments > 1 or image is not None:
            mode = "i2v"

        pipeline = gpu_load(self._cache_key(mode), lambda: self._build_pipeline(mode))

        log.info(
            "wan22_generate_start",
            job_id=request.job_id,
            task=s.wan_task,
            mode=mode,
            segments=segments,
            num_frames=num_frames,
            seconds=round(requested, 2),
        )

        # The distilled weights carry the guidance internally, so the run is 4
        # steps at guidance 1.0 instead of 40 at 5.0. Dropping guidance is half
        # the saving on its own: above 1.0 the pipeline evaluates the
        # transformer twice per step, once conditioned and once not.
        distilled = s.wan_lightning
        steps = s.wan_distilled_steps if distilled else s.wan_inference_steps
        guidance = 1.0 if distilled else s.wan_guidance_scale

        frames: list = []
        carry = image

        for index in range(segments):
            call_kwargs = dict(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt or None,
                height=height,
                width=width,
                num_frames=num_frames,
                guidance_scale=guidance,
                num_inference_steps=steps,
                # Each segment gets its own generator, offset from the job's
                # seed. Reusing one generator would make every segment of a
                # seeded job identical; deriving them keeps the whole render
                # reproducible from the single seed the user chose.
                generator=make_generator(
                    None if request.seed is None else request.seed + index
                ),
            )
            # The second scale governs the low-noise expert, and has to be
            # dropped alongside the first or half the render pays for guidance
            # the distillation already removed. Asked of the pipeline rather
            # than of a task table, so a future single-expert model needs no
            # branch here.
            if hasattr(pipeline, "transformer_2"):
                call_kwargs["guidance_scale_2"] = guidance
            if carry is not None:
                call_kwargs["image"] = carry

            if segments > 1:
                log.info(
                    "wan22_segment",
                    job_id=request.job_id,
                    segment=index + 1,
                    of=segments,
                )

            try:
                produced = pipeline(**call_kwargs).frames[0]
            except Exception as exc:
                message = str(exc).lower()
                if "out of memory" in message or "cuda oom" in message:
                    from ..gpu import unload

                    unload()
                    raise OutOfMemoryError(str(exc)) from exc
                raise TransientError(
                    f"Wan 2.2 inference failed on segment {index + 1} of {segments}: {exc}"
                ) from exc

            # Drop the first frame of every continuation. It is a reconstruction
            # of the conditioning image, so keeping it repeats the previous
            # segment's last frame and the join reads as a stutter.
            frames.extend(produced if index == 0 else produced[1:])

            # The next segment starts where this one ended.
            carry = produced[-1]

        output = frames

        output_path = request.workdir / "wan_output.mp4"
        export_to_video(output, str(output_path), fps=FPS)

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise TransientError("Wan 2.2 produced an empty output file")

        log.info("wan22_generate_done", job_id=request.job_id)

        return GenerationResult(
            video_path=output_path,
            # Video only - the model produces no audio track of its own.
            has_audio=False,
            metadata={
                "backend": self.name,
                "model": self._model_id(mode),
                "conditioning": "first_frame_i2v" if image is not None else "text_only",
                "segments": str(segments),
                "seconds": str(round(requested, 2)),
                "steps": str(steps),
                "guidance_scale": str(guidance),
                "distilled": str(distilled),
                "quantization": s.wan_quantization,
                "cache": s.wan_cache,
                "attention": s.wan_attention_backend or "default",
                "num_frames": str(len(output)),
                "fps": str(FPS),
                "resolution": f"{width}x{height}",
                "vram_profile": s.wan_vram_profile,
            },
        )
