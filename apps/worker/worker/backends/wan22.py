"""Wan video backend - direct diffusers inference.

Runs the diffusers Wan pipelines in-process rather than shelling out to the
upstream repo's `generate.py`. In-process is what lets gpu.py hold the model
resident between jobs and evict it deliberately when another is needed; a
subprocess would load and free gigabytes of weights on every single render.

The default engine is FusionX on Wan 2.1 14B: official Wan-AI Diffusers
checkpoints plus the FusionX LoRA (vrgamedevgirl84). That is a single dense
transformer, not the Wan 2.2 A14B mixture-of-experts pair. Text- and
image-conditioned generation are still separate repositories, so the mode
picks the repository as well as the pipeline class.

`WAN_TASK=a14B` still loads Wan 2.2 A14B (two experts, optional Lightning).
The product name is ANT-1 either way; the job records still say WAN22.

It does not fit on a 24GB card unquantized; see `_quantize`.
"""

from __future__ import annotations

import gc
import math

import structlog

from ..config import settings
from ..db import Resolution
from ..errors import (
    CudaContextError,
    ModelUnavailableError,
    OutOfMemoryError,
    TransientError,
    is_cuda_context_dead,
)
from ..gpu import load as gpu_load
from .base import GenerationRequest, GenerationResult
from .loading import (
    VramProfile,
    apply_attention_backend,
    apply_memory_strategy,
    compile_transformers,
    wrap_dit_inference_mode,
    make_generator,
    require_cuda,
    resolve_dimensions,
    torch_module,
)

log = structlog.get_logger(__name__)

# Diffusers-format conversions of the official weights, per task and per mode.
#
# fusionx-14B is a dense Wan 2.1 transformer. a14B is the Wan 2.2 MoE pair
# (transformer + transformer_2). I2V for Wan 2.1 is published as a 720P
# checkpoint; 480P jobs still use it rather than a second I2V repo.
MODEL_IDS = {
    "fusionx-14B": {
        "t2v": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "i2v": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
    },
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

# Wan 2.1 / FusionX is trained at 16fps with 4n+1 frames (81 for a 5s clip).
# 24fps was inflating a 3s job to 73 frames - the same sequence length as a
# 5s native clip, plus 50% more than the 2s job that survived on this 24GB
# laptop - and the denoise step then killed the CUDA context (`device not ready`).
FPS = 16
# The temporal VAE decodes 4n+1 frames.
FRAME_BASE = 4
FRAME_OFFSET = 1


def pipeline_mode_for_carry(carry) -> str:
    """Which Wan pipeline a segment needs.

    Image-to-video requires a start frame. A text-only opening segment (no
    reference image, and not a continuation) must stay on text-to-video,
    otherwise `WanImageToVideoPipeline` raises for a missing `image`.
    """
    return "i2v" if carry is not None else "t2v"


def frame_as_condition_image(frame):
    """Turn a decoded frame into something Wan I2V will accept.

    The pipeline emits numpy arrays. `WanImageToVideoPipeline` only accepts
    `PIL.Image.Image` or `torch.Tensor`, so handing the last frame through
    unchanged fails the second segment of every multi-pass render.
    """
    if frame is None:
        return None

    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame

    try:
        import torch

        if isinstance(frame, torch.Tensor):
            return frame
    except ImportError:
        pass

    import numpy as np

    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255)
    return Image.fromarray(arr.astype("uint8"))


def snap_num_frames(target_seconds: float, max_seconds: float) -> int:
    raw = int(round(min(target_seconds, max_seconds) * FPS))
    n = max(1, -(-(raw - FRAME_OFFSET) // FRAME_BASE))  # ceil division
    return FRAME_BASE * n + FRAME_OFFSET


def pipeline_has_second_expert(pipeline) -> bool:
    """True only when a low-noise expert is actually loaded.

    Wan 2.1 / FusionX uses the same `WanPipeline` class as Wan 2.2. That class
    always declares `transformer_2`, so `hasattr` is true even when the
    attribute is None. Passing `guidance_scale_2` in that case raises.
    """
    return getattr(pipeline, "transformer_2", None) is not None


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
                # keeps serving Wan-AI checkpoints (plus documented adapters),
                # and a warning in a log is not something that survives a
                # deployment.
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

    def _expert_id(self, mode: str = "t2v") -> str | None:
        """Optional finetune that replaces the two transformer experts.

        None means use the stock Wan-AI experts inside `_model_id`. A third-party
        repo (AnimeGen, a bf16 mirror of the experts only) is refused unless
        `wan_allow_third_party_weights` is on, same rule as the full override.
        """
        s = settings()
        expert = s.wan_expert_i2v if mode == "i2v" else s.wan_expert_t2v
        if not expert:
            return None
        if not (expert.startswith(OFFICIAL_ORG) or s.wan_allow_third_party_weights):
            raise TransientError(
                f"WAN_EXPERT_{mode.upper()}={expert!r} is not published by "
                f"{OFFICIAL_ORG.rstrip('/')}. Set "
                "WAN_ALLOW_THIRD_PARTY_WEIGHTS=true to override.",
                user_message="The render engine is misconfigured on this server.",
            )
        return expert

    def _transformer_names(self) -> tuple[str, ...]:
        """Which transformer modules this task actually has.

        Wan 2.2 A14B is a pair (high-noise + low-noise). FusionX / Wan 2.1 14B
        is a single dense transformer; asking for transformer_2 there 404s
        the Hub and fails the load.
        """
        if settings().wan_task == "a14B":
            return ("transformer", "transformer_2")
        return ("transformer",)

    def _uses_fusionx(self) -> bool:
        return bool(settings().wan_fusionx) and settings().wan_task != "a14B"

    def _cache_key(self, mode: str) -> str:
        s = settings()
        # Quantization, LoRAs and which finetune is baked into the resident
        # weights, so a change to any of them has to miss the cache.
        expert = self._expert_id(mode) or "stock"
        fusionx_weight = (
            s.wan_fusionx_i2v_weight if mode == "i2v" else s.wan_fusionx_t2v_weight
        )
        return (
            f"wan22:{mode}:{s.wan_task}:{expert}:{s.wan_vram_profile}"
            f":{s.wan_quantization}:{int(s.wan_lightning)}:{int(self._uses_fusionx())}"
            f":{fusionx_weight}:{s.wan_flow_shift}:{s.wan_cache}:{s.wan_cache_threshold}"
            f":{s.wan_cache_uncond_skip}:{s.wan_attention_backend}"
            f":{int(s.wan_compile)}:{int(s.wan_cuda_graphs)}:{int(s.wan_inference_mode)}"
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

        pipeline_cls = WanImageToVideoPipeline if mode == "i2v" else WanPipeline

        # Quantize on the way in where possible - see _load_experts for why the
        # obvious ordering runs the host out of memory. When Lightning is on,
        # that same path fuses each expert's LoRA before shrinking it, so the
        # host never holds both in bf16.
        #
        # VAE is loaded after the experts so the peak during expert 2 is
        # "quantized expert 1 + bf16 expert 2", not that plus an fp32 VAE.
        # The VAE itself stays fp32: in bf16 it bands colour and occasionally
        # emits NaNs in the decoded frames.
        experts = self._load_experts(model_id, mode, torch) or {}
        vae = AutoencoderKLWan.from_pretrained(
            model_id, subfolder="vae", torch_dtype=torch.float32
        )
        pipeline = pipeline_cls.from_pretrained(
            model_id, vae=vae, torch_dtype=torch.bfloat16, **experts
        )

        # Quantization is off, so adapters were not fused on the way in.
        # Fuse against the fully loaded pipeline, then quantize if configured.
        if not experts:
            if self._uses_fusionx():
                self._fuse_fusionx(pipeline, mode)
            elif s.wan_lightning:
                self._fuse_lightning(pipeline, mode)
            for name in self._transformer_names():
                self._quantize_module(
                    getattr(pipeline, name, None), s.wan_quantization, name
                )

        self._apply_flow_shift(pipeline)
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

        apply_memory_strategy(
            pipeline,
            profile,
            pin_dit=s.wan_compile or s.wan_cuda_graphs or s.wan_inference_mode,
        )
        apply_attention_backend(s.wan_attention_backend, pipeline)
        if s.wan_inference_mode:
            wrap_dit_inference_mode(pipeline)
        if s.wan_compile:
            compile_transformers(
                pipeline,
                profile,
                cuda_graphs=s.wan_cuda_graphs,
                cache=s.wan_cache,
            )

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

    def _fuse_fusionx(self, pipeline, mode: str) -> None:
        """Merge the FusionX LoRA into the Wan 2.1 transformer.

        FusionX is published as both a full ComfyUI checkpoint and a LoRA on
        the official Wan 2.1 14B weights. The LoRA is what Diffusers can load
        without a Comfy graph. It is fused rather than left live for the same
        reason Lightning is: an attached adapter costs matmuls on every step.
        """
        s = settings()
        weight = (
            s.wan_fusionx_i2v_weight if mode == "i2v" else s.wan_fusionx_t2v_weight
        )
        try:
            pipeline.load_lora_weights(
                s.wan_fusionx_repo,
                weight_name=weight,
                adapter_name="fusionx",
            )
            pipeline.fuse_lora(adapter_names=["fusionx"], lora_scale=1.0)
            pipeline.unload_lora_weights()
        except Exception as exc:  # noqa: BLE001
            log.warning("fusionx_load_failed", weight=weight, error=str(exc))
            return
        log.info("fusionx_fused", weight=weight)

    def _fuse_fusionx_into_module(self, module, mode: str) -> bool:
        """Fuse FusionX into a standalone transformer before quantization."""
        import os

        from diffusers import WanPipeline

        s = settings()
        weight = (
            s.wan_fusionx_i2v_weight if mode == "i2v" else s.wan_fusionx_t2v_weight
        )
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        try:
            state_dict = WanPipeline.lora_state_dict(
                s.wan_fusionx_repo,
                weight_name=weight,
                local_files_only=offline,
            )
            metadata = None
            if isinstance(state_dict, tuple):
                state_dict, metadata = state_dict
            WanPipeline.load_lora_into_transformer(
                state_dict,
                transformer=module,
                adapter_name="fusionx",
                metadata=metadata,
            )
            if hasattr(module, "fuse_lora"):
                module.fuse_lora(adapter_names=["fusionx"], lora_scale=1.0)
            if hasattr(module, "unload_lora"):
                module.unload_lora()
            elif hasattr(module, "unload_lora_weights"):
                module.unload_lora_weights()
        except Exception as exc:  # noqa: BLE001
            log.warning("fusionx_load_failed", weight=weight, error=str(exc))
            return False
        log.info("fusionx_fused", weight=weight)
        return True

    def _apply_flow_shift(self, pipeline) -> None:
        """Set the flow-matching shift FusionX (and Wan 2.1) were tuned with.

        Official Wan 2.1 uses 3.0 at 480p and 5.0 at 720p. FusionX's card
        recommends 2.0. 0 disables the override and keeps the checkpoint's
        scheduler as shipped.
        """
        s = settings()
        if s.wan_flow_shift <= 0:
            return
        try:
            from diffusers import UniPCMultistepScheduler

            pipeline.scheduler = UniPCMultistepScheduler.from_config(
                pipeline.scheduler.config,
                flow_shift=s.wan_flow_shift,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "flow_shift_failed",
                shift=s.wan_flow_shift,
                error=str(exc),
            )
            return
        log.info("flow_shift_applied", shift=s.wan_flow_shift)

    def _fuse_lightning_into_module(self, module, filename: str, folder: str) -> bool:
        """Fuse one Lightning LoRA into a standalone transformer.

        Used by `_load_experts` so each expert can be distilled and quantized
        before the next one is loaded. The pipeline-level `_fuse_lightning`
        cannot do that: it needs both experts already resident.
        """
        import os

        from diffusers import WanPipeline

        s = settings()
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        try:
            state_dict = WanPipeline.lora_state_dict(
                s.wan_lightning_repo,
                weight_name=f"{folder}/{filename}",
                local_files_only=offline,
            )
            metadata = None
            if isinstance(state_dict, tuple):
                state_dict, metadata = state_dict
            WanPipeline.load_lora_into_transformer(
                state_dict,
                transformer=module,
                adapter_name="lightning",
                metadata=metadata,
            )
            if hasattr(module, "fuse_lora"):
                module.fuse_lora(adapter_names=["lightning"], lora_scale=1.0)
            if hasattr(module, "unload_lora"):
                module.unload_lora()
            elif hasattr(module, "unload_lora_weights"):
                module.unload_lora_weights()
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "lightning_load_failed",
                weight=f"{folder}/{filename}",
                error=str(exc),
            )
            return False
        log.info("lightning_fused", target=filename)
        return True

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
                    # Lightning and FusionX both run at CFG 1.0, so there is no
                    # unconditional pass to skip a second time.
                    is_guidance_distilled=s.wan_lightning or self._uses_fusionx(),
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

        This is what makes a 14B transformer possible on 24GB at all rather
        than a tuning choice: the dense Wan 2.1 14B is ~28GB in bf16.

        `Float8WeightOnlyConfig` only stores the weights in fp8. On this
        torchao it then dequantizes each linear back to the original dtype and
        runs `torch.matmul` - a full DiT step takes tens of minutes and the
        long kernel trips a CUDA unknown error on this laptop. Native inference
        fp8 quantizes activations as well and uses `torch._scaled_mm`.
        """
        if mode == "none" or module is None:
            return False
        try:
            from torchao.quantization import (
                Float8DynamicActivationFloat8WeightConfig,
                Int8WeightOnlyConfig,
                quantize_,
            )
        except ImportError:
            log.warning("quantization_unavailable", requested=mode)
            return False

        torch = torch_module()
        # FusionX fuse can leave some linears in fp32. Native fp8 kernels
        # require bf16 weights.
        module.to(dtype=torch.bfloat16)

        applied = mode
        if mode == "fp8":
            # PerTensor, not PerRow: torchao rejects PerRow unless every
            # weight is already bf16 at inspect time, and the fused module
            # can still trip that even after the cast above.
            config = Float8DynamicActivationFloat8WeightConfig()
            applied = "fp8_scaled_mm"
        else:
            config = Int8WeightOnlyConfig()
        try:
            quantize_(module, config)
        except Exception as exc:  # noqa: BLE001
            log.warning("quantization_failed", component=label, error=str(exc))
            raise TransientError(
                f"Could not apply {mode} quantization to {label}: {exc}",
                user_message="The render engine could not fit this model on the GPU.",
            ) from exc
        log.info("quantized", component=label, mode=applied)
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

        Returns None when quantization is off and the pipeline must load the
        experts itself. Lightning used to take that path too, because LoRAs
        have to fuse against bf16 weights - but holding both experts in bf16
        at once is what OOMs a 64GB box. Fuse-then-quantize per expert instead.
        """
        s = settings()
        if s.wan_quantization == "none":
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

        lora_files = None
        if s.wan_lightning and not self._uses_fusionx():
            folder = s.wan_lightning_i2v_dir if mode == "i2v" else s.wan_lightning_t2v_dir
            lora_files = {
                "transformer": ("high_noise_model.safetensors", folder),
                "transformer_2": ("low_noise_model.safetensors", folder),
            }

        experts = {}
        for name in self._transformer_names():
            module = self._instantiate_expert(
                official_id=model_id,
                expert_id=self._expert_id(mode),
                name=name,
                torch=torch,
                offline=offline,
            )
            if self._uses_fusionx() and name == "transformer":
                self._fuse_fusionx_into_module(module, mode)
            elif lora_files is not None:
                filename, folder = lora_files[name]
                self._fuse_lightning_into_module(module, filename, folder)
            self._quantize_module(module, s.wan_quantization, name)
            experts[name] = module
            gc.collect()
        return experts

    def _instantiate_expert(
        self,
        official_id: str,
        expert_id: str | None,
        name: str,
        torch,
        offline: bool,
    ):
        """Load one MoE expert.

        AnimeGen-I2V ships Diffusers `transformer/` shards. AnimeGen-T2V ships
        Comfy-style `high_noise.safetensors` / `low_noise.safetensors` and needs
        the official config plus a state-dict swap. Stock Wan uses the official
        repo for both.
        """
        from diffusers import WanTransformer3DModel

        source = expert_id or official_id
        try:
            module = WanTransformer3DModel.from_pretrained(
                source,
                subfolder=name,
                torch_dtype=torch.bfloat16,
                local_files_only=offline,
            )
            if expert_id:
                log.info("expert_loaded_diffusers", repo=expert_id, component=name)
            return module
        except Exception as first:
            if not expert_id:
                raise

        filename = (
            "high_noise.safetensors" if name == "transformer" else "low_noise.safetensors"
        )
        try:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            path = hf_hub_download(
                expert_id, filename, local_files_only=offline
            )
            module = WanTransformer3DModel.from_pretrained(
                official_id,
                subfolder=name,
                torch_dtype=torch.bfloat16,
                local_files_only=offline,
            )
            state = load_file(path)
            if state and next(iter(state)).startswith("model."):
                state = {key.removeprefix("model."): value for key, value in state.items()}
            result = module.load_state_dict(state, strict=False)
            log.info(
                "expert_loaded_safetensors",
                repo=expert_id,
                file=filename,
                missing=len(result.missing_keys),
                unexpected=len(result.unexpected_keys),
            )
            return module
        except Exception as second:
            raise TransientError(
                f"Could not load expert {name} from {expert_id}: {second}"
            ) from first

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

        log.info(
            "wan22_generate_start",
            job_id=request.job_id,
            task=s.wan_task,
            segments=segments,
            num_frames=num_frames,
            fps=FPS,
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
        pipeline = None

        for index in range(segments):
            # Per segment, not once for the whole job: a 10s text prompt has
            # no opening frame, so segment 1 is t2v and segment 2 is i2v
            # conditioned on the last frame. Forcing i2v for every multi-segment
            # job was loading the image pipeline and then calling it with
            # image=None.
            mode = pipeline_mode_for_carry(carry)
            # gpu_load() evicts the previous checkpoint from its cache, but
            # Python will not free those ~30GB while this local still points
            # at them. A 10s job then held T2V and I2V at once and the OOM
            # killer SIGKILL'd the worker with no traceback.
            pipeline = None
            gc.collect()
            pipeline = gpu_load(
                self._cache_key(mode),
                lambda current=mode: self._build_pipeline(current),
            )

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
            # The second scale governs the low-noise expert. Wan 2.1 / FusionX
            # still *declares* transformer_2 on WanPipeline, so hasattr is true
            # even when the attribute is None and the dense pipeline then
            # rejects guidance_scale_2.
            if pipeline_has_second_expert(pipeline):
                call_kwargs["guidance_scale_2"] = guidance
            if carry is not None:
                call_kwargs["image"] = carry

            if segments > 1:
                log.info(
                    "wan22_segment",
                    job_id=request.job_id,
                    segment=index + 1,
                    of=segments,
                    mode=mode,
                )

            try:
                produced = pipeline(**call_kwargs).frames[0]
            except Exception as exc:
                message = str(exc).lower()
                if is_cuda_context_dead(exc):
                    raise CudaContextError(str(exc)) from exc
                if "out of memory" in message or "cuda oom" in message:
                    from ..gpu import unload

                    unload()
                    raise OutOfMemoryError(str(exc)) from exc
                raise TransientError(
                    f"Wan inference failed on segment {index + 1} of {segments}: {exc}"
                ) from exc

            # Drop the first frame of every continuation. It is a reconstruction
            # of the conditioning image, so keeping it repeats the previous
            # segment's last frame and the join reads as a stutter.
            frames.extend(produced if index == 0 else produced[1:])

            # The next segment starts where this one ended. Convert here:
            # produced frames are numpy arrays, and I2V rejects those.
            carry = frame_as_condition_image(produced[-1])

        output = frames

        output_path = request.workdir / "wan_output.mp4"
        export_to_video(output, str(output_path), fps=FPS)

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise TransientError("Wan produced an empty output file")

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
                "fusionx": str(self._uses_fusionx()),
                "flow_shift": str(s.wan_flow_shift),
                "quantization": s.wan_quantization,
                "cache": s.wan_cache,
                "attention": s.wan_attention_backend or "default",
                "num_frames": str(len(output)),
                "fps": str(FPS),
                "resolution": f"{width}x{height}",
                "vram_profile": s.wan_vram_profile,
            },
        )
