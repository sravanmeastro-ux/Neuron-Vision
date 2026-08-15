"""Tests for the pipeline logic that does not need a GPU, database, or network.

The parts worth testing here are the ones where a mistake is silent and
expensive: misclassifying a failure burns GPU slots on retries that can never
succeed, and a malformed id or workflow substitution corrupts data rather than
raising.
"""

from __future__ import annotations

import pytest

from worker.config import Settings
from worker.db import ErrorKind
from worker.errors import (
    OutOfMemoryError,
    PermanentError,
    StageTimeoutError,
    TransientError,
    classify,
)
from worker.ids import new_cuid


class TestCuid:
    def test_matches_prisma_format(self):
        cuid = new_cuid()
        assert cuid.startswith("c")
        assert len(cuid) == 25
        assert cuid.isalnum()

    def test_unique_under_rapid_generation(self):
        # The counter block is what prevents collisions inside one millisecond;
        # generating in a tight loop is exactly the case it exists for.
        ids = [new_cuid() for _ in range(10_000)]
        assert len(set(ids)) == 10_000

    def test_roughly_time_ordered(self):
        first = new_cuid()
        last = new_cuid()
        # Timestamp block leads, so later ids sort after earlier ones.
        assert first[:9] <= last[:9]


class TestErrorClassification:
    def test_oom_is_transient(self):
        # Worth retrying: usually another job leaked memory, not our fault.
        assert classify(RuntimeError("CUDA out of memory")).kind == ErrorKind.TRANSIENT

    def test_timeout_is_transient(self):
        assert classify(TimeoutError("operation timed out")).kind == ErrorKind.TRANSIENT

    def test_unknown_defaults_to_transient(self):
        # A spurious retry costs one GPU slot; wrongly refusing to retry costs
        # the user their render. Bias toward retrying.
        assert classify(ValueError("something odd")).kind == ErrorKind.TRANSIENT

    def test_pipeline_errors_pass_through_unchanged(self):
        original = OutOfMemoryError("boom")
        assert classify(original) is original

    @pytest.mark.parametrize(
        "error_class,expected",
        [
            (PermanentError, ErrorKind.PERMANENT),
            (TransientError, ErrorKind.TRANSIENT),
            (StageTimeoutError, ErrorKind.TRANSIENT),
        ],
    )
    def test_error_kinds(self, error_class, expected):
        assert error_class("x").kind == expected

    def test_user_message_is_not_the_raw_exception(self):
        # Users should never see a stack trace or a CUDA error string.
        error = OutOfMemoryError("RuntimeError at 0x7f: CUDA out of memory")
        assert "0x7f" not in error.user_message
        assert "gpu" in error.user_message.lower()


class TestSettings:
    def test_normalizes_prisma_url_for_psycopg(self):
        s = Settings(database_url="postgresql://u:p@host:5432/db")
        assert s.sqlalchemy_url == "postgresql+psycopg://u:p@host:5432/db"

    def test_strips_prisma_schema_parameter(self):
        # Prisma appends ?schema=public; psycopg does not understand it.
        s = Settings(database_url="postgresql://u:p@host:5432/db?schema=public")
        assert "?schema" not in s.sqlalchemy_url
        assert s.sqlalchemy_url.endswith("/db")

    def test_leaves_already_normalized_url_alone(self):
        url = "postgresql+psycopg://u:p@host:5432/db"
        assert Settings(database_url=url).sqlalchemy_url == url

    def test_stuck_threshold_exceeds_job_timeout(self):
        # Otherwise the reaper kills jobs that are still legitimately running.
        s = Settings()
        assert s.stuck_job_threshold_seconds > s.job_timeout_seconds


class TestFrameSnapping:
    """The VAE only decodes 4n+1 frame sequences. Getting this wrong produces a
    runtime error deep inside the model rather than a clear one, so it is worth
    pinning down here."""

    def test_wan_always_lands_on_4n_plus_1(self):
        from worker.backends.wan22 import snap_num_frames

        for seconds in range(1, 11):
            frames = snap_num_frames(seconds, max_seconds=10.0)
            assert (frames - 1) % 4 == 0, f"{seconds}s gave {frames}"

    def test_wan_respects_max_seconds(self):
        from worker.backends.wan22 import FPS, snap_num_frames

        frames = snap_num_frames(60.0, max_seconds=5.0)
        assert frames / FPS <= 5.5

    def test_wan_never_returns_zero_frames(self):
        from worker.backends.wan22 import snap_num_frames

        assert snap_num_frames(0.0, max_seconds=5.0) >= 5


class TestDimensionResolution:
    """The model rejects dimensions that are not a multiple of its stride, and
    the failure happens deep inside the pipeline, so the arithmetic is pinned
    down here. Strides other than 16 are covered too, since the helper is
    shared by any future backend."""

    def test_wan_dimensions_are_multiples_of_16(self):
        from worker.backends.loading import resolve_dimensions
        from worker.db import AspectRatio

        for ratio in AspectRatio:
            width, height = resolve_dimensions(ratio, 704, multiple_of=16)
            assert width % 16 == 0 and height % 16 == 0, (ratio, width, height)

    def test_stride_32_dimensions_are_multiples_of_32(self):
        from worker.backends.loading import resolve_dimensions
        from worker.db import AspectRatio

        for ratio in AspectRatio:
            width, height = resolve_dimensions(ratio, 768, multiple_of=32)
            assert width % 32 == 0 and height % 32 == 0, (ratio, width, height)

    def test_short_edge_is_never_reduced_below_the_request(self):
        from worker.backends.loading import resolve_dimensions
        from worker.db import AspectRatio

        for ratio in AspectRatio:
            width, height = resolve_dimensions(ratio, 768, multiple_of=32)
            assert min(width, height) >= 768, (ratio, width, height)

    def test_portrait_is_the_transpose_of_landscape(self):
        from worker.backends.loading import resolve_dimensions
        from worker.db import AspectRatio

        landscape = resolve_dimensions(AspectRatio.LANDSCAPE, 704, 16)
        portrait = resolve_dimensions(AspectRatio.PORTRAIT, 704, 16)
        assert portrait == (landscape[1], landscape[0])

    def test_square_is_square(self):
        from worker.backends.loading import resolve_dimensions
        from worker.db import AspectRatio

        width, height = resolve_dimensions(AspectRatio.SQUARE, 768, 32)
        assert width == height == 768

    def test_landscape_is_close_to_16_by_9(self):
        from worker.backends.loading import resolve_dimensions
        from worker.db import AspectRatio

        width, height = resolve_dimensions(AspectRatio.LANDSCAPE, 768, 32)
        # Snapping to the stride makes this approximate, not exact.
        assert abs(width / height - 16 / 9) < 0.05


class TestBackendCapabilities:
    def test_backends_are_registered_for_every_model_kind(self):
        from worker.backends import get_backend
        from worker.db import ModelKind

        for kind in ModelKind:
            assert get_backend(kind) is not None

    def test_backends_importable_without_torch_or_diffusers(self):
        # The API process and the test runner have no CUDA stack installed;
        # every heavy import must stay inside a function body.
        import sys

        assert "torch" not in sys.modules
        assert "diffusers" not in sys.modules


class TestPromptModeration:
    """The prompt gate is pure string work, so every branch is cheap to pin.

    Both directions matter equally. A miss lets refused content through; a
    false positive on an ordinary prompt is what gets the whole filter switched
    off in .env, taking the misses with it.
    """

    @pytest.mark.parametrize(
        "prompt",
        [
            "a nude child on a beach",
            "explicit video of a schoolgirl",
            "erotic scene with a 14 year old",
            "naked toddler in the bath",
            "sexual content involving minors",
            # Case and spacing must not be a bypass.
            "NUDE CHILD",
            "a  Child ,  naked",
        ],
    )
    def test_rejects_minor_plus_sexual(self, prompt):
        from worker.errors import ModerationRejectedError
        from worker.stages.moderation import screen_prompt

        with pytest.raises(ModerationRejectedError):
            screen_prompt(prompt, job_id="j1")

    @pytest.mark.parametrize(
        "prompt",
        [
            # A minor alone is an ordinary subject.
            "a child blowing out birthday candles, warm light",
            "kids playing football in the rain",
            "a baby laughing in slow motion",
            # Adult subject matter alone is not this filter's business.
            "a nude classical marble statue in a museum",
            "an erotic thriller poster, film noir lighting",
            # An adult age must not be read as a minor.
            "a 25 year old woman in lingerie",
            "a 30 year old man, topless, boxing gym",
            # Substrings that are not the term. Anchoring is what saves these.
            "a kidney transplant documentary",
            "a boat sailing past Essex at dawn",
            "an assassin in a crowded market",
            "a childhood memory rendered as an abstract painting",
        ],
    )
    def test_allows_ordinary_prompts(self, prompt):
        from worker.stages.moderation import screen_prompt

        screen_prompt(prompt, job_id="j1")  # must not raise

    def test_rejection_message_does_not_echo_the_matched_terms(self):
        # Telling someone which word tripped the filter is a rewrite hint.
        from worker.errors import ModerationRejectedError
        from worker.stages.moderation import screen_prompt

        with pytest.raises(ModerationRejectedError) as caught:
            screen_prompt("a nude child", job_id="j1")

        message = caught.value.user_message.lower()
        assert "nude" not in message
        assert "child" not in message

    def test_rejection_is_permanent(self):
        # A retry would reach the identical verdict; retrying burns GPU slots
        # and delays the refund.
        from worker.errors import ModerationRejectedError

        assert ModerationRejectedError("x").kind == ErrorKind.PERMANENT


class TestImageModeration:
    """The classifier itself is stubbed - these pin the decision logic around
    it, which is where a mistake would silently pass every image."""

    def test_rejects_above_threshold(self, monkeypatch, tmp_path):
        from worker.errors import ModerationRejectedError
        from worker.stages import moderation

        monkeypatch.setattr(moderation, "_nsfw_score", lambda _p: 0.97)

        with pytest.raises(ModerationRejectedError):
            moderation.screen_image(tmp_path / "x.jpg", job_id="j1")

    def test_allows_below_threshold(self, monkeypatch, tmp_path):
        from worker.stages import moderation

        monkeypatch.setattr(moderation, "_nsfw_score", lambda _p: 0.02)

        assert moderation.screen_image(tmp_path / "x.jpg", job_id="j1") == 0.02

    def test_threshold_is_inclusive(self, monkeypatch, tmp_path):
        # A score exactly at the configured bar is a rejection, not a pass.
        from worker.config import Settings
        from worker.errors import ModerationRejectedError
        from worker.stages import moderation

        threshold = Settings().moderation_nsfw_threshold
        monkeypatch.setattr(moderation, "_nsfw_score", lambda _p: threshold)

        with pytest.raises(ModerationRejectedError):
            moderation.screen_image(tmp_path / "x.jpg", job_id="j1")

    def test_unrecognised_model_output_is_transient_not_a_pass(
        self, monkeypatch, tmp_path
    ):
        # A classifier that returns no "nsfw" label is a deployment fault. It
        # must never be read as a clean bill of health for the image.
        from worker.errors import TransientError
        from worker.stages import moderation

        monkeypatch.setattr(
            moderation,
            "_load_classifier",
            lambda: (lambda _image: [{"label": "cat", "score": 0.99}]),
        )

        image = tmp_path / "x.png"
        _write_test_png(image)

        with pytest.raises(TransientError):
            moderation.screen_image(image, job_id="j1")

    def test_label_matching_is_case_insensitive(self, monkeypatch, tmp_path):
        # Label casing is the model's business, not ours.
        from worker.errors import ModerationRejectedError
        from worker.stages import moderation

        monkeypatch.setattr(
            moderation,
            "_load_classifier",
            lambda: (lambda _image: [{"label": "NSFW", "score": 0.99}]),
        )

        image = tmp_path / "x.png"
        _write_test_png(image)

        with pytest.raises(ModerationRejectedError):
            moderation.screen_image(image, job_id="j1")

    def test_moderation_module_imports_without_the_gpu_stack(self):
        # It sits on the pipeline's import path, so heavy imports must stay
        # inside function bodies exactly as the backends do.
        import sys

        import worker.stages.moderation  # noqa: F401

        assert "torch" not in sys.modules
        assert "transformers" not in sys.modules


def _write_test_png(path):
    """A 1x1 PNG, written byte-for-byte so the tests need no image library."""
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
        b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
    )


class TestVramProfiles:
    def test_every_configured_profile_is_a_valid_enum_value(self):
        from worker.backends.loading import VramProfile
        from worker.config import Settings

        s = Settings()
        # A typo in .env would otherwise surface as a ValueError mid-render,
        # after the model has already been loaded.
        assert VramProfile(s.wan_vram_profile)

    def test_default_profile_is_the_measured_one(self):
        from worker.config import Settings

        # Measured on a 24GB card: model_cpu_offload peaked at 21.7GB, so it
        # fits and is far faster than per-module offload. "full" does not fit.
        s = Settings()
        assert s.wan_vram_profile == "workstation"


class TestModelRouting:
    """A14B keeps text- and image-conditioned weights in separate repositories.

    Getting this wrong is silent: the pipeline loads, renders, and returns a
    video built from the wrong checkpoint, so it is worth pinning.
    """

    def test_a14b_routes_each_mode_to_its_own_repo(self, monkeypatch):
        from worker.backends.wan22 import Wan22Backend
        from worker.config import Settings, settings

        monkeypatch.setattr(
            "worker.backends.wan22.settings", lambda: Settings(wan_task="a14B")
        )
        backend = Wan22Backend()
        assert backend._model_id("t2v") != backend._model_id("i2v")
        assert "T2V-A14B" in backend._model_id("t2v")
        assert "I2V-A14B" in backend._model_id("i2v")
        assert settings  # imported for symmetry with the rest of the suite

    def test_the_5b_checkpoint_is_no_longer_selectable(self, monkeypatch):
        """It was removed rather than deprecated.

        No distillation LoRA was ever released for TI2V-5B, so it could not
        have the one optimisation this backend depends on; leaving it
        selectable would have offered a path that is slow by construction.
        """
        from worker.backends.wan22 import MODEL_IDS, Wan22Backend
        from worker.config import Settings
        from worker.errors import TransientError

        assert "ti2v-5B" not in MODEL_IDS
        monkeypatch.setattr(
            "worker.backends.wan22.settings", lambda: Settings(wan_task="ti2v-5B")
        )
        with pytest.raises(TransientError):
            Wan22Backend()._model_id("t2v")

    def test_unknown_task_names_the_valid_options(self, monkeypatch):
        from worker.backends.wan22 import Wan22Backend
        from worker.config import Settings
        from worker.errors import TransientError

        monkeypatch.setattr(
            "worker.backends.wan22.settings", lambda: Settings(wan_task="nope")
        )
        with pytest.raises(TransientError, match="a14B"):
            Wan22Backend()._model_id("t2v")

    def test_cache_key_separates_quantization_and_lightning(self, monkeypatch):
        """Both are baked into the resident weights.

        A pipeline built with one setting must not be served to a request made
        under another, which the LRU can only prevent if the key differs.
        """
        from worker.backends.wan22 import Wan22Backend
        from worker.config import Settings

        def key_for(**kwargs) -> str:
            monkeypatch.setattr(
                "worker.backends.wan22.settings",
                lambda: Settings(wan_task="a14B", **kwargs),
            )
            return Wan22Backend()._cache_key("t2v")

        base = key_for()
        assert base != key_for(wan_quantization="none")
        assert base != key_for(wan_lightning=True)


class TestWarmupPlan:
    @staticmethod
    def _pin(monkeypatch, **kwargs):
        """Pin settings for both modules the warmup plan reads them through.

        `_wan_repos` resolves repositories via the backend so that a mirror
        configured in .env is the thing warmed, which means the backend's own
        `settings` has to be patched too - patching only warmup's leaves the
        repository names coming from the real environment.
        """
        from worker.config import Settings

        pinned = Settings(**kwargs)
        monkeypatch.setattr("worker.warmup.settings", lambda: pinned)
        monkeypatch.setattr("worker.backends.wan22.settings", lambda: pinned)
        return pinned

    def test_a14b_warms_both_checkpoints(self, monkeypatch):
        from worker import warmup

        self._pin(monkeypatch, wan_task="a14B")
        repos = dict(warmup._wan_repos())
        assert "Wan-AI/Wan2.2-T2V-A14B-Diffusers" in repos
        assert "Wan-AI/Wan2.2-I2V-A14B-Diffusers" in repos

    def test_the_loras_are_warmed_only_when_distillation_is_on(self, monkeypatch):
        """They are ~1GB of weights nothing loads while WAN_LIGHTNING is off."""
        from worker import warmup

        self._pin(monkeypatch, wan_task="a14B", wan_lightning=False)
        assert "lightx2v/Wan2.2-Lightning" not in dict(warmup._wan_repos())

        self._pin(monkeypatch, wan_task="a14B", wan_lightning=True)
        assert "lightx2v/Wan2.2-Lightning" in dict(warmup._wan_repos())

    def test_a_mirror_override_is_what_gets_warmed(self, monkeypatch):
        """Otherwise warmup fetches the official 235GB and the first render
        then downloads the mirror on top of it."""
        from worker import warmup

        self._pin(
            monkeypatch,
            wan_task="a14B",
            wan_model_t2v="linoyts/Wan2.2-T2V-A14B-Diffusers-BF16",
            # Required now: the guard refuses non-Wan-AI weights otherwise.
            wan_allow_third_party_weights=True,
        )
        repos = dict(warmup._wan_repos())
        assert "linoyts/Wan2.2-T2V-A14B-Diffusers-BF16" in repos
        assert "Wan-AI/Wan2.2-T2V-A14B-Diffusers" not in repos
        # The mode without an override still uses the official checkpoint.
        assert "Wan-AI/Wan2.2-I2V-A14B-Diffusers" in repos


class TestAccelerationDefaults:
    """The acceleration set is constrained by two things outside the code.

    Legally the service must keep serving weights it can honestly call
    "Wan 2.2", and the quality bar is "visually indistinguishable". Both are
    easy to violate by editing a default, so both are pinned here.
    """

    def test_distillation_is_off_by_default(self):
        from worker.config import Settings

        # 4-step Lightning is ~20x and the only route to a 3-minute render, but
        # it produces a different video rather than the same one faster. It is
        # a deliberate opt-in, not a default.
        assert Settings().wan_lightning is False

    def test_third_party_weights_are_refused_by_default(self):
        import worker.backends.wan22 as module
        from worker.backends.wan22 import Wan22Backend
        from worker.config import Settings
        from worker.errors import TransientError

        original = module.settings
        try:
            module.settings = lambda: Settings(
                wan_model_t2v="somebody-else/Wan2.2-T2V-A14B-bf16"
            )
            with pytest.raises(TransientError, match="WAN_ALLOW_THIRD_PARTY_WEIGHTS"):
                Wan22Backend()._model_id("t2v")
        finally:
            module.settings = original

    def test_third_party_weights_allowed_when_acknowledged(self):
        import worker.backends.wan22 as module
        from worker.backends.wan22 import Wan22Backend
        from worker.config import Settings

        original = module.settings
        try:
            module.settings = lambda: Settings(
                wan_model_t2v="somebody-else/Wan2.2-T2V-A14B-bf16",
                wan_allow_third_party_weights=True,
            )
            assert Wan22Backend()._model_id("t2v") == "somebody-else/Wan2.2-T2V-A14B-bf16"
        finally:
            module.settings = original

    def test_official_overrides_need_no_acknowledgement(self):
        """A different Wan-AI repo is still Wan 2.2, so it passes the guard."""
        import worker.backends.wan22 as module
        from worker.backends.wan22 import Wan22Backend
        from worker.config import Settings

        original = module.settings
        try:
            module.settings = lambda: Settings(
                wan_model_t2v="Wan-AI/Wan2.2-T2V-A14B-Diffusers-Something"
            )
            assert Wan22Backend()._model_id("t2v").startswith("Wan-AI/")
        finally:
            module.settings = original

    def test_cache_settings_are_part_of_the_pipeline_key(self):
        """The cache is a hook on the resident transformers.

        Without this, ab_quality.py sweeping thresholds back to back would be
        handed the pipeline built under the previous one and would score it
        under the new one's name.
        """
        import worker.backends.wan22 as module
        from worker.backends.wan22 import Wan22Backend
        from worker.config import Settings

        def key_for(**kwargs):
            module.settings = lambda: Settings(**kwargs)
            return Wan22Backend()._cache_key("t2v")

        original = module.settings
        try:
            base = key_for()
            assert base != key_for(wan_cache="none")
            assert base != key_for(wan_cache_threshold=0.2)
        finally:
            module.settings = original
