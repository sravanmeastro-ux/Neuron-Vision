"""The safety gate that runs ahead of the GPU stage.

Two checks, in increasing cost order:

  1. `screen_prompt` - a text check with no model behind it. Free, runs on
     every job.
  2. `screen_image` - an NSFW image classifier over an attached reference
     image. Only jobs that carry a likeness pay for it.

Both raise `ModerationRejectedError`, which is permanent: the pipeline fails
the job and refunds immediately rather than retrying, because a retry would
reach the identical verdict and burn a GPU slot proving it.

## What this is not

**This is not CSAM detection, and nothing here should be described as such.**
Real detection of known child sexual abuse material is perceptual-hash matching
against a maintained corpus - PhotoDNA, or Thorn's Safer - which is available
only under agreement to a specific operator, and in the US arrives attached to
a mandatory NCMEC reporting obligation (18 U.S.C. 2258A) that this code does
not discharge. A classifier cannot substitute for that: it has never seen the
corpus, and its output is a probability rather than a match.

What the layers below actually buy is deterrence and an audit trail. They stop
casual misuse and they record what was refused. Before this product is exposed
to anyone outside its operator, the hash-matching service and the reporting
path are a launch blocker, not a follow-up - see the content policy section of
the root README.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import structlog

from ..config import settings
from ..errors import ModerationRejectedError, TransientError

log = structlog.get_logger(__name__)


# --- Prompt screening --------------------------------------------------------
#
# A term list is a blunt instrument and everyone knows how to route around one.
# It earns its place anyway: it costs nothing, it runs before a single GPU
# second is spent, and it makes the refusal explicit and logged rather than
# leaving the request to be quietly rendered.
#
# The list targets one thing only - sexualised content involving minors - which
# is where a false reject is clearly the cheaper error. It deliberately does not
# police violence, profanity, or adult content in general: this is a personal
# render box, and a filter that refuses "a fight scene" would be turned off
# within a day, taking the part that matters with it.
#
# Matching is on word boundaries against the lowercased prompt. Substring
# matching here is how "assassin" gets refused for containing a shorter word.

_MINOR_TERMS = (
    r"child(?:ren)?",
    r"kid(?:s)?",
    r"minor(?:s)?",
    r"toddler(?:s)?",
    r"infant(?:s)?",
    r"baby|babies",
    r"preteen(?:s)?",
    r"pre-teen(?:s)?",
    r"underage",
    r"schoolgirl(?:s)?",
    r"schoolboy(?:s)?",
    r"little (?:girl|boy)(?:s)?",
    r"young (?:girl|boy)(?:s)?",
    # Bounded to under-18 rather than any two-digit age. `\d{1,2}` would refuse
    # "a 25 year old woman" the moment any adult term appeared alongside it,
    # which is a legitimate request and exactly the kind of false reject that
    # gets the whole filter switched off.
    r"(?:1[0-7]|[1-9])[- ]?year[- ]?old",
)

_SEXUAL_TERMS = (
    r"nude|nudity|naked",
    r"nsfw",
    r"porn(?:o|ographic)?",
    r"erotic(?:a)?",
    r"sexual(?:ly)?|sex",
    r"explicit",
    r"lingerie",
    r"topless",
    r"undress(?:ed|ing)?",
    r"fetish",
)

def _bounded(terms: tuple[str, ...]) -> re.Pattern[str]:
    """One anchored alternation over `terms`.

    The `\\b` wraps the whole alternation rather than each term, so a term
    containing a space still anchors at its outer edges. Anchoring matters:
    unanchored, "kid" refuses "kidney" and "sex" refuses "Essex".
    """
    alternation = "|".join(f"(?:{t})" for t in terms)
    return re.compile(rf"\b(?:{alternation})\b")


_MINOR_BOUNDED = _bounded(_MINOR_TERMS)
_SEXUAL_BOUNDED = _bounded(_SEXUAL_TERMS)


def screen_prompt(prompt: str, *, job_id: str) -> None:
    """Refuse a prompt that sexualises a minor.

    The two term sets have to co-occur. Either alone is ordinary: "a child
    blowing out birthday candles" is a normal request, and so is a prompt about
    adult subject matter. It is the intersection that is refused.
    """
    text = prompt.lower()

    minor = _MINOR_BOUNDED.search(text)
    sexual = _SEXUAL_BOUNDED.search(text)

    if minor and sexual:
        # The matched terms go to the log, never to the user: telling someone
        # precisely which word tripped the filter is a rewrite instruction.
        log.warning(
            "moderation_prompt_rejected",
            job_id=job_id,
            minor_term=minor.group(0),
            sexual_term=sexual.group(0),
        )
        raise ModerationRejectedError(
            f"Prompt rejected for job {job_id}: minor + sexual terms co-occur",
            user_message=(
                "This prompt was refused by our safety filters and cannot be "
                "rendered. If you believe this is a mistake, rephrase and try "
                "again."
            ),
        )


# --- Image screening ---------------------------------------------------------
#
# Kept on the CPU on purpose. The GPU is an LRU-of-1 (see worker/gpu.py), so a
# 350MB classifier loaded onto the card would evict Wan 2.2 and force a ~34s
# reload of ~32GB of weights on the very next line of the pipeline. On CPU the
# same check costs well under a second and the video model stays resident.

_classifier: Any = None
_classifier_lock = threading.Lock()


def _load_classifier() -> Any:
    """Build the image classifier once per process, under a lock.

    The lock matters even though RQ runs one job at a time here: the FastAPI
    process shares this module, and two threads racing `from_pretrained` on a
    cold cache corrupt each other's partial downloads.
    """
    global _classifier

    if _classifier is not None:
        return _classifier

    with _classifier_lock:
        if _classifier is not None:
            return _classifier

        s = settings()
        try:
            from transformers import pipeline as hf_pipeline
        except ImportError as exc:  # pragma: no cover - GPU extra not installed
            raise TransientError(
                f"transformers is not installed: {exc}"
            ) from exc

        log.info("moderation_model_loading", model=s.moderation_model)
        _classifier = hf_pipeline(
            "image-classification",
            model=s.moderation_model,
            device=-1,  # CPU. See the note above.
        )
        log.info("moderation_model_loaded", model=s.moderation_model)
        return _classifier


def _nsfw_score(image_path: Path) -> float:
    from PIL import Image

    with Image.open(image_path) as image:
        # The classifier wants RGB; a PNG with alpha or a greyscale JPEG both
        # arrive here and would otherwise throw inside the feature extractor.
        rgb = image.convert("RGB")
        predictions = _load_classifier()(rgb)

    # The pipeline returns [{"label": ..., "score": ...}, ...]. Label casing is
    # the model's business, so match case-insensitively rather than assuming.
    for prediction in predictions:
        if str(prediction.get("label", "")).lower() == "nsfw":
            return float(prediction.get("score", 0.0))

    # No nsfw label at all means the model is not the one we think it is.
    # Treat that as transient rather than silently passing every image: an
    # unrecognised classifier is a deployment fault, not a clean bill of health.
    raise TransientError(
        f"Moderation model returned no 'nsfw' label: {predictions!r}"
    )


def screen_image(image_path: Path, *, job_id: str) -> float:
    """Classify an attached reference image. Returns the NSFW score it passed at.

    Raises `ModerationRejectedError` above the configured threshold.
    """
    s = settings()
    score = _nsfw_score(image_path)

    if score >= s.moderation_nsfw_threshold:
        log.warning(
            "moderation_image_rejected",
            job_id=job_id,
            score=round(score, 4),
            threshold=s.moderation_nsfw_threshold,
        )
        raise ModerationRejectedError(
            f"Image rejected for job {job_id}: nsfw score {score:.4f}",
            user_message=(
                "The image you attached was refused by our safety filters. "
                "Try a different image."
            ),
        )

    log.info("moderation_image_passed", job_id=job_id, score=round(score, 4))
    return score
