"""NeuronVision GPU worker: text/image-to-video generation pipeline.

Hugging Face is configured here, at package import, because both settings are
read by `huggingface_hub` into module constants when *it* is first imported.
Setting them later - inside a backend, say - silently has no effect, which
presents as a render that stalls on the network with the GPU idle and no disk
activity.

This is a deliberate import-time side effect. It only touches os.environ, and
it never overrides a value the operator set themselves.
"""

from .config import configure_hf_cache, configure_hf_offline, settings

__version__ = "0.1.0"

configure_hf_cache()
configure_hf_offline(settings().hf_offline)
