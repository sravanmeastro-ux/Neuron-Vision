"""Patch CPython APIs that Ubuntu 22.04's python3.11 package is missing.

That distro package is 3.11.0rc1 (August 2022). It reports as 3.11, so
PyTorch 2.6+ dynamo polyfills call `sys.get_int_max_str_digits`, which only
landed in 3.11.0 final. The consumer then dies during `import diffusers`
before the GPU is touched, the job looks queued, and retries refund.

Import this module before torch or diffusers. Harmless on a real 3.11+.
"""

from __future__ import annotations

import sys

# CPython 3.11.0 default. See https://docs.python.org/3/library/sys.html
_DEFAULT_MAX_STR_DIGITS = 4300


if not hasattr(sys, "get_int_max_str_digits"):

    def get_int_max_str_digits() -> int:
        return _DEFAULT_MAX_STR_DIGITS

    def set_int_max_str_digits(maxdigits: int) -> None:  # noqa: ARG001
        return None

    sys.get_int_max_str_digits = get_int_max_str_digits  # type: ignore[attr-defined]
    sys.set_int_max_str_digits = set_int_max_str_digits  # type: ignore[attr-defined]
else:
    # sitecustomize may have installed lambda stubs whose signatures break
    # torch dynamo (`(maxdigits=None) != (maxdigits: int)`). Replace those.
    if getattr(sys.get_int_max_str_digits, "__name__", "") == "<lambda>":

        def get_int_max_str_digits() -> int:
            return _DEFAULT_MAX_STR_DIGITS

        def set_int_max_str_digits(maxdigits: int) -> None:  # noqa: ARG001
            return None

        sys.get_int_max_str_digits = get_int_max_str_digits  # type: ignore[attr-defined]
        sys.set_int_max_str_digits = set_int_max_str_digits  # type: ignore[attr-defined]
