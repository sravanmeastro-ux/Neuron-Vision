"""CUID generation.

Rows created by the worker (assets, job events, credit transactions) must carry
ids in the same format Prisma's @default(cuid()) produces on the web side, so
that nothing downstream can tell which service wrote a given row.

Layout, 25 characters total, matching cuid v1:
    c + timestamp(8) + counter(4) + fingerprint(4) + random(8)
"""

from __future__ import annotations

import os
import socket
import time
from functools import lru_cache
from threading import Lock

_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"
_BLOCK_SIZE = 4
_DISCRETE_VALUES = 36**_BLOCK_SIZE

_counter = 0
_counter_lock = Lock()


def _to_base36(number: int, pad: int) -> str:
    if number == 0:
        return "0" * pad
    digits = ""
    while number > 0:
        digits = _BASE36[number % 36] + digits
        number //= 36
    return digits[-pad:].rjust(pad, "0")


@lru_cache(maxsize=1)
def _fingerprint() -> str:
    """4-char machine identifier: 2 from the pid, 2 from the hostname.

    Two worker processes, or two boxes, can generate ids in the same
    millisecond; this is what keeps those apart.
    """
    pid_block = _to_base36(os.getpid(), 2)[-2:]

    hostname = socket.gethostname()
    host_sum = sum(ord(c) for c in hostname) + len(hostname) + 36
    host_block = _to_base36(host_sum, 2)[-2:]

    return pid_block + host_block


def _next_counter() -> int:
    global _counter
    with _counter_lock:
        _counter = (_counter + 1) % _DISCRETE_VALUES
        return _counter


def new_cuid() -> str:
    """Collision-resistant, roughly time-sortable id matching Prisma's format."""
    timestamp = _to_base36(int(time.time() * 1000), 8)
    counter = _to_base36(_next_counter(), _BLOCK_SIZE)
    random_block = _to_base36(
        int.from_bytes(os.urandom(8), "big") % (_DISCRETE_VALUES**2),
        _BLOCK_SIZE * 2,
    )
    return f"c{timestamp}{counter}{_fingerprint()}{random_block}"
