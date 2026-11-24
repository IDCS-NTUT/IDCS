"""Warn-instead-of-stop for motion-quality checks (user 2026-11-24: "I need none of these safety features ...
that's what the E-stop is for").

``check(tag, message)`` raises ValueError when ``resident_hil.tuning.strict_checks`` is on (the old behaviour,
also used by the tests); otherwise it prints one warning per tag at most every 2 s and returns, and the caller
continues (clamping where a value was out of range). Counters show how often each check would have stopped.
"""
from __future__ import annotations

from collections import Counter
import time

counts = Counter()
_last = {}


def strict() -> bool:
    from common import hil_timing
    return bool(hil_timing.tuning().strict_checks)


def check(tag: str, message: str) -> None:
    if strict():
        raise ValueError(message)
    counts[tag] += 1
    now = time.monotonic()
    if now - _last.get(tag, -1e9) >= 2.0:
        _last[tag] = now
        print(f'[soft-check] {tag} (x{counts[tag]}): {message}', flush=True)
