"""Bench diagnostics: log Python garbage-collection pauses (enabled by IDCS_BRIDGE_SLOW_LOOP_MS)."""
import gc
import os
import time


def install(label, threshold_ms=10.0):
    if not os.environ.get('IDCS_BRIDGE_SLOW_LOOP_MS'):
        return
    started = {}

    def callback(phase, info):
        if phase == 'start':
            started['t'] = time.monotonic()
        elif 't' in started:
            ms = (time.monotonic() - started.pop('t')) * 1000
            if ms > threshold_ms:
                print(f'[{label}] gc generation {info.get("generation")} pause {ms:.1f} ms '
                      f'(collected {info.get("collected")})', flush=True)
    gc.callbacks.append(callback)


def freeze_startup(label):
    """Collect once, then move every object allocated so far to the permanent generation (gc.freeze).

    Full (generation-2) collections otherwise scan all imported modules, configs and models: 41-47 ms
    pauses in the motion owner and controller (rehearsal 2026-11-23) tripped 50 ms safety windows. Later
    collections only scan objects created after startup. Call after setup, before the control loop."""
    gc.collect()
    gc.freeze()
    # Young generations stay automatic (short); full collections only via maybe_full_collect() while idle:
    # even after the freeze they paused 31-35 ms during HIL motion (rehearsal 2026-11-23).
    gc.set_threshold(700, 10, 1_000_000)
    install(label)


_last_full = [time.monotonic()]


def maybe_full_collect(idle, every_s=10.0):
    """A full collection at most every ``every_s`` and only while ``idle`` (no real-motor session)."""
    now = time.monotonic()
    if idle and now - _last_full[0] >= every_s:
        _last_full[0] = now
        gc.collect()
