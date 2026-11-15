"""Restart-only CPython callback handoff policy; no native or device changes."""
import math
import sys


def switch_interval_ms(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not .5 <= value <= 5:
        raise ValueError('deepstream.resident.python_switch_interval_ms must be a finite number in0.5..5')
    return float(value)


def apply_resident_scheduling(settings, *, setter=None):
    if settings.input_mode != 'resident':
        return None
    interval = switch_interval_ms(settings.resident_python_switch_interval_ms)
    (sys.setswitchinterval if setter is None else setter)(interval / 1000)
    return interval
