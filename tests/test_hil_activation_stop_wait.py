"""Soft mode waits (bounded) for the stop proof before re-activation; strict mode keeps the single check (2026-11-25)."""
import time
from types import SimpleNamespace
import pytest
from common import soft_check
from jetson.motion.hil_backend import RealMotionBackend


class Serial:
    def __init__(self, confirm_after):
        self.calls = 0; self.confirm_after = confirm_after; self.activated = None
    def stop(self):
        self.calls += 1
        return {'stopped': self.confirm_after is not None and self.calls >= self.confirm_after}
    def activate(self, lease):
        self.activated = lease


def backend(serial):
    now = time.monotonic_ns()
    return SimpleNamespace(activated=False, clock=time.monotonic_ns, grant=SimpleNamespace(expires_ns=now + 10**9),
                           ACTIVATION_STOP_WAIT_NS=RealMotionBackend.ACTIVATION_STOP_WAIT_NS, serial=serial,
                           token='t', _lease=lambda token, t, exp: ('lease', exp), paused=False, pause_started_ns=None)


def test_soft_mode_activates_once_the_stop_is_proven(monkeypatch):
    monkeypatch.setattr(soft_check, 'strict', lambda: False)
    s = Serial(confirm_after=3); b = backend(s); now = time.monotonic_ns()
    RealMotionBackend.renew(b, now, now + 300_000_000)
    assert s.calls == 3 and s.activated is not None and b.activated


def test_soft_mode_still_refuses_an_unproven_stop_after_the_bounded_wait(monkeypatch):
    monkeypatch.setattr(soft_check, 'strict', lambda: False)
    s = Serial(confirm_after=None); b = backend(s); now = time.monotonic_ns(); t0 = time.monotonic()
    with pytest.raises(ValueError, match='activation stop unconfirmed'):
        RealMotionBackend.renew(b, now, now + 300_000_000)
    assert s.activated is None and time.monotonic() - t0 < 0.3


def test_strict_mode_keeps_the_single_check(monkeypatch):
    monkeypatch.setattr(soft_check, 'strict', lambda: True)
    s = Serial(confirm_after=2); b = backend(s); now = time.monotonic_ns()
    with pytest.raises(ValueError, match='activation stop unconfirmed'):
        RealMotionBackend.renew(b, now, now + 300_000_000)
    assert s.calls == 1 and s.activated is None
