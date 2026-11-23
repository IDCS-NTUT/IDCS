"""Device-independent intent validation shared by real and simulated bridges."""
from __future__ import annotations

import math
from dataclasses import dataclass
from common.schemas import ControlIntent


def rates_have_motion(yaw_rate_rad_s: float, pitch_rate_rad_s: float) -> bool:
    return any(abs(value) > 1e-12 for value in (yaw_rate_rad_s, pitch_rate_rad_s))


@dataclass(frozen=True)
class IntentGateResult:
    accepted: bool
    reason: str
    stop_required: bool


class LiveIntentGate:
    """Fail-closed ordering, authority, and local-monotonic freshness gate."""

    def __init__(self, *, watchdog_ns: int, future_tolerance_ns: int = 25_000_000) -> None:
        if watchdog_ns <= 0:
            raise ValueError('watchdog_ns must be positive')
        self._watchdog_ns = watchdog_ns
        self._future_tolerance_ns = future_tolerance_ns
        self._last_sequence = -1
        self._last_observation_sequence = -1
        self._last_received_ns = None
        self._last_valid_until_ns = None
        self._stopped = True

    def accept(self, intent: ControlIntent, *, now_ns: int) -> IntentGateResult:
        if intent.mode != 'live':
            return IntentGateResult(False, 'non_live_intent', not self._stopped)
        if intent.issued_monotonic_ns > now_ns + self._future_tolerance_ns:
            return IntentGateResult(False, 'issued_in_future', not self._stopped)
        if intent.valid_until_monotonic_ns < now_ns:
            return IntentGateResult(False, 'intent_expired', not self._stopped)
        if intent.sequence <= self._last_sequence:
            return IntentGateResult(False, 'intent_out_of_order', not self._stopped)
        if intent.observation_sequence < self._last_observation_sequence:
            return IntentGateResult(False, 'observation_out_of_order', not self._stopped)
        rates = (intent.yaw_rate_rad_s, intent.pitch_rate_rad_s)
        if not all(math.isfinite(value) for value in rates):
            return IntentGateResult(False, 'non_finite_rate', not self._stopped)
        if rates_have_motion(*rates) and intent.reason not in {
                'tracking', 'coasting', 'position_limit_hold', 'idle_return', 'manual'}:
            return IntentGateResult(False, 'motion_reason_not_authorized', not self._stopped)
        self._last_sequence = intent.sequence
        self._last_observation_sequence = intent.observation_sequence
        self._last_received_ns = now_ns
        self._last_valid_until_ns = intent.valid_until_monotonic_ns
        # A zero-rate hold accepted while already stopped keeps the gate stopped: the intent watchdog guards
        # motion, and arming it for holds revoked HIL sessions before any movement (rehearsal 2026-11-23).
        # While moving, any accepted intent keeps the watchdog armed until the stop is confirmed.
        self._stopped = self._stopped and not rates_have_motion(*rates)
        return IntentGateResult(True, 'accepted', False)

    def watchdog_stop_required(self, *, now_ns: int) -> bool:
        if self._stopped or self._last_received_ns is None or self._last_valid_until_ns is None:
            return False
        return now_ns > min(self._last_valid_until_ns, self._last_received_ns + self._watchdog_ns)

    def mark_stopped(self) -> None:
        self._stopped = True

    @property
    def stopped(self) -> bool:
        return self._stopped

    def mark_command_sent(self, intent: ControlIntent) -> None:
        self._stopped = not rates_have_motion(intent.yaw_rate_rad_s, intent.pitch_rate_rad_s)
