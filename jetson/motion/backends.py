"""Motion interfaces and stable substitute. No serial, sockets or device imports."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol
from common.runtime_state import MotionIntent, RuntimeToken


NO_RETRY_TAG = '(operator fix required)'


class NoRetryFault(ValueError):
    """A real-backend fault that a retry cannot fix (operator action required, e.g. Yaw home). Soft mode latches it
    like strict mode instead of holding and re-arming every 300 ms; the next Enable after the fix recovers. The
    message carries NO_RETRY_TAG so owners that only see the fault text (the coordinator) can tell."""

    def __init__(self, message):
        super().__init__(f'{message} {NO_RETRY_TAG}')


def is_no_retry(fault) -> bool:
    return NO_RETRY_TAG in str(fault or '')


@dataclass(frozen=True)
class StopEvidence:
    confirmed: bool
    reason: str


@dataclass(frozen=True)
class PoseSample:
    sampled_ns: int
    yaw: float
    pitch: float
    yaw_rate: float
    pitch_rate: float
    hardware_available: bool = False
    yaw_sample_ns: int | None = None
    pitch_sample_ns: int | None = None

    def __post_init__(self):
        if type(self.sampled_ns) is not int or self.sampled_ns < 0 or not all(math.isfinite(v)
                for v in (self.yaw, self.pitch, self.yaw_rate, self.pitch_rate)):
            raise ValueError('invalid backend pose')
        if any(v is not None and (type(v) is not int or not 0<=v<=self.sampled_ns)
                for v in (self.yaw_sample_ns,self.pitch_sample_ns)):
            raise ValueError('invalid independent axis sample time')


@dataclass(frozen=True)
class MotionSubmission:
    """Pending backend work, never application/stop/physical motion proof."""
    token: RuntimeToken
    intent_sequence: int
    submission_id: str

    def __post_init__(self):
        if (not isinstance(self.token,RuntimeToken) or type(self.intent_sequence) is not int or self.intent_sequence<0
                or not isinstance(self.submission_id,str) or not 1<=len(self.submission_id)<=160):
            raise ValueError('invalid backend submission')


@dataclass(frozen=True)
class MotionApplication:
    """Actual sink completion supplied by a separately scoped backend adapter.

    For serial this means all configured writes completed, not firmware ACK,
    physical stop or confirmation that the requested mechanical rate occurred.
    """
    submission: MotionSubmission
    completed_ns: int

    def __post_init__(self):
        if not isinstance(self.submission,MotionSubmission) or type(self.completed_ns) is not int or self.completed_ns<0:
            raise ValueError('invalid backend application time')


class MotionBackend(Protocol):
    kind: str
    def prepare(self, token: RuntimeToken, now_ns: int) -> None: ...
    def apply(self, command: MotionIntent, now_ns: int) -> MotionSubmission | None: ...
    def sample(self, now_ns: int) -> PoseSample | None: ...
    def stop(self, now_ns: int) -> StopEvidence: ...


class DisabledBackend:
    kind = 'disabled'
    def prepare(self, token, now_ns):
        if token.backend != self.kind: raise ValueError('backend mismatch')
    def apply(self, command, now_ns): raise RuntimeError('motion disabled')
    def sample(self, now_ns): return None
    def stop(self, now_ns): return StopEvidence(True, 'disabled')


class SimulatedBackend:
    """Exact first-order rate response, independent of F6 or hardware gains.

    The command expires at its actual lease boundary even if no caller polls.
    A stop is immediate in this ideal substitute, not a physical brake claim.
    """
    kind = 'simulated'

    def __init__(self, *, response_s: float = .05, rate_limit: float = .8,
                 yaw_bounds=(-math.pi, math.pi), pitch_bounds=(-.2, 1.0)):
        if not math.isfinite(response_s) or response_s <= 0 or not math.isfinite(rate_limit) or rate_limit <= 0:
            raise ValueError('invalid simulated dynamics')
        if any(not all(math.isfinite(v) for v in b) or b[0] >= b[1] or not b[0] <= 0 <= b[1]
               for b in (yaw_bounds, pitch_bounds)):
            raise ValueError('invalid simulated travel bounds')
        self.response_s, self.rate_limit = response_s, rate_limit
        self.bounds = (yaw_bounds, pitch_bounds)
        self.position = [0., 0.]
        self.velocity = [0., 0.]
        self.demand = [0., 0.]
        self.now_ns = None
        self.expiry_ns = None
        self.token = None

    def prepare(self, token, now_ns):
        if token.backend != self.kind: raise ValueError('backend mismatch')
        self._advance(now_ns)
        self.token = token
        self.stop(now_ns)

    def _integrate(self, elapsed_ns, demand):
        dt = elapsed_ns / 1e9
        decay = math.exp(-dt / self.response_s)
        for axis in (0, 1):
            velocity = self.velocity[axis]
            self.position[axis] += demand[axis]*dt + (velocity-demand[axis])*self.response_s*(1-decay)
            self.velocity[axis] = demand[axis] + (velocity-demand[axis])*decay
            lower, upper = self.bounds[axis]
            if not lower <= self.position[axis] <= upper:
                self.position[axis] = max(lower, min(upper, self.position[axis]))
                self.velocity[axis] = 0.

    def _advance(self, now_ns):
        if type(now_ns) is not int or now_ns < 0: raise ValueError('invalid monotonic time')
        if self.now_ns is None: self.now_ns = now_ns
        if now_ns < self.now_ns: raise ValueError('backend clock regressed')
        if self.expiry_ns is not None and self.now_ns < self.expiry_ns < now_ns:
            self._integrate(self.expiry_ns-self.now_ns, self.demand)
            self.now_ns = self.expiry_ns
        if self.expiry_ns is not None and now_ns > self.expiry_ns:
            self.demand = [0., 0.]
        self._integrate(now_ns-self.now_ns, self.demand)
        self.now_ns = now_ns

    def apply(self, command, now_ns):
        if command.token != self.token: raise ValueError('backend epoch mismatch')
        if not command.intent.issued_monotonic_ns <= now_ns < command.intent.valid_until_monotonic_ns:
            raise ValueError('command not currently valid')
        self._advance(now_ns)
        rates = (command.intent.yaw_rate_rad_s, command.intent.pitch_rate_rad_s)
        self.demand = [max(-self.rate_limit, min(self.rate_limit, v)) for v in rates]
        self.expiry_ns = command.intent.valid_until_monotonic_ns

    def sample(self, now_ns):
        self._advance(now_ns)
        return PoseSample(now_ns, *self.position, *self.velocity)

    def stop(self, now_ns):
        self._advance(now_ns)
        self.demand = self.velocity = [0., 0.]
        self.expiry_ns = now_ns
        return StopEvidence(True, 'simulated stop applied')
