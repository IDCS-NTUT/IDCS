"""Camera-stage pose from the stage IMU gyro, for the video feedforward estimator (pure logic, no I/O).

Why (bench 2026-11-29, laptop session): the feedforward estimator forms the target's world angle as
``camera pose at frame capture + bearing error``. Its camera pose came from the motor encoders, but the camera
sits on the stage, which lags the motor (yaw ~115 ms, pitch ~40 ms of drive compliance) and, in pitch, turns only
0.72x the motor (pitch-stage rework). A static target then appeared to move at 54 % (yaw) / 78 % (pitch) of the
camera's own rate, and that false target rate was fed forward (oscillation on large pitch steps). The IMU sits on
the stage; its integrated gyro aligned at frame time cancels the image motion of a static target to ~2 px, and the
false rate drops to 0.005 / 0.007 rad/s (calibration sweeps cal-yaw/cal-pitch + imu-cal, 2026-11-29).

The angles are relative (gyro integration, anchored to the encoder pose when integration starts); the estimator
only needs them consistent within one integration ``generation``. Gyro bias is learned only while the encoders
have been still for ``static_window_ns``. Signs map the IMU into the controller's pose convention and are
verified online against the encoder rates: a disagreement disables the IMU source (it never auto-flips).
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

from common.gimbal.slip_monitor import ImuMount, imu_pitch_up_rad, imu_yaw_rate

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StagePoseConfig:
    # Controller-pose sign of the IMU rates (bench 2026-11-29: imu_yaw_rate / encoder yaw rate = -0.93,
    # gyro y / encoder pitch rate = +0.68 -- the 0.72 pitch transmission ratio, not a sign issue).
    yaw_sign: float = -1.0
    pitch_sign: float = 1.0
    pitch_gyro_axis: int = 1                   # gyro y (d(pitch_up)/dt = 1.03 x gyro y)
    max_sample_gap_ns: int = 50_000_000        # a longer IMU gap restarts integration (new generation)
    static_window_ns: int = 400_000_000        # encoders still this long -> learn gyro bias
    static_encoder_rad: float = 0.0005         # max encoder excursion over the window to count as still
    static_gyro_rad_s: float = 0.05            # ...and the gyro within this of the learned bias (stage settled)
    bias_ready_ns: int = 500_000_000           # accumulated still time before the first use
    bias_tau_s: float = 1.0
    tilt_tau_s: float = 0.2
    # Online sign check: rate agreement while the encoder moves faster than this (rad/s).
    sign_check_min_rate: float = 0.03
    sign_check_tau_s: float = 1.0
    mount: ImuMount = field(default_factory=ImuMount)

    def __post_init__(self):
        if self.yaw_sign not in (-1.0, 1.0) or self.pitch_sign not in (-1.0, 1.0):
            raise ValueError('stage pose signs must be +-1')
        if self.pitch_gyro_axis not in (0, 1, 2):
            raise ValueError('pitch gyro axis must be 0, 1 or 2')
        for name in ('max_sample_gap_ns', 'static_window_ns', 'bias_ready_ns'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        for name in ('static_encoder_rad', 'static_gyro_rad_s', 'bias_tau_s', 'tilt_tau_s', 'sign_check_min_rate', 'sign_check_tau_s'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive')


class ImuStagePose:
    """Integrates IMU samples into stage (yaw, pitch); ``observe_imu`` returns None until usable."""

    def __init__(self, config: StagePoseConfig | None = None) -> None:
        self.config = config or StagePoseConfig()
        self._encoder: deque[tuple[int, float, float]] = deque(maxlen=512)
        self._bias: list[float] | None = None
        self._still_ns = 0
        self._tilt: float | None = None
        self._last: tuple[int, float, float] | None = None   # (t_ns, yaw rate, pitch rate) of the last sample
        self.yaw = 0.0
        self.pitch = 0.0
        self.generation = 0
        self._running = False
        # Sign check: exponentially weighted mean of sign(imu rate * encoder rate) during motion, per axis.
        self._agree = [1.0, 1.0]
        self.sign_fault: str | None = None

    # -- encoder side -------------------------------------------------------------------------------------------
    def observe_encoder(self, t_ns: int | None, yaw: float, pitch: float) -> None:
        if t_ns is None or not (math.isfinite(yaw) and math.isfinite(pitch)):
            return
        if self._encoder and t_ns <= self._encoder[-1][0]:
            return
        self._encoder.append((int(t_ns), float(yaw), float(pitch)))
        horizon = t_ns - 2 * self.config.static_window_ns
        while self._encoder and self._encoder[0][0] < horizon:
            self._encoder.popleft()

    def _encoder_still(self, t_ns: int) -> bool:
        start = t_ns - self.config.static_window_ns
        if not self._encoder or self._encoder[0][0] > start or t_ns - self._encoder[-1][0] > 100_000_000:
            return False
        window = [e for e in self._encoder if e[0] >= start]
        if len(window) < 3:
            return False
        limit = self.config.static_encoder_rad
        return (max(e[1] for e in window) - min(e[1] for e in window) <= limit
                and max(e[2] for e in window) - min(e[2] for e in window) <= limit)

    def _encoder_rates(self, t_ns: int) -> tuple[float, float] | None:
        window = [e for e in self._encoder if t_ns - 100_000_000 <= e[0] <= t_ns]
        if len(window) < 2 or window[-1][0] == window[0][0]:
            return None
        dt = (window[-1][0] - window[0][0]) / 1e9
        return (window[-1][1] - window[0][1]) / dt, (window[-1][2] - window[0][2]) / dt

    # -- IMU side -----------------------------------------------------------------------------------------------
    @property
    def bias_ready(self) -> bool:
        return self._bias is not None and self._still_ns >= self.config.bias_ready_ns

    def observe_imu(self, t_ns: int | None, acc, gyro) -> tuple[int, float, float] | None:
        """Add one IMU sample; returns (t_ns, yaw, pitch) of the stage when usable, else None."""
        cfg = self.config
        if t_ns is None or len(acc) != 3 or len(gyro) != 3:
            return None
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (*acc, *gyro)):
            return None
        t_ns = int(t_ns)
        if self._last is not None and t_ns <= self._last[0]:
            return None
        gap = self._last is None or t_ns - self._last[0] > cfg.max_sample_gap_ns
        dt = None if gap else (t_ns - self._last[0]) / 1e9
        tilt = imu_pitch_up_rad(*acc, cfg.mount)
        self._tilt = tilt if (self._tilt is None or dt is None) else (
            self._tilt + min(1.0, dt / cfg.tilt_tau_s) * (tilt - self._tilt))
        if self._encoder_still(t_ns):
            if self._bias is None:
                self._bias = [float(v) for v in gyro]
            elif dt is not None and max(abs(g - b) for g, b in zip(gyro, self._bias)) <= cfg.static_gyro_rad_s:
                a = min(1.0, dt / cfg.bias_tau_s)
                self._bias = [b + a * (g - b) for b, g in zip(self._bias, gyro)]
                self._still_ns += int(dt * 1e9)
        if not self.bias_ready:
            self._last = (t_ns, 0.0, 0.0)
            self._running = False
            return None
        g = [v - b for v, b in zip(gyro, self._bias)]
        yaw_rate = cfg.yaw_sign * imu_yaw_rate(g[0], g[2], self._tilt, cfg.mount)
        pitch_rate = cfg.pitch_sign * g[cfg.pitch_gyro_axis]
        if dt is not None:
            self._check_signs(t_ns, dt, yaw_rate, pitch_rate)
        if not self._running or dt is None:
            anchor = self._encoder[-1] if self._encoder else None
            self.yaw, self.pitch = (anchor[1], anchor[2]) if anchor is not None else (0.0, 0.0)
            self.generation += 1
            self._running = True
        else:
            self.yaw += 0.5 * (yaw_rate + self._last[1]) * dt
            self.pitch += 0.5 * (pitch_rate + self._last[2]) * dt
        self._last = (t_ns, yaw_rate, pitch_rate)
        if self.sign_fault is not None:
            return None
        return t_ns, self.yaw, self.pitch

    def _check_signs(self, t_ns: int, dt: float, yaw_rate: float, pitch_rate: float) -> None:
        cfg = self.config
        rates = self._encoder_rates(t_ns)
        if rates is None or self.sign_fault is not None:
            return
        a = min(1.0, dt / cfg.sign_check_tau_s)
        for index, (imu, enc, name) in enumerate(((yaw_rate, rates[0], 'yaw'), (pitch_rate, rates[1], 'pitch'))):
            if abs(enc) < cfg.sign_check_min_rate or abs(imu) < cfg.sign_check_min_rate / 2:
                continue
            self._agree[index] += a * ((1.0 if imu * enc > 0 else -1.0) - self._agree[index])
            if self._agree[index] < -0.5:
                self.sign_fault = f'{name} IMU rate opposes the encoder rate'
                log.error('stage pose disabled: %s (check StagePoseConfig signs)', self.sign_fault)
