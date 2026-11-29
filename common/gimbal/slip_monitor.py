"""Coupling-slip detection for the gimbal from encoders + the pitch-stage IMU (pure logic, no I/O).

Background (bench 2026-11-22): pitch A's shaft coupling slipped repeatedly; the motor encoder kept
counting while the load stayed put, so the encoders alone looked plausible. Two independent checks:

* Pitch: the two pitch encoders (A, B) must agree on a rigid shaft, and the encoder pitch must agree
  with the IMU's gravity tilt (static only: accelerometer tilt is wrong while the stage accelerates).
  When A and B disagree, the one farther from the IMU is the slipping one.
* Yaw (one motor, one encoder): the yaw rate the gyro sees must match the encoder rate. The IMU sits
  on the pitch stage, so the yaw rate projects onto the IMU z and x axes by the pitch angle.

All angles in radians, pitch positive UP, yaw positive counter-clockwise. The caller converts raw
counts with the measured signs (pitch: up = -A counts = +B counts). Monitors return warnings, never
stop motion: slips are maintenance faults, the backend's twist limit remains the hard stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ImuMount:
    """How the IMU sits on the pitch stage (measured 2026-11-22: IMU tilt is opposite to pitch-up,
    a 1.87 deg encoder move read as 1.75 deg on the IMU)."""
    pitch_sign: float = -1.0        # pitch_up = pitch_sign * imu_tilt / pitch_scale
    pitch_scale: float = 0.94
    pitch_offset_rad: float = 0.0   # IMU tilt (after sign/scale) when the stage is level
    yaw_gyro_sign: float = 1.0      # yaw_rate = yaw_gyro_sign * (gz*cos(p) + yaw_x_sign*gx*sin(p))
    # -1 since the 2026-11-25 pitch-stage rework (stage reversed): fit over 18 yaw steps on 2026-11-26 gave
    # enc = 0.84*gz - 0.32*gx (tilt -20.9 deg at pitch ~19 deg). With +1 the stage read 0.74x the motor at that
    # pitch, so the slip monitor "lost" 26 % of every move and stopped yaw (RE-ARM loop).
    yaw_x_sign: float = -1.0


def imu_tilt_rad(ax: float, ay: float, az: float) -> float:
    """Accelerometer tilt about the IMU y axis (same formula as camstate_devices / the bench check)."""
    return math.atan2(ax, math.sqrt(ay * ay + az * az))


def imu_pitch_up_rad(ax: float, ay: float, az: float, mount: ImuMount) -> float:
    return mount.pitch_sign * imu_tilt_rad(ax, ay, az) / mount.pitch_scale - mount.pitch_offset_rad


def imu_yaw_rate(gx: float, gz: float, pitch_up_rad: float, mount: ImuMount) -> float:
    return mount.yaw_gyro_sign * (gz * math.cos(pitch_up_rad) + mount.yaw_x_sign * gx * math.sin(pitch_up_rad))


@dataclass(frozen=True)
class SlipWarning:
    kind: str          # 'pitch_ab_disagree' | 'pitch_imu_disagree' | 'yaw_gyro_disagree'
    suspect: str       # 'pitch_a' | 'pitch_b' | 'pitch' | 'yaw' | 'unknown'
    value_rad: float
    limit_rad: float
    t_s: float
    hard: bool = False  # the stage is not following the motor: motion must stop (bench 2026-11-25)

    def message(self) -> str:
        if self.kind == 'pitch_coupling_loose':
            return (f'pitch coupling loose: stage turns {self.value_rad:.2f}x the motor per swing '
                    f'(< {self.limit_rad:.2f}); check the pitch coupling')
        if self.kind == 'pitch_coupling_creep':
            return (f'pitch coupling creep: stage moved {math.degrees(self.value_rad):.1f} deg against the motor at the '
                    f'same position (> {math.degrees(self.limit_rad):.1f} deg); check the pitch coupling')
        return (f'{self.kind}: {math.degrees(self.value_rad):.2f} deg > {math.degrees(self.limit_rad):.2f} deg'
                f' (suspect {self.suspect}); check the coupling, re-level (92H) after fixing')


@dataclass
class _Latch:
    """Persistence + hysteresis: raise after `persist_s` above the limit, re-arm below limit/2."""
    persist_s: float
    since: float | None = None
    active: bool = False

    def update(self, t: float, value: float, limit: float) -> bool:
        if value <= limit * 0.5:
            self.since = None; self.active = False; return False
        if value <= limit:
            self.since = None; return False
        if self.since is None:
            self.since = t
        if not self.active and t - self.since >= self.persist_s:
            self.active = True; return True
        return False


@dataclass
class PitchSlipMonitor:
    ab_limit_rad: float = math.radians(0.5)    # A/B held within 0.15 deg after the repair
    imu_limit_rad: float = math.radians(1.5)   # static IMU vs encoder, after the levelling baseline
    static_gyro_rad_s: float = 0.03            # |gyro| below this ...
    static_hold_s: float = 0.3                 # ... for this long -> accelerometer tilt is usable
    persist_s: float = 0.2
    # IMU-minus-encoder pitch; None = learn at the first static moment (per HIL session), so the IMU
    # check catches slips during the session. ~0 after the startup levelling (encoder zero = level).
    imu_baseline_rad: float | None = None
    _ab: _Latch = field(default_factory=lambda: _Latch(0.2))
    _imu: _Latch = field(default_factory=lambda: _Latch(0.0))
    _static_since: float | None = None

    def __post_init__(self):
        self._ab = _Latch(self.persist_s); self._imu = _Latch(0.0)

    def update(self, t_s: float, a_up_rad: float, b_up_rad: float, imu_up_rad: float | None = None,
               gyro_norm_rad_s: float | None = None) -> list[SlipWarning]:
        out: list[SlipWarning] = []
        static = False
        if imu_up_rad is not None and gyro_norm_rad_s is not None and gyro_norm_rad_s < self.static_gyro_rad_s:
            if self._static_since is None:
                self._static_since = t_s
            static = t_s - self._static_since >= self.static_hold_s
        else:
            self._static_since = None
        ab = abs(a_up_rad - b_up_rad)
        if self._ab.update(t_s, ab, self.ab_limit_rad):
            suspect = 'unknown'
            # Attribution needs only a momentarily still stage (a 2:1 disagreement is far above the
            # accelerometer error); the IMU-vs-encoder check below needs the full static hold.
            if imu_up_rad is not None and gyro_norm_rad_s is not None and gyro_norm_rad_s < self.static_gyro_rad_s:
                ref = imu_up_rad - (self.imu_baseline_rad or 0.0)
                suspect = 'pitch_a' if abs(a_up_rad - ref) > abs(b_up_rad - ref) else 'pitch_b'
            out.append(SlipWarning('pitch_ab_disagree', suspect, ab, self.ab_limit_rad, t_s))
        if static and self.imu_baseline_rad is None and ab <= self.ab_limit_rad:
            self.imu_baseline_rad = imu_up_rad - 0.5 * (a_up_rad + b_up_rad)
        elif static and self.imu_baseline_rad is not None:
            err = abs((imu_up_rad - self.imu_baseline_rad) - 0.5 * (a_up_rad + b_up_rad))
            if self._imu.update(t_s, err, self.imu_limit_rad):
                out.append(SlipWarning('pitch_imu_disagree', 'pitch', err, self.imu_limit_rad, t_s))
        return out


@dataclass
class YawSlipMonitor:
    """Compares the encoder yaw change with the integrated gyro yaw rate over windows of motion.

    The gyro bias is learned while the yaw encoder is stationary. A window closes after `window_s`;
    it is judged only if the encoder moved at least `min_move_rad` (a slip shows as the encoder
    turning more than the load). Limit = max(abs_limit, rel_limit * |encoder change|).
    """
    window_s: float = 1.0
    min_move_rad: float = math.radians(3.0)
    abs_limit_rad: float = math.radians(1.0)
    rel_limit: float = 0.15
    still_rate_rad_s: float = 0.005
    bias_tau_s: float = 5.0
    bias_rad_s: float = 0.0
    # Gyro-to-encoder sign; None = learn from the first judged window whose ratio is within 30 % of +-1
    # (not yet measured on the rig). Windows are not judged until the sign is known.
    gyro_sign: float | None = None
    # Hard detection (bench 2026-11-25: the yaw motor turned 28 deg .. 2.1 rad while the stage stayed put; the
    # controller kept winding it). Dead stage, sign-free: `dead_windows` consecutive judged windows in which the
    # stage turns less than `dead_ratio` of the motor's >= min_move. Divergence, once the sign is known: within
    # one motion episode (reset after `still_reset_s` at rest) motor and stage drift apart by > hard_limit_rad.
    # Loosened 2026-11-26 (user: "the dragging happens, so the slip detection needs to be much looser"): after the
    # coupling rework yaw has 4.5-6.8 deg lost motion per reversal plus stage lag at speed and a few % gyro scale,
    # so a 10 deg episode limit stopped normal tracking (RE-ARM loop). A runaway (28 deg .. 2.1 rad) still trips.
    dead_ratio: float = 0.3
    dead_windows: int = 3
    dead_min_move_rad: float = math.radians(10.0)  # a dead-stage window must move the motor more than the play
    hard_limit_rad: float = math.radians(30.0)
    still_reset_s: float = 2.0
    # An encoder jump no motor can make between two samples is a re-reference (Yaw home 92H), not motion.
    rezero_jump_rad: float = 0.5
    _dead: int = 0
    _diverge: float = 0.0
    _still_since: float | None = None
    _hard: bool = False
    _prev: tuple[float, float] | None = None
    _win_t0: float | None = None
    _enc0: float = 0.0
    _gyro_int: float = 0.0
    _active: bool = False

    def update(self, t_s: float, yaw_enc_rad: float, gyro_yaw_rad_s: float) -> list[SlipWarning]:
        out: list[SlipWarning] = []
        if self._prev is None:
            self._prev = (t_s, yaw_enc_rad); self._win_t0 = t_s; self._enc0 = yaw_enc_rad; return out
        pt, pe = self._prev; dt = t_s - pt
        if dt <= 0:
            return out
        if abs(yaw_enc_rad - pe) > self.rezero_jump_rad:
            # Bench 2026-11-26: Yaw home moved the encoder 243 deg -> 0 and the divergence rule read it as motion.
            self._prev = (t_s, yaw_enc_rad); self._win_t0 = t_s; self._enc0 = yaw_enc_rad; self._gyro_int = 0.0
            self._diverge = 0.0; self._dead = 0; self._hard = False; self._still_since = None
            return out
        enc_rate = (yaw_enc_rad - pe) / dt
        if abs(enc_rate) < self.still_rate_rad_s:
            k = min(1.0, dt / self.bias_tau_s)
            self.bias_rad_s += k * (gyro_yaw_rad_s - self.bias_rad_s)
            self._still_since = t_s if self._still_since is None else self._still_since
            if t_s - self._still_since >= self.still_reset_s:
                self._diverge = 0.0; self._hard = False
        else:
            self._still_since = None
        stage_rate = gyro_yaw_rad_s - self.bias_rad_s
        self._gyro_int += stage_rate * dt
        if self.gyro_sign is not None:
            self._diverge += (yaw_enc_rad - pe) - self.gyro_sign * stage_rate * dt
            if abs(self._diverge) > self.hard_limit_rad and not self._hard:
                self._hard = True
                out.append(SlipWarning('yaw_stage_not_following', 'yaw', abs(self._diverge), self.hard_limit_rad, t_s, True))
        self._prev = (t_s, yaw_enc_rad)
        if t_s - self._win_t0 >= self.window_s:
            enc_move = yaw_enc_rad - self._enc0
            if abs(enc_move) >= max(self.min_move_rad, self.dead_min_move_rad):
                self._dead = self._dead + 1 if abs(self._gyro_int) < self.dead_ratio * abs(enc_move) else 0
                if self._dead >= self.dead_windows and not self._hard:
                    self._hard = True
                    out.append(SlipWarning('yaw_stage_not_following', 'yaw', abs(enc_move) - abs(self._gyro_int),
                                           self.dead_ratio * abs(enc_move), t_s, True))
            elif abs(enc_move) < self.still_rate_rad_s * self.window_s:
                self._dead = 0
            if abs(enc_move) >= self.min_move_rad and self.gyro_sign is None:
                ratio = self._gyro_int / enc_move
                if abs(abs(ratio) - 1.0) <= 0.3:
                    self.gyro_sign = 1.0 if ratio > 0 else -1.0
            elif abs(enc_move) >= self.min_move_rad:
                err = abs(enc_move - self.gyro_sign * self._gyro_int)
                limit = max(self.abs_limit_rad, self.rel_limit * abs(enc_move))
                if err > limit:
                    if not self._active:
                        out.append(SlipWarning('yaw_gyro_disagree', 'yaw', err, limit, t_s))
                    self._active = True
                else:
                    self._active = False
            self._win_t0 = t_s; self._enc0 = yaw_enc_rad; self._gyro_int = 0.0
        return out


@dataclass
class PitchCouplingMonitor:
    """Warn-only loose-coupling alert for pitch (user 2026-11-29: "make it a warning in the system later, if the coupling
    gets loose"). Judged at rests, where the stage IMU accelerometer gives an absolute stage pitch:

    - per-swing ratio (stage swing / motor swing between consecutive rests, swings >= ``min_swing_rad``): the median of
      the last ``ratio_window`` below ``min_ratio`` warns. Laptop calibration 2026-11-29: ~0.70 loose, ~0.83 re-tightened
      (the stage always covers less than the motor; the offset at a given place repeats).
    - creep: at a rest within ``same_place_rad`` of an earlier rest, the stage-minus-motor offset moved more than
      ``creep_rad`` (slip accumulating).
    Never stops motion.
    """
    min_ratio: float = 0.70
    creep_rad: float = math.radians(2.0)
    rest_s: float = 0.8
    still_rad: float = 0.002
    min_swing_rad: float = math.radians(3.0)
    same_place_rad: float = math.radians(1.0)
    ratio_window: int = 3
    _win: list = field(default_factory=list)
    _rests: list = field(default_factory=list)
    _ratios: list = field(default_factory=list)
    _in_rest: bool = False
    _warned_ratio: bool = False
    _warned_creep: bool = False

    def update(self, t_s: float, motor_up_rad: float, stage_up_rad: float) -> list[SlipWarning]:
        out: list[SlipWarning] = []
        self._win.append((t_s, motor_up_rad, stage_up_rad))
        while self._win and t_s - self._win[0][0] > self.rest_s:
            self._win.pop(0)
        motors = [w[1] for w in self._win]
        resting = (self._win[-1][0] - self._win[0][0] >= 0.9 * self.rest_s
                   and max(motors) - min(motors) < self.still_rad)
        if not resting:
            self._in_rest = False
            return out
        if self._in_rest:
            return out
        self._in_rest = True
        m = sorted(motors)[len(motors) // 2]
        s = sorted(w[2] for w in self._win)[len(self._win) // 2]
        if self._rests:
            pm, ps = self._rests[-1]
            if abs(m - pm) >= self.min_swing_rad:
                self._ratios = (self._ratios + [(s - ps) / (m - pm)])[-self.ratio_window:]
                if len(self._ratios) >= self.ratio_window:
                    med = sorted(self._ratios)[len(self._ratios) // 2]
                    if med < self.min_ratio and not self._warned_ratio:
                        self._warned_ratio = True
                        out.append(SlipWarning('pitch_coupling_loose', 'pitch', med, self.min_ratio, t_s))
                    elif med >= self.min_ratio + 0.05:
                        self._warned_ratio = False
            near = [r for r in self._rests if abs(r[0] - m) < self.same_place_rad]
            if near:
                drift = abs((s - m) - (near[0][1] - near[0][0]))
                if drift > self.creep_rad and not self._warned_creep:
                    self._warned_creep = True
                    out.append(SlipWarning('pitch_coupling_creep', 'pitch', drift, self.creep_rad, t_s))
        self._rests = (self._rests + [(m, s)])[-50:]
        return out
