"""Resident HIL timing: one source for every limit and tuning value (restructure 2026-11-24).

Two groups:

  HilLimits  safety limits: what is allowed. Bound into the grant envelope (``timing_limits``) by the grant
             drafter; the motion owner and the serial owner refuse a grant whose limits differ from their
             own configuration, so a limit cannot drift between processes or change without a new grant.
  HilTuning  how the limits are met: rewrite intervals, poll periods, renewal cadence. Free to tune within
             the budget check.

Values come from ``resident_hil.limits`` / ``resident_hil.tuning`` in the configuration (registry: restart
tier, bounded). Each process calls ``configure(config)`` once at startup. Tests and tools without
configuration use the defaults below. The 2026-11-23 rehearsal qualified the timing budget. The
2026-12-02 hardware sweeps inform the soft-mode stage compensation values.

``check_budget`` verifies the values fit together (renewals per permit, feedback age against the read
cadence on the measured bus, command validity against the controller cadence) and is run by the grant
drafter and ``tools/hil_timing.py check``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Mapping

MS = 1_000_000


@dataclass(frozen=True)
class HilLimits:
    panel_fresh_ms: float = 100.0        # newest physical panel sample (E-stop path)
    feedback_max_age_ms: float = 100.0   # motor feedback used for motion and the controller's gimbal pose
    intent_ttl_ms: float = 50.0          # controller command validity = motion owner intent watchdog
    permit_ms: float = 300.0             # coordinator permit = serial permission lease cap (real backend)
    dispatch_lease_ms: float = 50.0      # one serial dispatch lease
    pose_hold_grace_ms: float = 300.0    # controller holds at zero on a stale pose, then latches
    stop_proof_valid_ms: float = 200.0   # F1 stop-status samples prove a stop for this long

    def ns(self, name):
        return int(getattr(self, name) * MS)


@dataclass(frozen=True)
class HilTuning:
    renew_interval_ms: float = 50.0          # coordinator health round + permit at most this often
    serial_renew_margin_ms: float = 150.0    # renew the serial lease when less than this remains
    poller_period_ms: float = 5.0            # motion owner background serial status fetch
    poller_max_age_ms: float = 30.0          # poller status older than this is not used
    refresh_reuse_ms: float = 8.0            # apply's pre-check reuses a status this fresh
    stop_reuse_ms: float = 150.0             # a confirmed stop is reused this long while stopped
    hold_rewrite_ms: float = 100.0           # unchanged hold/null targets rewritten at most this often
    motion_rewrite_ms: float = 20.0          # moving targets rewritten every controller tick (50 Hz, user
                                             # 2026-11-24; 40 ms re-planned the drivers' moves at 25 Hz)
    stall_read_every: int = 4                # stall status read every Nth feedback round (was every round)
    encoder_read_every: int = 4              # encoder (step agreement) read every Nth round (was every 2nd)
    motion_rewrite_rate: float = 0.1         # ... or on a rate change above this (rad/s)
    accel_jitter_ms: float = 20.0            # one controller tick of timing jitter in the speed-up check
    feedback_round_ms: float = 20.0          # serial owner feedback round period
    f1_attempt_ms: float = 8.0               # one stop-status read attempt
    f1_requeue_limit: int = 6                # missed stop-status reads re-queued at most this often
    agreement_max_age_ms: float = 200.0      # step-based position needs an encoder agreement this recent
    stop_proof_refresh_ms: float = 100.0     # keep a stop proof younger than this while stopped/paused
    controller_period_ms: float = 20.0       # controller tick (used by the budget check)
    late_completion_grace_ms: float = 10.0   # a write admitted in time may complete this much after validity
    sim_hil_pose_delay_ms: float = 70.0      # SIM HIL: frames show the mount pose this long ago, interpolated
                                             # between motor-feedback samples (software SIM: 18 ms, 5 ms poses)
                                             # -- the fallback when the render pose model is off
    render_model_horizon_ms: float = 80.0    # calculated render pose: newest step read at most this old
    render_model_max_error_mrad: float = 10.0  # model off after 3 consecutive read-vs-prediction errors above
    nice: int = -10                          # session drop-in CPU priority for control-path units
    f5_limit_targets: bool = True            # soft mode: F5 target at the travel limit, speed only (>= 1 RPM)
    yaw_backlash_mrad: float = 62.0          # soft mode: yaw lost motion compensated (0 = off); jetson.motion.backlash.
                                             # 62 mrad halves the stick-slip residual (camera ROI steps 2026-11-30)
    yaw_backlash_max_mrad: float = 175.0     # width estimate and IMU-assisted take-up/floor travel cap
    yaw_backlash_takeup_rad_s: float = 0.4   # fastest gap take-up rate
    yaw_backlash_adapt: bool = False         # IMU estimate updates the width. Off (2026-11-30): it never ran before
                                             # (no IMU rate with the slip monitor off) and its estimate includes the
                                             # stage's 0.76 travel ratio (~120 instead of 62 mrad on 0.3 rad moves)
    yaw_imu_gate: bool = True                # use fresh stage rates to stop reversal take-up
    yaw_breakaway_rad_s: float = 0.03        # stage rate that indicates breakaway
    yaw_engage_samples: int = 2              # consecutive new IMU samples in the commanded direction
    yaw_stage_slope: float = 0.77            # moving stage/motor slope for reversal play measurements
    yaw_hold_rate_rad_s: float = 0.02        # controller demand at or below this holds when IMU is fresh
    yaw_min_breakaway_rate_rad_s: float = 0.10  # minimum motor demand while the stage is stuck (0 = off)
    yaw_stage_kd_s: float = 0.05            # yaw stage-rate feedback (soft mode only)
    pitch_stage_kd_s: float = 0.20          # pitch stage-rate feedback (soft mode only)
    command_deadband_mrad: float = 9.0       # soft mode: a sub-RPM F5 target within this of the last sent target is not
                                             # sent (the driver keeps holding); 0 = off. Bench 2026-11-25: 49-69 % of
                                             # SIM commands are sub-RPM and each became a short drive step (shake).
    motion_multi_frame: bool = False         # one 0xFC frame per motion batch; OFF: on the bench (2026-11-24)
                                             # it made pitch oscillate 20-30 deg p-p at ~2.8 Hz and yaw slow
    # SIM truth for the camera stage (jetson.motion.stage_plant; sysid 2026-11-29, 128 microsteps): the SIM renderers
    # draw the stage, not the motor. Defaults = the measured values; 0 / gain 1 = off (stage = motor, stiff mount).
    sim_stage_yaw_play_mrad: float = 70.0    # yaw play operator width (measured 50-90 mrad)
    sim_stage_yaw_lag_ms: float = 20.0       # yaw first-order lag after the play
    sim_stage_pitch_gain: float = 0.9       # pitch stage / motor (measured 0.84-0.94)
    sim_stage_pitch_delay_ms: float = 15.0   # pitch pure delay (measured ~15 ms)
    sim_stage_pitch_lag_ms: float = 40.0     # pitch first-order lag (measured 26-60 ms)
    sim_stage_yaw_contact: dict | None = None    # backlash-with-inertia stage per axis (sysid 2026-12-03), replaces
    sim_stage_pitch_contact: dict | None = None  # that axis's model above; None = off. tools/export_sim_stage_params.py
    coupling_warning: bool = True            # warn-only loose pitch coupling (stage IMU vs motor at rests; user 2026-11-29)
    coupling_min_ratio: float = 0.70         # warn when the stage turns less than this x the motor per swing (median of 3)
    coupling_creep_deg: float = 2.0          # warn when the stage-motor offset at the same position moved more than this
    slip_monitor: bool = False               # yaw/pitch IMU slip checks (warnings + the yaw stage stop). OFF (user
                                             # 2026-11-26 "still reporting slip. need it off"): after the stage
                                             # rework it stopped normal yaw tracking even at 30 deg.
    strict_checks: bool = False              # motion-quality checks stop motion (True) or warn (False, user
                                             # 2026-11-24: the E-stop is the safety); see common.soft_check

    def ns(self, name):
        return int(getattr(self, name) * MS)


_current = [HilLimits(), HilTuning()]


def limits() -> HilLimits:
    return _current[0]


def tuning() -> HilTuning:
    return _current[1]


def _build(cls, values: Mapping | None):
    values = dict(values or {})
    names = {f.name for f in fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise ValueError(f'unknown resident_hil {cls.__name__} keys: {sorted(unknown)}')
    return replace(cls(), **values)


def from_config(config: Mapping) -> tuple[HilLimits, HilTuning]:
    section = (config or {}).get('resident_hil') or {}
    return _build(HilLimits, section.get('limits')), _build(HilTuning, section.get('tuning'))


def configure(config: Mapping) -> tuple[HilLimits, HilTuning]:
    """Load once at process start (every resident HIL participant)."""
    _current[0], _current[1] = from_config(config)
    return tuple(_current)


def limits_dict(value: HilLimits | None = None) -> dict:
    return asdict(value or limits())


def check_budget(lim: HilLimits | None = None, tun: HilTuning | None = None, *, bus_ms: float = 2.3,
                 axes: int = 2, write_ms: float | None = None, overhead_ms: float = 1.5) -> list[dict]:
    """Rows of (check, value, limit, ok). ``bus_ms``: measured RS485 read round trip (3.0 ms, 2026-11-23);
    ``overhead_ms``: serial owner time per transaction beyond the wire (1.5 ms measured in the rehearsal).
    A model: scheduling jitter is not included; the rehearsal report gives the measured p99 against the limits."""
    lim = lim or limits(); tun = tun or tuning()
    bus_ms = bus_ms + overhead_ms; write_ms = bus_ms if write_ms is None else write_ms + overhead_ms
    rows = []

    def row(name, value, bound, ok, note=''):
        rows.append(dict(check=name, value=round(value, 1), limit=round(bound, 1), ok=bool(ok), note=note))
    # Permit renewals: at least three per permit, and the serial lease renewed before it can run out.
    row('renewals per permit', lim.permit_ms / tun.renew_interval_ms, 3, lim.permit_ms / tun.renew_interval_ms >= 3)
    row('serial renew margin vs renewal interval', tun.serial_renew_margin_ms, 2 * tun.renew_interval_ms,
        tun.serial_renew_margin_ms >= 2 * tun.renew_interval_ms and tun.serial_renew_margin_ms < lim.permit_ms,
        'margin must cover two renewal intervals and stay under the permit')
    # Feedback age: worst = one feedback round period + reading a full round (3 reads/axis) + motion writes
    # in between + poller age, against the limit.
    full_round = axes * bus_ms * (1 + 1 / tun.stall_read_every + 1 / tun.encoder_read_every)
    writes = axes * write_ms * (tun.feedback_round_ms / tun.motion_rewrite_ms + 1)
    worst_feedback = tun.feedback_round_ms + full_round + writes + tun.poller_max_age_ms
    row('worst feedback age (ms)', worst_feedback, lim.feedback_max_age_ms, worst_feedback <= lim.feedback_max_age_ms,
        f'round {tun.feedback_round_ms} + reads {full_round:.0f} + writes {writes:.0f} + poller {tun.poller_max_age_ms}')
    row('stall/encoder agreement age vs limit', tun.agreement_max_age_ms, 2 * lim.feedback_max_age_ms,
        tun.agreement_max_age_ms <= 2 * lim.feedback_max_age_ms)
    # Command validity: a command must survive one missed controller tick plus the motion owner's latency.
    row('command validity vs two controller ticks', lim.intent_ttl_ms, 2 * tun.controller_period_ms,
        lim.intent_ttl_ms >= 2 * tun.controller_period_ms)
    row('moving rewrite within F5 lead (100 ms)', tun.motion_rewrite_ms, 100, tun.motion_rewrite_ms < 100)
    row('hold rewrite vs feedback age', tun.hold_rewrite_ms, lim.feedback_max_age_ms,
        tun.hold_rewrite_ms <= lim.feedback_max_age_ms)
    row('stop-proof refresh vs proof validity', tun.stop_proof_refresh_ms, lim.stop_proof_valid_ms,
        tun.stop_proof_refresh_ms < lim.stop_proof_valid_ms)
    row('stop-status attempts (ms)', tun.f1_attempt_ms * tun.f1_requeue_limit, lim.permit_ms / 2,
        tun.f1_attempt_ms * tun.f1_requeue_limit <= lim.permit_ms / 2)
    row('poller age vs feedback limit', tun.poller_max_age_ms, lim.feedback_max_age_ms / 2,
        tun.poller_max_age_ms <= lim.feedback_max_age_ms / 2)
    row('dispatch lease vs command validity', lim.dispatch_lease_ms, lim.intent_ttl_ms,
        lim.dispatch_lease_ms <= lim.intent_ttl_ms)
    # SIM HIL render delay: a frame instant needs a feedback sample on each side, so the delay must exceed the
    # longest interval between samples (one round period + reading a round + writes in between); and the
    # newest sample must still pass the renderer's pose-age check (the feedback limit) when the frame is drawn.
    sample_gap = tun.feedback_round_ms + full_round + writes
    row('render model horizon vs feedback sample gap', tun.render_model_horizon_ms, sample_gap,
        sample_gap < tun.render_model_horizon_ms <= lim.feedback_max_age_ms,
        'the model must bridge the worst gap between step reads, never past the feedback age limit')
    row('SIM HIL render delay vs feedback sample gap', tun.sim_hil_pose_delay_ms, sample_gap,
        sample_gap < tun.sim_hil_pose_delay_ms < lim.feedback_max_age_ms,
        'delay must exceed the worst sample gap and stay under the feedback age limit')
    return rows


def budget_problems(**kwargs) -> list[str]:
    return [f"{r['check']}: {r['value']} vs {r['limit']} {r['note']}".strip() for r in check_budget(**kwargs) if not r['ok']]
