"""Open-loop response sweep with streamed F5 lead targets (sysid for the f5_lead actuation).

Bench tool: needs the user's motion authorization, the resident stack NOT owning the bus, and an
envelope. Each tick (``--hz``) it reads the encoder(s), then commands the requested axis rate as the
resident f5_lead backend does: target = position + rate x lead, speed field quantized by microstep mode,
zero rate = hold at the measured position. Pitch drives both motors in one synchronized 0xFC frame
(A +, B mirrored). Output: a CSV with the columns ``tools/fit_gimbal_response.py`` reads, so the
fit/validate stages run unchanged, plus a JSON manifest.

Stepped-sine rows keep one setting_id per dwell and record excitation_freq_hz.
The encoder resolution stays at 16384 counts/turn for every --microsteps mode.

Safety: --max-rate cap; pitch A-count window and divergence guard; yaw travel cap from the start;
any guard, missing reply or exception sends F7 to every driven motor and exits non-zero.
Sign: angle_rad = sign x (counts - start) x 2*pi/16384 with the user's measured signs (yaw +counts =
counter-clockwise = +angle; pitch +A counts = DOWN, so pitch angle = -A counts).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import serial

CPR = 16384
RAD_PER_COUNT = 2 * math.pi / CPR
FIELDS = ["sample_idx", "setting_id", "axis", "trial", "direction", "phase", "profile", "rate_setting_rad_s",
          "accel_byte", "cmd_rate_rad_s", "cmd_rate_applied_rad_s", "cmd_rate_encoded_rad_s", "limit_blocked",
          "command_addrs", "command_payloads_hex", "command_tx_monotonic_ns", "elapsed_s", "phase_elapsed_s",
          "encoder_addr", "counts", "angle_rad", "omega_rad_s", "encoder_dt_s", "valid_encoder", "send_ok",
          "missing_reply", "send_dropped", "omega_valid", "reply_latency_ms", "pending_query_count",
          "encoder_sample_monotonic_ns", "counts_b", "mirror_error_counts",
          # --imu: pitch-stage MPU-9255, gyro minus the bias captured at rest before any motion (rad/s,
          # raw IMU axes, not yet mapped to yaw/pitch) and accel (g), read right after the encoder.
          "imu_t_ns", "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z",
          # Nominal physical RPM and raw field, including configured speed headroom.
          "f5_speed_rpm", "f5_speed_field", "excitation_freq_hz"]


def open_imu():
    """BiasedImu from jetson/motion/imu_sampler.py; bias captured now, so the stage must be still."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from jetson.motion.imu_sampler import BiasedImu
    imu = BiasedImu()
    # DLPF 41 Hz (CONFIG bits 2:0 = 3, 5.9 ms delay): at 50 Hz logging the default (off, ~250 Hz) aliases
    # stepper holding vibration into the samples (bench 2026-11-23: instantaneous gyro up to 2x encoder rate).
    bus, addr = imu.reader.bus, imu.reader.addr
    before = bus.read_byte_data(addr, 0x1A); bus.write_byte_data(addr, 0x1A, (before & 0xF8) | 3)
    # The stage sways briefly after a centring move: settle, then up to three capture windows.
    for attempt in range(3):
        time.sleep(1.5)
        try:
            info = imu.capture_bias(); break
        except RuntimeError:
            if attempt == 2:
                raise
    info.update(dlpf_config_before=before, dlpf_config=(before & 0xF8) | 3, bias_attempts=attempt + 1)
    return imu, info


class Bus:
    def __init__(self, port, baud):
        self.s = serial.Serial(port, baud, timeout=0.02)

    def _tx(self, frame, need, timeout=0.05):
        self.s.reset_input_buffer(); self.s.write(frame); self.s.flush()
        raw = b''; end = time.monotonic() + timeout
        while len(raw) < need and time.monotonic() < end:
            raw += self.s.read(need - len(raw))
        return raw

    @staticmethod
    def frame(addr, func, data=b''):
        body = bytes([0xFA, addr, func]) + bytes(data)
        return body + bytes([sum(body) & 0xFF])

    def read(self, addr, func, n):
        for _ in range(2):  # reads only: one retry
            raw = self._tx(self.frame(addr, func), 4 + n)
            if (len(raw) == 4 + n and raw[0] == 0xFB and raw[1] == addr and raw[2] == func
                    and sum(raw[:-1]) & 0xFF == raw[-1]):
                return raw[3:-1]
        raise IOError(f'missing/bad reply addr {addr} func {func:#x}')

    def counts(self, addr):
        return int.from_bytes(self.read(addr, 0x31, 6), 'big', signed=True)

    def f5(self, addr, rpm, acc, target):
        data = bytes([rpm >> 8, rpm & 0xFF, acc]) + target.to_bytes(4, 'big', signed=True)
        raw = self._tx(self.frame(addr, 0xF5, data), 5)
        if len(raw) < 5 or raw[2] != 0xF5:
            raise IOError(f'missing F5 reply addr {addr}')
        return data

    def multi_f5(self, cmds):
        body = bytearray([0xFC])
        for addr, rpm, acc, target in cmds:
            c = bytes([addr, 0xF5, rpm >> 8, rpm & 0xFF, acc]) + target.to_bytes(4, 'big', signed=True)
            body += c + bytes(10 - len(c))
        body += bytes(10 * (5 - len(cmds))); body.append(sum(body) & 0xFF)
        self.s.reset_input_buffer(); self.s.write(bytes(body)); self.s.flush()
        return bytes(body)

    def stop(self, addr):
        self._tx(self.frame(addr, 0xF7), 5, timeout=0.1)


def rpm_of(rate, speed_unit_rpm=1.0):
    """Return the raw F5 field for the requested rate, before speed headroom."""
    units = abs(rate) * 60 / (2 * math.pi * speed_unit_rpm)
    return 0 if rate == 0 else max(1, round(units))


def profile(rates, step_s, settle_s, rng, random_steps):
    """(phase, rate, duration) list: +/- step pairs per rate, then random steps; net travel ~0."""
    out = []
    for r in rates:
        for d in (1, -1):
            out += [('step', d * r, step_s), ('settle', 0.0, settle_s), ('step', -d * r, step_s), ('settle', 0.0, settle_s)]
    for _ in range(random_steps):
        r = rng.choice(rates) * rng.choice((1, -1)); t = rng.uniform(.3, 1.) * step_s
        out += [('random_step', r, t), ('settle', 0.0, settle_s * .5), ('random_step', -r, t), ('settle', 0.0, settle_s * .5)]
    return out


def chirp_plan(f0, f1, duration_s, max_rate, max_accel, pos_amp, hz):
    """Log-frequency rate chirp f0 -> f1 Hz as one-tick (phase, rate, dt) entries, for frequency-response
    measurement. Rate amplitude at frequency f: min(max_rate, 0.9 max_accel / (2 pi f), pos_amp 2 pi f),
    so it never asks for more than the rate cap or the acceleration limit and the angle swing stays
    within +-pos_amp. Fades in and out over 1 s (zero rate at both ends), net travel ~0."""
    dt = 1.0 / hz; n = int(duration_s * hz); k = f1 / f0; out = []
    for i in range(n + 1):
        t = i * dt
        f = f0 * k ** (t / duration_s)
        phase = 2 * math.pi * f0 * duration_s / math.log(k) * (k ** (t / duration_s) - 1)
        amp = min(max_rate, 0.9 * max_accel / (2 * math.pi * f), pos_amp * 2 * math.pi * f)
        taper = min(1.0, t / 1.0, (duration_s - t) / 1.0)  # 1 s fade in/out
        # cos rate -> sin angle: the swing is centred (a sin rate would swing one-sidedly, 0..2x).
        out.append(('chirp', max(0.0, taper) * amp * math.cos(phase), dt))
    # Guarantee the swing: integrate the planned angle and scale the whole profile if needed.
    angle = swing = 0.0
    for _ph, r, d in out:
        angle += r * d; swing = max(swing, abs(angle))
    if swing > pos_amp:
        out = [(ph, r * pos_amp / swing, d) for ph, r, d in out]
    out.append(('settle', 0.0, 1.0))
    return out


def stepped_sine_plan(frequencies, cycles, max_rate, max_accel, pos_amp, settle_s):
    """One setting per dwell, with a sinusoidal rate and an integer number of cycles.

    Starting at zero rate gives a continuous transition to/from each hold. The
    ideal reference returns to its starting angle and its peak excursion is
    2 * rate_amplitude / angular_frequency.
    """
    plan = []
    for frequency in frequencies:
        omega = 2 * math.pi * frequency
        amplitude = min(max_rate, 0.9 * max_accel / omega, pos_amp * omega / 2)
        plan.append(('sine', amplitude, cycles / frequency, frequency))
        if settle_s > 0:
            plan.append(('settle', 0.0, settle_s, None))
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--axis', choices=('yaw', 'pitch'), required=True)
    p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
    p.add_argument('--rates', default='0.2,0.5,0.8,1.0'); p.add_argument('--max-rate', type=float, default=1.05)
    p.add_argument('--step-s', type=float, default=0.4); p.add_argument('--settle-s', type=float, default=0.6)
    p.add_argument('--random-steps', type=int, default=6); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--acc', type=int, default=250); p.add_argument('--lead-s', type=float, default=0.1)
    p.add_argument('--hz', type=float, default=50.0)
    p.add_argument('--yaw-travel-deg', type=float, default=90.0)
    p.add_argument('--pitch-min-a', type=int); p.add_argument('--pitch-max-a', type=int)
    p.add_argument('--diverge-deg', type=float, default=0.5, help='steady pitch twist limit')
    p.add_argument('--diverge-transient-deg', type=float, default=1.0, help='hard twist limit (any duration); 1.5-2.0 was a slip workaround')
    p.add_argument('--diverge-transient-s', type=float, default=0.1, help='max time above the steady limit')
    p.add_argument('--max-accel', type=float, default=0.0,
                   help='rad/s^2 slew limit on the commanded rate (0 = steps); the controller limits acceleration too')
    p.add_argument('--out', required=True, help='output CSV path (manifest written next to it)')
    p.add_argument('--imu', action='store_true', help='log the pitch-stage gyro/accel each tick (bias at rest first)')
    p.add_argument('--pitch-motor', choices=('both', 'b'), default='both',
                   help="'b': pitch driven by motor B alone (A must be disabled; user 2026-11-23). Window "
                        "arguments stay in A-count convention (+ = down) and are mirrored onto B")
    p.add_argument('--pitch-b-offset', type=int, default=0,
                   help='pitch B target = -A target + offset (counts, from the shared 92H zero; 2026-11-23: '
                        'relative mirroring let A/B targets random-walk ~1.3 deg apart over runs)')
    p.add_argument('--microsteps', type=int, choices=(16, 32, 64, 128), default=16,
                   help='existing driver subdivision (default 16); 128 uses 0.125 RPM per F5 speed unit')
    p.add_argument('--speed-scale', type=float, default=1.0,
                   help='F5 speed field = RPM of the reference rate x this (+ --speed-add-rpm); 1.0 = the backend. '
                        '>1 lets the driver catch up lag built while accelerating')
    p.add_argument('--speed-add-rpm', type=int, default=0, help='physical RPM added to the speed field, also while holding')
    excitation = p.add_mutually_exclusive_group()
    excitation.add_argument('--chirp', metavar='F0,F1,SECONDS',
                            help='log rate chirp instead of steps (frequency response), e.g. 0.1,5,60')
    excitation.add_argument('--stepped-sine', metavar='HZ[,HZ...]',
                            help='dwell at each listed frequency in order (at least 8 samples per cycle)')
    p.add_argument('--chirp-pos-amp', type=float, default=0.10, help='max angle swing of the chirp (rad)')
    p.add_argument('--sine-cycles', type=int, default=6, help='whole cycles per stepped-sine dwell (minimum 3)')
    p.add_argument('--sine-pos-amp', type=float, default=0.10, help='max planned angle excursion per sine dwell (rad)')
    p.add_argument('--track-deg', type=float, default=2.0,
                   help='static reference/encoder allowance (plus |rate| x 0.15 s); the loaded yaw overshoots ~2.3 deg')
    p.add_argument('--pitch-b-sign', type=int, choices=(1, -1), default=1,
                   help='B counts per +angle (up): +1 before the 2026-11-25 rework, -1 after (envelope pitch B signs)')
    p.add_argument('--target-mode', choices=('lead', 'limit'), default='lead',
                   help='limit: like HIL soft mode since 2026-11-24 -- F5 target at the travel limit while >= one speed unit, '
                        'written on change + 100 ms keepalive, an unchanged hold written once')
    a = p.parse_args(argv)
    rates = [float(x) for x in a.rates.split(',')]
    assert all(0 < r <= a.max_rate <= 1.2 for r in rates) and 0 <= a.acc <= 255
    if not math.isfinite(a.hz) or a.hz <= 0:
        p.error('--hz must be finite and positive')
    # The driver uses 1 RPM units at 16/32/64 and 1/8 RPM at 128 (see common/gimbal/f5_position.py).
    speed_unit_rpm = 0.125 if a.microsteps == 128 else 1.0
    add_units = round(a.speed_add_rpm / speed_unit_rpm)
    if not math.isfinite(a.speed_scale) or a.speed_scale <= 0 or add_units < 0:
        p.error('--speed-scale must be finite and positive and --speed-add-rpm must be nonnegative')
    max_field = rpm_of(max(rates), speed_unit_rpm) * a.speed_scale
    if not math.isfinite(max_field) or max(1, round(max_field)) + add_units > 3000:
        p.error('the configured F5 speed exceeds the maximum field value of 3000')
    pitch = a.axis == 'pitch'
    if pitch:
        assert a.pitch_min_a is not None and a.pitch_max_a is not None and a.pitch_min_a < a.pitch_max_a
        assert a.acc != 0, 'acc 0 made the coupled pitch motors diverge (2026-11-22)'
    bonly = pitch and a.pitch_motor == 'b'
    dual = pitch and not bonly
    addrs = (3,) if bonly else (2, 3) if pitch else (1,)
    # counts per +angle (up): A +counts = down; B +counts = up until the 2026-11-25 rework, DOWN since (envelope
    # pitch B signs -1): --pitch-b-sign -1 gives B A's sign and A's count window.
    b_up = a.pitch_b_sign == 1
    sign = (1 if b_up else -1) if bonly else -1 if pitch else 1
    pmin, pmax = ((-a.pitch_max_a, -a.pitch_min_a) if bonly and b_up else (a.pitch_min_a, a.pitch_max_a)) if pitch else (None, None)
    if a.stepped_sine is not None:
        try:
            frequencies = [float(x) for x in a.stepped_sine.split(',')]
        except ValueError:
            p.error('--stepped-sine requires a comma-separated list of frequencies in Hz')
        if not all(0 < f <= a.hz / 8 for f in frequencies):
            p.error('--stepped-sine frequencies must be positive and at most --hz / 8')
        if a.sine_cycles < 3 or not all(math.isfinite(a.sine_cycles / f) for f in frequencies):
            p.error('--sine-cycles must specify at least 3 cycles with finite dwell durations')
        if not (math.isfinite(a.sine_pos_amp) and a.sine_pos_amp > 0 and math.isfinite(a.settle_s) and a.settle_s >= 0
                and math.isfinite(a.max_accel) and a.max_accel >= 0):
            p.error('stepped sine requires positive angle excursion and nonnegative settle time and acceleration')
        plan = stepped_sine_plan(frequencies, a.sine_cycles, max(rates), a.max_accel or 2.0, a.sine_pos_amp, a.settle_s)
    elif a.chirp:
        f0, f1, dur = (float(x) for x in a.chirp.split(','))
        assert 0 < f0 < f1 <= 10 and 5 <= dur <= 180
        plan = chirp_plan(f0, f1, dur, max(rates), a.max_accel if a.max_accel > 0 else 2.0, a.chirp_pos_amp, a.hz)
    else:
        plan = profile(rates, a.step_s, a.settle_s, random.Random(a.seed), a.random_steps)
    bus = Bus(a.port, a.baud)
    imu, imu_bias = open_imu() if a.imu else (None, None)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    events = []

    def stop_all(reason):
        for ad in addrs:
            try: bus.stop(ad)
            except Exception: pass
        events.append(dict(event='ABORT_F7', reason=reason)); print('ABORT_F7', reason, flush=True)

    start = [bus.counts(ad) for ad in addrs]
    if bonly and bus.read(2, 0x3A, 1)[0] != 0:
        raise SystemExit('pitch A is enabled: disable it first (jetson/tools/pitch_hold_share.py off)')
    if pitch and not pmin <= start[0] <= pmax:
        raise SystemExit('pitch outside window at start')
    if dual and abs(start[0] + start[1] - a.pitch_b_offset) > round(1.0 / 360 * CPR):
        raise SystemExit(f'pitch A/B mirror off by {start[0] + start[1] - a.pitch_b_offset} counts (> 1 deg): '
                         're-centre with jetson/tools/pitch_mirror_centre.py first')
    div = round(a.diverge_deg / 360 * CPR); yaw_cap = round(a.yaw_travel_deg / 360 * CPR)
    div_hard = round(a.diverge_transient_deg / 360 * CPR); over_since = None
    period = 1.0 / a.hz; idx = 0; ok = True
    prev = None; t_start = time.monotonic_ns()
    # Integrated reference in A-counts (pitch B mirrors A): never re-anchored to the encoder (see hil_backend).
    ref = float(start[0]); ref_t = time.monotonic(); track = round(a.track_deg / 360 * CPR)
    u = 0.0  # slewed rate actually commanded
    last_write = None; was_moving = False
    with out.open('x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
        try:
            for setting_id, (phase, amplitude, dur, *frequency) in enumerate(plan):
                freq_hz = frequency[0] if frequency else None
                t_phase_ns = time.monotonic_ns()
                t_phase = t_phase_ns / 1e9; nxt = t_phase
                while time.monotonic() - t_phase < dur:
                    t_enc = time.monotonic_ns()
                    c = [bus.counts(ad) for ad in addrs]
                    lat = (time.monotonic_ns() - t_enc) / 1e6
                    imu_row = {}
                    if imu is not None:
                        t_imu, g, acc = imu.read()
                        imu_row = dict(imu_t_ns=t_imu, gyro_x=g[0], gyro_y=g[1], gyro_z=g[2],
                                       acc_x=acc[0], acc_y=acc[1], acc_z=acc[2])
                    # Guards on measured position.
                    if dual:
                        twist = abs(c[0] + c[1] - a.pitch_b_offset)  # absolute mirror error
                        if twist > div_hard:
                            raise RuntimeError(f'pitch twist {twist} counts > hard limit {c}')
                        if twist > div:
                            over_since = over_since or time.monotonic()
                            if time.monotonic() - over_since > a.diverge_transient_s:
                                raise RuntimeError(f'pitch twist {twist} counts above steady limit too long {c}')
                        else:
                            over_since = None
                    if pitch and not pmin <= c[0] <= pmax:
                        raise RuntimeError(f'pitch window {c[0]}')
                    elif not pitch and abs(c[0] - start[0]) > yaw_cap:
                        raise RuntimeError(f'yaw travel cap {c[0] - start[0]}')
                    # Command (rate in axis frame; counts frame = sign x axis for A).
                    now = time.monotonic(); dt_cmd = now - ref_t
                    rate = amplitude
                    if freq_hz is not None:
                        rate *= math.sin(2 * math.pi * freq_hz * min(now - t_phase, dur))
                    if a.max_accel > 0:
                        u += max(-a.max_accel * dt_cmd, min(a.max_accel * dt_cmd, rate - u))
                    else:
                        u = rate
                    units = rpm_of(u, speed_unit_rpm)
                    applied = math.copysign(units * speed_unit_rpm * 2 * math.pi / 60, u) if units else 0.0
                    field = max(1, round(units * a.speed_scale)) + add_units
                    ref += sign * u * dt_cmd / RAD_PER_COUNT; ref_t = now
                    if pitch: ref = min(pmax, max(pmin, ref))
                    if abs(ref - c[0]) > track + abs(u) * 0.15 / RAD_PER_COUNT:  # same rule as hil_backend
                        raise RuntimeError(f'reference/encoder divergence {ref - c[0]:.0f} counts')
                    lead = round(sign * u * a.lead_s / RAD_PER_COUNT)
                    ta = round(ref) + lead
                    t_tx = time.monotonic_ns()
                    if a.target_mode == 'limit':
                        assert not dual, 'limit targets: single-motor axes only'
                        # 1 deg inside the window: driven into the top limit target, pitch overshot it by 16 counts
                        # (0.35 deg) and tripped the window guard (bench 2026-11-24).
                        inset = round(1.0 / 360 * CPR)
                        lo, hi = ((pmin + inset, pmax - inset) if pitch
                                  else (start[0] - yaw_cap + inset, start[0] + yaw_cap - inset))
                        moving = abs(u) * 60 / (2 * math.pi) >= speed_unit_rpm
                        if moving:
                            ta = hi if sign * u > 0 else lo
                        elif was_moving:
                            ref = float(c[0]); ta = c[0]   # come to rest: hold where the motor is
                        was_moving = moving
                        key = (field, ta)
                        if last_write is not None and last_write[0] == key and (
                                not moving or time.monotonic() - last_write[1] < 0.1):
                            payload = b''   # unchanged: not re-sent (HIL soft mode)
                        else:
                            last_write = (key, time.monotonic())
                            payload = bus.f5(3 if bonly else 1, field, a.acc, ta)
                    elif bonly:
                        ta = min(pmax, max(pmin, ta))
                        payload = bus.f5(3, field, a.acc, ta)
                    elif dual:
                        ta = min(pmax, max(pmin, ta))
                        tb = a.pitch_b_offset - ta
                        payload = bus.multi_f5([(2, field, a.acc, ta), (3, field, a.acc, tb)])
                        time.sleep(0.003)
                    else:
                        payload = bus.f5(1, field, a.acc, ta)
                    angle = sign * (c[0] - start[0]) * RAD_PER_COUNT
                    omega, dt, ov = 0.0, 0.0, 0
                    if prev is not None:
                        dt = (t_enc - prev[0]) / 1e9
                        if dt > 0: omega, ov = (angle - prev[1]) / dt, 1
                    prev = (t_enc, angle)
                    w.writerow(dict(sample_idx=idx, setting_id=setting_id, axis=a.axis, trial=0,
                        direction=(rate > 0) - (rate < 0), phase=phase,
                        profile='stepped_sine' if a.stepped_sine else phase, rate_setting_rad_s=abs(amplitude),
                        accel_byte=a.acc, cmd_rate_rad_s=u, cmd_rate_applied_rad_s=applied,
                        cmd_rate_encoded_rad_s=applied, limit_blocked=0, command_addrs=' '.join(map(str, addrs)),
                        command_payloads_hex=payload.hex(), command_tx_monotonic_ns=t_tx,
                        elapsed_s=(t_enc - t_start) / 1e9, phase_elapsed_s=(t_enc - t_phase_ns) / 1e9,
                        encoder_addr=addrs[0], counts=c[0], angle_rad=angle, omega_rad_s=omega, encoder_dt_s=dt,
                        valid_encoder=1, send_ok=1, missing_reply=0, send_dropped=0, omega_valid=ov,
                        reply_latency_ms=lat, pending_query_count=0, encoder_sample_monotonic_ns=t_enc,
                        counts_b=c[1] if dual else '', mirror_error_counts=c[0] + c[1] - a.pitch_b_offset if dual else '',
                        f5_speed_rpm=field * speed_unit_rpm, f5_speed_field=field,
                        excitation_freq_hz=freq_hz, **imu_row))
                    idx += 1
                    nxt += period; time.sleep(max(0.0, nxt - time.monotonic()))
            # Final hold at the reference (latched).
            hold = 1 + add_units
            if dual: bus.multi_f5([(2, hold, a.acc, round(ref)), (3, hold, a.acc, a.pitch_b_offset - round(ref))])
            else: bus.f5(addrs[0], hold, a.acc, round(ref))
        except Exception as e:
            ok = False; stop_all(repr(e))
    manifest = dict(tool='jetson.tools.f5_response_sweep', actuation='f5_limit' if a.target_mode == 'limit' else 'f5_lead', ok=ok, args=vars(a), samples=idx,
                    start_counts=start, rad_per_count=RAD_PER_COUNT, sign=sign, plan=plan, events=events,
                    speed_unit_rpm=speed_unit_rpm,
                    imu_bias=imu_bias)
    out.with_suffix('.json').write_text(json.dumps(manifest, indent=1))
    print(json.dumps(dict(ok=ok, samples=idx, csv=str(out))), flush=True)
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())
