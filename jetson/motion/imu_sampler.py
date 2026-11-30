"""Background MPU-9255 accelerometer + gyro sampler for the slip monitor (pitch-stage IMU).

Reads I2C bus 7 / 0x68 at ~100 Hz on a daemon thread and keeps only the latest sample. In the resident
stack nothing else owns the MPU, so the only write is waking it (PWR_MGMT_1 = 0x01) if it is asleep;
full-scale ranges are read from the device, never changed. Failures never raise into the caller:
latest() returns None while the IMU is unavailable or stale, and the error is kept for status.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImuSample:
    t_ns: int
    acc: tuple[float, float, float]     # g
    gyro: tuple[float, float, float]    # rad/s


class Mpu9255:
    def __init__(self, bus_no=7, addr=0x68, wake=True):
        from smbus2 import SMBus
        self.bus, self.addr = SMBus(bus_no), addr
        if self.bus.read_byte_data(addr, 0x6B) & 0x40:
            if not wake:
                raise RuntimeError('MPU asleep (PWR_MGMT_1 bit 6)')
            self.bus.write_byte_data(addr, 0x6B, 0x01); time.sleep(0.1)
        self.acc_lsb = 16384.0 / (1 << ((self.bus.read_byte_data(addr, 0x1C) >> 3) & 3))
        self.gyro_lsb = 131.0 / (1 << ((self.bus.read_byte_data(addr, 0x1B) >> 3) & 3))

    def read(self):
        raw = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)
        v = [int.from_bytes(bytes(raw[i:i + 2]), 'big', signed=True) for i in range(0, 14, 2)]
        return (tuple(x / self.acc_lsb for x in v[0:3]),
                tuple(math.radians(x / self.gyro_lsb) for x in v[4:7]))

    def close(self):
        try: self.bus.close()
        except Exception: pass


class ImuSampler:
    def __init__(self, reader_factory=Mpu9255, hz=100.0, max_age_ns=50_000_000, clock=time.monotonic_ns, publish=None):
        self.reader_factory, self.period, self.max_age_ns, self.clock = reader_factory, 1.0 / hz, max_age_ns, clock
        # Optional loopback PUB of every sample (smoothness / hold measurements, bench 2026-11-24).
        self.publish = publish
        self._latest: ImuSample | None = None
        self.error: str | None = None
        self._stop = threading.Event(); self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name='imu-sampler', daemon=True); self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def latest(self, now_ns: int | None = None) -> ImuSample | None:
        s = self._latest
        if s is None:
            return None
        now = self.clock() if now_ns is None else now_ns
        return s if 0 <= now - s.t_ns <= self.max_age_ns else None

    def _run(self):
        reader = None
        pub = None
        if self.publish:
            import json as _json
            import zmq
            pub = zmq.Context.instance().socket(zmq.PUB); pub.setsockopt(zmq.LINGER, 0); pub.setsockopt(zmq.SNDHWM, 256)
            pub.bind(self.publish)
        while not self._stop.is_set():
            try:
                if reader is None:
                    reader = self.reader_factory()
                acc, gyro = reader.read()
                self._latest = ImuSample(self.clock(), acc, gyro)
                if pub is not None:
                    try:pub.send_string(_json.dumps(dict(t_ns=self._latest.t_ns, acc=acc, gyro=gyro)), flags=1)  # NOBLOCK
                    except Exception:  # noqa: BLE001 - measurement only
                        pass
                if self.error is not None:
                    _LOG.info('IMU sampler recovered'); self.error = None
            except Exception as exc:  # noqa: BLE001 - IMU loss must not affect motion
                if self.error is None:
                    _LOG.warning('IMU sampler unavailable: %s', exc)
                self.error = repr(exc)
                if reader is not None:
                    reader.close(); reader = None
                self._stop.wait(1.0); continue
            self._stop.wait(self.period)


class BiasedImu:
    """Polled reader with a gyro bias captured at rest (bench sweeps log load-side rate next to encoders)."""

    def __init__(self, reader=None, clock=time.monotonic_ns):
        self.reader = reader if reader is not None else Mpu9255()
        self.clock = clock
        self.bias = (0.0, 0.0, 0.0)

    def capture_bias(self, seconds=1.0, hz=200.0, max_drift_rad_s=0.005, sleep=time.sleep):
        """Average the gyro while the stage is still. Stillness = the first- and second-half means agree
        within max_drift: holding vibration (DLPF off, per-sample spread ~0.01 rad/s) averages out,
        real motion does not (bench 2026-11-23)."""
        n = max(10, int(seconds * hz)); rows = []
        for _ in range(n):
            rows.append(self.reader.read()[1]); sleep(1.0 / hz)
        h = n // 2
        mean = tuple(sum(r[i] for r in rows) / n for i in range(3))
        first = [sum(r[i] for r in rows[:h]) / h for i in range(3)]
        second = [sum(r[i] for r in rows[h:]) / (n - h) for i in range(3)]
        drift = max(abs(first[i] - second[i]) for i in range(3))
        std = max(math.sqrt(sum((r[i] - mean[i]) ** 2 for r in rows) / n) for i in range(3))
        if drift > max_drift_rad_s:
            raise RuntimeError(f'gyro not still during bias capture (mean changed {drift:.4f} rad/s)')
        self.bias = mean
        return dict(bias_rad_s=list(mean), std_rad_s=std, half_mean_drift_rad_s=drift, samples=n)

    def read(self):
        """(t_ns, gyro minus bias, accel)."""
        acc, gyro = self.reader.read(); t = self.clock()
        return t, tuple(g - b for g, b in zip(gyro, self.bias)), acc


class Mpu9255Fifo:
    """Gyro samples from the MPU FIFO at a fixed rate with per-sample timestamps (latency measurement).

    Configures SMPLRT_DIV / CONFIG (DLPF) / FIFO_EN / USER_CTRL and restores the original values on
    close(). Each burst is timestamped backwards from its read time at the nominal period; the DLPF
    group delay (gyro DLPF_CFG=1: 2.9 ms) is reported so analyses can remove it.
    """
    DLPF_DELAY_S = {0: 0.00097, 1: 0.0029, 2: 0.0039, 3: 0.0059}
    _REGS = (0x19, 0x1A, 0x1B, 0x23, 0x6A)

    def __init__(self, bus_no=7, addr=0x68, rate_hz=500, dlpf=1, clock=time.monotonic_ns, bus=None):
        if bus is None:
            from smbus2 import SMBus
            bus = SMBus(bus_no)
        self.bus, self.addr, self.clock = bus, addr, clock
        if self.bus.read_byte_data(addr, 0x6B) & 0x40:
            self.bus.write_byte_data(addr, 0x6B, 0x01); time.sleep(0.1)
        self.saved = {r: self.bus.read_byte_data(addr, r) for r in self._REGS}
        self.period_s = 1.0 / rate_hz; self.dlpf = dlpf
        self.group_delay_s = self.DLPF_DELAY_S[dlpf]
        self.gyro_lsb = 131.0 / (1 << ((self.saved[0x1B] >> 3) & 3))
        w = self.bus.write_byte_data
        w(addr, 0x19, max(0, round(1000 / rate_hz) - 1))      # 1 kHz internal / (1 + div)
        w(addr, 0x1A, (self.saved[0x1A] & 0xB8) | 0x40 | dlpf)  # FIFO_MODE=1 (no overwrite), DLPF
        w(addr, 0x1B, self.saved[0x1B] & 0xFC)                  # FCHOICE_B = 0: DLPF in use
        w(addr, 0x23, 0x70)                                     # gyro X, Y, Z into the FIFO
        w(addr, 0x6A, (self.saved[0x6A] | 0x04) & ~0x40 & 0xFF); time.sleep(0.01)  # reset FIFO
        w(addr, 0x6A, (self.saved[0x6A] | 0x40) & 0xFF)          # enable FIFO
        self.overflows = 0

    def read_burst(self):
        """[(t_ns, gx, gy, gz)] for every complete sample in the FIFO now."""
        if self.bus.read_byte_data(self.addr, 0x3A) & 0x10:
            self.overflows += 1
        hi, lo = self.bus.read_byte_data(self.addr, 0x72), self.bus.read_byte_data(self.addr, 0x73)
        # Anchor at the count read: the newest counted sample was written within one period before it.
        # (Anchoring after the data transfer would add the I2C transfer time to every sample.)
        t_read = self.clock() - round(0.5 * self.period_s * 1e9)
        count = ((hi & 0x1F) << 8 | lo) // 6 * 6
        data = []
        while len(data) < count:
            data += self.bus.read_i2c_block_data(self.addr, 0x74, min(30, count - len(data)))
        n = count // 6; out = []
        for i in range(n):
            v = [int.from_bytes(bytes(data[6 * i + k:6 * i + k + 2]), 'big', signed=True) for k in (0, 2, 4)]
            t = t_read - round((n - 1 - i) * self.period_s * 1e9)
            out.append((t,) + tuple(math.radians(x / self.gyro_lsb) for x in v))
        return out

    def close(self):
        for reg, value in self.saved.items():
            try: self.bus.write_byte_data(self.addr, reg, value)
            except Exception: pass


def stage_tilt(endpoint: str = 'tcp://127.0.0.1:25579', seconds: float = 0.6, *, max_gyro_rad_s: float = 0.05,
               timeout_s: float = 2.0, mount=None) -> float:
    """Pitch-up tilt (rad) of the still stage from the motion owner's published IMU samples, averaged over
    `seconds` (Operations > Pitch level, 2026-11-30). Raises ValueError when no samples arrive or the stage moves."""
    import json
    import zmq
    from common.gimbal.slip_monitor import ImuMount, imu_pitch_up_rad
    ctx = zmq.Context.instance(); sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.LINGER, 0); sock.setsockopt_string(zmq.SUBSCRIBE, ''); sock.connect(endpoint)
    acc, gyro = [], []
    try:
        start = time.monotonic(); end = start + seconds
        while time.monotonic() < max(end, start + 0.05) or (not acc and time.monotonic() < start + timeout_s):
            if sock.poll(100):
                m = json.loads(sock.recv())
                acc.append(m['acc']); gyro.append(math.sqrt(sum(g * g for g in m['gyro'])))
    finally:
        sock.close(0)
    if len(acc) < 10:
        raise ValueError(f'stage IMU: {len(acc)} samples in {seconds:.1f} s (IMU stream down?)')
    if max(gyro) > max_gyro_rad_s:
        raise ValueError(f'stage moving ({max(gyro):.2f} rad/s): let it settle and try again')
    mean = [sum(v[i] for v in acc) / len(acc) for i in range(3)]
    return imu_pitch_up_rad(*mean, mount or ImuMount())
