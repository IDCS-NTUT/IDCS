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
    def __init__(self, reader_factory=Mpu9255, hz=100.0, max_age_ns=50_000_000, clock=time.monotonic_ns):
        self.reader_factory, self.period, self.max_age_ns, self.clock = reader_factory, 1.0 / hz, max_age_ns, clock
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
        while not self._stop.is_set():
            try:
                if reader is None:
                    reader = self.reader_factory()
                acc, gyro = reader.read()
                self._latest = ImuSample(self.clock(), acc, gyro)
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
