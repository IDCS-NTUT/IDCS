import math

import numpy as np
import pytest

from common.imu_latency import command_to_motion, fit_delay, fit_delay_any_axis
from jetson.motion.imu_sampler import BiasedImu, Mpu9255Fifo


def scene(delay_s=0.023, fps=60.0, seconds=8.0, seed=1):
    rng = np.random.default_rng(seed)
    gt = np.arange(0, seconds, 0.002)                     # 500 Hz gyro
    rate = np.zeros_like(gt)
    for start in np.arange(0.5, seconds - 1, 0.7):        # alternating ~1 rad/s moves
        on = (gt >= start) & (gt < start + 0.25)
        rate[on] = (1 if int(start / 0.7) % 2 else -1) * np.sin(np.pi * (gt[on] - start) / 0.25)
    angle = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(gt))])
    ft = np.arange(0.1, seconds - 0.1, 1 / fps)
    ft = ft + rng.normal(0, 0.0005, ft.size)                # stamp jitter
    true_angle = np.interp(ft - delay_s, gt, angle)
    px = 300.0 * true_angle                                  # pixels per rad
    shift = np.r_[0, np.diff(px)] + rng.normal(0, 0.05, ft.size)
    noisy_rate = rate + rng.normal(0, 0.002, rate.size) + 0.003   # noise + residual bias
    return gt, noisy_rate, ft, shift


def test_recovers_delay_and_scale():
    gt, rate, ft, shift = scene(0.023)
    f = fit_delay(gt, rate, ft, shift)
    assert f.delay_s == pytest.approx(0.023, abs=0.001)
    assert f.scale == pytest.approx(300.0, rel=0.03) and f.explained > 0.95


def test_negative_delay_and_axis_sign_found():
    gt, rate, ft, shift = scene(-0.008, seed=2)
    xyz = np.column_stack([np.random.default_rng(3).normal(0, 0.01, gt.size), np.zeros_like(gt), -rate])
    f = fit_delay_any_axis(gt, xyz, ft, shift)
    assert f.axis == 2 and f.sign == -1.0 and f.delay_s == pytest.approx(-0.008, abs=0.001)


def test_command_to_motion():
    gt = np.arange(0, 2, 0.002); rate = np.where((gt > 1.031) & (gt < 1.3), 0.5, 0.0)
    assert command_to_motion([1.0], gt, rate)[0] == pytest.approx(0.032, abs=0.0025)


class _Reader:
    """Holding vibration (zero-mean wobble) always; `moving` adds a real rotation that speeds up."""
    def __init__(self, moving=False):
        self.moving = moving; self.i = 0

    def read(self):
        self.i += 1
        wobble = 0.015 * math.sin(self.i)
        ramp = 0.0001 * self.i if self.moving else 0.0
        return (0.0, 0.0, 1.0), (0.01 + wobble + ramp, -0.02, 0.003)


def test_bias_capture_and_refusal():
    imu = BiasedImu(reader=_Reader(), clock=lambda: 5)
    info = imu.capture_bias(sleep=lambda s: None)
    assert info['bias_rad_s'] == pytest.approx([0.01, -0.02, 0.003], abs=2e-4)   # vibration averages out
    assert info['std_rad_s'] > 0.01                                               # ... though it is there
    with pytest.raises(RuntimeError):
        BiasedImu(reader=_Reader(moving=True)).capture_bias(sleep=lambda s: None)


class _Bus:
    """MPU register file with a FIFO holding three gyro samples."""
    def __init__(self):
        self.regs = {0x6B: 0x01, 0x19: 0x07, 0x1A: 0x03, 0x1B: 0x00, 0x23: 0x00, 0x6A: 0x00, 0x3A: 0x00}
        raw = b''.join(int(v).to_bytes(2, 'big', signed=True) for v in (131, 0, -262, 0, 131, 0, 262, 0, 0))
        self.fifo = list(raw); self.writes = []

    def read_byte_data(self, addr, reg):
        if reg == 0x72: return len(self.fifo) >> 8
        if reg == 0x73: return len(self.fifo) & 0xFF
        return self.regs.get(reg, 0)

    def write_byte_data(self, addr, reg, value):
        self.writes.append((reg, value)); self.regs[reg] = value

    def read_i2c_block_data(self, addr, reg, n):
        out, self.fifo = self.fifo[:n], self.fifo[n:]; return out


def test_fifo_reader_timestamps_and_restores_registers():
    bus = _Bus(); t = [1_000_000_000]
    fifo = Mpu9255Fifo(bus=bus, rate_hz=500, clock=lambda: t[0])
    assert bus.regs[0x19] == 1 and bus.regs[0x23] == 0x70 and bus.regs[0x1A] & 0x07 == 1
    samples = fifo.read_burst()
    assert len(samples) == 3
    assert samples[0][1] == pytest.approx(math.radians(1)) and samples[0][3] == pytest.approx(math.radians(-2))
    assert samples[2][0] - samples[1][0] == 2_000_000 and samples[2][0] == 1_000_000_000 - 1_000_000
    fifo.close()
    assert all(bus.regs[r] == v for r, v in {0x19: 0x07, 0x1A: 0x03, 0x23: 0x00, 0x6A: 0x00}.items())


def test_image_shifts_recover_known_motion():
    pytest.importorskip('cv2')
    import sys
    sys.path.insert(0, 'jetson/tools')
    from imu_frame_latency import image_shifts
    rng = np.random.default_rng(0)
    big = rng.random((400, 800)).astype(np.float32)
    import cv2
    big = cv2.GaussianBlur(big, (0, 0), 2.0)
    frames = []
    for x in (0.0, 2.5, 6.0, 6.0, 4.0):
        m = np.float32([[1, 0, -x - 100], [0, 1, -100]])
        frames.append((cv2.warpAffine(big, m, (320, 180)) * 255).astype(np.uint8))
    dx = image_shifts(frames)[:, 0]
    assert np.allclose(np.abs(dx[1:]), [2.5, 3.5, 0.0, 2.0], atol=0.3)   # phase-correlation pixel locking
