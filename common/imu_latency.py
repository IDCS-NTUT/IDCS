"""Camera latency from the pitch-stage gyro: when did the camera physically turn vs when does the image
show it (pure analysis; capture in jetson/tools/imu_frame_latency.py).

Frame i has a timestamp t_i (Argus start-of-frame, or arrival in software) and an image shift s_i from
frame i-1 (phase correlation, pixels). With the gyro angle G(t) (integrated, sample times already
corrected for the gyro's own filter delay), the model is

    s_i = k * (G(t_i - d) - G(t_{i-1} - d))

d is the delay: the image content of a frame stamped t was captured at t - d. A grid search over d
(least squares for k at each d) is refined by a parabola through the best three points. Increments,
not absolute angles, are compared, so gyro bias drift and phase-correlation offsets do not accumulate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DelayFit:
    delay_s: float
    scale: float          # image units per gyro radian (pixels/rad for pixel shifts)
    residual_rms: float   # in image units
    explained: float      # 1 - SSE/SS of the shifts (0..1)
    axis: int | None = None
    sign: float = 1.0


def integrate(t_s: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Trapezoid integral of the rate (angle up to a constant)."""
    out = np.zeros_like(rate, dtype=float)
    out[1:] = np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t_s))
    return out


def fit_delay(gyro_t_s, gyro_rate, frame_t_s, frame_shift, *, delays_s=None) -> DelayFit:
    gt = np.asarray(gyro_t_s, float); gr = np.asarray(gyro_rate, float)
    ft = np.asarray(frame_t_s, float); fs = np.asarray(frame_shift, float)
    if delays_s is None:
        delays_s = np.arange(-0.05, 0.25 + 1e-9, 0.0005)
    angle = integrate(gt, gr)
    ok = (ft[1:] - 0.3 > gt[0]) & (ft[1:] < gt[-1])   # whole delay range inside the gyro record
    s = fs[1:][ok]
    if s.size < 10:
        raise ValueError('too few frames overlap the gyro record')
    ss = float(np.sum((s - 0.0) ** 2))
    costs = []
    for d in delays_s:
        p = np.interp(ft[1:][ok] - d, gt, angle) - np.interp(ft[:-1][ok] - d, gt, angle)
        pp = float(p @ p)
        k = float(p @ s) / pp if pp > 0 else 0.0
        costs.append((float(np.sum((s - k * p) ** 2)), k))
    sse = np.array([c[0] for c in costs]); j = int(np.argmin(sse))
    d = float(delays_s[j])
    if 0 < j < len(delays_s) - 1:
        y0, y1, y2 = sse[j - 1], sse[j], sse[j + 1]; den = y0 - 2 * y1 + y2
        if den > 0:
            d += 0.5 * (y0 - y2) / den * float(delays_s[1] - delays_s[0])
    p = np.interp(ft[1:][ok] - d, gt, angle) - np.interp(ft[:-1][ok] - d, gt, angle)
    pp = float(p @ p)
    if pp == 0.0:  # this gyro axis saw no motion
        return DelayFit(d, 0.0, float(math.sqrt(np.mean(s ** 2))), 0.0)
    k = float(p @ s) / pp
    res = s - k * p
    return DelayFit(d, k, float(math.sqrt(np.mean(res ** 2))), 1.0 - float(res @ res) / ss if ss > 0 else 0.0)


def fit_delay_any_axis(gyro_t_s, gyro_xyz, frame_t_s, frame_shift, **kw) -> DelayFit:
    """Try each raw gyro axis (mapping not yet calibrated); the best-explained one wins."""
    g = np.asarray(gyro_xyz, float)
    fits = []
    for axis in range(3):
        f = fit_delay(gyro_t_s, g[:, axis], frame_t_s, frame_shift, **kw)
        fits.append(DelayFit(f.delay_s, abs(f.scale), f.residual_rms, f.explained, axis, 1.0 if f.scale >= 0 else -1.0))
    return max(fits, key=lambda f: f.explained)


def command_to_motion(command_t_s, gyro_t_s, gyro_rate, *, threshold_rad_s=0.05, window_s=0.5):
    """Per command: delay from the write to the first gyro sample above threshold."""
    gt = np.asarray(gyro_t_s, float); gr = np.abs(np.asarray(gyro_rate, float)); out = []
    for c in command_t_s:
        idx = np.nonzero((gt >= c) & (gt <= c + window_s) & (gr > threshold_rad_s))[0]
        if idx.size:
            out.append(float(gt[idx[0]] - c))
    return out
