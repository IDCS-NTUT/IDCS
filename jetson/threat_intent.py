"""Per-track flight-intent estimate from a short observed trajectory (System 1).

The zone/breakthrough rules (``jetson.swarm_planner``) see one instant: range,
closing speed and zone. This model sees the last 1.5 s of the track in the
defended asset's frame (heading, turns, dives, orbits) and estimates the
flight's intent: benign (transit / fly-by), suspicious (loiter, feint) or
threatening (attack run). It is advisory: callers may only raise attention
or engagement priority with it; the rules remain the floor.

The three classes label simulated drone flight trajectories (fly-by transit, loiter/feint,
inward approach toward the camera reference point) for a multi-target camera-scheduling
study; there is no effector.

Inputs are what the live pipeline measures for a track: time, absolute bearing
(azimuth/elevation of the target from the camera, from mount pose plus pixel
offset), known-size range and detector confidence. The asset is the camera
position projected to the ground plane. Inference is a small numpy MLP (no
GPU, no TensorRT): weights come from ``tools/train_threat_intent.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

INTENT_CLASSES = ("benign", "suspicious", "threatening")
WINDOW_S = 1.5
STEP_S = 0.1
STEPS = int(round(WINDOW_S / STEP_S))  # 15 resampled history steps
VELOCITY_WINDOW_S = 1.0
MIN_OBSERVATIONS = 6
FEATURE_SIZE = STEPS * 4 + 11


@dataclass(frozen=True)
class TrackObservation:
    time_s: float
    azimuth_rad: float   # bearing in the ground plane, any fixed origin
    elevation_rad: float  # above the horizon
    range_m: float       # camera-to-target (known-size estimate)
    confidence: float


def _fit_velocity(pos: np.ndarray) -> np.ndarray:
    """Least-squares (vx, vz, valt) over the samples given; zeros if too short."""
    if len(pos) < 3 or pos[-1, 0] - pos[0, 0] < 0.25:
        return np.zeros(3)
    t = pos[:, 0] - pos[:, 0].mean()
    denom = max(float(np.dot(t, t)), 1e-9)
    return np.array([float(np.dot(t, pos[:, k] - pos[:, k].mean())) / denom for k in (1, 2, 3)])


def track_features(obs: Sequence[TrackObservation], *, camera_height_m: float = 1.0,
                   first_time_s: Optional[float] = None) -> Optional[np.ndarray]:
    """Feature vector for the newest observation, or None while the track is too short.

    ``obs`` needs to cover at least the last WINDOW_S; ``first_time_s`` is when
    the track was first seen (default: the oldest observation given).

    Planar coordinates are rotated so the target's current position lies on
    +u (away from the asset) and mirrored so its lateral velocity is >= 0:
    a left-to-right fly-by and its mirror image look the same.
    """
    if len(obs) < MIN_OBSERVATIONS:
        return None
    now = obs[-1].time_s
    first = obs[0].time_s if first_time_s is None else first_time_s
    arr = np.array([(o.time_s, o.azimuth_rad, o.elevation_rad, o.range_m, o.confidence) for o in obs
                    if now - o.time_s <= WINDOW_S + 1e-9], dtype=np.float64)
    if len(arr) < MIN_OBSERVATIONS:
        return None
    times = arr[:, 0]
    horizontal = arr[:, 3] * np.cos(arr[:, 2])
    pos = np.column_stack((times, horizontal * np.sin(arr[:, 1]), horizontal * np.cos(arr[:, 1]),
                           camera_height_m + arr[:, 3] * np.sin(arr[:, 2])))
    cur = pos[-1]
    r_now = math.hypot(cur[1], cur[2])
    if r_now < 1e-6:
        return None
    u = np.array([cur[1], cur[2]]) / r_now
    v = np.array([-u[1], u[0]])
    vx, vz, valt = (float(x) for x in _fit_velocity(pos[times >= now - VELOCITY_WINDOW_S]))
    radial = vx * u[0] + vz * u[1]          # + = moving away from the asset
    lateral = vx * v[0] + vz * v[1]
    sign = 1.0 if lateral >= 0 else -1.0
    lateral *= sign
    speed = math.hypot(radial, lateral)
    closing = -radial
    if closing > 1e-3:
        t_cpa = r_now * closing / max(speed * speed, 1e-9)
        miss = r_now * lateral / max(speed, 1e-9)
    else:
        t_cpa, miss = 0.0, r_now
    # Nearest sample to each 0.1 s history instant (ties: the earlier sample).
    t_k = now - (STEPS - 1 - np.arange(STEPS)) * STEP_S
    right = np.clip(np.searchsorted(times, t_k), 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    j = np.where(np.abs(times[left] - t_k) <= np.abs(times[right] - t_k), left, right)
    filled = np.abs(times[j] - t_k) <= STEP_S * 0.75
    d = pos[j, 1:3] - cur[1:3]
    history = np.column_stack((d @ u / 5.0, sign * (d @ v) / 5.0, (pos[j, 3] - cur[3]) / 5.0, np.ones(STEPS)))
    history[~filled] = 0.0
    clip = lambda x, lo, hi: lo if x < lo else hi if x > hi else x  # noqa: E731 (scalar np.clip is slow)
    scalars = np.array([
        min(r_now / 20.0, 2.0), clip(cur[3] / 5.0, -1.0, 3.0),
        clip(closing / 5.0, -2.0, 2.0), clip(lateral / 5.0, 0.0, 2.0), clip(valt / 5.0, -2.0, 2.0),
        clip(miss / 10.0, 0.0, 2.0), clip(t_cpa / 20.0, 0.0, 1.0),
        min((now - first) / 5.0, 2.0),
        float(filled.mean()),  # filled share of the history: rate-independent
        float(arr[:, 4].mean()), 1.0 if closing > 0.1 else 0.0,
    ])
    return np.concatenate([history.reshape(-1), scalars]).astype(np.float32)


class ThreatIntentModel:
    """Numpy MLP: features -> probabilities over INTENT_CLASSES."""

    def __init__(self, weights: dict):
        self.layers = []
        k = 0
        while f"w{k}" in weights:
            self.layers.append((np.asarray(weights[f"w{k}"], np.float32), np.asarray(weights[f"b{k}"], np.float32)))
            k += 1
        if not self.layers or self.layers[0][0].shape[0] != FEATURE_SIZE:
            raise ValueError(f"intent model must take {FEATURE_SIZE} features")
        if self.layers[-1][0].shape[1] != len(INTENT_CLASSES):
            raise ValueError("intent model must output one score per intent class")
        self.mean = np.asarray(weights["mean"], np.float32)
        self.std = np.asarray(weights["std"], np.float32)

    @classmethod
    def load(cls, path: Path | str) -> "ThreatIntentModel":
        with np.load(path) as data:
            return cls({k: data[k] for k in data.files})

    def predict(self, features: np.ndarray) -> np.ndarray:
        """(N, FEATURE_SIZE) or (FEATURE_SIZE,) -> (N, 3) probabilities."""
        x = (np.atleast_2d(features).astype(np.float32) - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)
