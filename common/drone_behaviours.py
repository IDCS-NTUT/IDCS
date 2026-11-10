"""Scripted drone flight behaviours around a defended asset, with ground-truth intent.

Shared by the offline intent simulator (tools/threat_intent_sim.py) and the
SIM swarm scene (pc/sim_camera.py planner_eval), so both fly the same
patterns. Coordinates are planar (x, z) relative to the asset at the origin,
plus altitude; intent labels are the script's, independent of zone rules.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

# behaviour -> intent index into jetson.threat_intent.INTENT_CLASSES
INTENTS = {
    "attack_direct": 2, "attack_dogleg": 2, "attack_popup": 2, "attack_weave": 2,
    "loiter": 1, "decoy": 1, "flyby": 0,
}


def _heading_to(p: np.ndarray, target_xz: np.ndarray) -> np.ndarray:
    d = target_xz - p
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else np.array([1.0, 0.0])


def _rotate(vec: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])


def _turn_towards(heading: np.ndarray, want: np.ndarray, max_step: float) -> np.ndarray:
    ang = math.atan2(want[1], want[0]) - math.atan2(heading[1], heading[0])
    ang = (ang + math.pi) % (2 * math.pi) - math.pi
    return _rotate(heading, max(-max_step, min(max_step, ang)))


def fly(rng: np.random.Generator, behaviour: str, start_xz, start_alt: float, speed: float, dt: float, *,
        breach_radius_m: float = 0.5, max_t: float = 30.0) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """True trajectory sampled every ``dt``: times (N,), positions (N, 3) as (x, altitude, z), breach time.

    Attacks end at the breach; fly-bys and decoys end once they are 6 m
    beyond their start range; loiters end after 15-25 s.
    """
    if behaviour not in INTENTS:
        raise ValueError(f"unknown behaviour {behaviour!r}")
    p = np.asarray(start_xz, dtype=np.float64).copy()
    start_range = float(np.linalg.norm(p))
    alt = float(start_alt)
    to_asset = _heading_to(p, np.zeros(2))
    turn_rate = math.radians(float(rng.uniform(60, 140)))
    heading = to_asset.copy()
    state: dict = {}
    if behaviour == "attack_direct":
        heading = _rotate(to_asset, float(rng.normal(0, 0.03)))
    elif behaviour == "attack_weave":
        state.update(amp=math.radians(float(rng.uniform(25, 50))), period=float(rng.uniform(1.5, 4.0)))
    elif behaviour == "attack_dogleg":
        miss = float(rng.uniform(3.0, 8.0))
        heading = _rotate(to_asset, math.asin(min(0.95, miss / max(start_range, 1e-6))) * rng.choice([-1, 1]))
        state["turn_at"] = float(rng.uniform(1.0, 5.0))
    elif behaviour == "attack_popup":
        alt = max(alt, float(rng.uniform(6.0, 10.0)))
        state["level_until"] = float(rng.uniform(0.5, 3.0))
    elif behaviour == "flyby":
        miss = float(rng.uniform(2.5, 10.0))
        heading = _rotate(to_asset, math.asin(min(0.98, miss / max(start_range, 1e-6))) * rng.choice([-1, 1]))
        max_t = min(max_t, float(rng.uniform(12.0, 25.0)))
    elif behaviour == "decoy":
        state.update(peel_range=float(rng.uniform(3.5, 8.0)),
                     peel_angle=math.radians(float(rng.uniform(90, 180))) * rng.choice([-1, 1]), peeled=None)
        max_t = min(max_t, float(rng.uniform(15.0, 25.0)))
    elif behaviour == "loiter":
        state.update(orbit=rng.random() < 0.5, radius=float(rng.uniform(0.5, 3.0)), centre=p.copy(),
                     phase=float(rng.uniform(0, 2 * math.pi)), drift=np.zeros(2))
        state["omega"] = min(speed, 1.5) / state["radius"] * rng.choice([-1, 1])
        max_t = min(max_t, float(rng.uniform(15.0, 25.0)))

    out, breach, t = [], None, 0.0
    while t <= max_t:
        if behaviour == "loiter":
            if state["orbit"]:
                ang = state["phase"] + state["omega"] * t
                p = state["centre"] + state["radius"] * np.array([math.cos(ang), math.sin(ang)])
            else:
                state["drift"] = 0.98 * state["drift"] + rng.normal(0, 0.05, 2)
                p = p + state["drift"] * dt
            alt_now = alt + 0.3 * math.sin(0.7 * t)
        else:
            if behaviour == "attack_popup" and t > state["level_until"]:
                alt = max(1.0, alt - (alt - 1.0) * speed * dt / max(float(np.linalg.norm(p)), 0.5))
            alt_now = alt
            far = np.linalg.norm(p) > 1.0
            if behaviour in ("attack_direct", "attack_popup") and far:
                heading = _heading_to(p, np.zeros(2))
            elif behaviour == "attack_weave" and far:
                heading = _rotate(_heading_to(p, np.zeros(2)), state["amp"] * math.sin(2 * math.pi * t / state["period"]))
            elif behaviour == "attack_dogleg" and t >= state["turn_at"]:
                heading = _turn_towards(heading, _heading_to(p, np.zeros(2)), turn_rate * dt)
            elif behaviour == "decoy":
                if state["peeled"] is None and np.linalg.norm(p) <= state["peel_range"]:
                    state["peeled"] = _rotate(heading, state["peel_angle"])
                if state["peeled"] is not None:
                    heading = _turn_towards(heading, state["peeled"], turn_rate * dt)
            p = p + heading * speed * dt
        out.append((t, p[0], alt_now, p[1]))
        if INTENTS[behaviour] == 2 and np.linalg.norm(p) <= breach_radius_m:
            breach = t
            break
        if behaviour in ("flyby", "decoy") and np.linalg.norm(p) > start_range + 6.0:
            break
        t += dt
    arr = np.array(out)
    return arr[:, 0], arr[:, 1:4], breach
