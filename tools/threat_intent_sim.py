#!/usr/bin/env python3
"""Kinematic drone behaviours with ground-truth intent, seen through our sensor errors.

Offline only (no renderer, no services). Each track is one drone flying one
scripted behaviour around a defended asset at the planar origin, observed
from a camera at the asset (height 1 m) the way the live pipeline sees it:
bearing with tracker jitter, known-size range with per-track bias (YOLO
boxes ~50% wider than the drone read short) and per-frame noise, dropouts,
and a detection range set by the drone's size.

Intent labels come from the script, independent of the zone rules:
  threatening  attack_direct, attack_dogleg, attack_popup (end in a breach)
  suspicious   loiter (orbit or hover at standoff), decoy (charge, then peel off)
  benign       flyby (straight transit, any miss distance >= 2.5 m)

Also scores the deployed rule classifier (the real
``SwarmPlannerRuntime._classify_live_threat_level``) and a closest-approach
rule on the same observations.

    python tools/threat_intent_sim.py baseline --tracks 1200 --seed 3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.drone_behaviours import INTENTS, fly  # noqa: E402
from jetson.threat_intent import INTENT_CLASSES, TrackObservation, track_features  # noqa: E402

DT = 1.0 / 30.0
CAMERA_HEIGHT_M = 1.0
FX_PX = 265.1          # deployed 1280-px, 135-degree camera
MIN_BOX_PX = 14.0      # smallest box the detector reliably holds
BREACH_RADIUS_M = 0.5
BEHAVIOURS = {k: v for k, v in INTENTS.items() if k != "attack_weave"}  # trained behaviours
# "shifted" tests generalisation: faster drones, worse ranging and tracking,
# more dropouts, and a weaving attack never seen in training.
PROFILES = {
    "nominal": dict(speed=(0.6, 3.0), bias=(0.65, 1.05), range_noise=0.05, bearing_px=1.5, drop_p=0.04,
                    behaviours=tuple(BEHAVIOURS)),
    "shifted": dict(speed=(1.5, 6.0), bias=(0.5, 1.1), range_noise=0.09, bearing_px=3.0, drop_p=0.08,
                    behaviours=(*BEHAVIOURS, "attack_weave")),
    # Training world: every track draws its own sensor quality (domain
    # randomisation across nominal..shifted); the weaving attack stays unseen.
    "broad": dict(speed=(0.6, 6.0), bias=(0.5, 1.1), range_noise=(0.03, 0.1), bearing_px=(1.0, 3.5),
                  drop_p=(0.02, 0.1), behaviours=tuple(BEHAVIOURS)),
}
LABELS = INTENTS
_profile = PROFILES["nominal"]


@dataclass
class Track:
    behaviour: str
    intent: int
    times: np.ndarray            # (N,)
    positions: np.ndarray        # (N, 3): x, altitude, z
    breach_time_s: Optional[float]
    observations: List[TrackObservation] = field(default_factory=list)
    obs_index: List[int] = field(default_factory=list)  # true-trajectory sample of each observation
    width_m: float = 0.35


def _fly(rng, behaviour: str, start_range: float) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """True trajectory (common.drone_behaviours) from a random bearing at ``start_range``."""
    speed = float(rng.uniform(*_profile["speed"]))
    bearing = float(rng.uniform(-math.pi, math.pi))
    if behaviour == "loiter":
        start_range = float(rng.uniform(5.0, 12.0))  # orbit / hover centre
    start = (math.sin(bearing) * start_range, math.cos(bearing) * start_range)
    return fly(rng, behaviour, start, float(rng.uniform(1.5, 4.0)), speed, DT, breach_radius_m=BREACH_RADIUS_M)


def make_track(rng, behaviour: str) -> Track:
    width = float(rng.uniform(0.35, 0.8))
    detect_range = FX_PX * width / MIN_BOX_PX
    start = detect_range + float(rng.uniform(0.0, 4.0))
    if behaviour == "loiter":
        start = detect_range
    times, pos, breach = _fly(rng, behaviour, start)
    track = Track(behaviour, LABELS[behaviour], times, pos, breach, width_m=width)
    observe(rng, track, detect_range)
    return track


def observe(rng, track: Track, detect_range: float) -> None:
    """Sensor model: bearing jitter, biased noisy known-size range, dropouts, detection range."""
    draw = lambda v: float(rng.uniform(*v)) if isinstance(v, tuple) else float(v)
    range_bias = draw(_profile["bias"])     # YOLO box width vs true size
    range_noise, bearing_px, drop_p = (draw(_profile[k]) for k in ("range_noise", "bearing_px", "drop_p"))
    range_ar = 0.0
    drop_burst = 0
    bearing_wander = np.zeros(2)
    for i, (t, (x, alt, z)) in enumerate(zip(track.times, track.positions)):
        dy = alt - CAMERA_HEIGHT_M
        horiz = math.hypot(x, z)
        rng_true = math.hypot(horiz, dy)
        range_ar = 0.8 * range_ar + rng.normal(0, range_noise)  # correlated ~8-10% noise
        bearing_wander = 0.95 * bearing_wander + rng.normal(0, 0.0008, 2)
        if rng_true > detect_range or rng_true < 0.3:
            continue
        if drop_burst > 0:
            drop_burst -= 1
            continue
        if rng.random() < drop_p:
            drop_burst = int(rng.integers(1, 10))
            continue
        az = math.atan2(x, z) + bearing_wander[0] + rng.normal(0, bearing_px / FX_PX)
        el = math.atan2(dy, horiz) + bearing_wander[1] + rng.normal(0, bearing_px / FX_PX)
        r = max(0.2, rng_true * range_bias * (1.0 + range_ar))
        conf = float(np.clip(rng.normal(0.88, 0.06), 0.3, 0.99))
        track.observations.append(TrackObservation(float(t), az, el, r, conf))
        track.obs_index.append(i)


def make_dataset(n_tracks: int, seed: int, profile: str = "nominal", hz: float = 30.0) -> List[Track]:
    """``hz``: observation (and trajectory) rate; live perception runs up to 60 Hz."""
    global _profile, DT
    _profile = PROFILES[profile]
    DT = 1.0 / hz
    rng = np.random.default_rng(seed)
    names = list(_profile["behaviours"])
    tracks = []
    while len(tracks) < n_tracks:
        tr = make_track(rng, names[len(tracks) % len(names)])
        if len(tr.observations) >= 12:
            tracks.append(tr)
    return tracks


# ---------------------------------------------------------------- baselines
def rule_classifier() -> Callable[..., str]:
    """The deployed rule classifier, built from configs/base like the Jetson runtime."""
    from common.config import load_config_bundle, resolve_config_paths
    from common.control import ControlConfig
    from jetson.swarm_planner import SwarmPlannerRuntime
    root = Path(__file__).resolve().parents[1]
    bundle = load_config_bundle(resolve_config_paths(root / "configs/base")).mutable_copy()
    bundle.setdefault("swarm_eval", {}).setdefault("learned_model", {})["enabled"] = False
    runtime = SwarmPlannerRuntime(ControlConfig.from_raw_config(bundle, (1280, 720)))

    def classify(distance_m: float, closing_m_s: float, observations: int, confidence: float) -> str:
        return runtime._classify_live_threat_level(
            distance_m=distance_m, radial_closing_speed_m_s=closing_m_s,
            yaw_error_rad=0.05, pitch_error_rad=0.02, confidence=confidence,
            track_observations=observations, range_source="average", tracker_mode="track",
            predictive_only=False, current_yaw_rate_rad_s=0.0, current_pitch_rate_rad_s=0.0)
    return classify


def _closing_speed(obs: Sequence[TrackObservation]) -> float:
    """The runtime's range-slope closing speed (1 s least squares)."""
    from jetson.swarm_planner import _closing_speed_from_samples
    now = obs[-1].time_s
    samples = [(o.time_s, o.range_m) for o in obs if now - o.time_s <= 1.0 + 1e-9]
    value = _closing_speed_from_samples(samples)
    return 0.0 if value is None else float(value)


def cpa_rule(features: Optional[np.ndarray]) -> bool:
    """Hand-written closest-approach rule: closing on a path that passes within 2 m within 10 s."""
    if features is None:
        return False
    s = features[-11:]
    closing, miss, t_cpa = s[2] * 5.0, s[5] * 10.0, s[6] * 20.0
    return closing > 0.2 and miss < 2.0 and t_cpa < 10.0


EVAL_STEP_S = 0.1
SUSTAIN = 3  # consecutive evaluations (0.3 s) before a decision counts


@dataclass
class Decisions:
    times: List[float]
    rule: List[int]          # rule threat level index
    cpa: List[bool]
    model_p: List[np.ndarray]
    features: List[np.ndarray]


def evaluate_track(track: Track, classify, model=None) -> Decisions:
    out = Decisions([], [], [], [], [])
    next_eval = -1.0
    consecutive = 0
    last_t = None
    for k, o in enumerate(track.observations):
        consecutive = consecutive + 1 if last_t is not None and o.time_s - last_t < 0.2 else 1
        last_t = o.time_s
        if o.time_s + 1e-9 < next_eval:
            continue
        next_eval = o.time_s + EVAL_STEP_S
        hist = track.observations[: k + 1]
        feats = track_features(hist, camera_height_m=CAMERA_HEIGHT_M)
        level = classify(o.range_m, _closing_speed(hist), consecutive, o.confidence)
        out.times.append(o.time_s)
        out.rule.append(INTENT_CLASSES.index(level))
        out.cpa.append(cpa_rule(feats))
        out.features.append(feats)
        if model is not None and feats is not None:
            out.model_p.append(model.predict(feats)[0])
        else:
            out.model_p.append(None)
    return out


def first_sustained(times: Sequence[float], flags: Sequence[bool]) -> Optional[float]:
    run = 0
    for t, f in zip(times, flags):
        run = run + 1 if f else 0
        if run >= SUSTAIN:
            return t
    return None


def score(tracks: Sequence[Track], decisions: Sequence[Decisions], deciders: Dict[str, Callable[[Decisions], List[bool]]]) -> dict:
    """Per decider: attack lead time before breach, misses, and false 'threatening' on non-attacks."""
    report = {}
    for name, decide in deciders.items():
        leads, missed, false_tracks, false_time, nonattack_time = [], 0, 0, 0.0, 0.0
        per_behaviour: Dict[str, List[int]] = {}
        for tr, d in zip(tracks, decisions):
            flags = decide(d)
            t_first = first_sustained(d.times, flags)
            per_behaviour.setdefault(tr.behaviour, [0, 0])
            per_behaviour[tr.behaviour][1] += 1
            if t_first is not None:
                per_behaviour[tr.behaviour][0] += 1
            if tr.intent == 2:
                end = tr.breach_time_s if tr.breach_time_s is not None else tr.times[-1]
                if t_first is None:
                    missed += 1
                else:
                    leads.append(end - t_first)
            else:
                if t_first is not None:
                    false_tracks += 1
                false_time += sum(EVAL_STEP_S for f in flags if f)
                nonattack_time += EVAL_STEP_S * len(flags)
        attacks = sum(1 for tr in tracks if tr.intent == 2)
        others = len(tracks) - attacks
        report[name] = dict(
            attacks=attacks, attack_missed=missed,
            lead_s_p10=round(float(np.percentile(leads, 10)), 2) if leads else None,
            lead_s_p50=round(float(np.median(leads)), 2) if leads else None,
            nonattack_tracks=others, false_alarm_tracks=false_tracks,
            false_alarm_track_rate=round(false_tracks / max(1, others), 3),
            false_alarm_time_rate=round(false_time / max(nonattack_time, 1e-9), 3),
            flagged_by_behaviour={k: f"{v[0]}/{v[1]}" for k, v in sorted(per_behaviour.items())},
        )
    return report


def model_deciders(thresholds=(0.5, 0.7, 0.8, 0.9, 0.95)):
    out = {}
    for tau in thresholds:
        out[f"model@{tau}"] = (lambda tau: lambda d: [m is not None and m[2] >= tau for m in d.model_p])(tau)
        out[f"rules|model@{tau}"] = (lambda tau: lambda d: [r == 2 or (m is not None and m[2] >= tau)
                                                            for r, m in zip(d.rule, d.model_p)])(tau)
    return out


RULE_DECIDERS = {
    "rules": lambda d: [r == 2 for r in d.rule],
    "rules+cpa": lambda d: [r == 2 or c for r, c in zip(d.rule, d.cpa)],
    "cpa_only": lambda d: list(d.cpa),
}


def run_bench(args) -> int:
    import time
    from jetson.threat_intent import ThreatIntentModel
    model = ThreatIntentModel.load(args.model)
    tracks = [tr for tr in make_dataset(args.targets * 4, 9) if len(tr.observations) >= 60][: args.targets]
    windows = [tr.observations[:60] for tr in tracks]  # 2 s of history each, like a live track
    classify = rule_classifier()
    feat_ns, model_ns, rule_ns = [], [], []
    for _ in range(args.frames):
        a = time.perf_counter_ns()
        feats = np.stack([track_features(w, camera_height_m=CAMERA_HEIGHT_M) for w in windows])
        b = time.perf_counter_ns()
        model.predict(feats)
        c = time.perf_counter_ns()
        for w in windows:
            classify(w[-1].range_m, _closing_speed(w), 10, w[-1].confidence)
        d = time.perf_counter_ns()
        feat_ns.append(b - a); model_ns.append(c - b); rule_ns.append(d - c)
    # The runtime path as deployed: every track observed each 60 Hz frame,
    # inference throttled to STEP_S per track (jetson.swarm_planner).
    from collections import Counter
    from types import SimpleNamespace
    from common.control import SwarmEvalConfig, SwarmIntentModelConfig
    from jetson.swarm_planner import SwarmPlannerRuntime
    runtime = object.__new__(SwarmPlannerRuntime)
    runtime._intent_model, runtime._intent_history, runtime.latest_intent = model, {}, {}
    runtime.intent_stats = Counter()
    runtime._swarm_config = SwarmEvalConfig(intent_model=SwarmIntentModelConfig(enabled=True, model_path=str(args.model)))
    live = [tr for tr in make_dataset(args.targets * 6, 10, "nominal", 60.0) if len(tr.observations) >= args.frames][: args.targets]
    frame_ns = []
    for k in range(args.frames):
        a = time.perf_counter_ns()
        for key, tr in enumerate(live, start=1):
            o = tr.observations[k]
            runtime._observe_intent(key, SimpleNamespace(conf=o.confidence), current_time_s=o.time_s + key * 0.013,
                                    cam_state=SimpleNamespace(pan=o.azimuth_rad, tilt=o.elevation_rad),
                                    yaw_error_rad=0.0, pitch_error_rad=0.0, distance_m=o.range_m)
        frame_ns.append(time.perf_counter_ns() - a)
    q = lambda v: dict(p50_ms=round(float(np.median(v)) / 1e6, 3), p99_ms=round(float(np.percentile(v, 99)) / 1e6, 3))
    print(json.dumps(dict(targets=len(windows), frames=args.frames, features=q(feat_ns), model=q(model_ns),
                          rules_existing=q(rule_ns),
                          runtime_60hz=dict(targets=len(live), mean_ms=round(float(np.mean(frame_ns)) / 1e6, 3),
                                            **q(frame_ns), max_ms=round(max(frame_ns) / 1e6, 3))), indent=1))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--tracks", type=int, default=1200)
    b.add_argument("--seed", type=int, default=3)
    b.add_argument("--output", type=Path)
    b.add_argument("--profile", choices=sorted(PROFILES), default="nominal")
    b.add_argument("--hz", type=float, default=30.0, help="observation rate")
    b.add_argument("--model", type=Path, help="also score this intent model (model alone and rules OR model)")
    bench = sub.add_parser("bench", help="per-frame cost: features + batched model vs the rule classifier")
    bench.add_argument("--model", type=Path, required=True)
    bench.add_argument("--targets", type=int, default=8)
    bench.add_argument("--frames", type=int, default=600)
    args = parser.parse_args(argv)
    if args.cmd == "bench":
        return run_bench(args)
    tracks = make_dataset(args.tracks, args.seed, args.profile, args.hz)
    classify = rule_classifier()
    model = None
    deciders = dict(RULE_DECIDERS)
    if args.model:
        from jetson.threat_intent import ThreatIntentModel
        model = ThreatIntentModel.load(args.model)
        deciders.update(model_deciders())
    decisions = [evaluate_track(tr, classify, model) for tr in tracks]
    report = score(tracks, decisions, deciders)
    text = json.dumps(report, indent=1)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
