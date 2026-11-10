#!/usr/bin/env python3
"""Offline engagement simulation: does the flight-intent model change who gets engaged?

Paired arms over identical seeded scenes. Each scene is the SIM swarm scene's
shape (up to 3 drones, spawns every 2-4 s at 5-8 m in the defended sector,
scripted behaviours with ground-truth intent from common.drone_behaviours),
seen through the sensor model of tools/threat_intent_sim.py (range bias and
noise, bearing jitter, dropouts, field of view). The deployed
SwarmPlannerRuntime chooses a target at 10 Hz (the selector's rate) from
those observations; a mount model slews toward the chosen target's measured
bearing (P 5.9/s, 0.8 rad/s, 4 rad/s^2, 0.15 s observation latency) and a
drone is eliminated after the boresight stays within 40 px of it for 0.35 s.
Attacks breach at 0.5 m.

Arms differ only in swarm_eval.intent_model: rules (off), escalate (on,
prioritize off) and prioritize (on, prioritize on: switch to a candidate the
model rates >= priority_margin more threatening); policy 'learned' runs the
deployed policy network (torch checkpoint of the Jetson engine), 'planner' the
search fallback.

    python tools/swarm_engagement_sim.py --scenes 200 --minutes 2 --output report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.drone_behaviours import INTENTS, fly  # noqa: E402

BEHAVIOURS = ("attack_direct", "attack_dogleg", "flyby", "loiter", "decoy")
PHYS_DT = 1.0 / 30.0
PLAN_DT = 0.1
CAMERA_HEIGHT = 1.0
FOV_X, FOV_Y = math.radians(135.0), math.radians(73.0)
SECTOR_HALF = math.radians(50.0)
KP, RATE, ACCEL, LATENCY_S = 5.9, 0.8, 4.0, 0.15
MATCH_PX, DWELL_S = 40.0, 0.35
DETECT_RANGE = 9.0
# "sim": the live SIM swarm scene (drones rarely overlap, so there is seldom a
# choice to make); "saturated": arrivals outpace the mount, so order matters.
SCENES = {
    "sim": dict(interval=(2.0, 4.0), max_alive=3, start=(5.0, 8.0), speed=(0.6, 1.2)),
    "saturated": dict(interval=(0.8, 1.6), max_alive=5, start=(6.0, 9.0), speed=(1.0, 2.5)),
}
ARMS = {
    "rules": dict(enabled=False, prioritize=False),
    "escalate": dict(enabled=True, prioritize=False),
    "prioritize": dict(enabled=True, prioritize=True, priority_mode="override"),
    "prio_onchange": dict(enabled=True, prioritize=True, priority_mode="on_change"),
    "prio_onchange_m05": dict(enabled=True, prioritize=True, priority_mode="on_change", priority_margin=0.5),
    "prio_override_m05": dict(enabled=True, prioritize=True, priority_mode="override", priority_margin=0.5),
}


@dataclass
class Drone:
    drone_id: int
    behaviour: str
    intent: int
    spawn_t: float
    traj: np.ndarray          # (N, 3) x, alt, z
    breach: bool
    range_bias: float
    dwell: float = 0.0
    done: Optional[str] = None  # eliminated | breached | exited
    noise: np.ndarray = field(default_factory=lambda: np.zeros(2))


def _bearing(p):
    x, alt, z = p
    h = math.hypot(x, z)
    return math.atan2(x, z), math.atan2(alt - CAMERA_HEIGHT, h), math.hypot(h, alt - CAMERA_HEIGHT)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def make_scene(seed: int, minutes: float, scene: str = "sim") -> List[Drone]:
    """All drones of one scene in spawn order (the alive cap is enforced at run time)."""
    cfg = SCENES[scene]
    rng = np.random.default_rng(seed)
    drones, t, k = [], 1.0, 0
    while t < minutes * 60:
        behaviour = BEHAVIOURS[int(rng.integers(len(BEHAVIOURS)))]
        az = float(rng.uniform(-SECTOR_HALF, SECTOR_HALF))
        d = float(rng.uniform(*cfg["start"]))
        start = (math.sin(az) * d, math.cos(az) * d)
        _, traj, breach = fly(rng, behaviour, start, float(rng.uniform(1.3, 3.0)),
                              float(rng.uniform(*cfg["speed"])), PHYS_DT, breach_radius_m=0.5)
        drones.append(Drone(k + 1, behaviour, INTENTS[behaviour], t, traj, breach is not None,
                            float(rng.uniform(0.65, 1.05))))
        k += 1
        t += float(rng.uniform(*cfg["interval"]))
    return drones


def build_runtime(arm: str, policy: str):
    from common.config import load_config_bundle, resolve_config_paths
    from common.control import ControlConfig
    from jetson.swarm_planner import SwarmPlannerRuntime
    bundle = load_config_bundle(resolve_config_paths(ROOT / "configs/base")).mutable_copy()
    swarm = bundle["swarm_eval"]
    swarm["learned_model"].update(enabled=policy == "learned", backend="torch",
                                  model_path="assets/models/swarm/swarm_policy.pt", async_worker=False)
    swarm["intent_model"].update(ARMS[arm])
    control = ControlConfig.from_raw_config(bundle, (1280, 720))
    return SwarmPlannerRuntime(control), control


def run_scene(args):
    seed, minutes, arm, policy, scene = args
    from jetson.swarm_planner import PlannerFrameObservation, PlannerTrackObservation
    runtime, cc = build_runtime(arm, policy)
    drones = make_scene(seed, minutes, scene)
    max_alive = SCENES[scene]["max_alive"]
    rng = np.random.default_rng(seed + 7919)          # identical sensor noise in every arm
    pan, tilt, vpan, vtilt = 0.0, 0.05, 0.0, 0.0
    chosen, previous = None, None
    obs_buffer: List[tuple] = []                       # (t, {id: (az, el, r_meas)})
    t, next_plan, frame = 0.0, 0.0, 0
    alive: List[Drone] = []
    pending = list(drones)
    contested = dict(total=0, attack_chosen=0)
    engaged_time = {0: 0.0, 1: 0.0, 2: 0.0}
    end_t = minutes * 60 + 30
    while t < end_t and (pending or alive):
        while pending and pending[0].spawn_t <= t and len(alive) < max_alive:
            d = pending.pop(0)
            d.spawn_t = t
            alive.append(d)
        while pending and pending[0].spawn_t <= t and len(alive) >= max_alive:
            pending.pop(0)                             # the scene's cap: spawn skipped
        # truth + sensor this physics step
        seen = {}
        for d in alive:
            i = int(round((t - d.spawn_t) / PHYS_DT))
            if i >= len(d.traj):
                d.done = "breached" if d.breach else "exited"
                continue
            az, el, r = _bearing(d.traj[i])
            d.noise = 0.9 * d.noise + rng.normal(0, 0.002, 2)
            if (r <= DETECT_RANGE and abs(_wrap(az - pan)) < FOV_X / 2 and abs(el - tilt) < FOV_Y / 2
                    and rng.random() > 0.04):
                seen[d.drone_id] = (az + d.noise[0], el + d.noise[1],
                                    r * d.range_bias * (1 + rng.normal(0, 0.06)))
            # engagement against truth
            if chosen == d.drone_id:
                err = math.hypot(_wrap(az - pan), el - tilt) * cc.fx_px
                d.dwell = d.dwell + PHYS_DT if err <= MATCH_PX else 0.0
                engaged_time[d.intent] += PHYS_DT
                if d.dwell >= DWELL_S:
                    d.done = "eliminated"
        alive = [d for d in alive if d.done is None]
        obs_buffer.append((t, seen))
        if t >= next_plan:
            next_plan += PLAN_DT
            # the selector sees the frame captured LATENCY_S ago
            past = [b for b in obs_buffer if b[0] <= t - LATENCY_S]
            obs_buffer = [b for b in obs_buffer if b[0] > t - LATENCY_S - 1.0]
            if past:
                t_obs, view = past[-1]
                tracks = []
                for did, (az, el, r) in view.items():
                    du, dv = _wrap(az - pan), el - tilt
                    u = cc.cx_px + cc.fx_px * math.tan(du)
                    v = cc.cy_px - cc.fy_px * math.tan(dv)
                    w = max(4.0, cc.fx_px * 0.35 / max(r, 0.3))
                    tracks.append(PlannerTrackObservation(
                        track_id=did, x=(u - w / 2) / 1280, y=(v - w / 2) / 720, w=w / 1280, h=w / 720,
                        class_id="drone", confidence=0.9, distance_m=r, distance_src="average"))
                frame += 1
                result = runtime.update_and_select_observation(
                    PlannerFrameObservation(frame, 1280, 720, tuple(tracks), tracker_mode="track"),
                    current_time_s=t_obs, previous_target_id=previous, intent_pose=(t_obs, pan, tilt))
                chosen = result.decision.chosen_target_id
                previous = chosen
                intents_in_view = {next(d.intent for d in alive if d.drone_id == did)
                                   for did in view if any(d.drone_id == did for d in alive)}
                if 2 in intents_in_view and intents_in_view - {2} and chosen is not None:
                    contested["total"] += 1
                    pick = next((d for d in alive if d.drone_id == chosen), None)
                    contested["attack_chosen"] += int(pick is not None and pick.intent == 2)
        # mount: P on the chosen target's latest measured bearing, rate/accel limited
        target = None
        if chosen is not None and obs_buffer:
            for _, view in reversed(obs_buffer):
                if chosen in view and _ <= t - LATENCY_S:
                    target = view[chosen]
                    break
        want_pan = want_tilt = 0.0
        if target is not None:
            want_pan = max(-RATE, min(RATE, KP * _wrap(target[0] - pan)))
            want_tilt = max(-RATE, min(RATE, KP * (target[1] - tilt)))
        vpan += max(-ACCEL * PHYS_DT, min(ACCEL * PHYS_DT, want_pan - vpan))
        vtilt += max(-ACCEL * PHYS_DT, min(ACCEL * PHYS_DT, want_tilt - vtilt))
        pan, tilt = _wrap(pan + vpan * PHYS_DT), tilt + vtilt * PHYS_DT
        t += PHYS_DT
    for d in alive:
        d.done = d.done or "unresolved"
    out = {}
    for d in drones:
        if d.done is None:
            continue  # never spawned (scene cap)
        key = f"{('benign', 'suspicious', 'threatening')[d.intent]}_{d.done}"
        out[key] = out.get(key, 0) + 1
    return dict(seed=seed, arm=arm, policy=policy, scene=scene, outcomes=out, contested=contested,
                engaged_s={str(k): round(v, 2) for k, v in engaged_time.items()},
                escalated=int(runtime.intent_stats.get("escalated", 0)),
                reprioritised=int(runtime.intent_stats.get("reprioritised", 0)))


def summarise(rows: List[dict], arms, policies) -> dict:
    by = {(r["arm"], r["policy"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(0)
    report = {}
    for policy in policies:
        for arm in arms:
            rs = [by[(arm, policy, s)] for s in seeds]
            o = lambda k: sum(r["outcomes"].get(k, 0) for r in rs)  # noqa: E731
            attacks = o("threatening_breached") + o("threatening_eliminated") + o("threatening_unresolved")
            others = sum(o(f"{c}_{x}") for c in ("benign", "suspicious") for x in ("eliminated", "exited", "unresolved"))
            ct = sum(r["contested"]["total"] for r in rs)
            report[f"{policy}/{arm}"] = dict(
                attacks=attacks, attack_breached=o("threatening_breached"), attack_eliminated=o("threatening_eliminated"),
                attack_breach_rate=round(o("threatening_breached") / max(1, attacks), 4),
                nonattacks=others,
                nonattack_eliminated=o("benign_eliminated") + o("suspicious_eliminated"),
                contested_decisions=ct,
                contested_attack_chosen_rate=round(sum(r["contested"]["attack_chosen"] for r in rs) / max(1, ct), 4),
                mount_time_on_nonattacks_s=round(sum(r["engaged_s"]["0"] + r["engaged_s"]["1"] for r in rs), 1),
                escalations=sum(r["escalated"] for r in rs),
                reprioritised=sum(r["reprioritised"] for r in rs))
        # paired per-scene difference in breaches vs rules, bootstrap 95% CI
        base = np.array([by[("rules", policy, s)]["outcomes"].get("threatening_breached", 0) for s in seeds], float)
        for arm in arms:
            if arm == "rules":
                continue
            diff = np.array([by[(arm, policy, s)]["outcomes"].get("threatening_breached", 0) for s in seeds], float) - base
            boots = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
            report[f"{policy}/{arm}"]["breaches_per_scene_vs_rules"] = dict(
                mean=round(float(diff.mean()), 3), ci95=[round(float(np.percentile(boots, 2.5)), 3),
                                                         round(float(np.percentile(boots, 97.5)), 3)])
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", type=int, default=200)
    p.add_argument("--minutes", type=float, default=2.0)
    p.add_argument("--policies", default="learned,planner")
    p.add_argument("--arms", default="rules,escalate,prioritize")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--scene", choices=sorted(SCENES), default="saturated")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    arms, policies = a.arms.split(","), a.policies.split(",")
    jobs = [(a.seed + i, a.minutes, arm, pol, a.scene) for i in range(a.scenes) for arm in arms for pol in policies]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_scene, jobs, chunksize=4))
    report = dict(scene=a.scene, scene_config=SCENES[a.scene], scenes=a.scenes, minutes_per_scene=a.minutes, seconds=round(time.time() - t0),
                  summary=summarise(rows, arms, policies), rows=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
