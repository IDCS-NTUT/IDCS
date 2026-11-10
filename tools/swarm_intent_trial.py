#!/usr/bin/env python3
"""Live SIM swarm trial: engagement outcomes by ground-truth intent over a fixed window.

Selects SIM Swarm with Planner selection, waits, then records the simulator's
swarm score (the renderer's status reply, PC loopback tcp://127.0.0.1:25562)
and the SIM mount's control activity for ``--minutes``, and restores the
previous mode.
Outcomes are the score difference over the window, split by the scene's
scripted intent (planner_eval.behaviours): attacks breached or eliminated,
non-attacks eliminated (wasted engagements) or exited. Truth is used only for
scoring; nothing here feeds the tracker or the planner.

Needs PC panel control with AUTO TRACK (the user's F4, then F1); no panel
input is synthesised. The run is marked invalid when the mount was not
tracking for most of it (e.g. a latched bridge).

    PYTHONPATH=. python3 tools/swarm_intent_trial.py --arm rules --minutes 10 --output artifacts/...json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import load_config_bundle, resolve_config_paths  # noqa: E402
from common.operator_commands import OperatorCommand  # noqa: E402
from common.runtime_ipc import OwnerCommand  # noqa: E402
from tools.roi_live_trial import Agent, selected_mode, wait_mode  # noqa: E402

RENDERER = "tcp://127.0.0.1:25562"
MIN_TRACKING_FRACTION = 0.3  # swarm mounts idle between targets; a latched bridge reads ~0


def score_delta(start: dict, end: dict) -> dict:
    """End minus start for the counters and per-intent outcomes (same score epoch)."""
    if start.get("epoch") != end.get("epoch"):
        raise RuntimeError("swarm score was reset during the trial window")
    out = {k: end[k] - start[k] for k in ("spawned", "eliminated", "breached")}
    keys = set(start.get("outcomes") or {}) | set(end.get("outcomes") or {})
    out["outcomes"] = {k: (end.get("outcomes") or {}).get(k, 0) - (start.get("outcomes") or {}).get(k, 0)
                       for k in sorted(keys)}
    return out


def summary(delta: dict) -> dict:
    o = delta["outcomes"]
    attacks_done = o.get("threatening_breached", 0) + o.get("threatening_eliminated", 0)
    others_eliminated = o.get("benign_eliminated", 0) + o.get("suspicious_eliminated", 0)
    others_done = others_eliminated + o.get("benign_exited", 0) + o.get("suspicious_exited", 0)
    return dict(
        attacks_resolved=attacks_done,
        attack_breach_rate=round(o.get("threatening_breached", 0) / attacks_done, 3) if attacks_done else None,
        nonattacks_resolved=others_done,
        nonattack_engaged_rate=round(others_eliminated / others_done, 3) if others_done else None,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, help="label for this run (e.g. rules, intent)")
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--warmup-s", type=float, default=20.0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    net = load_config_bundle(resolve_config_paths("configs/base")).data["net"]
    ctx = zmq.Context()
    agent = Agent(ctx, net["zmq_operator_command"])
    found_state = agent.state()
    found, found_selection = selected_mode(found_state), found_state.get("selection_mode")
    pose = ctx.socket(zmq.SUB)
    pose.setsockopt(zmq.SUBSCRIBE, b"")
    pose.setsockopt(zmq.LINGER, 0)
    pose.connect(net["zmq_gimbal_state"])
    poller = zmq.Poller()
    poller.register(pose, zmq.POLLIN)

    def swarm_stats():
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 2000)
        sock.connect(RENDERER)
        try:
            sock.send_string(OwnerCommand(request_id=uuid.uuid4().hex, phase="status").model_dump_json())
            return sock.recv_json().get("swarm_stats")
        except zmq.Again:
            return None
        finally:
            sock.close(0)
    report = dict(arm=a.arm, minutes=a.minutes, started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    try:
        for attempt in range(3):  # the first SIM selection after an install can be refused once
            agent.send(OperatorCommand("set_mode", mode="sim", scene="swarm"))
            try:
                wait_mode(agent, "sim", "swarm", timeout_s=40)
                break
            except RuntimeError as exc:
                print("retry:", exc, flush=True)
                time.sleep(2)
        else:
            raise RuntimeError("SIM Swarm not selectable")
        reply = agent.send(OperatorCommand("selection_mode", mode="planner"))
        if not reply.get("ok", True):
            raise RuntimeError(f"planner selection refused: {reply}")

        activity = Counter()

        def pump(timeout_ms=100):
            events = dict(poller.poll(timeout_ms))
            if pose in events:
                while True:
                    try:
                        m = pose.recv_json(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    reason = ((m.get("state") or {}).get("control_activity") or {}).get("reason")
                    if reason:
                        activity[reason] += 1

        end = time.monotonic() + a.warmup_s
        while time.monotonic() < end:
            pump()
        latest = start_score = swarm_stats()
        if not start_score or "outcomes" not in start_score:
            raise RuntimeError(f"no per-intent swarm stats (planner_eval.behaviours configured?): {start_score}")
        activity = Counter()
        t0 = time.monotonic()
        next_log = t0 + 60
        while time.monotonic() - t0 < a.minutes * 60:
            pump()
            if time.monotonic() >= next_log:
                next_log += 60
                latest = swarm_stats() or latest
                d = score_delta(start_score, latest)
                print(json.dumps(dict(t_min=round((time.monotonic() - t0) / 60, 1), **summary(d),
                                      outcomes=d["outcomes"])), flush=True)
        latest = swarm_stats()
        delta = score_delta(start_score, latest)
        ticks = sum(activity.values())
        tracking = activity.get("tracking", 0) + activity.get("coasting", 0)
        fraction = tracking / ticks if ticks else 0.0
        report.update(score_start=start_score, score_end=latest, delta=delta, **summary(delta),
                      mount_activity=dict(activity), mount_tracking_fraction=round(fraction, 3),
                      valid=fraction >= MIN_TRACKING_FRACTION)
    finally:
        if found_selection in ("planner", "operator"):
            agent.send(OperatorCommand("selection_mode", mode=found_selection))
        if found and found[0]:
            report["restored"] = agent.send(OperatorCommand("set_mode", mode=found[0], scene=found[1])).get("ok")
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k not in ("score_start", "score_end")}), flush=True)
    return 0 if report.get("valid") else 1


if __name__ == "__main__":
    raise SystemExit(main())
