import math

import numpy as np
import pytest

from jetson.threat_intent import (
    FEATURE_SIZE,
    INTENT_CLASSES,
    MIN_OBSERVATIONS,
    ThreatIntentModel,
    TrackObservation,
    track_features,
)


def _straight(azimuth_offset=0.0, mirror=False, start=(4.0, 10.0), velocity=(-0.2, -1.0), n=45):
    obs = []
    for i in range(n):
        t = i / 30.0
        x, z = start[0] + velocity[0] * t, start[1] + velocity[1] * t
        if mirror:
            x = -x
        r_h = math.hypot(x, z)
        obs.append(TrackObservation(t, math.atan2(x, z) + azimuth_offset, math.atan2(1.0, r_h),
                                    math.hypot(r_h, 1.0), 0.9))
    return obs


def test_short_tracks_have_no_features():
    assert track_features(_straight(n=MIN_OBSERVATIONS - 1)) is None
    assert track_features(_straight(n=MIN_OBSERVATIONS)).shape == (FEATURE_SIZE,)


def test_features_ignore_where_the_track_is_and_which_side_it_passes():
    base = track_features(_straight())
    assert np.allclose(base, track_features(_straight(azimuth_offset=1.3)), atol=1e-5)
    assert np.allclose(base, track_features(_straight(mirror=True)), atol=1e-5)


def test_direct_approach_reads_as_closing_with_small_miss():
    direct = track_features(_straight(start=(0.0, 10.0), velocity=(0.0, -1.5)))[-11:]
    flyby = track_features(_straight(start=(6.0, 10.0), velocity=(0.0, -1.5)))[-11:]
    assert direct[2] * 5.0 == pytest.approx(1.5, abs=0.05)   # closing speed
    assert direct[5] * 10.0 < 0.2                          # predicted miss distance
    assert flyby[5] * 10.0 > 4.0


def _weights(hidden=4):
    rng = np.random.default_rng(0)
    return {"w0": rng.normal(size=(FEATURE_SIZE, hidden)).astype(np.float32), "b0": np.zeros(hidden, np.float32),
            "w1": rng.normal(size=(hidden, len(INTENT_CLASSES))).astype(np.float32),
            "b1": np.zeros(len(INTENT_CLASSES), np.float32),
            "mean": np.zeros(FEATURE_SIZE, np.float32), "std": np.ones(FEATURE_SIZE, np.float32)}


def test_model_outputs_probabilities_matching_a_reference(tmp_path):
    w = _weights()
    np.savez(tmp_path / "m.npz", **w)
    model = ThreatIntentModel.load(tmp_path / "m.npz")
    x = track_features(_straight())
    p = model.predict(np.stack([x, x]))
    logits = np.maximum(x @ w["w0"] + w["b0"], 0) @ w["w1"] + w["b1"]
    ref = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    assert p.shape == (2, 3)
    assert np.allclose(p[0], ref, atol=1e-5)
    assert np.allclose(p.sum(1), 1.0)


def test_model_rejects_mismatched_shapes():
    w = _weights()
    w["w0"] = w["w0"][:-1]
    with pytest.raises(ValueError, match="features"):
        ThreatIntentModel(w)


# ------------------------------------------------------------ runtime integration
from collections import Counter
from types import SimpleNamespace

from common.control import ControlConfigError, SwarmEvalConfig, SwarmIntentModelConfig, _parse_swarm_eval_config

SHIPPED = "assets/models/threat_intent/threat_intent.npz"


def _runtime(model=True, **intent):
    from jetson.swarm_planner import SwarmPlannerRuntime
    runtime = object.__new__(SwarmPlannerRuntime)
    runtime._intent_model = ThreatIntentModel.load(SHIPPED) if model else None
    runtime._intent_history = {}
    runtime.latest_intent = {}
    runtime.intent_stats = Counter()
    runtime._swarm_config = SwarmEvalConfig(intent_model=SwarmIntentModelConfig(enabled=model, model_path=SHIPPED, **intent))
    return runtime


def test_intent_only_escalates_and_never_lowers_a_rule_level():
    runtime = _runtime()
    assert runtime._apply_intent("suspicious", 2.0, np.array([0.05, 0.1, 0.85])) == ("threatening", 2.0)
    assert runtime._apply_intent("threatening", 2.0, np.array([0.9, 0.05, 0.05])) == ("threatening", 2.0)
    assert runtime._apply_intent("benign", 2.0, np.array([0.2, 0.2, 0.6]))[0] == "benign"
    assert runtime.intent_stats["escalated"] == 1


def _decision(chosen, *ids):
    from jetson.swarm_planner import PlannerDecision
    results = tuple(SimpleNamespace(target_id=i, box_index=i) for i in ids)
    return PlannerDecision(chosen_target_id=chosen, chosen_box_index=chosen, expected_total_damage=0.0,
                           candidate_results=results)


def test_prioritize_switches_only_on_a_clear_intent_margin():
    runtime = _runtime(prioritize=True, priority_margin=0.35, priority_mode="override")
    runtime.latest_intent = {1: np.array([0.8, 0.1, 0.1]), 2: np.array([0.1, 0.1, 0.8]), 3: np.array([0.25, 0.2, 0.55])}
    assert runtime._intent_priority(_decision(1, 1, 2)).chosen_target_id == 2      # 0.8 vs 0.1
    assert runtime._intent_priority(_decision(3, 3, 2)).chosen_target_id == 3      # 0.8 vs 0.55: under margin
    assert runtime._intent_priority(_decision(4, 4, 2)).chosen_target_id == 4      # unscored counts 0.5
    assert runtime._intent_priority(_decision(1, 1, 4)).chosen_target_id == 4      # unknown 0.5 beats benign 0.1
    assert runtime.intent_stats["reprioritised"] == 2
    off = _runtime(prioritize=False)
    off.latest_intent = runtime.latest_intent
    assert off._intent_priority(_decision(1, 1, 2)).chosen_target_id == 1


def _feed(runtime, track_key, start, velocity, seconds=2.0, hz=60.0):
    """Mount pointing at the target with a small offset, like live tracking."""
    probs = None
    for i in range(int(seconds * hz)):
        t = i / hz
        x, z = start[0] + velocity[0] * t, start[1] + velocity[1] * t
        r_h = math.hypot(x, z)
        az, el = math.atan2(x, z), math.atan2(1.0, r_h)
        cam = SimpleNamespace(pan=az - 0.02, tilt=el + 0.01)
        probs = runtime._observe_intent(track_key, SimpleNamespace(conf=0.9), current_time_s=10.0 + t, cam_state=cam,
                                        yaw_error_rad=0.02, pitch_error_rad=-0.01, distance_m=math.hypot(r_h, 1.0))
    return probs


def test_shipped_model_separates_an_attack_run_from_a_fly_by():
    # A straight run in also starts like a decoy (charge, then peel off): the
    # threat probability builds as it keeps coming (0.65 at 1 s, 0.86 at 3.5 s,
    # 4 m out); the fly-by stays <= 0.05 from 2 s on.
    runtime = _runtime()
    attack = _feed(runtime, 1, (0.0, 11.0), (0.0, -2.0), seconds=3.5)
    flyby = _feed(runtime, 2, (8.0, 11.0), (0.0, -2.0), seconds=3.5)
    assert attack[2] > 0.8
    assert flyby[2] < 0.25
    assert set(runtime.latest_intent) == {1, 2}


def test_intent_needs_a_model_a_pose_and_a_range():
    assert _feed(_runtime(model=False), 1, (0.0, 11.0), (0.0, -2.0)) is None
    runtime = _runtime()
    assert runtime._observe_intent(1, SimpleNamespace(conf=0.9), current_time_s=1.0, cam_state=None,
                                   yaw_error_rad=0.0, pitch_error_rad=0.0, distance_m=5.0) is None
    assert runtime._observe_intent(1, SimpleNamespace(conf=0.9), current_time_s=1.0,
                                   cam_state=SimpleNamespace(pan=0.0, tilt=0.0),
                                   yaw_error_rad=0.0, pitch_error_rad=0.0, distance_m=math.inf) is None


def test_policy_model_annotation_cannot_downgrade_the_rule_level():
    runtime = _runtime()
    runtime._latest_model_class_predictions = {5: ("benign", 0.9, np.array([0.9, 0.05, 0.05]))}
    box = SimpleNamespace(threat_level="threatening", threat_confidence=0.8)
    runtime._apply_model_threat_annotation(box, 5)
    assert (box.threat_level, box.threat_confidence) == ("threatening", 0.8)
    assert runtime.intent_stats["policy_downgrade_blocked"] == 1
    box = SimpleNamespace(threat_level="benign", threat_confidence=0.8)
    runtime._latest_model_class_predictions = {5: ("suspicious", 0.7, np.array([0.1, 0.7, 0.2]))}
    runtime._apply_model_threat_annotation(box, 5)
    assert box.threat_level == "suspicious"


def test_intent_config_requires_a_model_path_when_enabled():
    with pytest.raises(ControlConfigError, match="model_path"):
        _parse_swarm_eval_config({"swarm_eval": {"intent_model": {"enabled": True}}})
    cfg = _parse_swarm_eval_config({"swarm_eval": {"intent_model": {
        "enabled": True, "model_path": SHIPPED, "escalate_threshold": 0.9}}})
    assert (cfg.intent_model.enabled, cfg.intent_model.escalate_threshold) == (True, 0.9)


def test_on_change_mode_keeps_an_engagement_in_progress():
    runtime = _runtime(prioritize=True, priority_margin=0.35, priority_mode="on_change")
    runtime.latest_intent = {1: np.array([0.8, 0.1, 0.1]), 2: np.array([0.1, 0.1, 0.8])}
    assert runtime._intent_priority(_decision(1, 1, 2), previous_target_id=1).chosen_target_id == 1
    assert runtime._intent_priority(_decision(1, 1, 2), previous_target_id=7).chosen_target_id == 2
    with pytest.raises(ControlConfigError, match="priority_mode"):
        _parse_swarm_eval_config({"swarm_eval": {"intent_model": {"priority_mode": "always"}}})
