from tools import swarm_engagement_sim as sim


def test_scenes_are_deterministic_and_follow_the_scene_shape():
    a, b = sim.make_scene(5, 0.5, "saturated"), sim.make_scene(5, 0.5, "saturated")
    assert [(d.behaviour, d.spawn_t) for d in a] == [(d.behaviour, d.spawn_t) for d in b]
    gaps = [y.spawn_t - x.spawn_t for x, y in zip(a, a[1:])]
    assert min(gaps) >= 0.8 and max(gaps) <= 1.6
    assert {d.behaviour for d in sim.make_scene(6, 3.0, "sim")} <= set(sim.BEHAVIOURS)


def test_a_short_scene_resolves_drones_in_both_arms():
    rows = [sim.run_scene((11, 0.3, arm, "planner", "saturated")) for arm in ("rules", "prioritize")]
    for row in rows:
        assert sum(row["outcomes"].values()) > 0
        assert set(row["outcomes"]) <= {f"{c}_{x}" for c in ("benign", "suspicious", "threatening")
                                       for x in ("eliminated", "breached", "exited", "unresolved")}
    assert rows[0]["reprioritised"] == 0
    summary = sim.summarise(rows, ["rules", "prioritize"], ["planner"])
    assert "breaches_per_scene_vs_rules" in summary["planner/prioritize"]
