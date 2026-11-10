import pytest

from tools.swarm_intent_trial import score_delta, summary


def test_outcome_delta_and_rates():
    start = dict(epoch=1, spawned=10, eliminated=4, breached=1,
                 outcomes={"threatening_breached": 1, "threatening_eliminated": 3, "benign_exited": 2})
    end = dict(epoch=1, spawned=30, eliminated=14, breached=3,
               outcomes={"threatening_breached": 3, "threatening_eliminated": 9, "benign_exited": 6,
                         "benign_eliminated": 2, "suspicious_exited": 2})
    d = score_delta(start, end)
    assert (d["spawned"], d["eliminated"], d["breached"]) == (20, 10, 2)
    s = summary(d)
    assert s["attacks_resolved"] == 8 and s["attack_breach_rate"] == 0.25
    assert s["nonattacks_resolved"] == 8 and s["nonattack_engaged_rate"] == 0.25


def test_score_reset_during_window_is_refused():
    with pytest.raises(RuntimeError, match="reset"):
        score_delta(dict(epoch=1, spawned=0, eliminated=0, breached=0), dict(epoch=2, spawned=0, eliminated=0, breached=0))
