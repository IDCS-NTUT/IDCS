import pytest
from common.cadence import advance_deadline


def test_small_poll_overshoot_does_not_accumulate_phase_drift():
    deadline=100
    for index in range(100):
        assert deadline==100+20*index
        deadline=advance_deadline(deadline,deadline+3,20)


def test_slow_work_skips_missed_ticks_instead_of_immediate_catchup():
    assert advance_deadline(100,145,20)==160
    assert advance_deadline(160,160,20)==180


@pytest.mark.parametrize('args',[(0,0,0),(-1,1,2),(10,9,2),(1,2,False),(1.,2,3)])
def test_invalid_or_regressed_cadence_is_not_silently_rebased(args):
    with pytest.raises(ValueError):advance_deadline(*args)
