from types import SimpleNamespace
import pytest
from tools.resident_clean_profile import require_clean


def settings(**kw):
    return SimpleNamespace(**(dict(input_mode='resident', frame_trace_enabled=False,
        frame_trace_split=False, resident_sim_decoded_queue_buffers=1,
        resident_sim_playout_delay_ms=0) | kw))


def test_reviewed_pair_is_clean_without_native_or_service_actions():
    result = require_clean(settings(), ['--resident-sources'], queue_buffers=1, playout_ms=0)
    assert result['service_actions'] is False
    assert (result['queue_buffers'], result['playout_ms']) == (1, 0)


@pytest.mark.parametrize('changes,argv', [
    ({'frame_trace_enabled': True}, []),
    ({'frame_trace_split': True}, []),
    ({}, ['--frame-trace', '/tmp/measurement.jsonl']),
    ({}, ['--frame-trace-split']),
    ({'resident_sim_decoded_queue_buffers': 4}, []),
    ({'resident_sim_playout_delay_ms': 30}, []),
    ({'input_mode': 'rtp'}, []),
])
def test_measurement_inheritance_or_wrong_trial_cannot_pass_clean_gate(changes, argv):
    with pytest.raises(ValueError):
        require_clean(settings(**changes), argv, queue_buffers=1, playout_ms=0)


def test_original_release120_defaults_remain_an_explicit_valid_baseline():
    s = SimpleNamespace(input_mode='resident', frame_trace_enabled=False, frame_trace_split=False)
    assert require_clean(s, [], queue_buffers=4, playout_ms=30)['queue_buffers'] == 4
