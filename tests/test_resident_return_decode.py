import pytest

from tools.resident_return_decode import decode_window,timestamp_progress


def receipts():
    return [dict(received_ns=i*1_000_000_000//30,pts_ns=i*1_000_000_000//30) for i in range(90)]


def evaluate(samples):
    return decode_window(samples,start_ns=500_000_000,end_ns=2_500_000_000)


def test_actual_decoded_window_passes_with_boundary_coverage():
    result=evaluate(receipts())
    assert result['passed'] and 29<=result['fps']<=31 and result['max_gap_ms']<34


def test_stalls_at_either_boundary_cannot_hide_behind_good_central_rate():
    for low,high in ((700_000_000,3_000_000_000),(0,2_300_000_000)):
        result=evaluate([sample for sample in receipts() if low<sample['received_ns']<high])
        assert not result['passed'] and result['max_gap_ms']>=200
    assert not evaluate([])['passed']


def test_good_average_cannot_hide_mid_window_gap_or_repeated_pts():
    values=[sample for sample in receipts() if not 1_000_000_000<sample['received_ns']<1_150_000_000]
    assert evaluate(values)['fps']>=28 and not evaluate(values)['passed']
    values=receipts();values[30]['pts_ns']=values[29]['pts_ns']
    assert not evaluate(values)['passed']
    with pytest.raises(ValueError):decode_window([],start_ns=1,end_ns=1)


def test_readiness_requires_actual_consecutive_valid_frame_progress_not_sleep():
    values=receipts()[:30]
    assert timestamp_progress(values) and not timestamp_progress(values[:29])
    values[-1]['pts_ns']=(1<<64)-1
    assert not timestamp_progress(values)
    values[-1]['pts_ns']=values[-2]['pts_ns']
    assert not timestamp_progress(values)
