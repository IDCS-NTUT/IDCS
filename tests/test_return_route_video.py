from copy import deepcopy

from tools.verify_return_route_video import measurements


def samples():
    return dict(mirror=[i*1_000_000_000//30 for i in range(210)],
        pc1=[i*1_000_000_000//30 for i in range(60)],
        pc2=[i*1_000_000_000//30 for i in range(61,132)])


def evaluate(values,**overrides):
    args=dict(began=0,switched_ns=2_000_000_000,expiry_ns=4_400_000_000,route_expired=True)
    args.update(overrides)
    return measurements(values,**args)


def test_decoded_receipts_pass_and_cold_acquisition_is_distinct():
    result=evaluate(samples())
    assert result['passed']
    assert 33<result['pc2_cold_first_decode_ms']<34
    assert 29.9<result['protected_mirror_warm_fps']<30.1


def test_empty_missing_or_pre_switch_samples_do_not_pass():
    assert not evaluate(dict(mirror=[],pc1=[],pc2=[]))['passed']
    assert not evaluate(samples(),switched_ns=None)['passed']
    values=samples();values['pc2'][0]=1_999_999_999
    assert not evaluate(values)['passed']


def test_high_average_rate_cannot_hide_gap_or_old_route_delivery():
    values=samples();values['mirror']=[t for t in values['mirror'] if not 3e9<t<3.2e9]
    assert evaluate(values)['protected_mirror_warm_fps']>28
    assert not evaluate(values)['passed']
    for key,late in (('pc1',2_300_000_000),('pc2',4_700_000_000)):
        values=deepcopy(samples());values[key].append(late)
        assert not evaluate(values)['passed']


def test_duplicate_receipts_or_unexpired_route_fail():
    values=samples();values['mirror'][30]=values['mirror'][29]
    assert not evaluate(values)['passed']
    assert not evaluate(samples(),route_expired=False)['passed']
