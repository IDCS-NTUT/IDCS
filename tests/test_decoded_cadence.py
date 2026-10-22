from common.video_health import DecodedCadence


def test_raw_decode_receipts_are_bounded_and_do_not_claim_source_or_display_time():
    cadence=DecodedCadence(capacity=3)
    for index in range(5):cadence.mark(100+index*33,200+index*33)
    value=cadence.snapshot()
    assert value['count']==5 and len(value['samples'])==3
    assert value['samples'][0]==dict(received_ns=166,pts_ns=266,generation=0)
    assert value['clock']=='local monotonic_ns'
    assert 'not optical/display' in value['scope']
    value['samples'].clear()
    assert len(cadence.snapshot()['samples'])==3


def test_decode_repair_and_invalid_stamps_are_visible_not_hidden_in_fps():
    cadence=DecodedCadence()
    cadence.mark(100,200);cadence.mark(110,190);cadence.mark(90,210)
    cadence.mark(120,(1<<64)-1);cadence.mark(130,0,generation=1)
    value=cadence.snapshot()
    assert value['count']==5 and value['invalid_pts']==1
    assert value['nonmonotonic_pts']==1 and value['clock_regressions']==1
    assert value['generation_changes']==1
