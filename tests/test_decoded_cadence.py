from common.video_health import DecodedCadence
from common.video_health import VideoBufferTrace
import pytest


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


def test_receiver_trace_observes_original_pts_and_ignores_retired_decoder(monkeypatch):
    from types import SimpleNamespace as NS
    from common.video_health import ReceiverBufferTrace
    import common.video_health as health
    monkeypatch.setattr(health.time,'monotonic_ns',lambda:1000)
    trace=ReceiverBufferTrace(capacity=2);callbacks=[];active=[True]
    gst=NS(PadProbeType=NS(BUFFER=1),PadProbeReturn=NS(OK='ok'))
    pad=NS(add_probe=lambda kind,fn:callbacks.append(fn))
    trace.attach(gst,NS(get_static_pad=lambda name:pad),'decoder_output',
        generation=3,current=lambda:active[0])
    info=NS(get_buffer=lambda:NS(pts=91))
    assert callbacks[0](None,info)=='ok'
    active[0]=False
    assert callbacks[0](None,info)=='ok'
    value=trace.snapshot()
    assert set(value)=={'access_unit','decoder_output'}
    assert value['decoder_output']['samples']==[dict(received_ns=1000,pts_ns=91,generation=3)]
    assert value['access_unit']['count']==0
    with pytest.raises(ValueError):trace.attach(gst,None,'access_unit')


def test_video_trace_records_only_explicit_stages_and_owns_bounded_snapshots():
    trace=VideoBufferTrace(capacity=3)
    for index in range(5):trace.mark('return_input',100+index*33,200+index*33)
    trace.mark('return_output',101,201)
    result=trace.snapshot()
    assert set(result)==set(VideoBufferTrace.STAGES)
    assert result['return_input']['count']==5 and len(result['return_input']['samples'])==3
    assert result['return_output']['count']==1 and result['decode']['count']==0
    assert 'not source identity' in result['return_input']['scope']
    result['return_input']['samples'].clear()
    assert len(trace.snapshot()['return_input']['samples'])==3
    with pytest.raises(KeyError):trace.mark('invented_stage',100,200)
    for capacity in (1,513,True):
        with pytest.raises(ValueError):VideoBufferTrace(capacity)


def test_native_return_probes_observe_actual_buffers_without_repair_or_admission_change(monkeypatch):
    from types import SimpleNamespace as NS
    from jetson.deepstream import pipeline
    trace=VideoBufferTrace();stats=pipeline.VerificationStats(video_trace=trace)
    gst=NS(PadProbeReturn=NS(OK='ok',DROP='drop'))
    gate=pipeline.ReturnRateGate(30);times=iter([1.,1.001,1.04])
    monotonic_ns=iter([100,101,102,103,104,105])
    monkeypatch.setattr(pipeline.time,'monotonic',lambda:next(times))
    monkeypatch.setattr(pipeline.time,'monotonic_ns',lambda:next(monotonic_ns))
    returned=[]
    for pts in [200,201,240]:
        buffer=NS(pts=pts);info=NS(get_buffer=lambda:buffer)
        result=pipeline._return_gate_probe(None,info,(gst,gate,trace))
        if result=='ok':
            returned.append(pts);pipeline._return_rate_probe(None,info,(gst,stats))
    pipeline._encoded_output_probe(None,info,(gst,stats))
    value=trace.snapshot()
    assert returned==[200,240] and stats.return_frames==2 and stats.encoded_buffers==1
    assert [v['pts_ns'] for v in value['return_input']['samples']]==[200,201,240]
    assert [v['pts_ns'] for v in value['return_output']['samples']]==returned
    assert value['encoded_output']['samples'][0]['pts_ns']==240
