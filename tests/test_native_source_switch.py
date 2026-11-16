from types import SimpleNamespace
import pytest
from jetson.deepstream.source_switch import NativeSourceSwitch


class Pad:
    def __init__(self):self.probes={};self.sequence=0
    def add_probe(self,kind,callback,*args):
        self.sequence+=1;self.probes[self.sequence]=(kind,callback,args)
        if kind==2:callback(self,None)
        return self.sequence
    def remove_probe(self,index):self.probes.pop(index)


def setup():
    pads={name:Pad() for name in ('sink_0','sink_1','src')}
    selector=SimpleNamespace(get_static_pad=lambda name:pads[name],set_property=lambda key,value:None)
    tracker=object()
    pipeline=SimpleNamespace(get_by_name=lambda name:dict(source_selector=selector,tracker=tracker)[name])
    Gst=SimpleNamespace(PadProbeType=SimpleNamespace(BUFFER=1,IDLE=2,EVENT_UPSTREAM=4),
        PadProbeReturn=SimpleNamespace(OK=0,DROP=1),EventType=SimpleNamespace(RECONFIGURE='reconfigure'))
    reset=SimpleNamespace(gst_element_send_nvevent_new_stream_reset=lambda element,source:True)
    now=[1_000_000_000]
    switch=NativeSourceSwitch(pipeline,Gst,reset,clock=lambda:now[0])
    for source in ('camera','sim'):switch._seen(None,None,source)
    return switch,now,reset,pads


def admit(switch,pts):
    return switch._admit(None,SimpleNamespace(get_buffer=lambda:SimpleNamespace(pts=pts)))


def test_native_admission_is_not_relabelled_after_switch_and_reused_pts_rejected():
    switch,now,reset,pads=setup()
    switch.switch('camera','epoch1');admit(switch,123)
    switch.switch('sim','epoch2')
    assert switch.consume(123) is None
    admit(switch,124);stamp=switch.consume(124)
    assert stamp.source=='sim' and stamp.token=='epoch2' and stamp.admitted_ns==now[0]
    admit(switch,125);admit(switch,125)
    assert switch.consume(125) is None
    assert switch.reset_count==2 and switch.rejected==2
    switch.close()
    assert all(not pad.probes for pad in pads.values())


def test_native_reset_refusal_or_stale_source_never_claims_destination():
    switch,now,reset,pads=setup()
    switch.switch('camera','epoch1')
    switch.reset_sender=lambda element,source:False
    with pytest.raises(RuntimeError,match='reset'):switch.switch('sim','epoch2')
    assert switch.current==('camera','epoch1') and not switch.switching
    assert len(pads['src'].probes)==1
    now[0]+=300_000_000
    with pytest.raises(ValueError,match='progressing'):switch.switch('sim','epoch3')
    assert switch.current==('camera','epoch1')


def test_failed_input_is_latched_and_late_buffers_cannot_restore_readiness():
    switch,now,reset,pads=setup()
    switch.switch('camera','epoch1');admit(switch,123)
    switch.input_failed('camera','camera disconnected')
    switch._seen(None,None,'camera')
    assert not switch.ready('camera') and switch.ready('sim')
    assert switch.consume(123) is None and admit(switch,124)==1
    with pytest.raises(ValueError,match='progressing'):switch.switch('camera','epoch2')
    switch.switch('sim','epoch2');admit(switch,125)
    assert switch.consume(125).token=='epoch2' and switch.fault is None


def test_cold_input_priming_never_grants_token_or_bypasses_committed_handover():
    switch,now,reset,pads=setup()
    assert switch.prime_unbound('sim') and switch.current is None
    admit(switch,123)
    assert switch.consume(123) is None
    switch.switch('camera','epoch1')
    assert not switch.prime_unbound('sim') and switch.current==('camera','epoch1')


def test_private_idle_standby_source_clears_identity_after_a_real_source():
    switch,now,reset,pads=setup()
    switch.sources=('idle','sim');switch.pads={'idle':pads['sink_0'],'sim':pads['sink_1']}
    switch.seen={'idle':now[0],'sim':now[0]}
    switch.switch('sim','epoch1')
    assert switch.enter_idle() and switch.current is None


@pytest.mark.parametrize('committed', [True, False])
def test_warm_standby_reselects_camera_after_sim_or_failed_unbound_priming(committed):
    switch,now,reset,pads=setup()
    selected=[]
    switch.selector.set_property=lambda key,value:selected.append(value)
    if committed:
        switch.switch('sim','old-sim');admit(switch,123)
    else:
        assert switch.prime_unbound('sim')
    resets=switch.reset_count
    assert switch.enter_standby()
    assert selected[-1] is pads['sink_0']
    assert switch.current is None and not switch.switching and switch.reset_count==resets
    assert switch.consume(123) is None
    admit(switch,124);assert switch.consume(124) is None
    switch.switch('camera','new-camera');admit(switch,125)
    stamp=switch.consume(125)
    assert stamp.source=='camera' and stamp.token=='new-camera'


def test_missing_warm_camera_clears_identity_without_synthetic_fallback():
    switch,now,reset,pads=setup()
    switch.switch('sim','old-sim');admit(switch,123)
    switch.input_failed('camera','absent')
    assert switch.enter_standby() is False
    assert switch.current is None and not switch.switching
    assert switch.consume(123) is None and not switch.ready('camera')


def test_cold_input_diagnostics_separate_parser_decoder_and_selected_readiness():
    switch,now,reset,pads=setup();switch.seen.clear()
    switch.gst.BufferFlags=SimpleNamespace(DELTA_UNIT=1)
    parsed,decoded=Pad(),Pad()
    parsed.get_current_caps=lambda:SimpleNamespace(to_string=lambda:'video/x-h264,alignment=au')
    decoded.get_current_caps=lambda:None
    switch.observe_input_stage('sim_parsed',parsed)
    switch.observe_input_stage('sim_decoded',decoded)
    def mark(pad,pts,delta):
        callback=next(iter(pad.probes.values()))[1]
        buffer=SimpleNamespace(pts=pts,has_flags=lambda flag:delta,get_size=lambda:128)
        assert callback(pad,SimpleNamespace(get_buffer=lambda:buffer))==0
    mark(parsed,77,False);now[0]+=1_000_000;mark(parsed,78,True)
    assert switch.input_stages['sim_parsed']==dict(buffers=2,first_ns=1_000_000_000,
        last_ns=1_001_000_000,first_pts_ns=77,last_pts_ns=78,first_nondelta_ns=1_000_000_000,
        last_size=128,caps='video/x-h264,alignment=au')
    assert switch.input_stages['sim_decoded']['buffers']==0
    assert not switch.ready('sim') and switch.current is None
    mark(decoded,77,False)
    assert not switch.ready('sim')  # Decoder output is diagnostic, not selector admission.
    with pytest.raises(ValueError,match='already'):switch.observe_input_stage('sim_parsed',parsed)
    switch.close();assert not parsed.probes and not decoded.probes


@pytest.mark.parametrize('name', ['sim_udp', 'sim_jitter'])
def test_packet_tasks_cannot_acquire_python_cold_input_probes(name):
    switch,now,reset,pads=setup()
    pad=Pad()
    with pytest.raises(ValueError,match='known native input stage'):
        switch.observe_input_stage(name,pad)
    assert not pad.probes


def test_mux_resource_rekey_is_exact_and_does_not_rewrite_source_identity():
    switch,now,reset,pads=setup()
    switch.drain_required=True;switch.batch_rekey=True
    switch.switch('camera','epoch1')
    admit(switch,123)
    switch.pyds.gst_buffer_get_nvds_batch_meta=lambda pointer:SimpleNamespace(
        frame_meta_list=SimpleNamespace(data=SimpleNamespace(buf_pts=123),next=None))
    switch.pyds.NvDsFrameMeta=SimpleNamespace(cast=lambda data:data)
    class Buffer:
        pts=456
    buffer=Buffer();info=SimpleNamespace(get_buffer=lambda:buffer)
    switch._batch(None,info)
    assert not switch.inflight and switch.encoding=={456}
    stamp=switch.consume(123)
    assert stamp.pts_ns==123 and stamp.token=='epoch1'
    switch._encoded(None,info)
    assert not switch.encoding and switch.fault is None
    switch._encoded(None,info)
    assert switch.fault and switch.unmatched_completion==1


@pytest.mark.parametrize("source", ["camera", "sim", "idle"])
def test_capture_reconfigure_is_only_blocked_after_first_frame_other_events_unchanged(source):
    switch,now,reset,pads=setup()
    switch.seen.clear();switch.reconfigure_blocked={source:0}
    info=SimpleNamespace(get_event=lambda:SimpleNamespace(type='reconfigure'))
    assert switch._upstream(None,info,source)==0
    switch._seen(None,None,source)
    assert switch._upstream(None,info,source)==1
    assert switch.reconfigure_blocked[source]==1
    other=SimpleNamespace(get_event=lambda:SimpleNamespace(type='flush-start'))
    assert switch._upstream(None,other,source)==0


def test_async_encoded_tail_is_fenced_not_required_to_empty_before_tracker_reset():
    switch,now,reset,pads=setup()
    switch.switch('camera','epoch1');admit(switch,123)
    switch.encoding.add(456)  # old output retained by the async tracker/encoder
    switch.switch('sim','epoch2')
    assert switch.consume(123) is None and switch.current==('sim','epoch2')
    assert switch.encoding=={456}


def test_mux_only_admission_does_not_require_every_input_in_rate_gated_encoder():
    switch,now,reset,pads=setup()
    switch.track_ingress=True;switch.batch_rekey=True
    admit(switch,123)
    switch.pyds.gst_buffer_get_nvds_batch_meta=lambda pointer:SimpleNamespace(
        frame_meta_list=SimpleNamespace(data=SimpleNamespace(buf_pts=123),next=None))
    switch.pyds.NvDsFrameMeta=SimpleNamespace(cast=lambda data:data)
    class Buffer:pts=456
    switch._batch(None,SimpleNamespace(get_buffer=lambda:Buffer()))
    assert not switch.inflight and not switch.encoding and switch.fault is None
    switch.switch('sim','new')
    assert switch.current==('sim','new')


def test_old_or_untagged_pc_scene_is_dropped_before_gpu_ledger_admission():
    switch,now,reset,pads=setup()
    switch.track_ingress=True
    switch.switch('sim','new-scene')
    old=SimpleNamespace(runtime_token='old-scene',source_clock_domain='pc_monotonic')
    switch.header_source=lambda **kw:old
    assert admit(switch,123)==1
    assert not switch.inflight and not switch.pending and switch.epoch_rejected==1
    switch.header_source=lambda **kw:None
    assert admit(switch,124)==1 and not switch.inflight
    good=SimpleNamespace(runtime_token='new-scene',source_clock_domain='pc_monotonic')
    switch.header_source=lambda **kw:good
    assert admit(switch,125)==0
    assert switch.inflight=={125} and switch.consume(125).header is good


def test_native_header_failure_drops_input_instead_of_escaping_gst_probe():
    switch,now,reset,pads=setup();switch.switch('sim','epoch')
    def broken(**kw):raise RuntimeError('header index unavailable')
    switch.header_source=broken
    assert admit(switch,123)==1 and 'header index unavailable' in switch.fault
    assert not switch.pending and not switch.inflight


def test_buffers_arriving_during_a_switch_are_dropped_under_either_token():
    # An IDLE probe does not hold the stream once its callback returns, so the
    # switch itself must fence admission around the tracker reset.
    switch,now,reset,pads=setup()
    switch.switch('camera','epoch1')
    arrived=[]
    def reset_sender(element,source):
        arrived.append(admit(switch,200))  # a camera frame lands mid-switch
        return True
    switch.reset_sender=reset_sender
    switch.switch('sim','epoch2')
    assert arrived==[1] and switch.switch_dropped==1 and switch.consume(200) is None
    admit(switch,201)
    assert switch.consume(201).token=='epoch2'  # admission resumes after the switch


def test_rtpbin_iterator_status_does_not_replace_input_diagnostics():
    switch,now,reset,pads=setup()
    switch.gst.IteratorResult=SimpleNamespace(OK=1,DONE=0)
    stats=SimpleNamespace(has_field=lambda key:key=='num-pushed',get_value=lambda key:23)
    jitter=SimpleNamespace(get_factory=lambda:SimpleNamespace(get_name=lambda:'rtpjitterbuffer'),
                           get_property=lambda name:stats)
    iterator=iter([(1,jitter),(0,None)])
    session=SimpleNamespace(iterate_recurse=lambda:SimpleNamespace(next=lambda:next(iterator)))
    switch.pipeline.get_by_name=lambda name:session if name=='uplink_session' else None
    result=switch.input_diagnostics()
    assert result['clock']=='jetson-local monotonic_ns'
    assert result['sim_rtp']=={'num-pushed':23}
    assert result['last_decoded_ns']==dict(switch.seen)
    assert result['decoded_handoffs']=={} and result['encoded_handoffs']=={}
