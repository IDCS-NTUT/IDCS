from types import SimpleNamespace as NS
from unittest.mock import Mock
import threading

import pytest

from common.runtime_ipc import OwnerCommand
from common.runtime_state import RuntimeToken,RuntimeSelection
from jetson.deepstream.pipeline import VerificationStats
from jetson.deepstream.resident_ingest import ResidentIngestOwner,resident_source_description
from tests.test_seamless_roi import image_frame
from common.perception import PerceptionSnapshotV2


def token(epoch=1,session='camera-A',digest='a'*64):
    return RuntimeToken(coordinator_session='coordinator',source_session=session,
        source_generation=epoch,tracking_revision=epoch,backend_epoch=1,
        backend='disabled',profile_digest=digest)


def setup():
    native=NS(lock=threading.Lock(),ready=lambda source:True,consume=Mock(),current=None,fault=None,
        epoch_rejected=0)
    native.switch=Mock(side_effect=lambda source,token,on_reset,**kw:on_reset(token))
    stats=VerificationStats()
    selector=Mock()
    return ResidentIngestOwner(native,stats,selector=selector),native,stats,selector


def commit(owner,selection,tok,request='1'):
    owner.session.handle(OwnerCommand(request_id=request,phase='prepare',token=tok,selection=selection),now_ns=10)
    return owner.session.handle(OwnerCommand(request_id=request,phase='commit',token=tok),now_ns=11)


def test_shared_source_description_keeps_one_fixed_camera_and_decoder():
    desc=resident_source_description('nvarguscamerasrc name=camera ! queue name=source_queue ! mux.sink_0 ',
        width=1280,height=720,port=5000)
    assert desc.count('nvarguscamerasrc')==1 and desc.count('nvv4l2decoder')==1
    assert 'source_selector.sink_0' in desc and 'source_selector.sink_1' in desc
    assert 'disable-passthrough=true' in desc
    assert 'name=camera_queue' in desc and 'name=uplink_session' in desc
    assert 'h264parse name=sim_parse ! nvv4l2decoder name=decoder' in desc
    assert desc.index('rtpbin name=uplink_session') < desc.index('rtp_packets') < desc.index('rtp_depay')
    assert 'bin.( name=camera_ingest' in desc and 'bin.( name=sim_ingest' in desc
    with pytest.raises(ValueError):resident_source_description(desc,width=640,height=480,port=5000)


def test_sim_only_source_description_omits_argus_and_has_private_idle_standby_pad():
    desc=resident_source_description(None,width=1280,height=720,port=5000,camera_enabled=False)
    assert 'nvarguscamerasrc' not in desc and 'camera_ingest' not in desc
    assert desc.count('nvv4l2decoder')==1 and 'source_selector.sink_0' in desc
    assert 'source_selector.sink_1' in desc and 'name=idle_ingest' in desc
    assert 'pattern=black' in desc and 'framerate=5/1' in desc


@pytest.mark.parametrize('progresses',[True,False])
def test_cold_input_acquisition_is_bounded_before_any_source_publication(monkeypatch,progresses):
    owner,native,stats,selector=setup();now=[0.]
    monkeypatch.setattr('jetson.deepstream.resident_ingest.time.monotonic',lambda:now[0])
    native.ready=lambda source:progresses and now[0]>=.75
    native.prime_unbound=Mock(return_value=True)
    native.enter_standby=Mock()
    def wait(delay):now[0]+=delay;return False
    owner.stop_event=NS(wait=wait)
    selection=RuntimeSelection(source='sim');tok=token(session='sim-new')
    if progresses:
        commit(owner,selection,tok)
        assert .75<=now[0]<1.
        assert owner.session.token==tok
    else:
        with pytest.raises(TimeoutError,match='not progressing'):commit(owner,selection,tok)
        assert 1.<=now[0]<=1.01
        assert owner.session.token is None and owner.session.fault
        native.switch.assert_not_called()
        native.enter_standby.assert_called_once_with()
    if progresses:native.enter_standby.assert_not_called()
    native.prime_unbound.assert_called_once_with('sim')


def test_camera_selection_is_refused_when_measurement_graph_omits_camera():
    owner,native,stats,selector=setup()
    owner.available_sources=frozenset(('sim',))
    with pytest.raises(ValueError,match='camera source unavailable: resident camera branch is disabled'):
        commit(owner,RuntimeSelection(source='camera'),token())
    native.switch.assert_not_called()


@pytest.mark.parametrize('native_standby', [True, False])
def test_standby_unbinds_stopped_sim_and_dispatches_native_passive_handoff(native_standby):
    owner,native,stats,selector=setup()
    native.current=('sim',token())
    if native_standby:
        def standby():
            assert owner.session.applying
            native.current=None
        native.enter_standby=Mock(side_effect=standby)
    else:
        # Older adapters can have enter_idle but no private idle pad. A false
        # return still has to clear the outgoing identity.
        native.enter_idle=Mock(return_value=False)
    commit(owner,RuntimeSelection(source='none'),token(2,'standby'))
    assert native.current is None and owner.session.selection.source=='none'
    assert owner.session.token==token(2,'standby') and not owner.session.applying
    native.switch.assert_not_called()
    if native_standby:native.enter_standby.assert_called_once_with()
    else:native.enter_idle.assert_called_once_with()


def test_ingest_preserves_actual_frame_times_and_fences_late_roi_results():
    owner,native,stats,selector=setup()
    selection=RuntimeSelection(source='camera')
    tok=token()
    commit(owner,selection,tok)
    frame=image_frame().model_copy(update=dict(tracker_session=tok.source_session,
        source_clock_domain='jetson_monotonic'))
    native.consume.return_value=NS(token=tok,source='camera')
    assert owner.stamp(1).token==tok and owner.stamp(None) is None
    assert owner.admit(owner.stamp(1),frame)
    snapshot=PerceptionSnapshotV2(sequence=1,frame=frame)
    message=owner.complete(snapshot)
    assert message.token==tok and message.snapshot.frame==frame
    assert owner.complete(snapshot) is None
    next_frame=frame.model_copy(update={'frame_id':frame.frame_id+1,'source_time_ns':frame.source_time_ns+1})
    assert owner.admit(owner.stamp(1),next_frame)
    commit(owner,selection,token(2,'camera-B'),'2')
    assert owner.complete(snapshot.model_copy(update={'frame':next_frame})) is None
    assert owner.stamp(1) is None
    assert selector.reset_source.call_count==2


def test_profile_only_change_keeps_native_tracking_and_source_history():
    owner,native,stats,selector=setup()
    selection=RuntimeSelection(source='camera')
    commit(owner,selection,token())
    selector.reset_source.reset_mock()
    commit(owner,selection,token(digest='b'*64),'2')
    assert native.switch.call_args.kwargs['reset_tracker'] is False
    selector.reset_source.assert_not_called()


def test_roi_unavailable_is_prepare_failure_without_disrupting_current_source():
    owner,native,stats,selector=setup()
    with pytest.raises(ValueError,match='ROI unavailable'):
        commit(owner,RuntimeSelection(source='camera',processing='roi'),token())
    native.switch.assert_not_called()
    assert owner.session.token is None


def test_input_fault_rejects_late_publication_but_allows_other_source_transition(monkeypatch):
    from jetson.deepstream import resident_ingest as ri
    restarts=[]
    monkeypatch.setattr(ri,'request_self_restart',lambda reason,**kw:restarts.append(reason) or True)
    owner,native,stats,selector=setup();tok=token()
    commit(owner,RuntimeSelection(source='camera'),tok)
    frame=image_frame().model_copy(update=dict(tracker_session=tok.source_session,
        source_clock_domain='jetson_monotonic'))
    stamp=NS(token=tok,source='camera')
    assert owner.admit(stamp,frame)
    native.input_faults={'camera':'disconnected'}
    assert owner.complete(PerceptionSnapshotV2(sequence=1,frame=frame)) is None
    assert not owner.admit(stamp,frame)
    with pytest.raises(ValueError,match='quarantined'):
        commit(owner,RuntimeSelection(source='camera'),token(2),'2')
    assert restarts==['camera input quarantined (disconnected)']   # self-recovery requested (2026-11-30)
    commit(owner,RuntimeSelection(source='sim'),token(2,'sim-B'),'3')
    assert owner.session.selection.source=='sim' and owner.session.fault is None


def test_video_diagnostics_cannot_apply_or_refresh_source_or_permission():
    owner,native,stats,selector=setup()
    owner.clock=lambda:123
    stats.video_trace.mark('return_input',100,200)
    state=(owner.session.token,owner.session.selection,owner.session.prepared,owner.session.fault)
    value=owner.video_diagnostics({'type':'ReturnVideoDiagnostics'})
    assert value['snapshot_started_ns']==value['snapshot_finished_ns']==123
    assert value['stages']['return_input']['samples'][0]['pts_ns']==200
    assert 'no source identity' in value['scope']
    assert state==(owner.session.token,owner.session.selection,owner.session.prepared,owner.session.fault)
    native.switch.assert_not_called();selector.reset_source.assert_not_called()
    for request in ({'type':'ReturnVideoDiagnostics','phase':'commit'}, {'type':'OwnerCommand'}):
        with pytest.raises(ValueError,match='exact read-only'):owner.video_diagnostics(request)


def test_entering_roi_skips_tracker_reset_and_leaving_roi_resets():
    owner,native,stats,selector=setup()
    stats.roi_pipeline=NS(roi=NS(capable=True),rebind_source=lambda *a,**k:None,mode_applied=lambda *a:None)
    tok=token()
    commit(owner,RuntimeSelection(source='camera'),tok)
    commit(owner,RuntimeSelection(source='camera',processing='roi'),tok,'2')
    assert native.switch.call_args.kwargs['reset_tracker'] is False
    commit(owner,RuntimeSelection(source='camera'),tok,'3')
    assert native.switch.call_args.kwargs['reset_tracker'] is True


@pytest.mark.parametrize('camera_enabled', [True, False])
def test_sim_repeat_headers_changes_only_native_parser_parameter(camera_enabled):
    camera='nvarguscamerasrc name=camera ! queue name=source_queue ! mux.sink_0 '
    kwargs=dict(width=1280,height=720,port=5000,camera_enabled=camera_enabled)
    original=resident_source_description(camera,**kwargs)
    enabled=resident_source_description(camera,sim_repeat_headers=True,**kwargs)
    assert enabled.replace('sim_parse config-interval=-1', 'sim_parse') == original
    assert 'config-interval' not in original
    with pytest.raises(ValueError,match='sim_repeat_headers'):
        resident_source_description(camera,sim_repeat_headers=1,**kwargs)


def test_sim_decoded_queue_bound_changes_only_raw_queue_and_preserves_protocol():
    camera='nvarguscamerasrc name=camera ! queue name=source_queue ! mux.sink_0 '
    kwargs=dict(width=1280,height=720,port=5000,sim_repeat_headers=True)
    baseline=resident_source_description(camera,**kwargs)
    smaller=resident_source_description(camera,sim_decoded_queue_buffers=1,**kwargs)
    assert baseline.replace('sim_queue max-size-buffers=4','sim_queue max-size-buffers=1')==smaller
    assert 'leaky=downstream' in smaller and 'num-extra-surfaces=4' in smaller
    for invalid in [True,None,0,5,1.0,'1']:
        with pytest.raises(ValueError,match='sim_decoded_queue_buffers'):
            resident_source_description(camera,sim_decoded_queue_buffers=invalid,**kwargs)
