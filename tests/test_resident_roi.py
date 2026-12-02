"""Resident-mode/worker contracts; deterministic pixels, no GPU or devices."""
import threading
import time
import uuid
from collections import deque

import pytest

from common.visual_roi_seed import VisualRoiMode, VisualRoiSelect, VisualRoiRelease
from jetson.deepstream.resident_roi import RoiWorker
from tests.test_seamless_roi import adapter, image_frame, seed, Pixels
from types import SimpleNamespace as NS
from unittest.mock import Mock


def wait_for(predicate):
    end=time.monotonic()+2
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(.002)
    assert predicate(), 'bounded worker wait expired'


def command(roi, mode, revision=None, **kw):
    return VisualRoiMode(str(uuid.uuid4()),roi.tracker_session,mode,
        roi.mode_revision if revision is None else revision,**kw)


def test_mode_is_scoped_revisioned_and_idempotent(adapter):
    roi,*_=adapter
    roi.explicit_modes=True
    request=command(roi,'roi')
    roi.enqueue(request.as_message());roi.begin_frame()
    assert roi.processing_mode=='roi' and roi.mode_revision==1
    roi.enqueue(request.as_message());roi.begin_frame()
    assert roi.mode_revision==1
    roi.enqueue(command(roi,'yolo',revision=0).as_message());roi.begin_frame()
    assert roi.processing_mode=='roi' and roi.mode_result['mode_accepted'] is False
    foreign=VisualRoiMode(str(uuid.uuid4()),'other-source','yolo',1)
    roi.enqueue(foreign.as_message());roi.begin_frame()
    assert roi.processing_mode=='roi'
    roi.enqueue(command(roi,'yolo').as_message());roi.begin_frame()
    assert roi.processing_mode=='yolo' and roi.mode_revision==2


def test_release_and_loss_do_not_change_operator_mode(adapter):
    roi,*_=adapter
    roi.explicit_modes=True
    roi.enqueue(command(roi,'roi').as_message());roi.begin_frame()
    lease=VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True)
    roi.enqueue(lease.as_message());roi.begin_frame()
    roi._cancel('texture lost')
    assert roi.processing_mode=='roi' and roi.begin_frame() is True
    assert roi.source_status()['selection_owner']=='visual_lock'


def test_worker_keeps_exact_identity_and_unique_target_on_relock(adapter):
    roi,*_=adapter
    roi.explicit_modes=True
    worker=RoiWorker(roi)
    try:
        roi.enqueue(command(roi,'roi').as_message());worker.wake()
        wait_for(lambda:roi.processing_mode=='roi')
        ids=[]
        index=0
        for _ in range(2):
            lease=VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True)
            roi.enqueue(lease.as_message());worker.wake()
            wait_for(lambda:roi.cache_enabled)
            first=image_frame(index)
            worker.submit(first,Pixels(),1000+index)
            wait_for(lambda:len(roi.cache._frames)>0)
            request=seed(first)
            roi.enqueue(request.as_message())
            for offset in (1,2,3):
                worker.submit(image_frame(index+offset),Pixels(),1000+index+offset)
                wait_for(lambda:worker.processed>=index+offset+1)
            value=worker.latest()
            assert value is not None
            _,snapshot,result,completed=value
            assert snapshot.frame.frame_id==index+3
            assert snapshot.frame.source_time_ns==image_frame(index+3).source_time_ns
            assert snapshot.frame.observed_time_ns==completed
            assert snapshot.selection is not None
            ids.append(snapshot.selection.track_id)
            roi.enqueue(VisualRoiRelease(request.request_id,roi.tracker_session).as_message())
            worker.wake();wait_for(lambda:not roi.owns_selection)
            assert roi.processing_mode=='roi'
            index+=4
        assert ids[0]!=ids[1] and min(ids) >= 1<<60
    finally:worker.close()
    assert not worker.thread.is_alive() and worker.error is None


def test_slow_initialization_cannot_block_submission_and_backlog_is_bounded(adapter):
    roi,*_=adapter
    roi.explicit_modes=True
    entered,finish=threading.Event(),threading.Event()
    original=roi.begin_frame
    def slow(**kwargs):
        entered.set()
        assert finish.wait(2)
        return original(**kwargs)
    roi.begin_frame=slow
    worker=RoiWorker(roi,capacity=2)
    images=[Pixels() for _ in range(12)]
    try:
        assert entered.wait(1)
        for i,image in enumerate(images):worker.submit(image_frame(i),image,i)
        assert len(worker.pending)==2 and worker.dropped==10
        assert sum(p.closed for p in images)==10
    finally:
        finish.set();worker.close()
    assert all(p.closed for p in images)


def test_clone_pool_reuses_exclusive_allocation_and_releases_registration_once():
    from jetson.visual_lock.live_surface import NVMMClonePool
    def cuda(handle,pointer,pitch):
        pointer._obj.value=handle*100
        pitch._obj.value=5120
        return 0
    lib=NS(vll_clone_cuda=Mock(side_effect=cuda),vll_clone_copy=Mock(return_value=0))
    images=[]
    def clone(buffer):
        image=NS(handle=len(images)+1,pointer=1000+len(images),cuda=None,close=Mock())
        images.append(image);return image
    borrower=NS(lib=lib,clone=Mock(side_effect=clone))
    pool=NVMMClonePool(borrower,capacity=2)
    a,b=pool.acquire(object()),pool.acquire(object())
    assert a.cuda==(100,5120) and b.cuda==(200,5120)
    assert pool.acquire(object()) is None
    a.close();a.close()
    c=pool.acquire(object())
    assert c.cuda==(100,5120) and len(pool.images)==2
    lib.vll_clone_copy.assert_called_once()
    assert not any(image.close.called for image in images)
    b.close();c.close();pool.close()
    for image in images:image.close.assert_called_once()


def test_clone_pool_reuses_the_most_recently_released_image():
    """A small working set keeps the tracker's 16-entry CUDA wrapper cache hitting."""
    from jetson.visual_lock.live_surface import NVMMClonePool
    def cuda(handle,pointer,pitch):
        pointer._obj.value=handle*100;pitch._obj.value=5120;return 0
    lib=NS(vll_clone_cuda=Mock(side_effect=cuda),vll_clone_copy=Mock(return_value=0))
    count=iter(range(1,100))
    borrower=NS(lib=lib,clone=Mock(side_effect=lambda _:NS(handle=(n:=next(count)),pointer=n,cuda=None,close=Mock())))
    pool=NVMMClonePool(borrower,capacity=34)
    held=[pool.acquire(object()) for _ in range(30)]
    for image in held:image.close()
    seen=set()
    for _ in range(200):            # one frame in flight at a time
        image=pool.acquire(object());seen.add(image.cuda);image.close()
    assert len(seen)==1
    pool.close()


def test_resident_sim_does_not_override_manual_with_legacy_auto_lease():
    import json
    from tools.sim_panel import RoiSimAuthority,armed_state
    authority=RoiSimAuthority()
    status=dict(type='visual_roi_status_v1',source_mode='sim',managed_mode='sim',roi_capable=True,
        source_ready=True,control_disabled=False,tracker_session='run',sequence=1,processing_mode='roi')
    assert authority.observe(json.dumps(status),1.,status=True)
    panel=armed_state().model_copy(update=dict(source='rpi.runtime_control',active=True,control_cmd_enabled=False))
    authority.engaged=True
    assert authority.apply(panel,1.1)==panel


def test_roi_range_does_not_invent_depth_for_parallax():
    from dataclasses import replace
    from common.aiming import solve_snapshot_aiming
    from common.control import LaserMountConfig
    from tests.test_control_observation import _config,_snapshot
    config=replace(_config(),aim_mode='laser_point')
    snap=_snapshot()
    snap=snap.model_copy(update={'tracks':(snap.tracks[0].model_copy(update={'class_id':'visual'}),)})
    mount=LaserMountConfig.from_raw_config({'laser':{'offset_m':[.1,0,0],'dir_cam':[0,0,1]}})
    result=solve_snapshot_aiming(snap,config,mount)
    assert result is not None and result.distance_m is None and not result.parallax_active


def test_all_operator_sim_controllers_consume_visual_not_truth():
    from pathlib import Path
    from common.config import load_config_bundle,resolve_config_paths
    from jetson.control.runtime_config import ControlRuntimeConfig
    root=Path(__file__).resolve().parents[1]
    for name in ('idcs-sim-controller','idcs-sim-swarm-controller','idcs-sim-visual-lock-controller'):
        text=(root/'deploy/systemd/pc'/f'{name}.service').read_text()
        for line in text.splitlines():
            if not line.startswith(('ExecStart=','ExecStartPre=')) or '--config-extra ' not in line:continue
            overlays=line.split('--config-extra ',1)[1].split()[0]
            config=load_config_bundle(resolve_config_paths(root/'configs/base',
                [root/p for p in overlays.split(',')])).data
            runtime=ControlRuntimeConfig.from_config(config)
            assert runtime.snapshot_endpoint==config['net']['zmq_perception_v2']
            assert runtime.local_clock=='pc'
            assert runtime.intent_bind=='tcp://127.0.0.1:5571'


def test_software_video_fixture_accepts_only_intents_and_owns_no_hardware():
    from pathlib import Path
    from common.config import load_config_bundle,resolve_config_paths
    from common.schemas import ControlIntent
    from tools.resident_sim_fixture import Capture
    root=Path(__file__).resolve().parents[1]
    cfg=load_config_bundle(resolve_config_paths(root/'configs/base',
        [root/'configs/sim/v2_scene.yaml',root/'configs/sim/mode_simulated_mount.yaml'])).mutable_copy()
    with pytest.raises(ValueError,match='explicit loopback'):
        Capture('sim',1280,720,60,cfg,sim_control_enabled=False)
    cap=Capture('sim',1280,720,60,cfg,sim_control_enabled=True)
    cap.handle_control_cmd({'type':'ControlCmd','pan_rate_cmd':1.})
    assert cap.intent is None
    stamp=time.monotonic_ns()
    intent=ControlIntent(sequence=1,observation_sequence=1,issued_monotonic_ns=stamp,
        valid_until_monotonic_ns=stamp+50_000_000,mode='live',yaw_rate_rad_s=.1,pitch_rate_rad_s=0.,reason='fixture')
    cap.handle_control_cmd(intent.model_dump(mode='json'))
    ok,pixels=cap.read()
    assert ok and pixels.shape==(720,1280,3)
    snap=cap.build_ground_truth_snapshot(5,cap.last_frame_source_ns)
    assert snap.selection is None and snap.tracks[0].class_id=='fixture'
    assert snap.frame.tracker_session==cap._control_activity.session
    assert cap.build_cam_state(5,0)['pan']>=0


def test_worker_fault_cannot_skip_pipeline_resource_cleanup():
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    pipeline=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    pipeline.worker=NS(close=Mock(side_effect=RuntimeError('native failed')))
    pipeline.pool=NS(close=Mock())
    pipeline.glib=NS(source_remove=Mock());pipeline.timer=42
    pipeline.pull=Mock();pipeline.pub=Mock();pipeline.context=Mock()
    pipeline.probes=[('queue','sink',7)]
    pipeline.detach=Mock();pipeline.active=pipeline.identity_live=True
    with pytest.raises(RuntimeError,match='native failed'):pipeline.close()
    pipeline.pool.close.assert_called_once()
    pipeline.glib.source_remove.assert_called_once_with(42)
    pipeline.pull.close.assert_called_once_with(0)
    pipeline.pub.close.assert_called_once_with(0)
    pipeline.context.term.assert_called_once()
    pipeline.detach.assert_called_once_with('queue','sink')
    assert pipeline.stopping and not pipeline.active and not pipeline.identity_live


def test_source_handover_retires_pixels_on_same_worker_and_rejects_old_frames(adapter):
    roi,*_=adapter
    roi.explicit_modes=True
    worker=RoiWorker(roi)
    image=Pixels()
    try:
        worker.call(lambda:roi.enqueue(command(roi,'roi').as_message()))
        wait_for(lambda:roi.processing_mode=='roi')
        lease=VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True)
        roi.enqueue(lease.as_message());worker.wake()
        wait_for(lambda:roi.cache_enabled)
        worker.submit(image_frame(),image,123)
        wait_for(lambda:bool(roi.cache._frames))
        owner=roi.owner_ident
        closed_by=[]
        original=image.close
        image.close=lambda:(closed_by.append(threading.get_ident()),original())
        generation=roi.generation
        worker.rebind('camera','new-camera','roi')
        assert worker.thread.ident==owner and roi.owner_ident==owner
        assert image.closed and closed_by==[owner]
        assert roi.borrower is adapter[1] and roi.capable
        assert roi.generation==generation+1 and roi.mode_revision==2
        assert roi.tracker_session=='new-camera' and roi.source=='camera'
        assert not roi.owns_selection and not roi.cache._frames and not roi.cache_enabled
        assert worker.latest() is None
        old=Pixels()
        worker.submit(image_frame(1),old,456)
        wait_for(lambda:old.closed)
        assert worker.dropped==1 and worker.latest() is None
    finally:worker.close()


def test_timed_out_queued_roi_control_never_applies_later(adapter):
    roi,*_=adapter
    worker=RoiWorker(roi)
    entered,release=threading.Event(),threading.Event()
    blocked=threading.Thread(target=lambda:worker.call(
        lambda:(entered.set(),release.wait(2)),timeout_s=3))
    applied=[]
    try:
        blocked.start();assert entered.wait(1)
        with pytest.raises(TimeoutError):worker.call(lambda:applied.append(True),timeout_s=.01)
        release.set();blocked.join(1)
        worker.call(lambda:None)
        assert not applied
    finally:
        release.set();blocked.join(1);worker.close()


def test_failed_roi_cleanup_cannot_acknowledge_new_source(adapter):
    roi,*_=adapter
    worker=RoiWorker(roi)
    try:
        roi.session=NS(close=Mock(side_effect=RuntimeError('broken destructor')))
        with pytest.raises(RuntimeError,match='broken destructor'):
            worker.rebind('camera','new-camera','yolo')
        assert roi.tracker_session=='pixels-A' and roi.source=='sim'
        assert not roi.capable and roi.counts['cleanup_faults']==1
        assert worker.thread.is_alive()
    finally:worker.close()


def test_old_revision_overlay_and_publication_are_not_reused(adapter):
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    roi,*_=adapter
    pipeline=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    pipeline.roi=roi;pipeline.stopping=False;pipeline.pool=None
    pipeline.worker=NS(latest=lambda:None)
    old=(roi.mode_revision-1,object(),object(),time.monotonic_ns())
    pipeline.last_draw=pipeline.completed=old
    assert pipeline.publication() is None
    assert pipeline.process_frame(image_frame(),object(),123) is None
    assert pipeline.last_draw is None


def test_permanent_probes_survive_source_generation_and_stop_on_shutdown(adapter):
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    from tests.test_native_source_switch import Pad
    roi,*_=adapter
    pipeline=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    pad=Pad();callback=Mock(return_value=42)
    callback.__name__='metadata'
    pipeline.pipeline=NS(get_by_name=lambda name:NS(get_static_pad=lambda name:pad))
    pipeline.roi=roi;pipeline.stopping=False;pipeline.probes={}
    pipeline.gst=NS(PadProbeType=NS(BUFFER=1),PadProbeReturn=NS(OK=0))
    pipeline.attach('osd','sink',callback)
    installed=list(pad.probes.values())[0][1]
    roi.generation+=1
    assert installed(None,None,None)==42
    callback.assert_called_once()
    pipeline.stopping=True
    assert installed(None,None,None)==0
    callback.assert_called_once()


def test_returned_seed_waits_for_its_exact_worker_frame_not_an_older_image(adapter):
    roi,*_=adapter
    roi.explicit_modes=True
    roi.enqueue(command(roi,'roi').as_message());roi.begin_frame()
    roi.enqueue(VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True).as_message())
    roi.begin_frame();roi.process(image_frame(),object())
    request=seed(image_frame(2))
    roi.enqueue(request.as_message())
    try:
        roi.begin_frame(through_frame=image_frame(1))
        assert roi.pending is None and not roi.commands.empty()
        assert roi.process(image_frame(1),object()) is None
        roi.begin_frame(through_frame=image_frame(2))
        assert roi.pending[0]==request
        result=roi.process(image_frame(2),object())
        assert result is not None and result.decision.state=='acquiring'
        assert roi.active==request
    finally:roi.close()


def test_queued_seed_expires_without_video_and_does_not_hold_control_queue(adapter):
    roi,_,_,clock=adapter
    roi.explicit_modes=True
    request=seed(image_frame(100))
    roi.enqueue(request.as_message())
    clock.t+=.51
    roi.begin_frame(allow_seed=False,count_frame=False)
    assert roi.commands.empty() and roi.pending is None
    reply=roi.messages.get_nowait()
    assert reply['request_id']==request.request_id and reply['accepted'] is False
    assert reply['reason']=='exact source frame absent or stale'


def queued_worker(*,active=True,frames=9):
    worker=RoiWorker.__new__(RoiWorker)
    reference=image_frame()
    worker.roi=NS(generation=1,active=object() if active else None,
        session=NS(lock=NS(frame=reference,gates=NS(max_gap_ns=150_000_000))))
    worker.pending=deque((image_frame(i),Pixels(),i,1) for i in range(1,frames+1))
    worker.dropped=worker.coalesced=0
    return worker


def test_tracking_backlog_within_the_lag_bound_is_tracked_in_order():
    worker=queued_worker()  # 9 frames: inside 150 ms
    assert (worker.pending[-1][0].source_time_ns-worker.pending[0][0].source_time_ns
            <=RoiWorker.LAG_BOUND_NS)
    for index in range(1,10):
        selected,retired=worker._next_frame_locked()
        assert selected[0].frame_id==image_frame(index).frame_id and not retired
        worker.roi.session.lock.frame=selected[0]
    assert worker.dropped==worker.coalesced==0


def test_a_backlog_past_the_lag_bound_is_sampled_within_the_gap_budget():
    worker=queued_worker(frames=20)
    selected,retired=worker._next_frame_locked()
    assert selected[0].source_time_ns-image_frame().source_time_ns<=75_000_000
    assert worker.dropped==len(retired)>0 and worker.coalesced==worker.dropped
    assert not any(p.closed for p in retired)  # caller releases outside mutex


def test_selecting_backlog_preserves_every_exact_image_and_real_gap_is_not_hidden():
    worker=queued_worker(active=False)
    selected,retired=worker._next_frame_locked()
    assert selected[0].frame_id==image_frame(1).frame_id and not retired
    worker=queued_worker()
    frame,pixels,pts,generation=worker.pending[0]
    worker.pending[0]=(frame.model_copy(update={'source_time_ns':image_frame().source_time_ns+151_000_000}),
        pixels,pts,generation)
    selected,retired=worker._next_frame_locked()
    assert selected[0].source_time_ns-image_frame().source_time_ns==151_000_000
    assert not retired and worker.dropped==0  # native preflight sees the fault


@pytest.mark.parametrize('enabled', [False, True])
def test_yolo_and_roi_keep_newest_ordered_frames_in_every_profile(enabled):
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    calls=[];p.yolo_latest=enabled;p.owner=NS(set_property=lambda k,v:calls.append((k,v)))
    p.queue_policy('yolo')
    assert dict(calls)=={'leaky':2,'max-size-buffers':1}
    calls.clear();p.queue_policy('roi')
    assert dict(calls)=={'leaky':2,'max-size-buffers':1}


def test_control_metadata_retires_exact_route_before_display_without_crossing_source(monkeypatch):
    from collections import Counter
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    from jetson.deepstream import pipeline
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    p.yolo_latest=True;p.frames_lock=threading.Lock()
    p.frames={1:(None,False),2:(None,False),3:(None,False),4:(None,False)}
    p.roi=NS(counts=Counter());p.gst=NS(PadProbeReturn=NS(OK='ok'))
    monkeypatch.setattr(pipeline,'_metadata_probe',lambda *a,**kw:'ok')
    assert p.control_probe(None,NS(get_buffer=lambda:NS(pts=3)),None)=='ok'
    assert set(p.frames)=={1,2,4} and not p.roi.counts['yolo_metadata_skipped']
    # Old-source completion must not erase the new source's ledger.
    p.frames={100:(None,False),101:(None,False)}
    assert p.control_probe(None,NS(get_buffer=lambda:NS(pts=3)),None)=='ok'
    assert set(p.frames)=={100,101}
    # A source rebind can reuse PTS. Retain the old entry object while the
    # callback runs so a new entry with the same key cannot be mistaken for it.
    p.frames={3:tuple([None,False])}
    replacement={2:tuple([None,False]),3:tuple([None,False])}
    def rebind_during_callback(*args,**kwargs):
        p.frames=replacement.copy()
        return 'ok'
    monkeypatch.setattr(pipeline,'_metadata_probe',rebind_during_callback)
    assert p.control_probe(None,NS(get_buffer=lambda:NS(pts=3)),None)=='ok'
    assert p.frames==replacement


def test_resident_gpu_guard_uses_cached_element_and_one_buffer_lookup():
    from collections import Counter
    from jetson.deepstream.roi_pipeline import RoiPipeline
    p=RoiPipeline.__new__(RoiPipeline);p.frames_lock=threading.Lock()
    p.frames={7:(None,False)};p.roi=NS(counts=Counter());faults=[]
    p.fault=faults.append;p.gst=NS(PadProbeReturn=NS(OK='ok',DROP='drop'))
    info=NS(get_buffer=Mock(return_value=NS(pts=7)))
    pad=NS(get_parent_element=Mock(side_effect=AssertionError('uncached GI lookup')))
    assert p.gpu_entry(pad,info,'tracker')=='ok'
    assert info.get_buffer.call_count==1 and p.roi.counts['tracker_input_buffers']==1
    p.frames[7]=(None,True)
    assert p.gpu_entry(pad,info,'tracker')=='drop'
    assert p.roi.counts['unexpected_gpu_input']==1
    assert faults==['ROI bypass contract violated: tracker received a skipped frame']


def test_latest_yolo_route_ledger_stays_bounded_without_any_downstream_callback():
    from collections import Counter
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    p.frames_lock=threading.Lock();p.frames={};p.yolo_latest=True
    p.desired_mode='yolo';p.selector=None
    p.roi=NS(processing_mode='yolo',counts=Counter())
    p.gst=NS(PadProbeReturn=NS(OK='ok'));p.fault=Mock()
    for pts in range(600):
        assert p.route(None,NS(get_buffer=lambda pts=pts:NS(pts=pts)),None)=='ok'
    assert len(p.frames)==512 and set(p.frames)==set(range(88,600))
    assert p.roi.counts['yolo_route_retired']==88
    p.fault.assert_not_called()


def test_control_publication_is_independent_of_display_and_roi_keeps_its_owner(monkeypatch):
    from collections import OrderedDict
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    from jetson.deepstream import pipeline
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    p.frames_lock=threading.Lock();p.frames={};p.display_frames=OrderedDict()
    p.control_before_display=True
    p.gst=NS(PadProbeReturn=NS(OK='ok'));p.fault=Mock()
    published=[];drawn=[]
    def metadata(pad,info,data,*,control_before_display=False):
        pts=int(info.get_buffer().pts)
        published.append((pts,control_before_display))
        if control_before_display:
            p.cache_yolo_display(pts,pts,infer_stage_ms=1,tracker_stage_ms=2,
                shadow=(),stable_ids={})
        return 'ok'
    monkeypatch.setattr(pipeline,'_metadata_probe',metadata)
    p.draw_yolo=lambda buffer,data:drawn.append((buffer.pts,p.display_frames.pop(buffer.pts)[0])) or 'ok'
    # Deliberately withhold the display callback while control publishes all
    # tracker outputs; the display queue can then discard any of those frames.
    for pts in range(4):
        p.frames[pts]=(None,False)
        assert p.control_probe(None,NS(get_buffer=lambda pts=pts:NS(pts=pts)),None)=='ok'
    assert published==[(i,True) for i in range(4)] and not drawn and not p.frames
    assert p.metadata_probe(None,NS(get_buffer=lambda:NS(pts=3)),None)=='ok'
    assert drawn==[(3,3)] and len(published)==4
    # ROI bypasses tracker.src, retaining its original RGBA metadata callback.
    p.frames[4]=(None,True)
    assert p.control_probe(None,NS(get_buffer=lambda:NS(pts=4)),None)=='ok'
    assert len(published)==4
    assert p.metadata_probe(None,NS(get_buffer=lambda:NS(pts=4)),None)=='ok'
    assert published[-1]==(4,False) and not p.frames
    for pts in range(600):
        p.cache_yolo_display(pts,pts,infer_stage_ms=1,tracker_stage_ms=2,shadow=(),stable_ids={})
    assert len(p.display_frames)==512 and list(p.display_frames)==list(range(88,600))
    p.fault.assert_not_called()


def test_display_join_uses_mux_frame_number_and_never_relabels_old_source(monkeypatch):
    from collections import OrderedDict
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    p.frames_lock=threading.Lock();p.display_frames=OrderedDict()
    p.roi=NS(tracker_session='new');p.record_frame=Mock()
    p.pyds=NS(gst_buffer_get_nvds_batch_meta=lambda _:NS(frame_meta_list=NS(
        data=NS(frame_num=10),next=None)),NvDsFrameMeta=NS(cast=lambda x:x))
    p.gst=NS(PadProbeReturn=NS(OK='ok'))
    old=NS(frame=NS(tracker_session='old'));new=NS(frame=NS(tracker_session='new'))
    for number,snapshot in [(10,old),(11,new)]:
        p.cache_yolo_display((7,number),snapshot,infer_stage_ms=1,tracker_stage_ms=2,
            shadow=(),stable_ids={})
    data=(p.gst,None,None,None,False,None,{})
    assert p.draw_yolo(type('Buffer',(),{'pts':7})(),data)=='ok'
    p.record_frame.assert_not_called()
    assert list(p.display_frames)==[(7,11)]
    p.pyds.gst_buffer_get_nvds_batch_meta=lambda _:NS(frame_meta_list=NS(data=NS(frame_num=11),next=None))
    assert p.draw_yolo(type('Buffer',(),{'pts':7})(),data)=='ok'
    p.record_frame.assert_called_once_with(NS(frame_num=11),new.frame)
    assert not p.display_frames


def test_nonresident_metadata_keeps_its_original_publication_site(monkeypatch):
    from jetson.deepstream.resident_roi import ResidentRoiPipeline
    from jetson.deepstream import pipeline
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    p.control_before_display=False;p.frames_lock=threading.Lock();p.frames={7:(None,False)}
    p.fault=Mock();p.gst=NS(PadProbeReturn=NS(OK='ok'))
    metadata=Mock(return_value='ok');monkeypatch.setattr(pipeline,'_metadata_probe',metadata)
    info=NS(get_buffer=lambda:NS(pts=7))
    assert p.metadata_probe(None,info,'data')=='ok'
    metadata.assert_called_once_with(None,info,'data')
    assert not p.frames;p.fault.assert_not_called()


def test_resident_control_owner_is_ordered_and_before_the_independent_display_queue():
    from pathlib import Path
    from jetson.deepstream.pipeline import _pipeline_description
    common=dict(input_file=None,live_argus=True,rtp_input_port=5000,
        argus_sensor_id=0,argus_sensor_mode=2,argus_width=1280,argus_height=720,
        argus_fps=60,nvinfer_config=Path('fixture.txt'),paced=False,tracker='nvdcf',
        gpu_osd=True,return_h264=True,return_udp_host='127.0.0.1',return_udp_port=5002,
        return_h264_file=None,seamless_roi=True)
    resident=_pipeline_description(**common,resident_sources=True)
    ordered='queue name=control_owner max-size-buffers=1 max-size-bytes=0 max-size-time=0'
    assert ordered in resident
    assert resident.index('nvtracker name=tracker')<resident.index(ordered)<resident.index('queue name=roi_owner')<resident.index('osd_rgba_convert')
    assert 'leaky=downstream' in resident.split(ordered,1)[1].split('! queue name=roi_owner',1)[0]
    assert ordered in _pipeline_description(**common,resident_sources=False)


@pytest.mark.parametrize('tail', ['ordered', 'real_gap', 'duplicate', 'reordered', 'overflow', 'capacity'])
def test_seed_keeps_bounded_exact_order_until_caught_up(adapter, tail):
    roi,*_=adapter
    roi.explicit_modes=True
    entered,finish=threading.Event(),threading.Event()
    original=roi.process
    seen=[]
    def blocked(frame,*args,**kwargs):
        if roi.pending is not None:
            entered.set()
            assert finish.wait(2)
        seen.append(frame)
        return original(frame,*args,**kwargs)
    roi.process=blocked
    worker=RoiWorker(roi)
    images=[]
    def submit(frame):
        image=Pixels();images.append(image);worker.submit(frame,image,frame.frame_id)
    try:
        roi.enqueue(command(roi,'roi').as_message());worker.wake()
        wait_for(lambda:roi.processing_mode=='roi')
        roi.enqueue(VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True).as_message())
        worker.wake();wait_for(lambda:roi.cache_enabled)
        submit(image_frame(0));wait_for(lambda:len(roi.cache._frames)==1)
        roi.enqueue(seed(image_frame(0)).as_message());submit(image_frame(1))
        assert entered.wait(1)
        # Nine 60 Hz frames arrive while the cold seed/catch-up is blocked:
        # 150 ms of source progress, matching the measured 149 ms failure.
        for i in range(2,11):submit(image_frame(i))
        assert len(worker.pending)==9
        assert worker.catching_up
        assert worker.dropped==0 and not any(p.closed for p in images[2:])
        if tail=='real_gap':
            submit(image_frame(11).model_copy(update={
                'source_time_ns':image_frame(10).source_time_ns+151_000_000}))
        elif tail=='duplicate':submit(image_frame(10))
        elif tail=='reordered':submit(image_frame(9))
        elif tail=='capacity':
            for i in range(11,31):
                submit(image_frame(i).model_copy(update={
                    'source_time_ns':image_frame(10).source_time_ns+(i-10)*1000}))
        elif tail=='overflow':
            for i in range(11,25):submit(image_frame(i))
        assert len(worker.pending)<=worker.CATCHUP_CAPACITY
        assert (abs(worker.pending[-1][0].source_time_ns-worker.pending[0][0].source_time_ns)
                <=worker.CATCHUP_MAX_SPAN_NS)   # 2026-12-02: bounded by capacity (thinned) and span, not 150 ms age
        finish.set()
        wait_for(lambda:not worker.busy and not worker.pending)
        if tail=='ordered':
            assert roi.active is not None and worker.dropped==0
            assert [f.frame_id for f in seen]==[image_frame(i).frame_id for i in range(11)]
            assert [f.source_time_ns for f in seen]==[image_frame(i).source_time_ns for i in range(11)]
            assert not worker.catching_up
            # Steady tracking resumes the one-frame admission policy.
            gate,held_entered=threading.Event(),threading.Event()
            held=threading.Thread(target=lambda:worker.call(
                lambda:(held_entered.set(),gate.wait(2)),timeout_s=3))
            try:
                held.start();assert held_entered.wait(1)
                for i in range(11,15):submit(image_frame(i))
                assert len(worker.pending)==1 and worker.dropped==3
            finally:gate.set();held.join(1)
        elif tail in ('overflow','capacity'):
            # 2026-12-02: an overflow thins the interior (seed-adjacent and newest images kept): the lock survives.
            assert roi.active is not None, roi.terminal
            assert not worker.catching_up and worker.catchup_overflows==1 and worker.catchup_skipped==0
            ids=[f.frame_id for f in seen]
            assert ids==sorted(set(ids)) and ids[:2]==[image_frame(0).frame_id,image_frame(1).frame_id]
        else:
            assert roi.active is None and roi.pending is None and roi.acquiring is None
            assert roi.terminal is not None
            assert not worker.catching_up
            assert worker.catchup_overflows==0   # a real source gap / duplicate / reorder is judged by the tracker
    finally:
        finish.set();worker.close()
    assert worker.error is None and all(p.closed for p in images)


def test_real_gap_over_150ms_still_ends_seeded_lock(adapter):
    roi,*_=adapter
    roi.explicit_modes=True
    worker=RoiWorker(roi)
    try:
        roi.enqueue(command(roi,'roi').as_message());worker.wake()
        wait_for(lambda:roi.processing_mode=='roi')
        roi.enqueue(VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True).as_message())
        worker.wake();wait_for(lambda:roi.cache_enabled)
        worker.submit(image_frame(0),Pixels(),0)
        wait_for(lambda:len(roi.cache._frames)==1)
        roi.enqueue(seed(image_frame(0)).as_message())
        worker.submit(image_frame(1),Pixels(),1)
        wait_for(lambda:roi.active is not None)
        worker.submit(image_frame(2).model_copy(update={
            'source_time_ns':image_frame(1).source_time_ns+151_000_000}),Pixels(),2)
        wait_for(lambda:roi.active is None)
        assert roi.terminal['reason']=='source frame gap'
        assert not worker.catching_up and worker.catchup_overflows==0
    finally:worker.close()


def test_catchup_backlog_within_capacity_is_tracked_fully_in_order(adapter):
    """Bench 2026-11-30 (candidate69 camera ROI): seed + replay took 172-253 ms, the 150 ms catch-up age bound dropped
    the oldest 1-6 queued frames and the lease was cancelled although the tracker was tracking. Since 2026-12-02 the
    catch-up queue is bounded by CATCHUP_CAPACITY images only (no age drop): an eleven-frame backlog is tracked
    completely, in order, nothing skipped."""
    roi,*_=adapter
    roi.explicit_modes=True
    entered,finish=threading.Event(),threading.Event()
    original=roi.process
    seen=[]
    def blocked(frame,*args,**kwargs):
        if roi.pending is not None:
            entered.set()
            assert finish.wait(2)
        seen.append(frame)
        return original(frame,*args,**kwargs)
    roi.process=blocked
    worker=RoiWorker(roi)
    images=[]
    def submit(frame):
        image=Pixels();images.append(image);worker.submit(frame,image,frame.frame_id)
    try:
        roi.enqueue(command(roi,'roi').as_message());worker.wake()
        wait_for(lambda:roi.processing_mode=='roi')
        roi.enqueue(VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True).as_message())
        worker.wake();wait_for(lambda:roi.cache_enabled)
        submit(image_frame(0));wait_for(lambda:len(roi.cache._frames)==1)
        roi.enqueue(seed(image_frame(0)).as_message());submit(image_frame(1))
        assert entered.wait(1)
        # Eleven 60 Hz frames (~167 ms) arrive while the seed/catch-up is blocked: they all fit.
        for i in range(2,13):submit(image_frame(i))
        assert not worker.catchup_overflow and worker.catchup_skipped==0 and worker.dropped==0
        assert [f.frame_id for f,*_ in worker.pending]==[image_frame(i).frame_id for i in range(2,13)]
        finish.set()
        wait_for(lambda:not worker.busy and not worker.pending)
        assert roi.active is not None, roi.terminal
        assert worker.catchup_overflows==0 and worker.catchup_skipped==0
        assert not worker.catching_up and not worker.catchup_overflow
        # Tracked in source order; the post-seed sampler (_next_frame_locked) steps at most 75 ms (half the gap budget).
        ids=[f.frame_id for f in seen]
        assert ids[:2]==[image_frame(0).frame_id,image_frame(1).frame_id] and ids[-1]==image_frame(12).frame_id
        assert ids==sorted(ids)
        times=[f.source_time_ns for f in seen[1:]]
        assert max(b-a for a,b in zip(times,times[1:]))<=75_000_000
    finally:
        finish.set();worker.close()
    assert worker.error is None and all(p.closed for p in images)


def test_catchup_overflow_thins_the_interior_and_keeps_the_lock(adapter):
    """Bench 2026-12-01: 8 of 19 starts ended 'source frame gap' after 2 frames -- the seed took 189-401 ms, the queue
    dropped its OLDEST images and the first step after the seed spanned the dropped block (> 150 ms). Now an overflow
    thins the interior: the image right after the seed and the newest stay, no step is wider than two frames, and the
    lock survives a 24-frame (~400 ms) backlog."""
    roi,*_=adapter
    roi.explicit_modes=True
    entered,finish=threading.Event(),threading.Event()
    original=roi.process
    seen=[]
    def blocked(frame,*args,**kwargs):
        if roi.pending is not None:
            entered.set()
            assert finish.wait(2)
        seen.append(frame)
        return original(frame,*args,**kwargs)
    roi.process=blocked
    worker=RoiWorker(roi)
    images=[]
    def submit(frame):
        image=Pixels();images.append(image);worker.submit(frame,image,frame.frame_id)
    try:
        roi.enqueue(command(roi,'roi').as_message());worker.wake()
        wait_for(lambda:roi.processing_mode=='roi')
        roi.enqueue(VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True).as_message())
        worker.wake();wait_for(lambda:roi.cache_enabled)
        submit(image_frame(0));wait_for(lambda:len(roi.cache._frames)==1)
        roi.enqueue(seed(image_frame(0)).as_message());submit(image_frame(1))
        assert entered.wait(1)
        for i in range(2,26):submit(image_frame(i))       # 24 frames while the seed is blocked
        kept=[f.frame_id for f,*_ in worker.pending]
        ids=lambda *r:[image_frame(i).frame_id for i in r]
        assert len(kept)==worker.CATCHUP_CAPACITY==16 and worker.catchup_skipped==8 and worker.dropped==8
        assert kept[0]==ids(2)[0] and kept[-1]==ids(25)[0] and kept==sorted(kept)   # head after the seed + newest kept
        steps=[b-a for a,b in zip([ids(1)[0]]+kept,kept)]
        assert max(steps)<=2, steps                                                   # never wider than two frames
        finish.set()
        wait_for(lambda:not worker.busy and not worker.pending)
        assert roi.active is not None, roi.terminal
        assert worker.catchup_overflows==1 and worker.catchup_skipped==0
        seen_ids=[f.frame_id for f in seen]
        assert seen_ids[:2]==ids(0,1) and seen_ids[-1]==ids(25)[0] and seen_ids==sorted(seen_ids)
        assert set(seen_ids[2:])<=set(kept)                    # only thinned survivors are tracked, in order
        times=[f.source_time_ns for f in seen[1:]]
        assert max(b-a for a,b in zip(times,times[1:]))<=75_000_000
    finally:
        finish.set();worker.close()
    assert worker.error is None and all(p.closed for p in images)


def test_catchup_backlog_beyond_the_span_cap_still_ends_by_the_gap_gate(adapter):
    """A 3 s backlog is past CATCHUP_MAX_SPAN_NS: even 16 images cannot bridge it, the head is dropped and the lock is lost by the tracker's own gap gate (not cancelled by the queue)."""
    roi,*_=adapter
    roi.explicit_modes=True
    entered,finish=threading.Event(),threading.Event()
    original=roi.process
    def blocked(frame,*args,**kwargs):
        if roi.pending is not None:
            entered.set()
            assert finish.wait(2)
        return original(frame,*args,**kwargs)
    roi.process=blocked
    worker=RoiWorker(roi)
    try:
        roi.enqueue(command(roi,'roi').as_message());worker.wake()
        wait_for(lambda:roi.processing_mode=='roi')
        roi.enqueue(VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True).as_message())
        worker.wake();wait_for(lambda:roi.cache_enabled)
        worker.submit(image_frame(0),Pixels(),0);wait_for(lambda:len(roi.cache._frames)==1)
        roi.enqueue(seed(image_frame(0)).as_message());worker.submit(image_frame(1),Pixels(),1)
        assert entered.wait(1)
        for i in range(2,182):worker.submit(image_frame(i),Pixels(),i)  # ~3 s: the head is dropped, > 150 ms past frame 1
        finish.set()
        wait_for(lambda:not worker.busy and not worker.pending)
        assert roi.active is None and roi.terminal['reason']=='source frame gap'
        assert worker.catchup_overflows==1
    finally:
        finish.set();worker.close()
    assert worker.error is None
