"""Latest decoded ownership, source fences and ROI gaps; no GPU/devices."""
from collections import OrderedDict,Counter
from pathlib import Path
from types import SimpleNamespace as NS
import threading
import uuid
import pytest
from common.uplink_rtp import uplink_receiver_head
from jetson.deepstream.pipeline import _pipeline_description
from jetson.deepstream.resident_ingest import resident_source_description
from jetson.deepstream.resident_roi import ResidentRoiPipeline,RoiWorker
from jetson.deepstream.source_switch import NativeSourceSwitch,NativeFrameStamp
from tests.test_seamless_roi import adapter,image_frame,seed,Pixels
from tests.test_resident_roi import command,wait_for


def description():
    return _pipeline_description(input_file=None,live_argus=True,rtp_input_port=5000,
        argus_sensor_id=0,argus_sensor_mode=2,argus_width=1280,argus_height=720,
        argus_fps=60,nvinfer_config=Path('fixture.txt'),paced=False,tracker='nvdcf',
        gpu_osd=True,return_h264=True,return_udp_host='127.0.0.1',return_udp_port=5002,
        return_h264_file=None,seamless_roi=True,resident_sources=True,
        resident_sim_decoded_queue_buffers=1,resident_newest_frame=True)


def test_only_yolo_waiting_slot_is_after_mux_before_inference_and_control_cannot_queue():
    text=description()
    pre=text.split('nvinfer name=primary')[0]
    decoded=pre.split('nvv4l2decoder name=decoder')[1]
    assert 'identity name=sim_queue' in decoded and 'identity name=camera_queue' in pre
    assert 'queue name=sim_queue' not in text and 'queue name=camera_queue' not in text
    assert 'queue name=control_owner' not in text and 'identity name=control_owner' in text
    slot='queue name=latest_infer max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream'
    assert text.index('nvstreammux name=mux')<text.index(slot)<text.index('nvinfer name=primary')
    assert 'queue name=roi_owner max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream' in text
    assert 'framerate=60/1' in text
    assert uplink_receiver_head(5000,native_counters=True,socket_buffer_bytes=212992) in text
    assert 'drop-on-latency=false' in text


def gpu_switch():
    frame=NS(buf_pts=77);s=NativeSourceSwitch.__new__(NativeSourceSwitch)
    s.pyds=NS(gst_buffer_get_nvds_batch_meta=lambda _:NS(frame_meta_list=NS(data=frame,next=None)),NvDsFrameMeta=NS(cast=lambda x:x))
    s.lock=threading.Lock();s.switching=False;s.current=('sim','epoch1');s.fault=None;s.input_faults={}
    s.pending=OrderedDict({77:NativeFrameStamp('sim','epoch1',77,1)})
    return s


@pytest.mark.parametrize('case', ['current','switching','new_epoch','unbound_old','unbound_fresh','input_fault'])
def test_queue_cannot_deliver_a_retired_frame_into_a_new_tracker_epoch(case):
    s=gpu_switch()
    if case=='switching':s.switching=True
    if case=='new_epoch':s.current=('sim','epoch2')
    if case=='unbound_old':s.current=None
    if case=='unbound_fresh':s.current=None;s.pending.clear()
    if case=='input_fault':s.input_faults={'sim':'decode failed'}
    assert s.gpu_input_current(object()) is (case in ('current','unbound_fresh'))
    assert s.fault is None


def test_epoch_rejection_happens_before_any_native_gpu_guard_count():
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline);p.newest_frame=True;p.gst=NS(PadProbeReturn=NS(DROP='drop'))
    p.metadata_data=(None,NS(resident_ingest=NS(native=NS(gpu_input_current=lambda buffer:False))))
    p.roi=NS(counts=Counter())
    assert p._gpu_entry_impl(None,NS(get_buffer=lambda:object()),'tracker')=='drop'
    assert p.roi.counts=={'retired_gpu_inputs':1}


@pytest.mark.parametrize('mode',['yolo','roi'])
def test_mode_switch_cannot_restore_two_frame_roi_fifo(mode):
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline);p.newest_frame=True;p.yolo_latest=False;calls=[]
    p.owner=NS(set_property=lambda k,v:calls.append((k,v)));p.queue_policy(mode)
    assert calls==[('max-size-buffers',1),('leaky',2)]


def test_roi_latest_slot_releases_all_superseded_images_without_retaining_history(adapter):
    roi,*_=adapter;entered=threading.Event();finish=threading.Event();original=roi.begin_frame
    def held(**kw):entered.set();assert finish.wait(2);return original(**kw)
    roi.begin_frame=held;worker=RoiWorker(roi,capacity=1);images=[Pixels() for _ in range(12)]
    try:
        assert entered.wait(1)
        for i,pixels in enumerate(images):worker.submit(image_frame(i),pixels,i)
        assert len(worker.pending)==1 and worker.pending[0][0]==image_frame(11)
        assert worker.dropped==11 and sum(x.closed for x in images)==11
    finally:finish.set();worker.close()
    assert all(x.closed for x in images)


def test_roi_exact_seed_and_uneven_real_frames_work_without_a_history_queue(adapter):
    roi,*_=adapter;roi.explicit_modes=True;worker=RoiWorker(roi,capacity=1)
    try:
        roi.enqueue(command(roi,'roi').as_message());worker.wake();wait_for(lambda:roi.processing_mode=='roi')
        from common.visual_roi_seed import VisualRoiSelect
        roi.enqueue(VisualRoiSelect(str(uuid.uuid4()),roi.tracker_session,True).as_message());worker.wake();wait_for(lambda:roi.cache_enabled)
        worker.submit(image_frame(0),Pixels(),100);wait_for(lambda:worker.processed>=1)
        roi.enqueue(seed(image_frame(0)).as_message())
        for count,index in enumerate([2,5,9],start=2):
            worker.submit(image_frame(index),Pixels(),100+index);wait_for(lambda:worker.processed>=count)
            value=worker.latest();assert value is not None
            assert value[1].frame.frame_id==image_frame(index).frame_id
        # Native acquisition needs its normal confirmation frames; do not
        # demand a target during its acquiring state.
        assert value[1].selection is not None
        # A real gap beyond150ms must terminate the lock, never be hidden by
        # interpolation or an automatic reseed from the latest mailbox.
        worker.submit(image_frame(20),Pixels(),120);wait_for(lambda:worker.processed>=5)
        assert not roi.owns_selection and roi.terminal is not None
        assert worker.latest()[1].selection is None
        assert worker.error is None
    finally:worker.close()
