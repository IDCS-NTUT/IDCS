"""Camera-only native handover canary; run under the scoped service guard.

One Argus camera plus a guaranteed synthetic NVMM source feed the same
NvDCF/encoder. Synthetic object metadata isolates handover from YOLO recall.
No controller, serial, GPIO, network control or actuation is instantiated.
The synthetic branch is NOT qualification of PC RTP identity/transport.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import threading
import time

from jetson.deepstream.source_switch import NativeSourceSwitch,NativeResetSender


def inject_canary_region(pyds,batch,frame,epoch):
    """A complete external detector registration, not just an OSD rectangle."""
    frame.bInferDone=False
    if epoch is None:return
    obj=pyds.nvds_acquire_obj_meta_from_pool(batch)
    if obj is None:raise RuntimeError('canary object pool exhausted')
    obj.object_id=(1<<64)-1;obj.class_id=int(epoch);obj.confidence=.99
    obj.unique_component_id=1;obj.obj_label='fixture'
    box=(600.,320.,80.,80.)
    obj.rect_params.left,obj.rect_params.top,obj.rect_params.width,obj.rect_params.height=box
    coords=obj.detector_bbox_info.org_bbox_coords
    coords.left,coords.top,coords.width,coords.height=box
    pyds.nvds_add_obj_meta_to_frame(frame,obj,None)
    frame.bInferDone=True


def run_native(*,camera=False,tracker_enabled=True,reset_enabled=True,inject_enabled=True,
               switch_count=4,phase_s=.6):
    import faulthandler
    deadline_s=max(15.,12+switch_count*phase_s)
    faulthandler.dump_traceback_later(deadline_s+5)
    import gi
    gi.require_version('Gst','1.0')
    from gi.repository import Gst,GLib
    import pyds
    Gst.init(None)
    tracker_config=Path('configs/deepstream/tracker_nvdcf.yml').resolve()
    tracking=(
        'nvtracker name=tracker ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so '
        f'll-config-file={tracker_config} tracker-width=960 tracker-height=544 tracking-id-reset-mode=1 ! '
        if tracker_enabled else 'identity name=tracker ! ')
    first_source=(
        'nvarguscamerasrc name=camera sensor-id=0 sensor-mode=4 ! '
        'video/x-raw(memory:NVMM),format=NV12,width=1280,height=720,framerate=60/1 ! '
        if camera else
        'videotestsrc name=camera is-live=true do-timestamp=true pattern=smpte ! '
        'video/x-raw,format=I420,width=1280,height=720,framerate=60/1 ! nvvideoconvert ! '
        'video/x-raw(memory:NVMM),format=NV12 ! ')
    description=(
        'input-selector name=source_selector sync-streams=true sync-mode=clock '
        'cache-buffers=false drop-backwards=true ! '
        'nvvideoconvert name=source_normalize disable-passthrough=true ! '
        'video/x-raw(memory:NVMM),format=NV12,width=1280,height=720 ! mux.sink_0 '
        'nvstreammux name=mux batch-size=1 width=1280 height=720 live-source=true batched-push-timeout=16666 ! '
        +tracking+
        'nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! '
        'nvv4l2h264enc name=encoder maxperf-enable=1 bitrate=2000000 iframeinterval=30 '
        'copy-timestamp=true num-B-Frames=0 num-Ref-Frames=1 ! '
        'h264parse name=output_parser ! video/x-h264,alignment=au ! fakesink name=sink sync=false async=false '
        +first_source+
        'queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! source_selector.sink_0 '
        'videotestsrc name=synthetic is-live=true do-timestamp=true pattern=ball ! '
        'video/x-raw,format=I420,width=1280,height=720,framerate=60/1 ! nvvideoconvert ! '
        'video/x-raw(memory:NVMM),format=NV12 ! '
        'queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! source_selector.sink_1')
    pipeline=Gst.parse_launch(description)
    print('native graph constructed',flush=True)
    switch=NativeSourceSwitch(pipeline,Gst,pyds,
        reset_sender=NativeResetSender() if reset_enabled else lambda element,source:True,
        completion_pad=pipeline.get_by_name('output_parser').get_static_pad('src'),
        batch_pad=pipeline.get_by_name('mux').get_static_pad('src'),
        fixed_sources=('camera',) if camera else ())
    trace=[];transitions=[];errors=[];counts=Counter();cancel=threading.Event()
    loop=GLib.MainLoop();tracker=pipeline.get_by_name('tracker');encoder=pipeline.get_by_name('encoder')
    original=(hash(tracker),hash(encoder),hash(pipeline))
    def metas(head,cast):
        item=head
        while item is not None:
            try:yield cast(item.data)
            except StopIteration:return
            try:item=item.next
            except StopIteration:return
    def inject_metadata(pad,info):
        try:
            batch=pyds.gst_buffer_get_nvds_batch_meta(hash(info.get_buffer()))
            for frame in metas(batch.frame_meta_list,pyds.NvDsFrameMeta.cast):
                with switch.lock:stamp=switch.pending.get(int(frame.buf_pts))
                inject_canary_region(pyds,batch,frame,None if stamp is None or not inject_enabled else stamp.token)
        except Exception as exc:errors.append('injection: '+str(exc))
        return Gst.PadProbeReturn.OK
    def observed(pad,info):
        try:
            batch=pyds.gst_buffer_get_nvds_batch_meta(hash(info.get_buffer()))
            for frame in metas(batch.frame_meta_list,pyds.NvDsFrameMeta.cast):
                stamp=switch.consume(int(frame.buf_pts))
                if stamp is None:continue
                classes=[int(obj.class_id) for obj in metas(frame.obj_meta_list,pyds.NvDsObjectMeta.cast)]
                counts['epoch_'+str(stamp.token)]+=1
                if classes:counts['objects_'+str(stamp.token)]+=1
                if reset_enabled and any(value!=int(stamp.token) for value in classes):
                    errors.append('old tracker class crossed source reset')
                trace.append(dict(epoch=stamp.token,source=stamp.source,pts_ns=stamp.pts_ns,
                    admitted_ns=stamp.admitted_ns,completed_ns=time.monotonic_ns(),classes=classes))
        except Exception as exc:errors.append('observation: '+str(exc))
        return Gst.PadProbeReturn.OK
    def encoded(pad,info):
        counts['encoded']+=1
        return Gst.PadProbeReturn.OK
    tracker.get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,inject_metadata)
    tracker.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,observed)
    encoder.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,encoded)
    def on_bus(bus,message):
        if message.type==Gst.MessageType.ERROR:
            error,debug=message.parse_error();errors.append(f'bus: {error}: {debug}');loop.quit()
        elif message.type==Gst.MessageType.EOS:loop.quit()
    bus=pipeline.get_bus();bus.add_signal_watch();bus.connect('message',on_bus)
    def work():
        try:
            print('waiting for source readiness',flush=True)
            deadline=time.monotonic()+8
            while not (all(switch.ready(source) for source in ('camera','sim')) and counts['encoded']>=10):
                if cancel.wait(.02):return
                if time.monotonic()>deadline:raise TimeoutError('camera/synthetic readiness timeout')
            for epoch in range(1,switch_count+1):
                source='camera' if epoch%2 else 'sim'
                if cancel.is_set():return
                print(f'switching epoch={epoch} source={source}',flush=True)
                started=time.monotonic_ns();switch.switch(source,epoch)
                print(f'committed epoch={epoch} source={source}',flush=True)
                transitions.append(dict(epoch=epoch,source=source,started_ns=started,committed_ns=time.monotonic_ns()))
                if cancel.wait(phase_s):return
        except Exception as exc:errors.append('switch: '+str(exc))
        finally:GLib.idle_add(lambda:(loop.quit(),False)[1])
    worker=threading.Thread(target=work,name='native-source-canary',daemon=True)
    def expired():
        errors.append('native canary deadline');cancel.set();loop.quit();return False
    timer=GLib.timeout_add(int(deadline_s*1000),expired)
    print('starting native graph',flush=True)
    pipeline.set_state(Gst.State.PLAYING)
    print('native graph state request returned',flush=True)
    worker.start()
    try:loop.run()
    finally:
        cancel.set();worker.join(timeout=1)
        pipeline.set_state(Gst.State.NULL)
        switch.close();bus.remove_signal_watch()
        if timer:GLib.source_remove(timer)
        faulthandler.cancel_dump_traceback_later()
    if worker.is_alive():errors.append('source owner did not exit')
    for epoch in range(1,switch_count+1):
        if counts['epoch_'+str(epoch)]<10:errors.append(f'epoch {epoch} did not progress')
        if inject_enabled and counts['objects_'+str(epoch)]<1:errors.append(f'epoch {epoch} lacked synthetic tracked metadata')
    if switch.reset_count!=switch_count:errors.append('not all native resets completed')
    if counts['encoded']<40:errors.append('shared encoder did not progress')
    if original!=(hash(tracker),hash(encoder),hash(pipeline)):errors.append('native owners replaced')
    return dict(passed=not errors,errors=errors,counts=dict(counts),transitions=transitions,trace=trace,
        admission=dict(admitted=switch.admitted,rejected=switch.rejected,resets=switch.reset_count,
            inflight=len(switch.inflight),pending_pts=sorted(switch.inflight)[:8],fault=switch.fault,
            encoded=switch.encoded,unmatched_completion=switch.unmatched_completion,
            last_encoded_pts=switch.last_encoded_pts,encoding_pts=sorted(switch.encoding)[:8],
            batch_keys=switch.batch_keys,encoded_keys=switch.encoded_keys),
        capture_reconfigure_blocked=switch.reconfigure_blocked,
        host=platform.node(),python=platform.python_version(),gstreamer=Gst.version_string(),
        fixture=dict(camera=camera,tracker=tracker_enabled,reset=reset_enabled,inject=inject_enabled),
        pipeline=description,tracker_sha256=hashlib.sha256(tracker_config.read_bytes()).hexdigest(),
        scope='Argus plus synthetic NVMM ingress, synthetic object metadata, shared NvDCF/encoder; no PC RTP qualification or motion')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--camera',action='store_true',help='use Argus; otherwise two synthetic inputs')
    parser.add_argument('--no-tracker',action='store_true',help='isolate transport from NvDCF')
    parser.add_argument('--no-reset',action='store_true',help='diagnostic only, not reset qualification')
    parser.add_argument('--no-injection',action='store_true',help='isolate GPU images from tracker metadata')
    parser.add_argument('--switch-count',type=int,default=4)
    parser.add_argument('--phase-s',type=float,default=.6)
    args=parser.parse_args(argv)
    if args.output.exists():parser.error('choose a new evidence file')
    if not 2<=args.switch_count<=100 or not .25<=args.phase_s<=2:
        parser.error('switch count must be [2,100], phase duration [.25,2] seconds')
    report=run_native(camera=args.camera,tracker_enabled=not args.no_tracker,
        reset_enabled=not args.no_reset,inject_enabled=not args.no_injection,
        switch_count=args.switch_count,phase_s=args.phase_s)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trace','pipeline')},indent=2))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
