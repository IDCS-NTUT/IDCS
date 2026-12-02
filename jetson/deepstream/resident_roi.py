"""Resident processing switch with video-independent, bounded ROI work.

One permanent NVMM path/encoder. GPU copies isolate tracker input from OSD;
neither initialization nor tracking is awaited by a video callback. Completed
observations keep their actual source frame/timestamps, never the display frame.
"""
import threading
import time
import os
from collections import OrderedDict, deque
from concurrent.futures import Future

from common.perception import RoiStateV2
from common.visual_roi_seed import VisualRoiMode, VisualRoiSeed
from jetson.deepstream.roi_pipeline import RoiPipeline, roi_probe


class RoiWorker:
    """Single native owner, bounded pending images; no socket or GPIO access."""
    def __init__(self, roi, capacity=1):
        self.roi = roi
        self.pending = deque()
        self.controls = deque()
        self.results = deque(maxlen=4)
        self.condition = threading.Condition()
        self.capacity = capacity
        self.catching_up = False
        self.catchup_overflow = False
        self.catchup_high_water = self.catchup_overflows = 0
        self.catchup_skipped = 0  # oldest queued images dropped by the bound during the current catch-up
        self.stopping = False
        self.busy = False
        self.error = None
        self.verify_count = int(os.environ.get('IDCS_RESIDENT_VERIFY_INPUT','0'))
        self.verifier = None
        self.submitted = self.processed = self.dropped = 0
        self.coalesced=0
        self.tracking_lag_ms=deque(maxlen=600)
        self.tracking_native_ms=deque(maxlen=600)
        self.thread = threading.Thread(target=self.run, name='resident-roi', daemon=True)
        self.thread.start()

    def submit(self, frame, image, pts):
        with self.condition:
            if self.stopping:
                image.close()
                return
            # Gst still admits newest raw frames. These are independently
            # owned pixel clones for exact-frame acquisition, not transport.
            # Arm as soon as begin_frame accepts a seed, before native work
            # can block. Retain this mode until its ordered backlog drains.
            if self.roi.pending is not None or self.roi.acquiring is not None:
                self.catching_up = True
            self.pending.append((frame,image,pts,self.roi.generation))
            if self.catching_up:
                # Catch-up (2026-12-02, bench 12-01: 8 of 19 starts ended 'source frame gap' after 2 frames): a slow seed
                # (300-400 ms on textured scenes) queues more images than CATCHUP_CAPACITY. Dropping the OLDEST ones
                # made the first step after the seed span the whole dropped block (> max_gap_ns, 150 ms). Thin the
                # INTERIOR instead: the image right after the seed and the newest stay, every step stays <= two frames
                # wide. A backlog that fits is still tracked fully in order.
                while len(self.pending) > self.CATCHUP_CAPACITY:
                    self._thin_pending_locked()
                while (len(self.pending) > 1 and frame.source_time_ns-self.pending[0][0].source_time_ns
                        > self.CATCHUP_MAX_SPAN_NS):
                    # Even CATCHUP_CAPACITY images could not bridge this within the tracker's gap gate: head drop.
                    _, old, _, _ = self.pending.popleft()
                    old.close()
                    self.dropped += 1
                    self.catchup_overflow = True
                    self.catchup_skipped += 1
            else:
                while len(self.pending) > self.capacity:
                    _, old, _, _ = self.pending.popleft()
                    old.close()
                    self.dropped += 1
            if self.catching_up:
                self.catchup_high_water=max(self.catchup_high_water,len(self.pending))
            self.submitted += 1
            self.condition.notify()

    def _thin_pending_locked(self):
        """Catch-up overflow: remove the interior queued image whose removal opens the smallest gap.

        Never the first (it follows the seed image) nor the newest; ties go to the newest end so the images right after
        the seed stay dense. On evenly spaced frames this decimates the backlog, so no step is wider than two frames."""
        items=self.pending
        n=len(items)
        if n<3:
            _,old,_,_=items.popleft()
            old.close()
        else:
            i=min(range(1,n-1),key=lambda k:(items[k+1][0].source_time_ns-items[k-1][0].source_time_ns,-k))
            _,old,_,_=items[i]
            del items[i]
            old.close()
        self.dropped+=1
        self.catchup_overflow=True
        self.catchup_skipped+=1

    def wake(self):
        with self.condition: self.condition.notify()

    def call(self, action, *, timeout_s=.5):
        """Bounded control handover on the same native owner, not a new context.

        A timed-out queued action is cancelled. An already-running native call
        cannot be preempted; the caller must inhibit its runtime transaction.
        """
        if threading.current_thread() is self.thread:
            raise RuntimeError('ROI owner cannot wait on itself')
        future=self.post(action)
        try:return future.result(timeout=timeout_s)
        except TimeoutError:
            future.cancel()
            raise

    def post(self,action):
        """Nonblocking state update, still executed by the native owner."""
        future=Future()
        with self.condition:
            if self.stopping or self.error or not self.thread.is_alive():
                raise RuntimeError(self.error or 'ROI worker unavailable')
            if len(self.controls)>=8:raise RuntimeError('ROI control queue full')
            self.controls.append((action,future))
            self.condition.notify()
        return future

    def rebind(self, source, tracker_session, processing_mode, *, timeout_s=.5):
        def apply():
            with self.condition:
                pending=list(self.pending)
                self.pending.clear()
                self.results.clear()
                self.catching_up = self.catchup_overflow = False
                self.catchup_skipped = 0
            # Images are released by their owner, never the RPC thread.
            for _,image,_,_ in pending:image.close()
            self.roi.rebind_source(source,tracker_session,processing_mode)
        return self.call(apply,timeout_s=timeout_s)

    def latest(self):
        with self.condition:
            value = self.results[-1] if self.results else None
            self.results.clear()
            return value

    # Queued images are tracked in order while the backlog is within this: a
    # skipped image lets a fast target move twice as far between looks (ROI
    # bench, 2026-11-04: 100% acquired in order, 62% when the post-seed backlog
    # was sampled). An observation older than this is no use to the SIM
    # controller (controller.sim.max_capture_age_ms), so a longer backlog is
    # still sampled down.
    LAG_BOUND_NS = 150_000_000
    CATCHUP_CAPACITY = 16  # hard allocation bound; beyond it the interior is thinned (see submit)
    CATCHUP_MAX_SPAN_NS = 2_000_000_000  # a longer backlog cannot be bridged by CATCHUP_CAPACITY images within max_gap_ns

    def _finish_catchup(self):
        """Leave catch-up once its ordered backlog drains; never reseed.

        A bound overflow (more than CATCHUP_CAPACITY queued images: the interior
        is thinned, the image after the seed and the newest stay) no longer ends
        the lease. The skipped step is judged like any other frame by the tracker's own gates: the
        native source-gap gate (max_gap_ns) loses the lock on a real gap, the
        acquisition/tracking gates on a target that moved too far. Bench
        2026-11-30 (candidate69, camera): 6 of 11 starts were cancelled here
        after tracking cleanly through catch-up -- seed + replay took
        172-253 ms against the 150 ms bound since the ROI start does more work
        (box x1.5, min 6 points, CLAHE).
        """
        with self.condition:
            overflow=self.catchup_overflow
            skipped,self.catchup_skipped=self.catchup_skipped,0
            self.catchup_overflow=False
        if overflow:
            self.catchup_overflows+=1
            print(f"[deepstream.roi] catch-up bound: thinned {skipped} queued frame(s) (seed-adjacent and newest kept); "
                  f"tracker gap/quality gates decide (generation={self.roi.generation})",flush=True)
        with self.condition:
            if not self.roi.owns_selection or not self.pending:
                self.catching_up = self.catchup_overflow = False
                self.catchup_skipped = 0
                while len(self.pending)>self.capacity:
                    _,image,_,_=self.pending.popleft()
                    image.close()
                    self.dropped+=1


    def _next_frame_locked(self):
        """Bound tracking lag without skipping the exact selecting/seed image.

        Once seeded, track queued images in order; only a backlog longer than
        ``LAG_BOUND_NS`` is sampled down, each step within half the existing
        native gap budget. Never interpolate, retimestamp, or cross an
        identity/non-monotonic/real source-gap fault.
        Returns retired pixels for release outside the producer mutex.
        """
        item=self.pending.popleft() if self.pending else None
        retired=[]
        roi=self.roi
        lock=None if roi.session is None else roi.session.lock
        reference=None if lock is None else lock.frame
        if item is None or roi.active is None or reference is None:return item,retired
        def valid(frame,generation,previous):
            return (generation==roi.generation and frame.source_identity_verified is True
                and frame.tracker_session==reference.tracker_session
                and frame.source_clock_domain==reference.source_clock_domain
                and (frame.width,frame.height)==(reference.width,reference.height)
                and frame.frame_id>previous.frame_id
                and 0<frame.source_time_ns-previous.source_time_ns<=lock.gates.max_gap_ns)
        if not valid(item[0],item[3],reference):return item,retired
        newest=self.pending[-1][0] if self.pending else item[0]
        while self.pending and newest.source_time_ns-item[0].source_time_ns>self.LAG_BOUND_NS:
            candidate=self.pending[0]
            if (not valid(candidate[0],candidate[3],item[0])
                    or candidate[0].source_time_ns-reference.source_time_ns>lock.gates.max_gap_ns//2):break
            retired.append(item[1]);item=self.pending.popleft()
            self.dropped+=1;self.coalesced+=1
        return item,retired

    def run(self):
        roi = self.roi
        try:
            while True:
                with self.condition:
                    if not self.pending and not self.controls and not self.stopping:
                        self.condition.wait(.01)
                    if self.stopping: break
                    self.busy = True
                    control=self.controls.popleft() if self.controls else None
                    item,retired=self._next_frame_locked() if control is None else (None,[])
                for image in retired:image.close()
                if control is not None:
                    action,future=control
                    if future.set_running_or_notify_cancel():
                        try:future.set_result(action())
                        except Exception as exc:future.set_exception(exc)
                    with self.condition:self.busy=False
                    continue
                # Commands/expiry still progress with no source frames. Their
                # mutations and all VPI/cache lifetime stay on this thread.
                seed_frame=(item[0] if item is not None and item[3]==roi.generation
                    and item[0].tracker_session==roi.tracker_session else None)
                roi.begin_frame(allow_seed=seed_frame is not None,count_frame=False,
                    through_frame=seed_frame)
                roi.service()
                if item is not None:
                    frame,image,pts,generation = item
                    try:
                        if (generation!=roi.generation
                                or frame.tracker_session!=roi.tracker_session):
                            self.dropped+=1
                            continue
                        if self.verify_count > 0:
                            if self.verifier is None:
                                from jetson.visual_lock.live_surface import CudaInputVerifier
                                self.verifier=CudaInputVerifier(roi.build/'libidcs_visual_lock.so')
                            if self.verifier.check(image) is not True:
                                raise RuntimeError('resident CUDA clone differs from fresh EGL pixels')
                            self.verify_count-=1
                        roi.skipped_before=len(retired)
                        result = (roi.process(frame,None,decoded_pts_ns=pts,owned_image=image)
                                  if roi.processing_mode == 'roi' else None)
                        self._finish_catchup()
                        if roi.processing_mode == 'roi':
                            snapshot = roi.snapshot(frame,result)
                            completed = time.monotonic_ns()
                            if snapshot.selection is not None:
                                self.tracking_lag_ms.append((completed-frame.observed_time_ns)/1e6)
                                self.tracking_native_ms.append(result.processing_ms)
                            snapshot = snapshot.model_copy(update={
                                'frame':snapshot.frame.model_copy(update={'observed_time_ns':completed}),
                                'roi_state':RoiStateV2(capable=roi.capable,owns_selection=True,
                                    request_id=None if roi.active is None else roi.active.request_id)})
                            with self.condition:
                                self.results.append((roi.mode_revision,snapshot,result,completed))
                        self.processed += 1
                    finally:
                        if not any(cached is image for _,cached in roi.cache._frames):
                            image.close()
                if item is None:self._finish_catchup()
                with self.condition: self.busy = False
        except Exception as exc:
            self.error = str(exc)
            roi.fault('resident ROI worker: '+str(exc))
        finally:
            if self.verifier is not None:self.verifier.close()
            try: roi.close()
            except Exception as exc: self.error = 'ROI worker cleanup: '+str(exc)
            with self.condition:
                while self.pending:
                    _,image,_,_ = self.pending.popleft()
                    image.close()
                while self.controls:
                    _,future=self.controls.popleft()
                    if not future.done():future.set_exception(RuntimeError(self.error or 'ROI worker stopped'))
                self.busy = False

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify()
        # Never destroy EGL while a native call still owns it.
        self.thread.join()
        if self.error: raise RuntimeError(self.error)


class ResidentRoiPipeline(RoiPipeline):
    def attach(self,name,pad_name,callback,flags=None,data=None):
        # Unlike RoiPipeline's temporary selecting-window probes, these probes
        # live for the whole graph. Source generations fence pixels/results,
        # not callback installation; capturing generation zero here would
        # silently disable every metadata/route callback after the first reset.
        element=self.pipeline.get_by_name(name)
        if element is None:raise RuntimeError(f'ROI pipeline element missing: {name}')
        pad=element.get_static_pad(pad_name)
        def resident(*args):
            if self.stopping:return self.gst.PadProbeReturn.OK
            return callback(*args)
        probe=pad.add_probe(flags or self.gst.PadProbeType.BUFFER,resident,data)
        self.probes[name,pad_name,callback.__name__]=(pad,probe)

    def __init__(self, *args, yolo_latest=False, control_before_display=False, newest_frame=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.yolo_latest = yolo_latest
        self.control_before_display=control_before_display
        self.newest_frame=newest_frame
        self.roi.prepare_on_select = newest_frame
        self.roi.managed_window = False
        self.roi.explicit_modes = True
        self.owner = self.pipeline.get_by_name('roi_owner')
        if self.owner is None: raise RuntimeError('resident ROI queue missing')
        self.queue_policy('yolo')
        self.metadata_pad.remove_probe(self.metadata_id)
        self.active = True
        from jetson.visual_lock.live_surface import NVMMClonePool
        try:self.pool=NVMMClonePool(self.roi.borrower) if self.roi.capable else None
        except Exception as exc:
            self.pool=None
            self.roi.fault('resident native pool unavailable: '+str(exc))
        self.worker = RoiWorker(self.roi,capacity=1)
        self.desired_mode = 'yolo'
        self.pending_mode = None
        self.completed = None
        self.last_draw = None
        self.last_revision = 0
        self.coordinated=False
        self.mode_forwarder=None
        self.display_frames=OrderedDict()
        # YOLO control metadata has an ordered native owner immediately after
        # NvDCF, before display. Do not serialize Python publication on NvDCF's
        # native output worker. ROI retains its ordered RGBA/native owner.
        if self.control_before_display:
            self.attach('control_owner','src',self.control_probe,data=self.metadata_data)
        self.attach('osd','sink',self.metadata_probe,data=self.metadata_data)
        self.attach('mux','src',self.route)
        self.attach('primary','sink',self.gpu_entry,data='primary')
        if self.pipeline.get_by_name('tracker') is not None:
            self.attach('tracker','sink',self.gpu_entry,data='tracker')
        self.attach('encoder','sink',self.encoder_input)
        self.attach('return_wire','src',self.return_rtp,
                    self.gst.PadProbeType.BUFFER | self.gst.PadProbeType.BUFFER_LIST)

    def sync_identity(self):
        # Fixed probes, cheap disabled branch. Never relink or remove an owner
        # while the video is running. History is still per selecting lease.
        wanted = (self.roi.cache_enabled
            and (not getattr(self.roi,'prepare_on_select',False)
                 or getattr(self.roi,'selection_resources_ready',False)))
        if wanted != self.identity_live:
            from jetson.visual_lock.return_identity import ReturnRtpMapper
            with self.frames_lock:
                self.identity_live = wanted
                self.identity_generation += 1
                self.identity_frames.clear()
                self.mapper = ReturnRtpMapper()

    def queue_policy(self, processing_mode):
        """Every live raw handoff keeps only the latest admitted frame.

        Exact ROI clones have a separate bounded acquisition/catch-up window
        on their native owner. Steady admission is newest; overload ends the
        lock rather than extending its source-time budget.
        """
        self.owner.set_property('max-size-buffers',1)
        self.owner.set_property('leaky',2)

    def _gpu_entry_impl(self,pad,info,data):
        if getattr(self,'metadata_data',None) is not None:
            buffer=info.get_buffer()
            resident=getattr(self.metadata_data[1],'resident_ingest',None)
            if (buffer is not None and resident is not None
                    and not getattr(resident.native,'entry_fenced',False)
                    and not resident.native.gpu_input_current(buffer)):
                self.roi.counts['retired_gpu_inputs']+=1
                return self.gst.PadProbeReturn.DROP
        result = super()._gpu_entry_impl(pad,info,data)
        name = data if isinstance(data,str) else pad.get_parent_element().get_name()
        if result != self.gst.PadProbeReturn.DROP and name == 'primary':
            buffer = info.get_buffer()
            if buffer is not None:
                from jetson.deepstream.metadata_adapter import clear_primary_input_objects
                removed = clear_primary_input_objects(self.pyds,buffer)
                if removed:
                    self.roi.counts['primary_input_frames_with_objects'] += 1
                    self.roi.counts['primary_input_objects_removed'] += removed
        return result

    def lifecycle(self):
        if not hasattr(self,'worker'): return
        if (self.pending_mode is not None
                and self.roi.mode_result.get('mode_command_id')==self.pending_mode):
            self.desired_mode=self.roi.processing_mode
            self.pending_mode=None
        if self.roi.mode_revision != self.last_revision:
            self.last_revision = self.roi.mode_revision
            self.completed = self.last_draw = None
        self.sync_identity()
        self.metadata_data[1].roi_idle_state = RoiStateV2(capable=self.roi.capable,
            owns_selection=self.roi.processing_mode=='roi')
        self.roi.probe_status = self.probe_state()

    def receive(self, message):
        if message.get('type') == 'visual_roi_mode_v1':
            command = VisualRoiMode.from_mapping(message)
            if getattr(self,'coordinated',False):
                forwarder=self.mode_forwarder
                if forwarder is None or not forwarder.submit(command):
                    self.mode_failed(command,dict(ok=False,message='processing coordinator unavailable or busy'))
                # Preparing must not route video or change native processing.
                return
            # Route away from inference immediately on entry, but do not reopen
            # YOLO until the worker acknowledges leaving ROI after native work.
            if (command.tracker_session == self.roi.tracker_session
                    and command.expected_revision == self.roi.mode_revision
                    and (command.mode=='yolo' or self.roi.capable)):
                self.desired_mode = command.mode
                self.pending_mode = command.command_id
            self.roi.enqueue(message)
        else:
            if message.get('type') == 'visual_roi_seed_v1':
                request = VisualRoiSeed.from_mapping(message)
                from jetson.visual_lock.return_identity import SourceIdentity
                key=SourceIdentity(request.tracker_session,request.frame_id,
                                   request.source_time_ns,request.source_clock_domain)
                with self.frames_lock: ready=key in self.identity_frames
                if not ready or not self.identity_live:
                    self.roi._notify(request,False,'exact displayed frame absent; wait for ROI ready')
                    return
            self.roi.enqueue(message)
        self.worker.wake()

    def configure_coordinator(self,endpoint=None):
        if getattr(self,'mode_forwarder',None) is not None:
            raise RuntimeError('mode coordinator already configured')
        self.coordinated=True
        self.mode_forwarder=None
        if endpoint is not None:
            from jetson.runtime_mode_channel import RuntimeModeForwarder
            self.mode_forwarder=RuntimeModeForwarder(endpoint,self.mode_failed)
            self.mode_forwarder.start()

    def mode_failed(self,command,reply):
        if reply.get('ok') is True:return  # Actual commit owns the success receipt.
        def record():
            if (self.roi.tracker_session==command.tracker_session
                    and self.roi.mode_result.get('mode_command_id')!=command.command_id):
                self.roi.mode_result=dict(mode_command_id=command.command_id,mode_accepted=False,
                    mode_reason=reply.get('message','processing transition failed'))
        self.worker.post(record)

    @roi_probe
    def route(self, _pad, info, _data):
        buffer = info.get_buffer()
        if buffer is None: return self.gst.PadProbeReturn.OK
        skipped = self.desired_mode=='roi' or self.roi.processing_mode=='roi'
        pts = int(buffer.pts)
        with self.frames_lock:
            self.frames[pts]=(None,skipped)
            # Bound the route ledger if inference/control stops completely.
            while len(self.frames)>512:
                self.frames.pop(next(iter(self.frames)))
                self.roi.counts['yolo_route_retired'] += 1
        self.roi.yolo_skipped = skipped
        if self.selector is not None and self.selector_paused != skipped:
            self.selector.pause_for_roi() if skipped else self.selector.resume_from_roi()
            self.selector_paused = skipped
        if skipped:
            if not (getattr(self.stage_clock, "native", False) is True):
                self.stage_clock.record_infer_input(time.monotonic(),pts_ns=pts)
            self.roi.counts['yolo_skipped'] += 1
            if self.owner.get_static_pad('sink').chain(buffer) != self.gst.FlowReturn.OK:
                self.fault('resident ROI video bypass failed')
            return self.gst.PadProbeReturn.DROP
        self.roi.counts['yolo_frames'] += 1
        return self.gst.PadProbeReturn.OK

    def retire_route(self, pts, route_entry):
        with self.frames_lock:
            if self.frames.get(pts) is route_entry:
                self.frames.pop(pts,None)

    def control_probe(self, pad, info, data):
        from jetson.deepstream.pipeline import _metadata_probe
        buffer=info.get_buffer()
        if buffer is None:return self.gst.PadProbeReturn.OK
        pts=int(buffer.pts)
        with self.frames_lock:route_entry=self.frames.get(pts)
        if route_entry is None or route_entry[1]:return self.gst.PadProbeReturn.OK
        try:
            return _metadata_probe(pad,info,data,control_before_display=True)
        except Exception as exc:
            self.fault('resident control metadata: '+str(exc))
            return self.gst.PadProbeReturn.OK
        finally:self.retire_route(pts,route_entry)

    def cache_yolo_display(self, key, snapshot, *, infer_stage_ms, tracker_stage_ms,
                           shadow, stable_ids):
        # Immutable V2 values only: no borrowed pyds metadata or pixel refs.
        # Source reset holds metadata_lock before clearing this bounded map.
        with self.frames_lock:
            self.display_frames[key]=(snapshot,infer_stage_ms,tracker_stage_ms,
                                      tuple(shadow),dict(stable_ids))
            while len(self.display_frames)>512:self.display_frames.popitem(last=False)

    def draw_yolo(self, buffer, data):
        from jetson.deepstream.pipeline import _iterate_meta, _decorate_osd_metadata
        gst,stats,_,_,gpu_osd,_,labels=data
        if buffer is None:return gst.PadProbeReturn.OK
        batch=self.pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
        if batch is None:return gst.PadProbeReturn.OK
        for meta in _iterate_meta(self.pyds,batch.frame_meta_list,self.pyds.NvDsFrameMeta.cast):
            # Require both exact mux-buffer PTS and native mux frame number;
            # a delayed old frame cannot draw a new source's reused PTS.
            with self.frames_lock:
                value=self.display_frames.pop((int(buffer.pts),int(meta.frame_num)),None)
            if value is None:continue
            snapshot,infer_ms,tracker_ms,shadow,stable_ids=value
            # Source identity/observed_time stay those published at tracker.
            with self.frames_lock:
                if snapshot.frame.tracker_session==self.roi.tracker_session:
                    self.record_frame(meta,snapshot.frame)
            if not gpu_osd:continue
            objects=list(_iterate_meta(self.pyds,meta.obj_meta_list,self.pyds.NvDsObjectMeta.cast))
            target=None if snapshot.selection is None else snapshot.selection.track_id
            assessment=next((a for a in snapshot.assessments if a.track_id==target),None)
            _decorate_osd_metadata(self.pyds,batch,meta,objects,target_track_id=target,
                class_labels=labels,target_assessment=assessment,assessments=snapshot.assessments,
                frame_id=snapshot.frame.frame_id,infer_stage_ms=infer_ms,tracker_stage_ms=tracker_ms,
                pipeline_fps=stats.current_pipeline_fps(),shadow_boxes=shadow,
                stable_id=lambda identity:stable_ids.get(identity,identity),
                accepted_tracks=snapshot.tracks if stats.tracking_enabled else None)
        return gst.PadProbeReturn.OK

    def metadata_probe(self, pad, info, data):
        from jetson.deepstream.pipeline import _metadata_probe
        buffer = info.get_buffer()
        pts = None if buffer is None else int(buffer.pts)
        with self.frames_lock:
            route_entry=self.frames.get(pts)
            self.metadata_skipped=False if route_entry is None else route_entry[1]
        # YOLO already published on tracker.src, even when its display output
        # is subsequently superseded. Never consume its stamp/ticket twice.
        if self.control_before_display and not self.metadata_skipped:
            try:return self.draw_yolo(buffer,data)
            except Exception as exc:
                self.fault('resident display metadata: '+str(exc))
                return self.gst.PadProbeReturn.OK
        try:
            return _metadata_probe(pad,info,data)
        except Exception as exc:
            self.fault('resident metadata: '+str(exc))
            return self.gst.PadProbeReturn.OK
        finally:
            self.retire_route(pts,route_entry)

    def process_frame(self, frame, buffer, pts):
        if self.stopping:return None
        if (frame is not None and frame.tracker_session==self.roi.tracker_session
                and self.pool is not None and self.roi.processing_mode=='roi'
                and (self.roi.cache_enabled or self.roi.owns_selection)):
            # Independent NVMM copy, before nvdsosd modifies the video surface.
            # A descriptor/ref alone would alias reused/OSD-mutated pixels.
            image=self.pool.acquire(buffer)
            if image is not None:self.worker.submit(frame,image,pts)
            else:self.roi.counts['pool_exhaustion_drops']+=1
        value=self.worker.latest()
        self.completed = value if value is not None and value[0]==self.roi.mode_revision else None
        if self.completed is not None: self.last_draw=self.completed
        if self.last_draw is not None and (self.last_draw[0]!=self.roi.mode_revision
                or time.monotonic_ns()-self.last_draw[3] > 150_000_000):
            self.last_draw=None
        return None if self.last_draw is None else self.last_draw[2]

    def publication(self):
        return (None if self.completed is None or self.completed[0]!=self.roi.mode_revision
                else self.completed[1])

    def rebind_source(self,source,tracker_session,processing_mode,*,timeout_s=.5,command_id=None):
        """Caller holds the native source barrier; video remains resident."""
        self.worker.rebind(source,tracker_session,processing_mode,timeout_s=timeout_s)
        self.queue_policy(processing_mode)
        if command_id is not None:
            self.mode_applied(command_id,timeout_s=timeout_s)
        from jetson.visual_lock.return_identity import ReturnRtpMapper
        with self.frames_lock:
            self.frames.clear()
            self.display_frames.clear()
            self.identity_frames.clear()
            self.identity_generation+=1
            self.mapper=ReturnRtpMapper()
        self.completed=self.last_draw=self.pending_mode=None
        self.last_revision=self.roi.mode_revision
        self.desired_mode=processing_mode

    def mode_applied(self,command_id,*,timeout_s=.5):
        def record():
            self.roi.mode_result=dict(mode_command_id=command_id,mode_accepted=True,
                mode_reason='processing mode applied')
        self.worker.call(record,timeout_s=timeout_s)

    def probe_state(self):
        value=super().probe_state()
        if hasattr(self,'worker'):
            value.update(resident=True,newest_frame=getattr(self,'newest_frame',False),
                roi_worker_capacity=self.worker.capacity,roi_worker_pending=len(self.worker.pending),
                roi_worker_catchup_capacity=self.worker.CATCHUP_CAPACITY,
                roi_worker_catching_up=self.worker.catching_up,
                roi_worker_catchup_high_water=self.worker.catchup_high_water,
                roi_worker_catchup_overflows=self.worker.catchup_overflows,
                roi_worker_processed=self.worker.processed,roi_worker_dropped=self.worker.dropped,
                roi_worker_coalesced=self.worker.coalesced,
                roi_worker_error=self.worker.error)
            if self.worker.verifier is not None:
                value['roi_input_verification']=self.worker.verifier.report()
            for name,samples in (('roi_tracking_lag_ms',self.worker.tracking_lag_ms),
                                 ('roi_tracking_native_ms',self.worker.tracking_native_ms)):
                values=sorted(samples)
                value[name]=None if not values else dict(count=len(values),median=values[len(values)//2],
                    p95=values[min(len(values)-1,int(.95*len(values)))],maximum=values[-1])
        if getattr(self,'pool',None) is not None:value.update(roi_pool_images=len(self.pool.images),roi_pool_capacity=self.pool.capacity)
        return value

    def close(self):
        self.stopping=True
        errors=[]
        def cleanup(action):
            try:action()
            except Exception as exc:errors.append(str(exc))
        if getattr(self,'mode_forwarder',None) is not None:cleanup(self.mode_forwarder.close)
        # close() joins the native owner before reporting its error. A failed
        # tracker must not skip pool/socket/probe teardown during shutdown.
        if hasattr(self,'worker'):cleanup(self.worker.close)
        if getattr(self,'pool',None) is not None:cleanup(self.pool.close)
        cleanup(lambda:self.glib.source_remove(self.timer))
        for sock in (self.pull,self.pub):
            if sock is not None:cleanup(lambda sock=sock:sock.close(0))
        cleanup(self.context.term)
        for name,pad,_ in list(self.probes):cleanup(lambda name=name,pad=pad:self.detach(name,pad))
        self.active=self.identity_live=False
        if errors:raise RuntimeError('resident ROI cleanup: '+'; '.join(errors))
