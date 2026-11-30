"""Opt-in resident native owner; no physical/control command interfaces.

RPC owns its REP socket. Metadata callbacks serialize publication with source
reset under metadata_lock; display-only work never publishes YOLO again.
Native handover is serialized separately from admission/async-result fencing.
"""
from collections import OrderedDict
import threading
import time
import json
import re

from common.runtime_ipc import OwnerCommand,loopback_endpoint
from jetson.deepstream.runtime_session import ResidentPerceptionSession
from jetson.deepstream.metadata_adapter import MissedFrameCounter
from common.runtime_return import ReturnRouteUpdate
from common.uplink_rtp import uplink_receiver_head


def resident_source_description(camera_source,*,width,height,port,camera_enabled=True,sim_repeat_headers=False,sim_decoded_queue_buffers=4,newest_frame=False,uplink_feedback_host=None):
    if (width,height)!=(1280,720):
        raise ValueError('resident source contract requires 1280x720')
    if not 1<=port<=65535:raise ValueError('invalid RTP port')
    if type(camera_enabled) is not bool:raise ValueError('camera_enabled must be boolean')
    if type(sim_repeat_headers) is not bool:raise ValueError('sim_repeat_headers must be boolean')
    if type(newest_frame) is not bool:raise ValueError('newest_frame must be boolean')
    if camera_enabled:
        if not camera_source or '! mux.sink_0' not in camera_source:raise ValueError('camera source link missing')
        camera=camera_source.replace('name=source_queue','name=camera_queue').replace('! mux.sink_0','').strip()
        camera=re.sub(r'queue name=camera_queue\b[^!]*',
            'queue name=camera_queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ',camera,count=1)
    if type(sim_decoded_queue_buffers) is not int or not 1<=sim_decoded_queue_buffers<=4:
        raise ValueError('sim_decoded_queue_buffers must be an integer in1..4')
    if newest_frame and sim_decoded_queue_buffers!=1:
        raise ValueError('newest_frame requires one decoded slot')
    def normalize(name):
        # r156's shared transform returned zero pixels for textured input at
        # the same PTS after a source switch. Keep each fixed-profile input's
        # GPU context and allocation pool alive independently of selection.
        return (
            f'nvvideoconvert name={name} compute-hw=1 disable-passthrough=true '
            + ('output-buffers=8 ' if newest_frame else '') + '! '
            f'capsfilter name={name}_caps caps="video/x-raw(memory:NVMM),format=NV12,width=1280,height=720" ')
    shared=(
        'input-selector name=source_selector sync-streams=true sync-mode=clock '
        'cache-buffers=false drop-backwards=true ! mux.sink_0 ')
    # Request the host's unprivileged rmem_max explicitly. Linux doubles this
    # SO_RCVBUF request for skb accounting (425984 here versus the inherited
    # 212992 default), retaining an initial IDR burst during cold negotiation.
    # This is a bounded socket reserve, not playout delay or a sysctl change.
    sim=('bin.( name=sim_ingest ' + uplink_receiver_head(port, native_counters=True,
                                                    socket_buffer_bytes=212992,feedback_host=uplink_feedback_host) +
        # The decoder discards parameter sets carried by pre-IDR delta AUs.
        # Let the native parser repeat its cached SPS/PPS at the next IDR;
        # neither frame timestamps nor RTP identity are changed.
        'h264parse name=sim_parse ' + ('config-interval=-1 ' if sim_repeat_headers else '') +
        # disable-dpb: output each frame as decoded. Both PC encoders send no B-frames; the laptop's VA
        # High-profile stream signals max_dec_frame_buffering=2, which otherwise held two frames
        # (decoder 34 -> 7.5 ms p50; laptop-host frame age +30 ms vs desktop, 2026-11-25).
        '! nvv4l2decoder name=decoder enable-max-performance=1 disable-dpb=1 '
        # Decoder allocation reserve is distinct from the depth-one pending
        # decoded handoff. The playout pacer can hold one executing raw frame.
        'num-extra-surfaces=4 ! '
        + 'queue name=sim_queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream '
        + '! ' + normalize('sim_normalize') + ') ! source_selector.sink_1 ')
    if camera_enabled:
        return shared + f'bin.( name=camera_ingest {camera} ! ' + normalize('camera_normalize') + ') ! source_selector.sink_0 ' + sim
    # Camera-off measurement builds still need an inactive Standby stream: the
    # resident readiness receipt and H.264 return proof are frame-driven.  This
    # internal black source is not an operator-selectable source and never has a
    # session/token, so it cannot publish a perception frame or substitute for
    # SIM identity.  Five fps is sufficient for liveness without resembling a
    # camera workload.
    idle=(
        'bin.( name=idle_ingest videotestsrc name=idle_black is-live=true do-timestamp=true pattern=black ! '
        'video/x-raw,format=I420,width=1280,height=720,framerate=5/1 ! '
        'nvvideoconvert name=idle_normalize compute-hw=1 disable-passthrough=true ! video/x-raw(memory:NVMM),format=NV12 ! '
        'queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ) '
        '! source_selector.sink_0 ')
    return shared + idle + sim



# --- SIM input self-recovery (bench 2026-11-25) -------------------------------------------------------------
# An input branch that errored or wedged cannot be restarted inside the live pipeline (setting a linked bin NULL
# can deadlock it), so recovery has always been a perception restart -- by hand, three times on 2026-11-25 after
# the SIM renderer restarted or moved to another PC. When a SIM selection is refused while H.264 access units are
# still being parsed (a renderer IS streaming) but nothing decodes, perception now restarts itself through its
# orderly shutdown (systemd Restart=on-failure), at most once per SELF_RESTART_MIN_S.
SELF_RESTART_GUARD = '/dev/shm/idcs-perception-self-restart'
SELF_RESTART_MIN_S = 600.0
restart_reason = None  # read by pipeline.run after teardown: a non-zero exit makes systemd restart perception


def sim_wedged(native, now_ns):
    """A renderer is streaming (parsed AUs within 1 s) but the SIM input decodes nothing (> 2 s) or is quarantined."""
    stages = getattr(native, 'input_stages', {}) or {}
    parsed = (stages.get('sim_parsed') or {}).get('last_ns')
    if parsed is None or not 0 <= now_ns - parsed <= 1_000_000_000:
        return False
    if (getattr(native, 'input_faults', {}) or {}).get('sim'):
        return True
    decoded = (getattr(native, 'seen', {}) or {}).get('sim')
    return decoded is None or now_ns - decoded > 2_000_000_000


def request_self_restart(reason, *, wall=None, kill=None, guard=SELF_RESTART_GUARD):
    """Orderly self-restart of perception (SIGTERM to itself), rate-limited by a /dev/shm guard."""
    import os, signal, threading, time as _time
    global restart_reason
    now = _time.time() if wall is None else wall
    if kill is None and os.environ.get('PYTEST_CURRENT_TEST'):
        # Never SIGTERM a test runner or touch the real guard (2026-11-30: a camera-quarantine test killed the suite).
        return False
    try:
        last = float(open(guard).read().strip())
    except (OSError, ValueError):
        last = 0.0
    if now - last < SELF_RESTART_MIN_S:
        print('[deepstream.ingest] %s; self-restart already used within %.0f s' % (reason, SELF_RESTART_MIN_S),
              flush=True)
        return False
    try:
        with open(guard, 'w') as f:
            f.write(str(now))
    except OSError:
        pass
    restart_reason = reason
    print('[deepstream.ingest] ' + reason + ' -> perception restarts itself', flush=True)
    send = kill or (lambda: os.kill(os.getpid(), signal.SIGTERM))
    threading.Timer(0.5, send).start()  # after the refusal reply has gone out
    return True

class ResidentIngestOwner:
    def __init__(self,native,stats,*,selector=None,clock=time.monotonic_ns,return_routes=None,available_sources=('camera','sim'),real_capable=False):
        self.real_capable=real_capable
        self.native,self.stats,self.selector,self.clock=native,stats,selector,clock
        from common.video_health import VideoBufferTrace
        if stats.video_trace is None:stats.video_trace=VideoBufferTrace()
        self.metadata_lock=threading.RLock()
        self.tickets=OrderedDict()
        self.session=ResidentPerceptionSession(self.prepare,self.apply,real_capable=real_capable)
        self.stop_event=threading.Event()
        self.thread=None
        self.error=None
        self.bound=threading.Event()
        self.return_routes=return_routes
        self.available_sources=frozenset(available_sources)
        self.branches=None

    def prepare(self,selection,token):
        if selection.source not in ('none','camera','sim'):raise ValueError('source unavailable')
        if selection.source=='camera' and 'camera' not in self.available_sources:
            raise ValueError('camera source unavailable: resident camera branch is disabled')
        if selection.source!='none' and getattr(self.native,'input_faults',{}).get(selection.source):
            if (selection.source=='sim' and sim_wedged(self.native,getattr(self.native,'clock',time.monotonic_ns)())
                    and request_self_restart('SIM input quarantined while a renderer streams')):
                raise ValueError('input branch quarantined: sim; perception restarting to recover it (retry in ~15 s)')
            if selection.source=='camera':
                # Bench 2026-11-30: after an electrical event the camera branch stayed quarantined and every Enable
                # was refused until perception was restarted by hand. The same rate-limited self-restart as SIM.
                fault=str(self.native.input_faults.get('camera'))[:120]
                if request_self_restart('camera input quarantined ('+fault+')'):
                    raise ValueError('input branch quarantined: camera; perception restarting to recover it (retry in ~15 s)')
            raise ValueError('input branch quarantined: '+selection.source)
        roi=self.stats.roi_pipeline
        if selection.processing=='roi' and (roi is None or not roi.roi.capable):
            raise ValueError('resident ROI unavailable')
        # Preparation never requires an already-active renderer. Its commit
        # precedes ours; actual destination progression is checked at handover.
        return selection

    def apply(self,selection,token):
        pacer=getattr(self.stats,'sim_playout',None)
        if pacer is not None:pacer.restart()
        previous=self.session.token
        old_selection=self.session.selection
        retire=(previous is None or previous.source_session!=token.source_session
            or old_selection.processing!=selection.processing)
        command_id=self.session.prepared[0].request_id
        def reset(_token):
            # Native reset has retired old tracker callbacks before taking this
            # lock. Do not hold it across a native reset/GPU-worker wait.
            from jetson.deepstream.split_trace import metadata_scope
            with metadata_scope(self, 'source_reset'):
                if retire:
                    if self.stats.roi_pipeline is not None:
                        source=selection.source if selection.source!='none' else 'camera'
                        self.stats.roi_pipeline.rebind_source(source,token.source_session,
                            selection.processing,command_id=command_id)
                    if self.selector is not None:
                        source=selection.source if selection.source!='none' else 'camera'
                        self.selector.reset_source(source,processing_mode=selection.processing)
                    self.stats.missed_frames=MissedFrameCounter()
                    self.stats.publication_filter.reset()
                    if self.stats.stitcher is not None:
                        self.stats.stitcher.reset_source_history()
                    self.stats.raw_detections.clear()
                    self.stats.detector_output_at_s.clear()
                elif self.stats.roi_pipeline is not None:
                    self.stats.roi_pipeline.mode_applied(command_id)
                self.stats.tracker_session=token.source_session
                self.stats.latest_source_frame=None
                self.tickets.clear()
        if selection.source=='none':
            reset(token)
            # A camera-off graph keeps a private black source selected in
            # Standby.  It advances the frame-driven liveness/return receipts,
            # but has no token and is never admitted or published.
            enter_standby=getattr(self.native,'enter_standby',None)
            if enter_standby is not None:enter_standby()
            else:
                enter_idle=getattr(self.native,'enter_idle',None)
                if enter_idle is None or not enter_idle():
                    with self.native.lock:self.native.current=None
            return
        deadline=time.monotonic()+1.
        primed=False
        try:
            if not self.native.ready(selection.source):
                prime=getattr(self.native,'prime_unbound',None)
                if prime is not None:primed=bool(prime(selection.source))
            while not self.native.ready(selection.source):
                if time.monotonic()>=deadline:
                    diagnostic=getattr(self.native,'input_diagnostics',None)
                    message='incoming resident source not progressing; '+str(
                        {} if diagnostic is None else diagnostic())
                    print('[deepstream.ingest] '+selection.source+' refused: '+message,flush=True)
                    if (selection.source=='sim' and sim_wedged(self.native,getattr(self.native,'clock',time.monotonic_ns)())
                            and request_self_restart('SIM input wedged (renderer streaming, nothing decoded)')):
                        raise TimeoutError('incoming resident source not progressing; SIM input wedged, '
                                           'perception restarting to recover it (retry in ~15 s)')
                    raise TimeoutError(message)
                if self.stop_event.wait(.005):raise RuntimeError('resident ingest stopping')
        except Exception:
            # A failed unbound prime has changed the native selector without
            # committing a logical source. The coordinator's subsequent
            # Standby can be a no-op, so restore passive video here, while
            # admission/publication are still inhibited by session.applying.
            if primed:self.native.enter_standby()
            raise
        # ROI frames bypass nvinfer and the tracker, so entering ROI on the same
        # source needs no tracker reset; leaving ROI (or any session change)
        # still resets before YOLO tracks resume.
        entering_roi=(previous is not None and previous.source_session==token.source_session
                      and selection.processing=='roi')
        self.native.switch(selection.source,token,on_reset=reset,reset_tracker=retire and not entering_roi)

    def stamp(self,pts_ns):
        if pts_ns is None:return None
        stamp=self.native.consume(pts_ns)
        if (stamp is None or self.session.applying or self.session.fault
                or stamp.token!=self.session.token):return None
        return stamp

    def admit(self,stamp,frame):
        if stamp.token!=self.session.token or stamp.source in getattr(self.native,'input_faults',{}):return False
        ticket=self.session.admit(stamp.source,frame_id=frame.frame_id,
            source_time_ns=frame.source_time_ns,source_clock_domain=frame.source_clock_domain,
            identity_verified=frame.source_identity_verified)
        if ticket is None:return False
        self.tickets[(frame.tracker_session,frame.frame_id)]=ticket
        while len(self.tickets)>512:self.tickets.popitem(last=False)
        return True

    def complete(self,snapshot):
        ticket=self.tickets.pop((snapshot.frame.tracker_session,snapshot.frame.frame_id),None)
        if ticket is not None and ticket.source in getattr(self.native,'input_faults',{}):return None
        return self.session.complete(ticket,snapshot)

    def video_diagnostics(self,request):
        """Explicit read-only request; never participates in readiness/leases."""
        if request!={'type':'ReturnVideoDiagnostics'}:
            raise ValueError('exact read-only video diagnostic request required')
        import os
        before=self.clock();stages=self.stats.video_trace.snapshot()
        diagnostic=getattr(self.native,'input_diagnostics',None)
        inputs=None if diagnostic is None else diagnostic()
        decode = None
        if getattr(self.stats, 'split_trace', False):
            from jetson.deepstream.split_trace import decode_snapshot
            decode = decode_snapshot(self.native.pipeline)
        after=self.clock()
        return dict(ok=True,type='ReturnVideoDiagnostics',pid=os.getpid(),
            clock='jetson-local monotonic_ns',snapshot_started_ns=before,
            snapshot_finished_ns=after,stages=stages,
            inputs=inputs, decode=decode,
            sim_playout=(None if getattr(self.stats,'sim_playout',None) is None
                         else self.stats.sim_playout.diagnostics()),
            scope='diagnostic only; no source identity, readiness, display or motion proof')

    def queue_diagnostics(self,request):
        """Small, explicitly requested native levels; no streaming callbacks."""
        if request!={'type':'ReturnQueueDiagnostics'}:raise ValueError('exact read-only queue diagnostic request required')
        pipeline=getattr(self.stats,'roi_pipeline',None)
        worker=None if pipeline is None else getattr(pipeline,'worker',None)
        roi=None if pipeline is None else pipeline.roi
        return dict(ok=True,type='ReturnQueueDiagnostics',monotonic_ns=self.clock(),
            inputs=self.native.input_diagnostics(),
            processing=None if roi is None else dict(mode=roi.processing_mode,counts=dict(roi.counts),
                worker_pending=None if worker is None else len(worker.pending),
                worker_capacity=None if worker is None else worker.capacity,
                worker_processed=None if worker is None else worker.processed,
                worker_dropped=None if worker is None else worker.dropped),
            scope='non-atomic read-only queue levels and cumulative counters; no readiness or motion authority')

    def start(self,endpoint):
        endpoint=loopback_endpoint(endpoint)
        def run():
            import zmq
            from common.zmq_keepalive import keepalive_context
            from common.stall_watch import StallWatch
            context=keepalive_context()
            socket=context.socket(zmq.REP)
            socket.setsockopt(zmq.LINGER,0)
            socket.setsockopt(zmq.MAXMSGSIZE,65536)
            # Status replies have 0.5 s and SIM permits 0.3 s: name what stalls this loop.
            watch=StallWatch('deepstream.ingest rpc')
            try:
                socket.bind(endpoint);self.bound.set()
                while not self.stop_event.is_set():
                    watch.tick('return routes')
                    if self.return_routes is not None:
                        try:self.return_routes.poll(self.clock())
                        except Exception:pass  # Read-only route fault remains in its status, not a camera fault.
                    watch.phase='poll'
                    if not socket.poll(20):continue
                    try:
                        payload=socket.recv()
                        message=json.loads(payload)
                        watch.phase='handle '+str(message.get('phase') or message.get('type'))
                        if message.get('type')=='ReturnVideoDiagnostics':
                            socket.send_json(self.video_diagnostics(message));continue
                        if message.get('type')=='ReturnQueueDiagnostics':
                            socket.send_json(self.queue_diagnostics(message));continue
                        if message.get('type')=='ReturnRouteUpdate':
                            if self.return_routes is None:raise ValueError('return registration is not configured')
                            reply=self.return_routes.update(ReturnRouteUpdate.model_validate_json(payload),now_ns=self.clock())
                            socket.send_json(reply);continue
                        command=OwnerCommand.model_validate_json(payload,context={'resident_hil':self.real_capable})
                        if self.native.fault:self.session.fault=self.native.fault
                        reply=self.session.handle(command,now_ns=self.clock())
                        reply=dict(reply,source_ready={source:self.native.ready(source)
                            for source in ('camera','sim')},native_resets=self.native.reset_count,
                            tracker_session=self.stats.roi.tracker_session,
                            processing_mode=self.stats.roi.processing_mode,
                            processing_revision=self.stats.roi.mode_revision,
                            return_frames=self.stats.return_frames,input_epoch_rejected=self.native.epoch_rejected,
                            video_counters=dict(metadata_frames=self.stats.frames,
                                encoded_buffers=self.stats.encoded_buffers),
                            return_route=None if self.return_routes is None else self.return_routes.status(),
                            input_branches=None if self.branches is None else self.branches.status())
                        selected=self.session.selection
                        if selected is not None and selected.source!='none':
                            failure=getattr(self.native,'input_faults',{}).get(selected.source)
                            if failure:reply['fault']='selected input quarantined: '+str(failure)
                    except Exception as exc:reply=dict(ok=False,owner='perception',error=str(exc))
                    socket.send_json(reply)
            except Exception as exc:
                self.error=str(exc);self.bound.set()
            finally:
                watch.close()
                socket.close(0);context.term()
        self.thread=threading.Thread(target=run,name='resident-ingest-rpc',daemon=True)
        self.thread.start()
        if not self.bound.wait(1) or self.error:raise RuntimeError(self.error or 'ingest RPC startup timeout')

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(2)
            if self.thread.is_alive():raise RuntimeError('resident ingest RPC did not retire')
        self.native.close()
