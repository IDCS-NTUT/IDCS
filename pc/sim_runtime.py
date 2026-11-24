"""One resident simulator/context/encoder, controlled through local RPC.

This candidate is opt-in and software-only. It does not start services, ingest
control intents, integrate a plant or generate an armed panel publisher.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import re
import threading
import time

import zmq
from common.zmq_keepalive import keepalive_context

from common.config import resolve_config_paths,resolve_active_video_profile
from common.cadence import advance_deadline
from common.live_config import runtime_bundle,resident_settings
from common.runtime_ipc import OwnerCommand,loopback_endpoint,tcp_endpoint,network_host
from common.runtime_state import MotionPose,RuntimePerception
from common.runtime_frame_tags import CapturedFrameTags
from common.shutdown import install_signal_handlers
from pc.clock_sync_service import ClockSyncResponder
from pc.resident_sim import POSE_DELAY_NS,ResidentSimRenderer
from pc.sim_camera import SimCamera
from pc.runtime_header_sender import RuntimeHeaderSender


def warm_renderer(camera,*,clock=time.perf_counter_ns):
    """Compile/upload lazy render resources before accepting source requests.

    This image is discarded: no RTP/header, source ID, pose or perception
    receipt is produced. First SIM commit still prepares/resets its own scene.
    """
    started=clock();ok,image=camera.next_frame();elapsed=clock()-started
    if not ok or image is None:raise RuntimeError('resident renderer warmup failed')
    return dict(unpublished_frames=1,render_ns=elapsed)


class PoseReceiver(threading.Thread):
    """Receives pose on its own thread so each message's receipt time is not
    delayed by render/encode; the main loop applies them in order."""
    def __init__(self,context,endpoint):
        super().__init__(name='pose-receiver',daemon=True)
        self.context,self.endpoint=context,endpoint
        self.received=deque(maxlen=256)  # (receipt monotonic ns, payload)
        self.stop=threading.Event()

    def run(self):
        sock=self.context.socket(zmq.SUB)
        try:
            sock.setsockopt(zmq.LINGER,0);sock.setsockopt(zmq.RCVHWM,64)
            sock.setsockopt(zmq.MAXMSGSIZE,1_048_576);sock.setsockopt(zmq.SUBSCRIBE,b'')
            sock.connect(self.endpoint)
            while not self.stop.is_set():
                if not sock.poll(100):continue
                while True:
                    try:payload=sock.recv(zmq.NOBLOCK)
                    except zmq.Again:break
                    self.received.append((time.monotonic_ns(),payload))
        finally:sock.close(0)

    def take(self):
        while True:
            try:yield self.received.popleft()
            except IndexError:return


CAPTURE_NAME=re.compile(r'[A-Za-z0-9_-]{1,80}')


def uplink_capture(writer,root,message):
    """Loopback command: on with a new name under root, or off. Never a control input."""
    try:
        if message.get('on'):
            name=str(message.get('name',''))
            if not CAPTURE_NAME.fullmatch(name):raise ValueError('capture name must match [A-Za-z0-9_-]{1,80}')
            return dict(type='SimUplinkCaptureReply',ok=True,**writer.start_capture(Path(root)/name))
        return dict(type='SimUplinkCaptureReply',ok=True,summary=writer.stop_capture())
    except (OSError,RuntimeError,ValueError) as exc:
        return dict(type='SimUplinkCaptureReply',ok=False,error=str(exc))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/base')
    parser.add_argument('--extra-config',default='configs/sim/v2_scene.yaml,configs/sim/renderer.yaml')
    parser.add_argument('--swarm-config',default='configs/sim/swarm.yaml')
    parser.add_argument('--fast-config',default='configs/sim/target_fast.yaml',
        help='overlay for the Fast target scene (the single drone, faster and on both axes)')
    parser.add_argument('--commands',type=loopback_endpoint,default='tcp://127.0.0.1:25562')
    parser.add_argument('--pose',type=tcp_endpoint,default='tcp://127.0.0.1:25558',help='read-only selected-backend pose')
    parser.add_argument('--pose-delay-ms',type=float,default=POSE_DELAY_NS/1e6,
        help='each frame shows and is stamped with the mount pose this long ago, interpolated between samples')
    parser.add_argument('--clock',type=loopback_endpoint,default='tcp://127.0.0.1:25563')
    parser.add_argument('--feedback',type=tcp_endpoint,help='read-only RuntimePerception for exact-frame Swarm scoring only')
    parser.add_argument('--scene-bind',type=lambda value:tcp_endpoint(value,bind=True),
        help='read-only scene/counters publication; no truth targets or control')
    parser.add_argument('--seed-truth-bind',type=loopback_endpoint,
        help='loopback-only target box per rendered frame, computed only while subscribed: '
             'the operator seed and live scoring of tools.roi_live_trial; never a tracker input')
    parser.add_argument('--capture-root',type=Path,default=Path.home()/'.local/share/idcs/uplink-capture',
        help='directory for SimUplinkCapture: a copy of the exact sent H.264 access units, for '
             'tools.roi_bench replay of a live lock (on only while a trial asks, size capped)')
    parser.add_argument('--headers',type=tcp_endpoint,required=True)
    parser.add_argument('--host',type=network_host,default='127.0.0.1')
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--duration-s',type=float)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    if args.duration_s is not None and not 0<args.duration_s<=3600:parser.error('duration must be (0,3600]')
    if not 1<=args.port<=65535:parser.error('invalid destination port')
    if not 0<=args.pose_delay_ms<=50:parser.error('pose delay must be 0..50 ms')
    paths=resolve_config_paths(args.config,args.extra_config)
    bundle=runtime_bundle(paths);config=bundle.mutable_copy()
    from common import hil_timing;hil_timing.configure(config)  # SIM HIL render delay (tuning)
    swarm=runtime_bundle([*paths,*resolve_config_paths(args.swarm_config)]).mutable_copy()
    fast=runtime_bundle([*paths,*resolve_config_paths(args.fast_config)]).mutable_copy()
    from common.resident_hil import enabled,command_context
    hil_capable=enabled(config)
    sim=config.get('sim') or {}
    if sim.get('use_jetson_cam_state') is not False:
        parser.error('software resident renderer requires explicit non-HIL configuration')
    if args.check:
        print(json.dumps(dict(real_capable=False,local_plant=False,resident_encoder=True,
            scenes=['single','fast','swarm'],private_control=True,pose=args.pose,pose_delay_ms=args.pose_delay_ms,video_host=args.host,headers=args.headers)))
        return 0
    # Keep GI/native writer import out of pure state-machine tests.
    from pc.video_writer import Gst,create_video_writer_with_auto_encoder
    Gst.init(None)
    video,_=resolve_active_video_profile(config)
    width,height,fps=int(video['width']),int(video['height']),int(video['fps'])
    camera=SimCamera(width,height,renderer_name=sim.get('renderer'),renderer_opts=sim.get('renderer_opts'),
        camera=sim.get('camera'),fps_hz=fps,scene=sim.get('scene'),threat_eval=config.get('threat_eval'))
    if sim.get('renderer')=='opengl' and getattr(camera._renderer,'_gl',None) is None:
        raise RuntimeError('configured OpenGL renderer is unavailable; CPU fallback is not qualified')
    owner=ResidentSimRenderer(camera,dict(single=sim.get('scene') or {},fast=fast['sim']['scene'],
        swarm=swarm['sim']['scene']),pose_delay_ns=int(round(args.pose_delay_ms*1e6)),real_capable=hil_capable)
    owner.startup_warmup=dict(warm_renderer(camera),gl_renderer=camera._renderer._gl.info.get('GL_RENDERER'))
    print('[resident-sim] unpublished render warmup '+json.dumps(owner.startup_warmup),flush=True)
    frame_tags=CapturedFrameTags()
    stop=install_signal_handlers();context=keepalive_context();sockets=[];writer=None;clock=None;header_sender=None;pose=None
    settings=resident_settings('pc.sim_runtime',paths,bundle)
    try:
        def socket(kind,endpoint,bind):
            sock=context.socket(kind);sock.setsockopt(zmq.LINGER,0)
            sock.setsockopt(zmq.SNDHWM,4);sock.setsockopt(zmq.RCVHWM,8)
            sock.setsockopt(zmq.MAXMSGSIZE,1_048_576)
            sock.setsockopt(zmq.SNDTIMEO,0)
            if kind==zmq.SUB:sock.setsockopt(zmq.SUBSCRIBE,b'')
            (sock.bind if bind else sock.connect)(endpoint);sockets.append(sock);return sock
        commands=socket(zmq.REP,args.commands,True)
        pose=PoseReceiver(context,args.pose);pose.start()
        feedback=None if args.feedback is None else socket(zmq.SUB,args.feedback,False)
        scene=None if args.scene_bind is None else socket(zmq.PUB,args.scene_bind,True)
        if scene is not None:scene.setsockopt(zmq.CONFLATE,1)
        seed_truth=None if args.seed_truth_bind is None else socket(zmq.XPUB,args.seed_truth_bind,True)
        seed_subscribers=0
        clock=ClockSyncResponder(args.clock);clock.start()
        writer,encoder_factory=create_video_writer_with_auto_encoder(w=width,h=height,fps=fps,
            br=int(video['bitrate_kbps']),host=args.host,port=args.port,verified_rtp_headers=True,
            continuous_clock=True,capture=True)
        # Warm the same encoder/context before serving readiness, then keep
        # both devices busy at 2 Hz while parked. Private frames are fenced
        # before any capture/RTP/header output and do not allocate source IDs.
        ok,image=camera.next_frame()
        if not ok or not writer.write_standby(image):
            raise RuntimeError('resident encoder warmup input failed')
        warm_deadline=time.monotonic()+6
        while writer.identity_report()['standby_frames']<1:
            report=writer.identity_report()
            if report['standby_error'] or time.monotonic()>warm_deadline:
                raise RuntimeError('resident encoder warmup failed: '+str(report))
            time.sleep(.005)
        owner.startup_warmup['encoder_factory']=encoder_factory
        next_standby=time.monotonic_ns()
        header_sender=RuntimeHeaderSender(writer,frame_tags,args.headers);header_sender.start()
        deadline=None if args.duration_s is None else time.monotonic()+args.duration_s
        next_frame=time.monotonic_ns()
        def serve(timeout_ms):
            # The coordinator's 100 ms motion permit is renewed only after every
            # owner's status reply. Answer between render and encode as well, so
            # a status request never waits for both (renderer status reached
            # 85 ms; a lapsed permit latches the bridge off, endurance01 9/41).
            if not commands.poll(timeout_ms):return
            try:
                payload=commands.recv()
                message=json.loads(payload)
                if not isinstance(message,dict):raise ValueError('renderer command must be an object')
                if message.get('type')=='SimScoreReset':reply=owner.clear_score(payload)
                elif message.get('type')=='SimUplinkCapture':reply=uplink_capture(writer,args.capture_root,message)
                else:reply=owner.handle(OwnerCommand.model_validate_json(payload,context=command_context(hil_capable)),now_ns=time.monotonic_ns())
            except (ValueError,RuntimeError,TypeError) as exc:reply=dict(ok=False,error=str(exc))
            commands.send_json(reply)
        def take_poses():
            for received,payload in pose.take():
                try:owner.pose(MotionPose.model_validate_json(payload),now_ns=time.monotonic_ns(),received_ns=received)
                except (ValueError,TypeError):pass
        while not stop.is_set() and (deadline is None or time.monotonic()<deadline):
            owner.header_sender_status=header_sender.status()
            owner.encoder_status=writer.identity_report()
            if owner.encoder_status['standby_error']:raise RuntimeError(owner.encoder_status['standby_error'])
            if owner.header_sender_status['error']:raise RuntimeError(owner.header_sender_status['error'])
            settings.tick(engaged=owner.selection is not None and owner.selection.source=='sim')
            serve(1)
            take_poses()
            now=time.monotonic_ns()
            if feedback is not None:
                for _ in range(8):
                    try:payload=feedback.recv(zmq.NOBLOCK)
                    except zmq.Again:break
                    try:owner.feedback(RuntimePerception.model_validate_json(payload),now_ns=now)
                    except (ValueError,TypeError):pass
            if now>=next_frame:
                take_poses()  # anything that arrived during feedback handling
                now=time.monotonic_ns()
                render_started=time.perf_counter_ns()
                frame=owner.frame(now_ns=now)
                render_elapsed=time.perf_counter_ns()-render_started
                if frame is not None:
                    owner.loop_timing['render_count']+=1
                    owner.loop_timing['last_render_ns']=render_elapsed
                    owner.loop_timing['max_render_ns']=max(owner.loop_timing['max_render_ns'],render_elapsed)
                    frame_id,source_ns,image=frame
                    frame_tags.remember(frame_id,source_ns,owner.token)
                    serve(0)
                    write_started=time.perf_counter_ns()
                    if not writer.write(image,frame_id=frame_id,source_time_ns=source_ns):
                        raise RuntimeError('resident encoder stopped')
                    write_elapsed=time.perf_counter_ns()-write_started
                    owner.loop_timing['last_write_ns']=write_elapsed
                    owner.loop_timing['max_write_ns']=max(owner.loop_timing['max_write_ns'],write_elapsed)
                    serve(0)
                    if seed_truth is not None:
                        # XPUB reports (un)subscriptions: no projection cost unless a trial listens.
                        while True:
                            try:event=seed_truth.recv(zmq.NOBLOCK)
                            except zmq.Again:break
                            if event[:1] in (b'\x00',b'\x01'):seed_subscribers+=1 if event[:1]==b'\x01' else -1
                        if seed_subscribers>0:
                            message=owner.seed_truth(frame_id,source_ns)
                            if message is not None:
                                try:seed_truth.send_json(message,flags=zmq.NOBLOCK)
                                except zmq.Again:pass
                    if scene is not None:
                        message=owner.scene_telemetry(frame_id,source_ns)
                        if message is not None:
                            try:scene.send_string(message.model_dump_json(),flags=zmq.NOBLOCK)
                            except zmq.Again:pass
                if (frame is None and (owner.render_inhibited or owner.selection is None
                        or owner.selection.source!='sim') and now>=next_standby):
                    ok,image=camera.next_frame()
                    if not ok or not writer.write_standby(image):
                        raise RuntimeError('resident standby warmup failed')
                    next_standby=time.monotonic_ns()+500_000_000
                next_frame=advance_deadline(next_frame,time.monotonic_ns(),int(1e9/fps))
    finally:
        errors=[]
        cleanups=[('headers',None if header_sender is None else header_sender.close),('settings',settings.close),
            ('writer',None if writer is None else writer.release),('clock',None if clock is None else clock.close)]
        def stop_pose():
            pose.stop.set();pose.join(2)
            if pose.is_alive():raise RuntimeError('pose receiver did not stop')
        if pose is not None:cleanups.append(('pose',stop_pose))
        cleanups.extend(('socket',lambda sock=sock:sock.close(0)) for sock in sockets)
        cleanups.append(('context',context.term))
        for name,close in cleanups:
            if close is None:continue
            try:close()
            except Exception as exc:errors.append(name+': '+str(exc))
        if errors:raise RuntimeError('resident renderer cleanup failed: '+'; '.join(errors))
    return 0


if __name__=='__main__':raise SystemExit(main())
