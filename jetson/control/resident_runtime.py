"""Persistent software controller owner for camera/SIM V2; local isolated IPC.

Real tokens require the explicit default-off resident_hil capability. This
controller never grants physical permission. Normal physical panel state is
required; no built-in armed publisher or synthetic observation generator.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import json
import os
import time
import zmq
from common.zmq_keepalive import keepalive_context
from common.config import resolve_config_paths
from common.cadence import advance_deadline
from common.live_config import runtime_bundle,resident_settings
from common.control import ControlConfig,LaserMountConfig
from common.runtime_ipc import OwnerCommand,loopback_endpoint,tcp_endpoint
from common.runtime_state import MotionPose,RuntimePerception
from common.schemas import manual_control_state_from_json
from common.shutdown import install_signal_handlers
from jetson.control.resident import ResidentController,ResidentControlProfile
from jetson.control.clock_poller import ClockPoller
from jetson.control.clock_watchdog import ClockWatchdogConfig


class SoftwareControllerOwner:
    def __init__(self,control,laser_mount=None,*,config_digest=None,real_capable=False,control_sim=None):
        self.real_capable=real_capable
        self.control,self.laser_mount=control,laser_mount
        # SIM sessions map pixels with the SIM renderer's camera, camera sessions with the real one (2026-11-29).
        self.control_sim=control_sim or control
        self.config_digest=config_digest
        self.session=None
        self.prepared=None
        self.receipts=OrderedDict()
        self.inhibited=True
        self.counts=Counter()
        self.last_reason=None
        self._panel_snapshot=None

    def panel(self,panel,*,now_ns):
        if self.session is None or self.inhibited:return False
        self.session.panel(panel,now_ns=now_ns)
        self._panel_snapshot=(self.session.token,now_ns,panel.control_cmd_valid,panel.control_cmd_enabled)
        return True

    def config_safety(self):
        session=self.session;sample=self._panel_snapshot
        panel=None
        if sample is not None and session is not None and sample[0]==session.token:
            panel=dict(received_ns=sample[1],valid=sample[2],enabled=sample[3])
        return dict(token=None if session is None else session.token.model_dump(),panel=panel)

    def handle(self,command:OwnerCommand,*,now_ns):
        if command.token is not None and command.token.backend=='real' and not self.real_capable:
            raise ValueError('real controller capability is OFF')
        if command.phase=='permit':raise ValueError('only bridge accepts motion permits')
        key=(command.request_id,command.phase)
        if key in self.receipts:
            body,result=self.receipts[key]
            if body!=command:raise ValueError('request ID/body mismatch')
            return result
        if command.phase=='prepare':
            if self.prepared is not None and self.prepared[0].request_id!=command.request_id:
                raise ValueError('another preparation pending')
            if command.token.backend!=command.selection.backend:raise ValueError('selection/backend mismatch')
            profile=ResidentControlProfile(**(command.profile or {}))
            if command.selection.source=='camera' and profile.source_clock!='jetson_monotonic':
                raise ValueError('camera needs sensor-local timing')
            if command.selection.source=='sim' and profile.source_clock!='pc_monotonic':
                raise ValueError('SIM needs explicit PC clock mapping')
            session=ResidentController(command.token,
                self.control_sim if command.selection.source=='sim' else self.control,profile,
                active=command.selection.execution=='active',laser_mount=self.laser_mount,
                config_digest=self.config_digest)
            self.prepared=(command,session)
        elif command.phase=='commit':
            if self.prepared is None or self.prepared[0].request_id!=command.request_id or self.prepared[0].token!=command.token:
                raise ValueError('matching preparation required')
            self.session=self.prepared[1];self.prepared=None;self.inhibited=False
            self._panel_snapshot=None
        elif command.phase in ('stop','abort'):
            self.inhibited=True
            self._panel_snapshot=None
            if command.phase=='abort' and self.prepared is not None and self.prepared[0].request_id==command.request_id:
                self.prepared=None
            if self.session:self.session.core.reset()
        sample=None if self.session is None else self.session.last_telemetry
        result=dict(ok=True,owner='controller',pid=os.getpid(),phase=command.phase,request_id=command.request_id,
            token=None if self.session is None else self.session.token.model_dump(),inhibited=self.inhibited,
            prepared=None if self.prepared is None else self.prepared[0].token.model_dump(),real_capable=self.real_capable,
            counts=dict(self.counts),last_reason=self.last_reason,
            config_safety=self.config_safety(),
            telemetry_sample_ns=None if sample is None else sample.observation.created_monotonic_ns)
        if self.real_capable and self.session is not None and self.session.token.backend=='real':
            result.update(hil_ready=self.session.hil_ready,fault=self.session.hil_fault)
        if command.phase!='status':
            self.receipts[key]=(command,result)
            while len(self.receipts)>128:self.receipts.popitem(last=False)
        return result


PANEL_MAIN='inproc://resident-controller-panel'


def panel_relay(context,panel_endpoint,hil_endpoint,stop,*,main_endpoint=PANEL_MAIN,clock=time.monotonic_ns,ready=None):
    """Own the Pi panel ingress in a dedicated thread (bench 2026-11-23).

    The controller's main loop also handles transition commands; while it was busy the physical panel
    samples were neither stamped nor forwarded, and the bridge revoked HIL on a stale panel during the
    enable. Here every Pi message is stamped on arrival and its typed HIL sample published at once on a
    dedicated channel (never shared with motion intents, never dropped behind them); the raw message
    goes on to the main loop, which still decodes it for manual control and inhibits on malformed input.
    """
    from common.resident_hil import HilPanelSample
    ingress=context.socket(zmq.PULL);hil=context.socket(zmq.PUB);main=context.socket(zmq.PUSH)
    try:
        for sock in (ingress,hil,main):sock.setsockopt(zmq.LINGER,0)
        ingress.setsockopt(zmq.RCVHWM,64);hil.setsockopt(zmq.SNDHWM,64);main.setsockopt(zmq.SNDHWM,16)
        ingress.bind(panel_endpoint);hil.bind(hil_endpoint);main.connect(main_endpoint)
        if ready is not None:ready.set()
        while not stop.is_set():
            if not ingress.poll(10):continue
            payload=ingress.recv();now=clock()
            try:
                sample=manual_control_state_from_json(payload)
                if sample.source=='rpi.runtime_control' and sample.hil is not None:
                    physical=HilPanelSample.model_validate(dict(sample.hil,received_ns=now))
                    hil.send_string(physical.model_dump_json(),flags=zmq.NOBLOCK)
            except (ValueError,TypeError,zmq.Again):pass  # the main loop sees the same payload and inhibits
            try:main.send(payload,flags=zmq.NOBLOCK)
            except zmq.Again:pass
    finally:
        for sock in (ingress,hil,main):sock.close(0)


def sim_control_config(config):
    """ControlConfig whose pixel -> angle map is the SIM renderer's camera (sim.camera fov), not the real camera."""
    from common.camera import intrinsics_for_source
    return ControlConfig.from_raw_config(config,(1280,720),
        camera_intrinsics=intrinsics_for_source(config,(1280,720),sim=True))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/base')
    parser.add_argument('--config-extra',default='',
        help='comma-separated overlays, e.g. configs/bench/hil_session.yaml (tools/hil_session.py)')
    parser.add_argument('--commands',type=loopback_endpoint,default='tcp://127.0.0.1:25561')
    parser.add_argument('--snapshots',type=loopback_endpoint,default='tcp://127.0.0.1:25564')
    parser.add_argument('--intents',type=loopback_endpoint,default='tcp://127.0.0.1:25557')
    parser.add_argument('--pose',type=loopback_endpoint,default='tcp://127.0.0.1:25558')
    parser.add_argument('--imu',type=loopback_endpoint,default='tcp://127.0.0.1:25579',
        help='stage IMU samples from the motion owner (feedforward camera pose, camera source)')
    parser.add_argument('--render-pose',type=loopback_endpoint,default='tcp://127.0.0.1:5577',
        help="the bridge's SIM render pose stream (feedforward pose source 'stage', SIM sessions)")
    parser.add_argument('--panel',type=lambda value:tcp_endpoint(value,bind=True),default='tcp://127.0.0.1:25559',
        help='panel PUSH ingress; explicit trusted-LAN bind permits real Pi inputs, never creates synthetic authority')
    parser.add_argument('--hil-panel',type=loopback_endpoint,default='tcp://127.0.0.1:25556',
        help='typed physical panel samples to the motion owner (HIL-capable only; dedicated relay thread)')
    parser.add_argument('--telemetry-bind',type=lambda value:tcp_endpoint(value,bind=True),
        help='optional read-only epoch-scoped controller diagnostics publication')
    parser.add_argument('--record-bind',type=lambda value:tcp_endpoint(value,bind=True),
        help='optional read-only atomic controller/engagement recording publication')
    parser.add_argument('--source-clock',type=loopback_endpoint,
        help='PC clock responder; absent mapping holds SIM control, never assumes zero offset')
    parser.add_argument('--duration-s',type=float)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    if args.duration_s is not None and not 0<args.duration_s<=3600:parser.error('duration must be (0,3600]')
    paths=resolve_config_paths(args.config,args.config_extra);bundle=runtime_bundle(paths);config=bundle.mutable_copy()
    control=ControlConfig.from_raw_config(config,(1280,720));laser=LaserMountConfig.from_raw_config(config)
    control_sim=sim_control_config(config)
    from common.resident_hil import enabled,command_context
    hil_capable=enabled(config)
    from common import hil_timing;hil_timing.configure(config)
    if args.check:print(json.dumps(dict(real_capable=hil_capable,panel_required=True,device_access=False,
        panel=args.panel,telemetry=args.telemetry_bind,records=args.record_bind)));return 0
    stop=install_signal_handlers();context=keepalive_context();sockets=[]
    relay=None
    def socket(kind,endpoint,bind):
        sock=context.socket(kind);sock.setsockopt(zmq.LINGER,0)
        sock.setsockopt(zmq.SNDHWM,4);sock.setsockopt(zmq.RCVHWM,4)
        if kind==zmq.SUB:sock.setsockopt(zmq.SUBSCRIBE,b'')
        (sock.bind if bind else sock.connect)(endpoint);sockets.append(sock);return sock
    owner=SoftwareControllerOwner(control,laser,config_digest=bundle.digest,real_capable=hil_capable,
        control_sim=control_sim)
    settings=resident_settings('jetson.control.resident_runtime',paths,bundle)
    clock=None
    try:
        if args.source_clock:
            clock_config=(config.get('controller') or {}).get('clock') or {}
            if clock_config.get('basis')!='slew_limited_ntp':
                raise ValueError('SIM requires the documented slew-limited clock policy')
            clock=ClockPoller(args.source_clock,ClockWatchdogConfig(
                max_exchange_age_ns=150_000_000,
                configured_max_drift_ppm=float(clock_config['drift_ppm']),
                max_interval_width_ns=15_000_000,max_capture_age_ns=250_000_000,
                max_mapping_uncertainty_ns=20_000_000))
            clock.start()
        commands=socket(zmq.REP,args.commands,True);snapshots=socket(zmq.SUB,args.snapshots,False)
        pose=socket(zmq.SUB,args.pose,False)
        imu=socket(zmq.SUB,args.imu,False);imu.setsockopt(zmq.RCVHWM,64)
        render=socket(zmq.SUB,args.render_pose,False);render.setsockopt(zmq.RCVHWM,64)
        if hil_capable:
            import threading
            panel=socket(zmq.PULL,PANEL_MAIN,True)
            relay_ready=threading.Event()
            relay=threading.Thread(target=panel_relay,args=(context,args.panel,args.hil_panel,stop),
                kwargs=dict(ready=relay_ready),name='panel-relay',daemon=True)
            relay.start()
            if not relay_ready.wait(5):raise RuntimeError('panel relay did not start')
        else:panel=socket(zmq.PULL,args.panel,True)
        intents=socket(zmq.PUB,args.intents,True)
        telemetry=None if args.telemetry_bind is None else socket(zmq.PUB,args.telemetry_bind,True)
        if telemetry is not None:telemetry.setsockopt(zmq.CONFLATE,1)
        records=None if args.record_bind is None else socket(zmq.PUB,args.record_bind,True)
        if records is not None:records.setsockopt(zmq.SNDHWM,1000)
        from common.gc_watch import freeze_startup;freeze_startup('controller')
        deadline=None if args.duration_s is None else time.monotonic()+args.duration_s
        next_tick=time.monotonic_ns()
        # Event-driven: wake on any input or at the next 20 ms tick. A fixed 1 ms commands.poll spun the loop
        # ~1000x/s and cost most of the controller's ~30 % CPU on the 6-core Jetson (py-spy, bench 2026-11-24);
        # inputs are still handled the moment they arrive.
        poller=zmq.Poller()
        for sock in (commands,snapshots,pose,panel,imu,render):poller.register(sock,zmq.POLLIN)
        from common.gc_watch import maybe_full_collect
        while not stop.is_set() and (deadline is None or time.monotonic()<deadline):
            settings.tick(engaged=owner.session is not None and not owner.inhibited)
            maybe_full_collect(owner.session is None or owner.session.token.backend!='real')
            wait_ms=min(50,max(0,-(-(next_tick-time.monotonic_ns())//1_000_000)))
            events=dict(poller.poll(wait_ms))
            if commands in events:
                try:reply=owner.handle(OwnerCommand.model_validate_json(commands.recv(),context=command_context(hil_capable)),now_ns=time.monotonic_ns())
                except (ValueError,RuntimeError,TypeError) as exc:reply=dict(ok=False,error=str(exc))
                commands.send_json(reply)
            for sock,kind in ((snapshots,'frame'),(pose,'pose'),(panel,'panel'),(imu,'imu'),(render,'render')):
                for _ in range(32 if kind in ('imu','render') else 8):
                    try:payload=sock.recv(zmq.NOBLOCK)
                    except zmq.Again:break
                    now=time.monotonic_ns()
                    try:
                        if owner.session is None or owner.inhibited:continue
                        if kind=='frame':
                            observation=RuntimePerception.model_validate_json(payload)
                            accepted=(observation.token==owner.session.token and
                                owner.session.observe(observation.snapshot,now_ns=now))
                        elif kind=='pose':accepted=owner.session.pose(MotionPose.model_validate_json(payload),now_ns=now)
                        elif kind=='imu':accepted=owner.session.imu(json.loads(payload),now_ns=now)
                        elif kind=='render':accepted=owner.session.stage_pose(MotionPose.model_validate_json(payload),now_ns=now)
                        else:
                            panel_sample=manual_control_state_from_json(payload)
                            accepted=owner.panel(panel_sample,now_ns=now)
                        owner.counts[kind if accepted else 'rejected_'+kind]+=1
                    except (ValueError,TypeError):
                        owner.counts['invalid_'+kind]+=1
                        if kind=='panel':owner.inhibited=True
            now=time.monotonic_ns()
            if now>=next_tick:
                if owner.session is not None and not owner.inhibited:
                    bounds,reason=(None,'clock_unavailable') if clock is None else clock.bounds(now_ns=now)
                    command,_=owner.session.tick(now_ns=now,clock=bounds,
                        allow_pose_clock=clock is None,clock_reason=reason)
                    owner.counts['ticks']+=1
                    owner.last_reason=command.intent.reason
                    if (owner.session.token.backend!='real' or owner.session.hil_ready):
                        intents.send_string(command.model_dump_json(),flags=zmq.NOBLOCK)
                    if telemetry is not None or records is not None:
                        message=owner.session.last_telemetry.model_dump_json()
                        for publisher in (telemetry,records):
                            if publisher is not None:
                                try:publisher.send_string(message,flags=zmq.NOBLOCK)
                                except zmq.Again:owner.counts['telemetry_dropped']+=1
                next_tick=advance_deadline(next_tick,time.monotonic_ns(),20_000_000)
    finally:
        stop.set()  # also ends the panel relay thread, which closes its own sockets
        if relay is not None:relay.join(2)
        settings.close()
        if clock is not None:clock.close()
        for sock in sockets:sock.close(0)
        context.term()
    return 0


if __name__=='__main__':raise SystemExit(main())
