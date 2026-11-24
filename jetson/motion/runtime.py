"""Persistent resident motion owner, software-only by default.

Physical composition requires the restart-tier resident_hil capability and a
separately granted bench session. Startup never starts serial or mints a grant.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
import time
import zmq
from common.cadence import advance_deadline
from common.runtime_ipc import OwnerCommand, loopback_endpoint,tcp_endpoint
from common.runtime_state import MotionIntent
from common.runtime_state import RuntimeClockMapping
from common.shutdown import install_signal_handlers
from common.stall_watch import StallWatch
from jetson.motion.backends import DisabledBackend, SimulatedBackend
from jetson.motion.bridge import ApplyReceipt,ResidentMotionBridge


class SoftwareMotionOwner:
    def __init__(self,simulated=SimulatedBackend):
        # simulated: factory for a fresh simulated mount (jetson.motion.plant).
        self.simulated=simulated
        self.source_clock=None
        self.real_capable=False
        self.bridge=ResidentMotionBridge()
        self.prepared=None
        self.receipts=OrderedDict()
        self.last_request=None
        self.inhibited=True
        self.permit_allowed=False
        self.permit_until_ns=None
        self.last_permit_ns=-1
        self.lapsed_ns=None  # when the last permit ran out without a renewal

    def poll(self, now_ns):
        if self.permit_until_ns is not None and now_ns>=self.permit_until_ns:
            self.lapsed_ns=self.permit_until_ns
            print('[motion] permit lapsed: no renewal %.0f ms after the last one'
                  %((now_ns-self.last_permit_ns)/1e6),flush=True)
            self.inhibited=True
            self.permit_allowed=False
            self.permit_until_ns=None
            self.bridge.stop(now_ns)

    def apply(self, command, *, now_ns):
        self.poll(now_ns)
        if self.inhibited:return ApplyReceipt(False,'coordinator inhibited')
        return self.bridge.apply(command,now_ns=now_ns)

    def handle(self, command: OwnerCommand, *, now_ns: int):
        if command.token is not None and command.token.backend=='real' and not self.real_capable:
            raise ValueError('resident HIL capability is OFF')
        self.poll(now_ns)
        key=(command.request_id,command.phase)
        if key in self.receipts:
            body,result=self.receipts[key]
            if body!=command:raise ValueError('request ID/body mismatch')
            return result
        if command.phase=='prepare':
            if self.prepared is not None and self.prepared.request_id!=command.request_id:
                raise ValueError('another preparation pending')
            if command.token.backend!=command.selection.backend:raise ValueError('selection/backend mismatch')
            self.prepared=command
        elif command.phase=='commit':
            if self.prepared is None or self.prepared.request_id!=command.request_id or self.prepared.token!=command.token:
                raise ValueError('matching preparation required')
            current=self.bridge.backend
            backend=(current if current.kind==command.token.backend else
                     self.simulated() if command.token.backend=='simulated' else DisabledBackend())
            execution=self.prepared.selection.execution
            self.bridge.switch(command.token,backend,now_ns=now_ns)
            self.prepared=None
            self.last_request=command.request_id
            # Commit binds state, but cannot start outputs. The coordinator
            # grants a short lease only after all required commit receipts.
            self.inhibited=True
            self.permit_allowed=execution=='active' and self.bridge.backend.kind!='disabled'
            self.permit_until_ns=None
            self.last_permit_ns=-1
            self.lapsed_ns=None
        elif command.phase=='permit':
            # Same refusal policy; the reason is named so a lapse can be diagnosed.
            reason=(('previous permit lapsed %.0f ms before this renewal'%((now_ns-self.lapsed_ns)/1e6)
                     if self.lapsed_ns is not None else 'permit not allowed for this selection')
                    if not self.permit_allowed else
                'permit token differs from the committed token' if command.token!=self.bridge.token else
                'permit issued in the future' if now_ns<command.issued_ns else
                'permit expired before arrival (age %.1f ms)'%((now_ns-command.issued_ns)/1e6)
                    if now_ns>=command.expires_ns else
                'permit not newer than the last one' if command.issued_ns<=self.last_permit_ns else None)
            if reason is not None:
                raise ValueError('stale, uncommitted or inhibited coordinator permit: '+reason)
            self.last_permit_ns=command.issued_ns
            self.permit_until_ns=command.expires_ns
            self.inhibited=False
        elif command.phase=='abort':
            self.inhibited=True
            self.permit_allowed=False
            self.permit_until_ns=None
            if self.prepared is not None and self.prepared.request_id==command.request_id:self.prepared=None
            self.bridge.stop(now_ns)
        elif command.phase=='stop':
            self.inhibited=True
            self.permit_allowed=False
            self.permit_until_ns=None
            self.bridge.stop(now_ns)
        result=dict(ok=True,owner='bridge',pid=os.getpid(),phase=command.phase,
            request_id=command.request_id,token=None if self.bridge.token is None else self.bridge.token.model_dump(),
            prepared=None if self.prepared is None else self.prepared.token.model_dump(),
            backend=self.bridge.backend.kind,fault=self.bridge.fault,last_request=self.last_request,
            real_capable=False,inhibited=self.inhibited,permit_until_ns=self.permit_until_ns,
            stopped=self.bridge.gate.stopped)
        if command.phase=='status' and self.source_clock is not None:
            result['source_clock']=self.source_clock.stats()
            bounds,reason=self.source_clock.bounds(now_ns=now_ns)
            result['source_clock_state']=dict(reason=reason,ready=bounds is not None)
        if command.phase!='status':
            self.receipts[key]=(command,result)
            while len(self.receipts)>128:self.receipts.popitem(last=False)
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commands',type=loopback_endpoint,default='tcp://127.0.0.1:25560')
    parser.add_argument('--intents',type=loopback_endpoint,default='tcp://127.0.0.1:25557')
    parser.add_argument('--pose',type=loopback_endpoint,default='tcp://127.0.0.1:25558')
    parser.add_argument('--pose-export',type=lambda value:tcp_endpoint(value,bind=True),
        help='optional read-only LAN pose PUB; command and intent endpoints stay private')
    parser.add_argument('--source-clock',type=loopback_endpoint,
        help='PC clock responder for software-only cross-clock pose mapping')
    # The PC renderer interpolates each frame between two pose samples, so its
    # render delay must exceed this period; 5 ms keeps that delay ~12 ms.
    parser.add_argument('--render-pose-export',type=lambda value:tcp_endpoint(value,bind=True),
        help='SIM renderer pose PUB: the pose stream, calculated from step reads in HIL (flagged modelled)')
    parser.add_argument('--pose-period-ms',type=float,default=5.,
        help='pose publication period (the controller still ticks at 50 Hz)')
    parser.add_argument('--hil-panel',type=loopback_endpoint,default='tcp://127.0.0.1:25556',
        help='typed physical panel samples from the controller relay (HIL-capable only)')
    parser.add_argument('--config',default='configs/base')
    parser.add_argument('--config-extra',default='',
        help='comma-separated overlays, e.g. configs/bench/hil_session.yaml (tools/hil_session.py)')
    parser.add_argument('--duration-s',type=float)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    if args.duration_s is not None and not 0<args.duration_s<=3600:parser.error('duration must be (0,3600]')
    if not 1<=args.pose_period_ms<=20:parser.error('pose period must be 1..20 ms')
    from common.config import resolve_config_paths
    from common.live_config import runtime_bundle,resident_settings
    paths=resolve_config_paths(args.config,args.config_extra);bundle=runtime_bundle(paths)
    from jetson.motion.plant import SimulatedMountConfig
    from common.resident_hil import enabled,command_context
    hil_capable=enabled(bundle.data)
    from common import hil_timing;hil_timing.configure(bundle.data)
    mount=SimulatedMountConfig.from_config(bundle.data)
    mount.build()  # an unqualified or missing fit refuses here, not at the first SIM switch
    if args.check:
        print(json.dumps(dict(real_capable=hil_capable,backend='disabled',device_access=False,
            simulated_mount=mount.plant,f6_quantization=mount.f6_quantization)));return 0
    stop=install_signal_handlers();context=zmq.Context();sockets=[]
    def socket(kind,endpoint,bind):
        sock=context.socket(kind);sock.setsockopt(zmq.LINGER,0)
        sock.setsockopt(zmq.RCVHWM,32);sock.setsockopt(zmq.SNDHWM,32)
        if kind==zmq.SUB:sock.setsockopt(zmq.SUBSCRIBE,b'')
        (sock.bind if bind else sock.connect)(endpoint);sockets.append(sock);return sock
    if hil_capable:
        from pathlib import Path
        from common.resident_hil import ConfiguredGrantReader
        from common.resident_hil_rpc import HilSerialClient,StatusPoller
        from jetson.motion.hil_owner import HilMotionOwner
        from jetson.motion.imu_sampler import ImuSampler
        # Pitch-stage IMU for slip warnings only (failures only reported in status). IDCS_HIL_NO_IMU=1 leaves
        # it off (bench diagnostics: its I2C reads run in this process).
        import os as _os
        imu=None if _os.environ.get('IDCS_HIL_NO_IMU') else ImuSampler(publish='tcp://127.0.0.1:25579').start()
        owner=HilMotionOwner(serial=HilSerialClient(),grant_reader=ConfiguredGrantReader(),
            boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),clock=time.monotonic_ns,simulated=mount.build,
            imu=imu,status_poller=StatusPoller().start())  # main loop never waits on serial status
    else:owner=SoftwareMotionOwner(simulated=mount.build)
    clock=None
    watch=StallWatch('motion')  # permits are renewed through this loop
    settings=resident_settings('jetson.motion.runtime',paths,bundle)
    try:
        if args.source_clock:
            from jetson.control.clock_poller import ClockPoller
            from jetson.control.clock_watchdog import ClockWatchdogConfig
            config=bundle.mutable_copy()
            policy=config['controller']['clock']
            if policy.get('basis')!='slew_limited_ntp':raise ValueError('qualified clock basis required')
            clock=ClockPoller(args.source_clock,ClockWatchdogConfig(max_exchange_age_ns=150_000_000,
                configured_max_drift_ppm=float(policy['drift_ppm']),max_interval_width_ns=15_000_000,
                max_capture_age_ns=250_000_000,max_mapping_uncertainty_ns=20_000_000),interval_s=.02)
            clock.start()
            owner.source_clock=clock
        commands=socket(zmq.REP,args.commands,True);intents=socket(zmq.SUB,args.intents,False)
        pose=socket(zmq.PUB,args.pose,True)
        if args.pose_export:pose.bind(args.pose_export)
        render_pose=None
        if args.render_pose_export:
            render_pose=socket(zmq.PUB,args.render_pose_export,True)
        render_stats_s=time.monotonic()
        hil_panel=None
        if hil_capable:
            hil_panel=socket(zmq.SUB,args.hil_panel,False);hil_panel.setsockopt(zmq.RCVHWM,64)
        def drain_panel():
            # Read before and after every command, so a blocking step (stop proof) never leaves the
            # owner judging an old sample while newer ones wait in the queue.
            if hil_panel is None:return
            from common.resident_hil import HilPanelSample
            batch=[]
            for _ in range(64):
                try:payload=hil_panel.recv(zmq.NOBLOCK)
                except zmq.Again:break
                try:batch.append(HilPanelSample.model_validate_json(payload))
                except ValueError:owner.revoke('malformed panel sample',time.monotonic_ns());return
            if batch:owner.on_panels(batch,now_ns=time.monotonic_ns())
        if hil_panel is not None:owner.panel_drain=drain_panel
        def drain_intents():
            newest=None
            for _ in range(32):
                try:payload=intents.recv(zmq.NOBLOCK)
                except zmq.Again:break
                try:
                    if hil_capable and json.loads(payload).get('type')=='HilPanelSample':
                        from common.resident_hil import HilPanelSample
                        owner.on_panel(HilPanelSample.model_validate_json(payload),now_ns=time.monotonic_ns());continue
                    command=MotionIntent.model_validate_json(payload)
                except ValueError:
                    (owner.revoke('malformed intent',time.monotonic_ns()) if hil_capable else owner.bridge.stop(time.monotonic_ns()));continue
                if not hil_capable:owner.apply(command,now_ns=time.monotonic_ns());continue
                # Each intent is the complete current demand; a newer one supersedes older ones. Applying
                # every queued intent cost one serial status RPC each (131 ms for a backlog, rehearsal
                # 2026-11-23) and let the newest expire. HIL applies only the newest of the batch.
                if newest is None or command.intent.sequence>newest.intent.sequence:newest=command
            if newest is not None:owner.apply(newest,now_ns=time.monotonic_ns())
        from common.gc_watch import freeze_startup;freeze_startup('motion')
        deadline=None if args.duration_s is None else time.monotonic()+args.duration_s
        next_tick=time.monotonic_ns()
        slow_log_s=0.0
        SLOW_LOOP_NS=int(float(os.environ.get("IDCS_BRIDGE_SLOW_LOOP_MS","40"))*1e6);SLOW_LOG_GAP_S=0.0 if os.environ.get("IDCS_BRIDGE_SLOW_LOOP_MS") else 1.0
        # Event-driven: wake on an intent, command or panel sample, or at the next pose tick (5 ms). A fixed
        # 1 ms commands.poll spun the loop ~1000x/s (py-spy, bench 2026-11-24: most of the bridge's ~60 % CPU on
        # the 6-core Jetson); every input is still handled the moment it arrives.
        poller=zmq.Poller()
        for sock in (intents,commands,hil_panel):
            if sock is not None:poller.register(sock,zmq.POLLIN)
        while not stop.is_set() and (deadline is None or time.monotonic()<deadline):
            marks=[('start',time.monotonic_ns())]
            watch.tick('settings')
            from common.gc_watch import maybe_full_collect;maybe_full_collect(owner.bridge.backend.kind!='real')
            settings.tick(engaged=not owner.inhibited)
            drain_panel()
            drain_intents()
            marks.append(('intents',time.monotonic_ns()))
            watch.phase='commands'
            wait_ms=min(20,max(0,-(-(next_tick-time.monotonic_ns())//1_000_000)))
            if commands in dict(poller.poll(wait_ms)) or commands.poll(0):
                try:
                    payload=commands.recv()
                    if hil_capable and json.loads(payload).get('type')=='ResidentHilRevoke':
                        owner.revoke('explicit operator revoke',time.monotonic_ns())
                        reply=dict(ok=True,stopped=owner.hil_state=='disabled',hil_state=owner.hil_state)
                    else:reply=owner.handle(OwnerCommand.model_validate_json(payload,context=command_context(hil_capable)),now_ns=time.monotonic_ns())
                except (ValueError,RuntimeError) as exc:reply=dict(ok=False,error=str(exc))
                commands.send_json(reply)
                drain_panel()
                # A command (permit -> synchronous serial renew) can block for 25-80 ms under load (bench
                # 2026-11-24); apply any intent that arrived meanwhile BEFORE the watchdog check in owner.poll,
                # instead of one loop later (the dead-man then held the motors with a valid intent unread).
                drain_intents()
            marks.append(('commands',time.monotonic_ns()))
            now=time.monotonic_ns()
            owner.poll(now)
            marks.append(('poll',time.monotonic_ns()))
            if hil_capable:now=time.monotonic_ns()
            if now>=next_tick:
                try:state=owner.bridge.sample(now_ns=now)
                except (ValueError,RuntimeError,OSError,TimeoutError) as exc:
                    if not hil_capable:raise
                    owner.revoke('pose/stop fault: '+str(exc)[:300],time.monotonic_ns());state=None
                if state is not None and clock is not None:
                    bounds,_=clock.bounds(now_ns=now)
                    if bounds is not None:
                        state=state.model_copy(update={'clock_mapping':RuntimeClockMapping(
                            offset_min_ns=bounds.offset_min_ns,offset_max_ns=bounds.offset_max_ns,
                            observed_jetson_ns=bounds.observed_jetson_ns,max_drift_ppm=bounds.max_drift_ppm)})
                if state is not None:pose.send_string(state.model_dump_json(),flags=zmq.NOBLOCK)
                if state is not None and render_pose is not None:
                    render_pose.send_string(owner.bridge.render_sample(state,now_ns=now).model_dump_json(),flags=zmq.NOBLOCK)
                stats=getattr(owner.bridge.backend,'render_model_stats',None)
                if stats is not None and time.monotonic()-render_stats_s>=5:
                    render_stats_s=time.monotonic();value=stats()
                    if value is not None and value['checks']:print('[render-model] '+json.dumps(value),flush=True)
                    counts=getattr(owner.bridge.activity,'counts',None)
                    if counts:print('[activity] '+json.dumps(counts),flush=True);counts.clear()
                next_tick=advance_deadline(next_tick,time.monotonic_ns(),int(args.pose_period_ms*1e6))
            marks.append(('sample',time.monotonic_ns()))
            if marks[-1][1]-marks[0][1]>SLOW_LOOP_NS and time.monotonic()-slow_log_s>SLOW_LOG_GAP_S:
                slow_log_s=time.monotonic()
                print('[motion] slow loop '+' '.join(f'{name} {(t-marks[i][1])/1e6:.1f}'
                    for i,(name,t) in enumerate(marks[1:])),flush=True)
    finally:
        watch.close()
        if hil_capable:owner.revoke('bridge shutdown',time.monotonic_ns())
        else:owner.bridge.stop(time.monotonic_ns())
        settings.close()
        if clock is not None:clock.close()
        for sock in sockets:sock.close(0)
        context.term()
    return 0


if __name__=='__main__':raise SystemExit(main())
