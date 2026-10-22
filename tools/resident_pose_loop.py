"""Isolated native pixel -> resident controller -> fake bridge -> PC pose canary.

Called only by the guarded verifier. Its synthetic panel uses fresh PRIVATE
loopback ports and refuses real-capable owners. No operational panel publisher,
motor endpoint, device, service action or repeated truth detection injection.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


def automatic_window(now,auto_at):
    return auto_at is not None and auto_at<=now<auto_at+5


class SoftwareLoopOwners:
    """Start software peers BEFORE the parent initializes any GPU pipeline.

    This matches separate service ownership and avoids fork/exec from a live
    multithreaded CUDA/GStreamer process. Native lifetime failures still require
    their own evidence; this is not a claim that every crash was a fork fault.
    """
    def __init__(self,config,output):
        import yaml
        self.root=Path(__file__).resolve().parents[1];self.output=output
        self.config=json.loads(json.dumps(config));self.config['control']['aim_mode']='camera_center'
        self.overlay=output/'pose-control.yaml';self.overlay.write_text(yaml.safe_dump(self.config))
        self.children={};self.logs=[]
        try:
            self.start('bridge','jetson.motion.runtime',['--commands','tcp://127.0.0.1:25580',
                '--intents','tcp://127.0.0.1:25582','--pose','tcp://127.0.0.1:25583',
                '--pose-export','tcp://0.0.0.0:25588','--source-clock','tcp://127.0.0.1:25586',
                '--config',str(self.overlay),'--duration-s','28'])
            self.start('controller','jetson.control.resident_runtime',['--commands','tcp://127.0.0.1:25581',
                '--intents','tcp://127.0.0.1:25582','--pose','tcp://127.0.0.1:25583',
                '--panel','tcp://127.0.0.1:25585','--snapshots','tcp://127.0.0.1:15993',
                '--source-clock','tcp://127.0.0.1:25586','--config',str(self.overlay),'--duration-s','28'])
        except BaseException:
            self.close();raise

    def start(self,name,module,args):
        stream=(self.output/(name+'.log')).open('w');self.logs.append(stream)
        env=dict(os.environ,IDCS_LIVE_CONFIG=str(self.output/'isolated-live.yaml'),PYTHONUNBUFFERED='1')
        self.children[name]=subprocess.Popen([sys.executable,'-m',module,*args],cwd=self.root,env=env,
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)

    def close(self):
        for child in self.children.values():
            if child.poll() is None:child.terminate()
            try:child.wait(5)
            except subprocess.TimeoutExpired:child.kill();child.wait(3)
        for stream in self.logs:stream.close()


def exercise_pose_loop(context,sub,native_rpc,report,output,prepared_owners):
    import zmq
    from common.control import ControlConfig
    from common.runtime_ipc import OwnerCommand
    from common.runtime_rpc import LocalOwnerRpc
    from common.runtime_state import MotionIntent,MotionPose,RuntimeToken,RuntimePerception
    from common.schemas import ManualControlState
    from common.visual_roi_seed import VisualRoiSeed,VisualRoiSelect,VisualRoiRelease
    from jetson.runtime_menu import RuntimeMenuActions
    from jetson.runtime_pc_channel import RuntimePcChannel
    from jetson.runtime_pc_server import RuntimePcServer
    from jetson.runtime_transaction import RuntimeTransaction
    from tools.resident_pose_fixture import seed_box
    # Only this isolated controller receives this projection-only test overlay.
    # No arbitrary ROI known size or truth range is manufactured for parallax.
    config=prepared_owners.config;children=prepared_owners.children
    control=ControlConfig.from_raw_config(config,(1280,720))
    sockets=[];runtime=None
    channel=RuntimePcChannel(allowed_roles={'renderer'})
    clock_channel=RuntimePcChannel(allowed_roles={'clock'})
    server=RuntimePcServer(channel,'tcp://0.0.0.0:25584')
    timing=RuntimePcServer(clock_channel,'tcp://0.0.0.0:25589',
        clock_endpoint='tcp://127.0.0.1:25586',expected_peer=lambda:channel.peer_session)
    local=LocalOwnerRpc(dict(controller='tcp://127.0.0.1:25581',bridge='tcp://127.0.0.1:25580'))
    def owner_call(role,command):
        if role=='perception':return native_rpc(command)
        if role=='renderer':return channel.call(role,command,timeout_s=.5,include_peer=True)
        return local(role,command)
    def sock(kind,endpoint,bind=False):
        item=context.socket(kind);item.setsockopt(zmq.LINGER,0);item.setsockopt(zmq.RCVHWM,128)
        item.setsockopt(zmq.SNDHWM,4);item.setsockopt(zmq.SNDTIMEO,0)
        if kind==zmq.SUB:item.setsockopt(zmq.SUBSCRIBE,b'')
        (item.bind if bind else item.connect)(endpoint);sockets.append(item);return item
    def wait_transition(revision):
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            state=runtime.status()
            if state['error']:raise RuntimeError('coordinator: '+state['error'])
            if state['revision']==revision and state['busy'] is None:return state
            if any(child.poll() is not None for child in children.values()):raise RuntimeError('software owner exited')
            time.sleep(.005)
        raise TimeoutError('software pose-loop transition deadline')
    try:
        server.start();timing.start()
        panel=sock(zmq.PUSH,'tcp://127.0.0.1:25585')
        intents=sock(zmq.SUB,'tcp://127.0.0.1:25582')
        poses=sock(zmq.SUB,'tcp://127.0.0.1:25583')
        commands=sock(zmq.PUSH,'tcp://127.0.0.1:15995')
        identities=sock(zmq.SUB,'tcp://127.0.0.1:15996')
        deadline=time.monotonic()+8
        while not channel.online() or not clock_channel.online():
            if time.monotonic()>=deadline:raise TimeoutError('pose fixture outbound peers unavailable')
            time.sleep(.01)
        fixture=channel.call('renderer',OwnerCommand(request_id=uuid.uuid4().hex,phase='status'),
            timeout_s=.5,include_peer=True)
        wire_origin=fixture.get('fixture_wire_origin')
        if type(wire_origin) is not int:raise AssertionError('exact fixture frame origin unavailable')
        for role in ('bridge','controller'):
            deadline=time.monotonic()+3
            while True:
                try:
                    reply=local(role,OwnerCommand(request_id=uuid.uuid4().hex,phase='status'))
                    if reply.get('real_capable') is not False:raise AssertionError('non-software owner refused')
                    break
                except TimeoutError:
                    if time.monotonic()>=deadline:raise
        runtime=RuntimeMenuActions(RuntimeTransaction(owner_call));runtime.start()
        if not runtime.request('sim',processing='roi')[0]:raise AssertionError('SIM ROI preset refused')
        state=wait_transition(1);token=RuntimeToken.model_validate(state['token'])
        if token.backend!='simulated':raise AssertionError('fixture cannot publish physical authority')
        report['pose_loop']=dict(passed=False,pids=state['owners'],token=state['token'],
            scope='private fake-only panel, texture ROI pixels, software bridge, cross-host pose',
            clock_policy=config['controller']['clock'],intents=[],poses=[],frames=[],seed=None,
            wire_origin=wire_origin)
        result=report['pose_loop'];lease=VisualRoiSelect(str(uuid.uuid4()),token.source_session,True)
        seed=None;locked_at=None;auto_at=None;last_panel=last_lease=0;return_start=None
        started=time.monotonic();deadline=started+10
        while time.monotonic()<deadline:
            now=time.monotonic();ns=time.monotonic_ns()
            state=runtime.status()
            if state['error']:raise RuntimeError('pose-loop health: '+state['error'])
            automatic=automatic_window(now,auto_at)
            if auto_at is not None and now>=auto_at+1 and return_start is None:
                status=native_rpc(OwnerCommand(request_id=uuid.uuid4().hex,phase='status'))
                return_start=(time.monotonic_ns(),status['return_frames'])
            if now-last_panel>=.04:
                message=ManualControlState(src_ts_ms=ns//1_000_000,source='isolated-resident-pose-fixture',
                    active=False,emergency=False,control_cmd_enabled=automatic,control_cmd_valid=True,
                    joystick_raw=(2048,2048),joystick_rate_cmd=(0.,0.))
                try:panel.send_string(message.model_dump_json(),flags=zmq.NOBLOCK)
                except zmq.Again:pass
                last_panel=now
            if now-last_lease>=.1:
                commands.send_json(lease.as_message());last_lease=now
            for _ in range(32):
                try:header=identities.recv_json(zmq.NOBLOCK)
                except zmq.Again:break
                if (seed is None and header.get('tracker_session')==token.source_session
                        and header.get('source_clock_domain')=='pc_monotonic' and 'rtp_timestamp' in header):
                    seed=VisualRoiSeed(str(uuid.uuid4()),token.source_session,header['frame_id'],
                        header['source_time_ns'],'pc_monotonic',*seed_box(header['frame_id']-wire_origin,control))
                    VisualRoiSeed.from_mapping(seed.as_message())  # Validate the actual wire, not only construction.
                    commands.send_json(seed.as_message());result['seed']=seed.as_message()
            for _ in range(32):
                try:envelope=RuntimePerception.model_validate_json(sub.recv(zmq.NOBLOCK))
                except zmq.Again:break
                if envelope.token!=token or envelope.snapshot.selection is None:continue
                frame=envelope.snapshot.frame
                track=next(t for t in envelope.snapshot.tracks if t.track_id==envelope.snapshot.selection.track_id)
                yaw=math.atan(((track.box.x+track.box.w/2)*1280-control.cx_px)/control.fx_px)
                pitch=math.atan(((track.box.y+track.box.h/2)*720-control.cy_px)/control.fy_px)
                if locked_at is None:locked_at=now;auto_at=now+.25;deadline=auto_at+5.8
                result['frames'].append(dict(received_ns=ns,frame_id=frame.frame_id,
                    source_time_ns=frame.source_time_ns,observed_ns=frame.observed_time_ns,
                    error_rad=math.hypot(yaw,pitch),automatic=automatic))
            for _ in range(32):
                try:command=MotionIntent.model_validate_json(intents.recv(zmq.NOBLOCK))
                except zmq.Again:break
                if command.token!=token:raise AssertionError('controller crossed epoch')
                result['intents'].append(dict(received_ns=ns,**command.intent.model_dump(),panel_auto=automatic))
            for _ in range(32):
                try:pose=MotionPose.model_validate_json(poses.recv(zmq.NOBLOCK))
                except zmq.Again:break
                if pose.token!=token:continue
                if pose.state.hardware_available is not False:raise AssertionError('fake claimed hardware')
                result['poses'].append(pose.model_dump(mode='json'))
            time.sleep(.002)
        if locked_at is None:raise AssertionError('native ROI never locked')
        status=native_rpc(OwnerCommand(request_id=uuid.uuid4().hex,phase='status'))
        return_end=time.monotonic_ns()
        if return_start is not None:
            result['return_counter']=dict(fps=(status['return_frames']-return_start[1])*1e9/(return_end-return_start[0]),
                frames=status['return_frames']-return_start[1],elapsed_ns=return_end-return_start[0],
                scope='encoded-return counter during warm software loop; not decoded display cadence')
        settled=[f['error_rad'] for f in result['frames'] if f['automatic'] and f['received_ns']>(auto_at+2)*1e9]
        if len(settled)<60:raise AssertionError('insufficient closed-loop visual observations')
        p95=sorted(settled)[int(.95*(len(settled)-1))]
        if p95>.04:raise AssertionError(f'closed-loop steady error {p95:.4f}rad exceeds40mrad')
        applied=[p for p in result['poses'] if (p['state'].get('control_activity') or {}).get('applied')
            and (p['state'].get('control_activity') or {}).get('reason')=='tracking']
        if len(applied)<30:raise AssertionError('fake bridge did not apply tracking commands')
        live=[item for item in result['intents'] if item['reason']=='tracking']
        if len(live)<100:raise AssertionError('insufficient50Hz tracking ticks')
        late=[item for item in result['intents'] if item['issued_monotonic_ns']>(auto_at+5.2)*1e9]
        if len(late)<10 or any(item['yaw_rate_rad_s'] or item['pitch_rate_rad_s'] for item in late):
            raise AssertionError('private panel OFF did not hold software control')
        result.update(passed=True,steady_error_p95_rad=p95,tracking_ticks=len(live),
            applied_tracking_samples=len(applied),automatic_start_ns=int(auto_at*1e9),
            late_panel_off_zero_ticks=len(late),
            final_controller=local('controller',OwnerCommand(request_id=uuid.uuid4().hex,phase='status')))
        commands.send_json(VisualRoiRelease(seed.request_id,token.source_session).as_message())
        commands.send_json(VisualRoiSelect(lease.selection_id,token.source_session,False).as_message())
        if not runtime.request('camera')[0]:raise AssertionError('return to camera refused')
        camera_state=wait_transition(2)
        if camera_state['owners']!=state['owners']:raise AssertionError('transition changed owner processes')
        result['camera_return']=camera_state
        report['passed']=True
    finally:
        if runtime is not None:runtime.close()
        timing.close();server.close()
        for item in sockets:item.close(0)
