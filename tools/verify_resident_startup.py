"""Bounded isolated startup/config/console/recording test (POSIX).

No native video, serial, GPIO, service commands or armed publisher. Uses fresh
loopback ports and separate temporary config state for both logical hosts.
Normally Standby only. An explicit external native fixture can additionally
qualify Camera/shadow and processing changes; never a motor mode.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time


def camera_bindings(value):
    from common.runtime_ipc import loopback_endpoint
    required={'owner','snapshots','mode','roi','ready_file','test_session'}
    if not required<=set(value) or set(value)-required-{'registered_return'}:
        raise ValueError('exact private camera fixture bindings required')
    result={key:loopback_endpoint(value[key]) for key in ('owner','snapshots','mode','roi')}
    if len(set(result.values()))!=4:raise ValueError('private camera fixture endpoints must be distinct')
    path=Path(value['ready_file'])
    if not path.is_absolute() or not isinstance(value['test_session'],str) or not value['test_session']:
        raise ValueError('absolute fresh camera readiness path/test session required')
    result.update(ready_file=str(path),test_session=value['test_session'])
    if 'registered_return' in value:
        if type(value['registered_return']) is not bool:raise ValueError('registered return fixture flag must be boolean')
        result['registered_return']=value['registered_return']
    return result


def validate_camera_recordings(output,token):
    """Closed real recorder segments, not an on/off ACK or invented samples."""
    import gzip
    from common.runtime_state import MotionIntent
    result={}
    for host in ('jetson','pc'):
        segments=sorted((output/(host+'-recordings')).rglob('segment-*.jsonl.gz'))
        count=0;last_sequence=last_received=-1
        for path in segments:
            with gzip.open(path,'rt') as stream:
                for line in stream:
                    row=json.loads(line);motion=MotionIntent.model_validate(row['msg'])
                    if (row['stream']!='intent' or motion.token.model_dump()!=token
                            or motion.intent.mode!='shadow' or motion.intent.yaw_rate_rad_s!=0
                            or motion.intent.pitch_rate_rad_s!=0
                            or row['rx_ns']<motion.intent.issued_monotonic_ns
                            or row['rx_ns']<=last_received or motion.intent.sequence<=last_sequence):
                        raise AssertionError('recorded Camera intent scope/authority/time differs')
                    count+=1;last_sequence=motion.intent.sequence;last_received=row['rx_ns']
        if count<5:raise AssertionError('insufficient actual closed recorder samples: '+host)
        result[host]=dict(messages=count,segments=[str(path) for path in segments])
    return result


def registered_return_proof(runtime,agent,native):
    expected=dict(host='127.0.0.1',rtp_port=15997,report_port=15999)
    if not isinstance(agent,dict) or agent.get('error'):raise AssertionError('registered return actor unhealthy')
    routes=(agent.get('receipt'),native.get('return_route'))
    for route in routes:
        if (not isinstance(route,dict) or route.get('ok') is not True or route.get('owner')!='return_route'
                or route.get('owner_session')!=runtime['coordinator_session'] or route.get('receiver')!=expected
                or not isinstance(route.get('peer_session'),str) or not route['peer_session']
                or type(route.get('sequence')) is not int or route['sequence']<1 or route.get('fault')):
            raise AssertionError('registered return route/peer/source receipt differs')
    if routes[0]['peer_session']!=routes[1]['peer_session']:raise AssertionError('return route peer changed')
    return dict(agent=routes[0],native=routes[1],qualification='current route receipts; decoded pixels checked separately')


def exercise_config_presence(context,scratch,children,stop,report):
    """Actual consumers/IPC, private overlay only. Never restart or arm anything."""
    import zmq
    from common.config_presence import presence
    from common.live_config import read_overlay,digest
    root=Path(__file__).resolve().parents[1]
    def request(value):
        sock=context.socket(zmq.REQ);sock.setsockopt(zmq.LINGER,0)
        sock.setsockopt(zmq.SNDTIMEO,300)
        try:
            sock.connect('ipc://'+str(scratch/'jetson/config-command.sock'))
            sock.send_json(dict(actor='resident-startup-fixture',**value))
            if not sock.poll(4000):raise TimeoutError('private config response missing')
            return sock.recv_json()
        finally:sock.close(0)
    def receipt(unit,module,pid):
        path=scratch/'jetson/config-status'/(unit.replace('/','--')+'.json')
        try:row=json.loads(path.read_text())
        except (OSError,ValueError):return None
        if (presence(row,module=module,root=root,now_ns=time.monotonic_ns())!='active'
                or row['process_owner']['pid']!=pid):return None
        return row
    controller='jetson/idcs-controller.service'
    local_operator='local/jetson.resident_operator'
    deadline=time.monotonic()+4
    while time.monotonic()<deadline:
        initial=request(dict(action='status'))
        controller_before=receipt(controller,'jetson.control.resident_runtime',children['controller'].pid)
        operator_before=receipt(local_operator,'jetson.resident_operator',children['operator'].pid)
        if initial.get('ok') and controller_before and operator_before:break
        if stop.is_set():raise InterruptedError('config fixture stopping')
        time.sleep(.02)
    else:raise AssertionError('fresh actual consumer receipts missing')
    if initial['units'][controller].get('presence')!='active':raise AssertionError('known controller reported absent')
    report.update(initial=initial,controller_before=controller_before,operator_before=operator_before)
    hot=request(dict(action='set',key='operator.lock_lost_s',value=.91))
    report['hot']=hot
    if (not hot.get('ok') or hot['units']['jetson/idcs-operator-agent.service']['state']!='presence_unknown'):
        raise AssertionError('custom operator stack falsely reported as installed/applied')
    deadline=time.monotonic()+4;operator_after=None
    while time.monotonic()<deadline:
        operator_after=receipt(local_operator,'jetson.resident_operator',children['operator'].pid)
        if (operator_after and operator_after['requested_digest']==hot['digest']
                and operator_after['config_digest']!=operator_before['config_digest']
                and not any(operator_after.get(key) for key in ('config_error','pending_config_keys','restart_config_keys'))):break
        if stop.is_set():raise InterruptedError('config fixture stopping')
        time.sleep(.02)
    else:raise AssertionError('actual operator did not acknowledge harmless hot config')
    report['operator_after']=operator_after
    cold=request(dict(action='set',key='controller.rate_limit_rad_s',value=.7))
    report['cold']=cold
    if not cold.get('ok') or cold['units'][controller]['state']!='restart_required':
        raise AssertionError('startup-only controller config falsely applied/inactive')
    deadline=time.monotonic()+4;controller_after=None
    while time.monotonic()<deadline:
        controller_after=receipt(controller,'jetson.control.resident_runtime',children['controller'].pid)
        if controller_after and controller_after['requested_digest']==cold['digest']:break
        if stop.is_set():raise InterruptedError('config fixture stopping')
        time.sleep(.02)
    else:raise AssertionError('actual controller config staging receipt missing')
    report['controller_after']=controller_after
    if (controller_after['config_digest']!=controller_before['config_digest']
            or 'controller.rate_limit_rad_s' not in controller_after['restart_config_keys']):
        raise AssertionError('cold controller config partially applied')
    before=digest(read_overlay(scratch/'jetson/live.yaml'))
    rejected=request(dict(action='set',key='laser.offset_m.x',value=.01))
    report.update(rejected=rejected,controller_after=controller_after)
    if rejected.get('ok') is not False or digest(read_overlay(scratch/'jetson/live.yaml'))!=before:
        raise AssertionError('missing panel proof allowed hazardous config publication')


def exercise_camera(context,wire,command,children,bindings,report,stop):
    """Production RPC/process composition, no synthetic target or panel input."""
    import uuid
    import zmq
    from common.runtime_ipc import OwnerCommand
    from common.runtime_rpc import LocalOwnerRpc
    from common.runtime_state import RuntimePerception,MotionIntent
    from common.visual_roi_seed import VisualRoiMode
    local=LocalOwnerRpc(dict(perception=wire['native'],controller=wire['controller'],bridge=wire['bridge']))
    def status(role):return local(role,OwnerCommand(request_id=uuid.uuid4().hex,phase='status'))
    deadline=time.monotonic()+12;readiness=None
    while time.monotonic()<deadline:
        if stop.is_set():raise InterruptedError('camera composition stopping')
        path=Path(bindings['ready_file'])
        if path.exists():
            readiness=json.loads(path.read_text())
            if readiness.get('test_session')!=bindings['test_session']:raise ValueError('camera readiness session differs')
            break
        time.sleep(.01)
    if readiness is None:raise TimeoutError('external native video/decoder readiness missing')
    initial={role:status(role) for role in ('controller','bridge','perception')}
    for role in ('controller','bridge'):
        if initial[role].get('real_capable') is not False or initial[role].get('pid')!=children[role].pid:
            raise AssertionError('private software capability/PID proof missing')
    if initial['perception']['pid']!=readiness.get('perception_pid'):raise AssertionError('native fixture owner changed')
    snapshots=context.socket(zmq.SUB);snapshots.setsockopt(zmq.LINGER,0)
    snapshots.setsockopt(zmq.SUBSCRIBE,b'');snapshots.setsockopt(zmq.RCVHWM,128);snapshots.connect(wire['snapshots'])
    intents=context.socket(zmq.SUB);intents.setsockopt(zmq.LINGER,0)
    intents.setsockopt(zmq.SUBSCRIBE,b'');intents.setsockopt(zmq.RCVHWM,1000);intents.connect(wire['intents'])
    modes=context.socket(zmq.PUSH);modes.setsockopt(zmq.LINGER,0)
    modes.setsockopt(zmq.SNDTIMEO,300);modes.connect(bindings['roi'])
    report.update(transitions=[],frames={},timing={},intents=[])
    try:
        for index,mode in enumerate(('yolo','roi','yolo','roi','yolo'),1):
            started=time.monotonic_ns()
            if index==1:
                reply=command(dict(command='set_mode',mode='camera'))
                if not reply or not reply.get('ok'):raise AssertionError('Camera console request refused')
            else:
                native=status('perception')
                request=VisualRoiMode(str(uuid.uuid4()),native['tracker_session'],mode,native['processing_revision'])
                modes.send_json(request.as_message())
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                reply=command(dict(command='status'))
                if any(child.poll() is not None for child in children.values()):raise RuntimeError('resident owner exited')
                if reply:
                    state=reply['state']['runtime']
                    if state['error']:raise RuntimeError('camera composition: '+state['error'])
                    if state['revision']==index+1 and not reply['state']['busy']:break
                time.sleep(.005)
            else:raise TimeoutError('actual resident Camera/processing transaction deadline')
            committed=time.monotonic_ns();native=status('perception');bridge=status('bridge')
            if (state['selection']['source']!='camera' or state['selection']['processing']!=mode
                    or state['selection']['backend']!='disabled' or state['selection']['execution']!='shadow'
                    or native['pid']!=initial['perception']['pid'] or native.get('token')!=state['token']
                    or bridge.get('backend')!='disabled' or bridge.get('inhibited') is not True):
                raise AssertionError('actual owners disagree or physical execution exposed')
            report['transitions'].append(dict(source='camera',mode=mode,token=state['token'],pid=native['pid'],
                started_ns=started,committed_ns=committed,owners=state['owners']))
            until=time.monotonic()+2;first=None;count=0
            while time.monotonic()<until:
                if snapshots.poll(10):
                    envelope=RuntimePerception.model_validate_json(snapshots.recv())
                    if envelope.token.model_dump()!=state['token']:continue
                    if envelope.snapshot.frame.source_identity_verified is not True:raise AssertionError('unverified native frame')
                    count+=1
                    if first is None:first=time.monotonic_ns();until=time.monotonic()+.35
                for _ in range(32):
                    try:motion=MotionIntent.model_validate_json(intents.recv(zmq.NOBLOCK))
                    except zmq.Again:break
                    if (motion.intent.mode!='shadow' or motion.intent.yaw_rate_rad_s!=0
                            or motion.intent.pitch_rate_rad_s!=0):raise AssertionError('Camera fixture emitted live/nonzero output')
                    report['intents'].append(motion.model_dump())
            if count<10:raise AssertionError('insufficient actual resident Camera frames')
            report['frames'][str(index)]=count
            report['timing'][str(index)]=dict(console_completion_ms=(committed-started)/1e6,
                first_observed_after_completion_ms=(first-committed)/1e6)
        controller=status('controller')
        if controller['counts'].get('frame',0)<20 or controller['counts'].get('ticks',0)<20:
            raise AssertionError('actual controller did not consume camera frames/tick')
        if controller['counts'].get('panel',0)!=0:raise AssertionError('private camera test received unexpected panel authority')
        if len(report['intents'])<20:raise AssertionError('missing observed actual controller output')
        report['camera_controller']=controller
        return state
    finally:snapshots.close(0);intents.close(0);modes.close(0)


def exercise_standby(wire,children):
    """Actual status-only proof for this isolated three-owner CPU fixture.

    Installed readiness additionally checks full unit/source/config cohorts.
    This does not manufacture those claims from an isolated trial directory.
    """
    from tools.resident_readiness import StandbyProbe
    from tools.resident_service_lifecycle import process
    from tools.runtime_process_guard import find_module_owners
    expected={role:process(children[role].pid) for role in ('operator','controller','bridge')}
    if any(value is None for value in expected.values()):raise RuntimeError('fixture owner identity unavailable')
    def current_os(identities):
        if any(process(row['pid'])!=row for row in identities.values()):
            raise RuntimeError('fixture owner changed during readiness collection')
        try:Path('/run/idcs/real-bus-authorized').lstat()
        except FileNotFoundError:pass
        else:raise RuntimeError('real permission present; isolated readiness refused')
        if find_module_owners(['tools.serial_io_service','jetson.gimbal_bridge']):
            raise RuntimeError('physical serial/bridge owner present; isolated readiness refused')
        return dict(owners_match=True,real_permission_absent=True,serial_inactive=True)
    probe=StandbyProbe(wire['commands'],{role:wire[role] for role in ('controller','bridge')})
    return probe.collect(expected,check_current_os=current_os)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--native-camera-bindings',type=Path,
        help='explicit external native fixture/private endpoints; Camera stays disabled/shadow')
    args=parser.parse_args(argv)
    if os.name!='posix':parser.error('run this IPC/process integration on Linux')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    bindings=None if args.native_camera_bindings is None else camera_bindings(json.loads(args.native_camera_bindings.read_text()))
    from common.shutdown import install_signal_handlers
    stop=install_signal_handlers()
    # Short path also keeps Unix-domain config sockets below sockaddr_un limits.
    scratch=Path(tempfile.mkdtemp(prefix='idcs-startup-'))
    children={};logs={};ports=set()
    report=dict(passed=False,errors=[],python=platform.python_version(),scratch=str(scratch),
        scope='isolated entry-point/config/standby/recording; no video, hardware or motion qualification')
    from tools.runtime_process_guard import find_module_owners
    report['preexisting_owners']=[dict(pid=owner['pid'],modules=owner['modules']) for owner in
        find_module_owners(['jetson.resident_operator','jetson.control.resident_runtime',
            'jetson.motion.runtime','pc.mode_agent'])]
    def endpoint():
        while True:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
            if port not in ports:ports.add(port);return f'tcp://127.0.0.1:{port}'
    wire={name:endpoint() for name in ('commands','selection','pc','config','activity','perception',
        'roi','controller','bridge','native','mode','clock','pose','intents','panel','snapshots','renderer','aux',
        'record_jetson','record_pc','clock_peer')}
    if bindings is not None:
        wire.update(native=bindings['owner'],snapshots=bindings['snapshots'],mode=bindings['mode'])
        report['scope']='actual resident entry points/Camera shadow/processing/REC/config; external native video, no panel or physical control'
    import yaml
    overlay=scratch/'ports.yaml'
    private_config=dict(net={
        'zmq_operator_command':wire['commands'],'zmq_operator_selection':wire['selection'],
        'zmq_operator_pc':wire['pc'],'zmq_config_link':wire['config'],'zmq_sim_activity':wire['activity'],
        'zmq_perception_v2':wire['perception'],'zmq_return_frame_identity':wire['roi']},
        operator=dict(state_file=str(scratch/'operator-state.json')))
    registered=bindings is not None and bindings.get('registered_return',False)
    if registered:private_config['net'].update(rtp_return_port=15997,return_rtcp_feedback_port=15998,
        return_rtcp_sender_report_port=15999,return_mirror_ips=[])
    overlay.write_text(yaml.safe_dump(private_config))
    configs=['--config',str(root/'configs/base'),'--config-extra',str(overlay)]
    def start(name,module,extra,host):
        env=dict(os.environ,IDCS_LIVE_CONFIG=str(scratch/host/'live.yaml'),PYTHONUNBUFFERED='1',
            IDCS_RUNTIME_TOPOLOGY='resident')
        log=(args.output/(name+'.log')).open('w');logs[name]=log
        children[name]=subprocess.Popen([sys.executable,'-m',module,*extra],cwd=root,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    import zmq
    context=zmq.Context()
    def command(value):
        if stop.is_set():raise InterruptedError('resident startup test stopping')
        sock=context.socket(zmq.REQ);sock.setsockopt(zmq.LINGER,0)
        sock.setsockopt(zmq.SNDTIMEO,200);sock.setsockopt(zmq.MAXMSGSIZE,65536)
        try:
            sock.connect(wire['commands']);sock.send_json(dict(type='OperatorCommand',**value))
            if not sock.poll(300):return None
            return sock.recv_json()
        except zmq.Again:return None
        finally:sock.close(0)
    try:
        for host in ('jetson','pc'):
            config_path=scratch/(host+'-recorder.yaml')
            config_path.write_text(yaml.safe_dump(dict(recorder=dict(root=str(args.output/(host+'-recordings')),
                segment_s=60,max_total_gb=1,streams=[dict(name='intent',endpoint=wire['intents'])]))))
            start('recorder_'+host,'tools.resident_recorder',['--config',str(config_path),
                '--commands',wire['record_'+host]],host)
        start('bridge','jetson.motion.runtime',['--commands',wire['bridge'],'--pose',wire['pose'],
            '--intents',wire['intents']], 'jetson')
        start('controller','jetson.control.resident_runtime',['--config',str(root/'configs/base'),
            '--commands',wire['controller'],'--intents',wire['intents'],'--pose',wire['pose'],
            '--snapshots',wire['snapshots'],'--panel',wire['panel'],'--source-clock',wire['clock']], 'jetson')
        registration=['--return-register'] if registered else []
        start('operator','jetson.resident_operator',[*configs,*registration,'--controller-owner',wire['controller'],
            '--bridge-owner',wire['bridge'],'--perception-owner',wire['native'],'--pose',wire['pose'],
            '--snapshots',wire['snapshots'],
            '--mode-bind',wire['mode'],'--source-clock-bind',wire['clock'],'--pc-aux-bind',wire['aux'],
            '--recorder-owner',wire['record_jetson'],'--pc-clock-bind',wire['clock_peer']], 'jetson')
        start('pc','pc.mode_agent',[*configs,'--resident',*registration,'--renderer-owner',wire['renderer'],
            '--aux-endpoint',wire['aux'],'--recorder-owner',wire['record_pc'],
            '--clock-endpoint',wire['clock_peer']], 'pc')
        deadline=time.monotonic()+12;status=None
        while time.monotonic()<deadline:
            if any(child.poll() is not None for child in children.values()):raise RuntimeError('owner exited at startup')
            status=command(dict(command='status'))
            if (status and status['state'].get('pc_online')
                    and status['state'].get('auxiliary',{}).get('pc_online')
                    and status['state'].get('clock_peer_online')):break
            time.sleep(.03)
        else:raise TimeoutError('outbound peer/config handshake did not become ready')
        from common.config_presence import valid_owner
        identity=status['state'].get('runtime_process_owner')
        if (not isinstance(identity,dict) or identity.get('pid')!=children['operator'].pid
                or not valid_owner(identity,module='jetson.resident_operator',root=root)):
            raise AssertionError('actual coordinator process/source identity proof missing')
        report['operator_process_owner']=identity
        from jetson.control.clock_poller import exchange_clock
        deadline=time.monotonic()+1;mapping=None
        while mapping is None and time.monotonic()<deadline:mapping=exchange_clock(context,wire['clock'])
        if mapping is None:raise AssertionError('process-scoped clock proxy unavailable')
        report['clock_interval_width_ns']=mapping.offset_max_ns-mapping.offset_min_ns
        if status['state']['runtime']['selection']['source']!='none':raise AssertionError('startup left standby')
        reply=command(dict(command='set_mode',mode='standby'))
        if not reply or not reply.get('ok'):raise AssertionError('standby console request refused')
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            status=command(dict(command='status'))
            if status and status['state']['runtime']['revision']==1 and not status['state']['busy']:break
            time.sleep(.01)
        else:raise TimeoutError('standby transition did not commit')
        state=status['state']['runtime']
        if state['error'] or not state['inhibited'] or state['selection']['backend']!='disabled':
            raise AssertionError('standby was not inhibited')
        report['standby_readiness']=exercise_standby(wire,children)
        deadline=time.monotonic()+4
        while time.monotonic()<deadline:
            markers={}
            for host,module,child in (('jetson','jetson.resident_operator','operator'),('pc','pc.mode_agent','pc')):
                try:row=json.loads((scratch/host/'config-shared.json').read_text())
                except (OSError,ValueError):break
                stamp=row.get('updated_monotonic_ns');owner=row.get('process_owner')
                if (row.get('ready') is not True or type(stamp) is not int
                        or not 0<=time.monotonic_ns()-stamp<=3_000_000_000
                        or not isinstance(owner,dict) or owner.get('pid')!=children[child].pid
                        or not valid_owner(owner,module=module,root=root)):break
                markers[host]=row
            if len(markers)==2:break
            if stop.is_set():raise InterruptedError('shared receipt fixture stopping')
            time.sleep(.02)
        else:raise TimeoutError('current shared config owner/reconciliation receipts unavailable')
        report['shared_process_receipts']=markers
        report['config_presence']={}
        exercise_config_presence(context,scratch,children,stop,report['config_presence'])
        if bindings is not None:state=exercise_camera(context,wire,command,children,bindings,report,stop)
        recording_revision=state['revision']
        recording=[]
        for enabled in (True,False):
            reply=command(dict(command='recording',on=enabled))
            if not reply or not reply.get('ok'):raise AssertionError('recording console request refused')
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                status=command(dict(command='status'))
                if status and status['state']['auxiliary']['busy'] is None:break
                time.sleep(.01)
            else:raise TimeoutError('recording console operation did not settle')
            aux=status['state']['auxiliary']
            if aux['recording'] is not enabled:raise AssertionError('recording state unconfirmed: '+str(aux))
            if status['state']['runtime']['revision']!=recording_revision:raise AssertionError('recording changed runtime epoch')
            recording.append(aux)
            if enabled and bindings is not None:
                from common.recording import RecordingCommand
                from common.runtime_rpc import LocalOwnerRpc
                import uuid
                record_rpc=LocalOwnerRpc(dict(jetson=wire['record_jetson'],pc=wire['record_pc']))
                deadline=time.monotonic()+2
                while time.monotonic()<deadline:
                    receipts={host:record_rpc(host,RecordingCommand(request_id=uuid.uuid4().hex))
                        for host in ('jetson','pc')}
                    if all(value.get('messages',{}).get('intent',0)>=5 and value.get('healthy') is True
                            and value.get('recording') is True for value in receipts.values()):break
                    if stop.is_set():raise InterruptedError('Camera recording test stopping')
                    time.sleep(.01)
                else:raise TimeoutError('actual Camera recorder counts did not progress')
        if bindings is not None:report['recorded_samples']=validate_camera_recordings(args.output,state['token'])
        if registered:
            from common.runtime_ipc import OwnerCommand
            from common.runtime_rpc import LocalOwnerRpc
            import uuid
            native=LocalOwnerRpc(dict(perception=wire['native']))('perception',
                OwnerCommand(request_id=uuid.uuid4().hex,phase='status'))
            report['registered_return']=registered_return_proof(state,status['state'].get('return_route'),native)
        report.update(state=state,pids={name:child.pid for name,child in children.items()},wire=wire,
            recording=recording,
            shared_state={host:json.loads((scratch/host/'config-shared.json').read_text())
                for host in ('jetson','pc')},passed=True)
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        # Coordinator first: its stop receipts complete while consumers exist.
        report['exitcodes']={}
        for name in ('operator','pc','controller','bridge','recorder_jetson','recorder_pc'):
            child=children.get(name)
            if child is None:continue
            if child.poll() is None:child.terminate()
            try:code=child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill();code=child.wait(5);report['errors'].append(name+' shutdown required kill')
            report['exitcodes'][name]=code
            if code!=0:report['errors'].append(f'{name} exit {code}')
        for log in logs.values():log.close()
        context.term()
        report['passed']=report['passed'] and not report['errors']
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],errors=report['errors'],scratch=str(scratch))))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
