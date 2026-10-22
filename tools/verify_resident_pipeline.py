"""Bounded real-camera resident integration; run under the scoped trial guard.

Exercises the production YOLO/NvDCF/ROI/OSD/return graph and runtime envelopes,
without a controller, motion bridge, panel publisher or hardware activation.
RTP destination remains loopback. No detector-effectiveness claim is made.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import threading
import time
import uuid

from common.runtime_ipc import OwnerCommand
from common.runtime_state import RuntimeSelection,RuntimeToken,RuntimePerception


def canary_phases(with_pc_rtp,camera_unavailable=False):
    if camera_unavailable:
        if not with_pc_rtp:raise ValueError('absent camera requires PC RTP fixture')
        return tuple(('sim',mode) for mode in ('yolo','roi','yolo','roi','yolo'))
    return (('camera','yolo'),('sim','yolo'),('sim','roi'),('camera','roi'),('camera','yolo')) if with_pc_rtp else tuple(
        ('camera',mode) for mode in ('yolo','roi','yolo','roi','yolo'))


def exercise_console(context,sub,rpc,config,report):
    """Actual legacy menu wire -> coordinator -> native owner, no devices."""
    import zmq
    from common.control import ControlConfig
    from common.visual_roi_seed import VisualRoiMode
    from jetson.control.resident_runtime import SoftwareControllerOwner
    from jetson.motion.runtime import SoftwareMotionOwner
    from jetson.runtime_transaction import RuntimeTransaction
    from jetson.runtime_menu import RuntimeMenuActions
    from jetson.runtime_mode_channel import RuntimeModeServer
    owners=dict(controller=SoftwareControllerOwner(ControlConfig.from_raw_config(config,(1280,720))),
        bridge=SoftwareMotionOwner())
    def call(role,command):
        return rpc(command) if role=='perception' else owners[role].handle(command,now_ns=time.monotonic_ns())
    runtime=RuntimeMenuActions(RuntimeTransaction(call))
    server=RuntimeModeServer(runtime,'tcp://127.0.0.1:15989')
    commands=context.socket(zmq.PUSH);commands.setsockopt(zmq.LINGER,0)
    commands.setsockopt(zmq.SNDTIMEO,500);commands.connect('tcp://127.0.0.1:15995')
    try:
        server.start();runtime.start()
        if not runtime.request('camera')[0]:raise AssertionError('camera request refused')
        for index,mode in enumerate(('yolo','roi','yolo','roi','yolo'),1):
            started=time.monotonic_ns()
            command=None
            if index>1:
                status=rpc(OwnerCommand(request_id=str(uuid.uuid4()),phase='status'))
                command=VisualRoiMode(str(uuid.uuid4()),status['tracker_session'],mode,
                    status['processing_revision'])
                commands.send_json(command.as_message())
            deadline=time.monotonic()+3
            while True:
                state=runtime.status()
                if state['revision']==index and state['busy'] is None:break
                if state['error']:raise AssertionError(state['error'])
                if time.monotonic()>=deadline:raise TimeoutError('console transition deadline')
                time.sleep(.005)
            if command is not None and not runtime.processing_result(command.command_id)['ok']:
                raise AssertionError('console processing transition failed')
            committed=time.monotonic_ns();token=RuntimeToken.model_validate(state['token'])
            status=rpc(OwnerCommand(request_id=str(uuid.uuid4()),phase='status'))
            if (status['token']!=state['token'] or owners['controller'].session.token!=token
                    or owners['bridge'].bridge.token!=token):raise AssertionError('participants disagree')
            report['transitions'].append(dict(source='camera',mode=mode,token=state['token'],
                started_ns=started,committed_ns=committed,pid=status['pid'],
                native_revision=status['processing_revision'],console_request=None if command is None else command.as_message()))
            count=0;first=None;deadline=time.monotonic()+2
            while time.monotonic()<deadline:
                if not sub.poll(30):continue
                result=RuntimePerception.model_validate_json(sub.recv())
                if result.token!=token:continue
                if result.snapshot.frame.source_clock_domain!='jetson_monotonic':
                    raise AssertionError('wrong native source clock')
                count+=1
                if first is None:first=time.monotonic_ns();deadline=time.monotonic()+.35
            report['frames'][str(index)]=count
            report['timing'][str(index)]=dict(console_completion_ms=(committed-started)/1e6,
                first_observed_after_completion_ms=None if first is None else (first-committed)/1e6)
            if count<10:raise AssertionError(f'insufficient console-mode frames: {count}')
        if len({item['pid'] for item in report['transitions']})!=1:raise AssertionError('perception restarted')
        report['passed']=True
    finally:commands.close(0);server.close();runtime.close()


def exercise_texture_lock(context,sub,token,report):
    """Known initial box only; subsequent native updates receive pixels only."""
    import zmq
    from common.visual_roi_seed import VisualRoiSelect,VisualRoiSeed,VisualRoiRelease
    from tools.resident_uplink_fixture import seed_geometry
    commands=context.socket(zmq.PUSH);commands.setsockopt(zmq.LINGER,0)
    commands.setsockopt(zmq.SNDTIMEO,500);commands.connect('tcp://127.0.0.1:15995')
    identities=context.socket(zmq.SUB);identities.setsockopt(zmq.LINGER,0)
    identities.setsockopt(zmq.SUBSCRIBE,b'');identities.connect('tcp://127.0.0.1:15996')
    lease=VisualRoiSelect(str(uuid.uuid4()),token.source_session,True)
    request=None
    try:
        deadline=time.monotonic()+2;next_lease=0;header=None
        while time.monotonic()<deadline:
            if time.monotonic()>=next_lease:
                commands.send_json(lease.as_message());next_lease=time.monotonic()+.1
            if not identities.poll(10):continue
            value=identities.recv_json()
            if (value.get('tracker_session')==token.source_session
                    and value.get('source_clock_domain')=='pc_monotonic'
                    and 'rtp_timestamp' in value):header=value;break
        if header is None:raise AssertionError('exact returned frame did not become selectable')
        request=VisualRoiSeed(str(uuid.uuid4()),token.source_session,header['frame_id'],
            header['source_time_ns'],'pc_monotonic',*seed_geometry(header['frame_id']))
        commands.send_json(request.as_message())
        samples=[];errors=[];first=None;deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            if time.monotonic()>=next_lease:
                commands.send_json(lease.as_message());next_lease=time.monotonic()+.1
            if not sub.poll(20):continue
            result=RuntimePerception.model_validate_json(sub.recv())
            if result.token!=token or result.snapshot.selection is None:continue
            snapshot=result.snapshot
            if snapshot.roi_state is None or snapshot.roi_state.request_id!=request.request_id:continue
            track=next(t for t in snapshot.tracks if t.track_id==snapshot.selection.track_id)
            if first is None:first=time.monotonic();deadline=first+.7
            expected=seed_geometry(snapshot.frame.frame_id)
            error=abs((track.box.x+track.box.w/2)*1280-(expected[0]+expected[2]/2))
            samples.append(dict(frame_id=snapshot.frame.frame_id,error_x_px=error,
                observed_ns=snapshot.frame.observed_time_ns,received_ns=time.monotonic_ns()))
            errors.append(error)
        report['texture_lock']=dict(seed=request.as_message(),samples=samples,
            maximum_error_x_px=max(errors) if errors else None)
        if len(samples)<10:raise AssertionError(f'native texture lock yielded only {len(samples)} observations')
        if max(errors)>12:raise AssertionError('native texture tracking error exceeds 12px')
    finally:
        if request is not None:commands.send_json(VisualRoiRelease(request.request_id,token.source_session).as_message())
        commands.send_json(VisualRoiSelect(lease.selection_id,token.source_session,False).as_message())
        identities.close(0);commands.close(0)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--with-pc-rtp',action='store_true',
        help='requires the separately guarded PC fixture; metadata input only on LAN')
    parser.add_argument('--lock-texture',action='store_true')
    parser.add_argument('--coordinated-menu',action='store_true',
        help='camera-only mode requests through the real console wire and embedded coordinator')
    parser.add_argument('--pose-loop',action='store_true',
        help='isolated fake-only controller/bridge with the separate pose-driven PC fixture')
    parser.add_argument('--camera-unavailable',action='store_true',
        help='controlled invalid camera index; shared SIM graph must still work (requires PC fixture)')
    parser.add_argument('--decode-return',action='store_true',
        help='persistent loopback CPU decoder; qualify warm window across actual native transitions')
    parser.add_argument('--resident-services',action='store_true',
        help='actual isolated CPU entry points/console/REC, Camera shadow only, no panel or physical output')
    args=parser.parse_args(argv)
    if args.lock_texture and not args.with_pc_rtp:parser.error('texture lock requires PC fixture')
    if args.coordinated_menu and args.with_pc_rtp:parser.error('console canary is camera-only')
    if args.pose_loop and (not args.with_pc_rtp or args.lock_texture or args.coordinated_menu):
        parser.error('pose loop requires PC RTP and its own textured fixture')
    if args.camera_unavailable and (not args.with_pc_rtp or args.pose_loop or args.coordinated_menu):
        parser.error('absent camera requires PC RTP without pose loop/console variant')
    if args.resident_services and (args.with_pc_rtp or args.pose_loop or args.coordinated_menu or args.camera_unavailable):
        parser.error('resident services fixture is the isolated Camera/shadow variant')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    from common.config import resolve_config_paths
    from jetson.deepstream.runtime import materialize_nvinfer_config
    from jetson.deepstream.pipeline import run
    profile=materialize_nvinfer_config(
        root/'configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt',
        base_dir=args.assets_root,output_dir=args.output)
    owner='tcp://127.0.0.1:15994'
    runtime='tcp://127.0.0.1:15993'
    report=dict(passed=False,errors=[],transitions=[],frames={},timing={},python=platform.python_version(),
        profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
        scope=('camera/PC RTP resident identity and mode handover' if args.with_pc_rtp else
            'camera resident modes/envelopes only; no PC RTP qualification')+'; no motion or detector-effectiveness qualification')
    if args.pose_loop:
        import faulthandler
        faulthandler.dump_traceback_later(8,repeat=True)
        report['scope']='native texture/controller/fake bridge/cross-host pose loop; no physical or detector-quality qualification'
        report['physical']=False
    if args.camera_unavailable:
        report['scope']='SIM/native identity/modes with deliberately invalid Argus camera index; no physical control or real disconnect recovery qualification'
    pose_owners=None
    if args.pose_loop:
        from common.config import load_config_bundle
        from tools.resident_pose_loop import SoftwareLoopOwners
        pose_owners=SoftwareLoopOwners(load_config_bundle(resolve_config_paths(root/'configs/base')).mutable_copy(),args.output)
    services=None
    if args.resident_services:
        from tools.resident_services_fixture import CameraServicesFixture
        services=CameraServicesFixture(args.output,owner=owner,snapshots=runtime,
            mode='tcp://127.0.0.1:15989',roi='tcp://127.0.0.1:15995')
        report['scope']='actual resident CPU entry points/Camera shadow/native modes/recording; no panel, live motion or physical service activation'
    decoder=None
    if args.decode_return:
        from tools.resident_return_decode import ReturnDecodeMonitor
        try:decoder=ReturnDecodeMonitor()
        except BaseException:
            if services is not None:services.close()
            if pose_owners is not None:pose_owners.close()
            raise
    done=threading.Event()
    def exercise():
        import zmq
        context=zmq.Context()
        pc_channel=pc_server=None
        sub=context.socket(zmq.SUB);sub.setsockopt(zmq.LINGER,0)
        sub.setsockopt(zmq.SUBSCRIBE,b'');sub.setsockopt(zmq.CONFLATE,1);sub.connect(runtime)
        def rpc(command):
            sock=context.socket(zmq.REQ);sock.setsockopt(zmq.LINGER,0)
            sock.connect(owner)
            try:
                sock.send_string(command.model_dump_json())
                if not sock.poll(1500):raise TimeoutError('resident RPC deadline')
                reply=sock.recv_json()
                if not reply.get('ok'):raise RuntimeError(str(reply))
                return reply
            finally:sock.close(0)
        try:
            if args.with_pc_rtp and not args.pose_loop:
                from jetson.runtime_pc_channel import RuntimePcChannel
                from jetson.runtime_pc_server import RuntimePcServer
                pc_channel=RuntimePcChannel();pc_server=RuntimePcServer(pc_channel,'tcp://0.0.0.0:15988')
                pc_server.start()
                deadline=time.monotonic()+5
                while not pc_channel.online():
                    if time.monotonic()>=deadline:raise TimeoutError('tagged PC fixture peer unavailable')
                    time.sleep(.005)
            # Context/model startup belongs to startup, not warm-switch timing.
            deadline=time.monotonic()+6
            while True:
                try:
                    status=rpc(OwnerCommand(request_id='ready',phase='status'))
                    if args.camera_unavailable:
                        branches=status.get('input_branches') or {}
                        if branches.get('started') and branches.get('faults',{}).get('camera'):
                            report['startup_input_branches']=branches;break
                    elif (status.get('source_ready',{}).get('camera')
                            and status.get('return_frames',0)>0):break
                    if time.monotonic()>=deadline:raise TimeoutError('camera startup deadline')
                    time.sleep(.05)
                except TimeoutError:
                    if time.monotonic()>=deadline:raise
            if decoder is not None and not args.camera_unavailable:decoder.wait_warm()
            if services is not None:
                services.ready(status['pid'],None if decoder is None else decoder.warm_ready_ns)
                result=services.result();report['resident_services']=result
                for key in ('transitions','frames','timing'):report[key]=result.get(key,{})
                if not result['passed']:raise AssertionError('resident services composition failed: '+str(result['errors']))
                report['passed']=True;return
            if args.coordinated_menu:
                from common.config import load_config_bundle
                config=load_config_bundle(resolve_config_paths(root/'configs/base')).mutable_copy()
                exercise_console(context,sub,rpc,config,report)
                return
            if args.pose_loop:
                from tools.resident_pose_loop import exercise_pose_loop
                exercise_pose_loop(context,sub,rpc,report,args.output,pose_owners)
                return
            phases=canary_phases(args.with_pc_rtp,args.camera_unavailable)
            generation=0;previous=None
            for revision,(source,mode) in enumerate(phases,1):
                if source!=previous:generation+=1;previous=source
                token=RuntimeToken(coordinator_session='native-canary',source_session=f'source-{generation}',
                    source_generation=generation,tracking_revision=revision,backend_epoch=1,
                    backend='disabled',profile_digest='a'*64)
                request=f'phase-{revision}'
                rpc(OwnerCommand(request_id=request,phase='prepare',token=token,
                    selection=RuntimeSelection(source=source,processing=mode)))
                if pc_channel is not None:
                    proposal=OwnerCommand(request_id=request,phase='prepare',token=token,
                        selection=RuntimeSelection(source=source,processing=mode))
                    for command in (proposal,OwnerCommand(request_id=request,phase='commit',token=token)):
                        result=pc_channel.call('renderer',command)
                        if result.get('ok') is not True:raise RuntimeError('PC fixture refused epoch: '+str(result))
                started=time.monotonic_ns()
                reply=rpc(OwnerCommand(request_id=request,phase='commit',token=token))
                committed=time.monotonic_ns()
                if reply.get('token')!=token.model_dump():raise AssertionError('wrong applied token')
                if decoder is not None and args.camera_unavailable and revision==1:decoder.wait_warm()
                report['transitions'].append(dict(source=source,mode=mode,token=token.model_dump(),
                    started_ns=started,committed_ns=committed,pid=reply['pid']))
                count=0;last_id=-1;received=[];source_ages=[]
                first=None
                until=time.monotonic()+2
                while time.monotonic()<until:
                    if not sub.poll(50):continue
                    envelope=RuntimePerception.model_validate_json(sub.recv())
                    if envelope.token!=token:continue  # previously queued publication
                    frame=envelope.snapshot.frame
                    if (frame.source_identity_verified is not True
                            or frame.source_clock_domain!=('jetson_monotonic' if source=='camera' else 'pc_monotonic')
                            or frame.frame_id<=last_id):raise AssertionError('camera identity invalid')
                    last_id=frame.frame_id;count+=1
                    now=time.monotonic_ns()
                    if first is None:first=now;until=time.monotonic()+.65
                    received.append(now)
                    if source=='camera':source_ages.append((now-frame.source_time_ns)/1e6)
                report['frames'][str(revision)]=count
                if pc_channel is not None:
                    status=rpc(OwnerCommand(request_id=str(uuid.uuid4()),phase='status'))
                    report['transitions'][-1]['input_epoch_rejected']=status.get('input_epoch_rejected')
                    report['transitions'][-1]['input_branches']=status.get('input_branches')
                    if args.camera_unavailable and (status.get('source_ready',{}).get('camera')
                            or not status.get('source_ready',{}).get('sim') or status.get('fault')):
                        raise AssertionError('camera quarantine damaged active SIM readiness')
                if first is not None:
                    report['timing'][str(revision)]=dict(
                        commit_to_first_qualified_ms=(first-committed)/1e6,
                        received_fps=(count-1)*1e9/(received[-1]-first) if count>1 else 0,
                        source_age_max_ms=max(source_ages) if source_ages else None)
                if count<10:raise AssertionError(f'insufficient qualified frames: {mode} {count}')
                if args.lock_texture and source=='sim' and mode=='roi':
                    exercise_texture_lock(context,sub,token,report)
            if len({item['pid'] for item in report['transitions']})!=1:
                raise AssertionError('perception restarted')
            report['passed']=True
        except Exception as exc:
            report['errors'].append(str(exc))
            print('resident control exercise failed: '+str(exc),flush=True)
        finally:
            if pc_server is not None:pc_server.close()
            sub.close(0);context.term();done.set()
            (args.output/'control-result.json').write_text(json.dumps(report,indent=2)+'\n')
    thread=threading.Thread(target=exercise,name='resident-canary-control',daemon=True)
    thread.start()
    command=['--live-argus','--rtp-input-port','15990','--duration-s','12',
        '--nvinfer-config',str(profile),'--tracker','nvdcf','--gpu-osd','--return-h264',
        '--return-udp-host','127.0.0.1','--return-udp-port','15997','--return-fps','30',
        '--return-feedback-port','15998','--return-sender-report-port','15999',
        '--snapshot-result-bind','tcp://127.0.0.1:15992','--header-bind','tcp://127.0.0.1:15991',
        '--verified-rtp-headers','--resident-sources','--resident-owner-bind',owner,
        '--runtime-snapshot-bind',runtime,'--seamless-roi',
        '--roi-build',str(args.assets_root/'build/visual-lock'),
        '--roi-evidence-root',str(args.output/'roi'),'--roi-bind','tcp://127.0.0.1:15995',
        '--return-identity-bind','tcp://127.0.0.1:15996',
        '--report',str(args.output/'pipeline.json'),'--target-selection']
    for path in resolve_config_paths(root/'configs/base',[root/'configs/controller/local_camera.yaml']):
        command+=['--idcs-config',str(path)]
    report['command']=command
    if args.with_pc_rtp:
        command[command.index('--header-bind')+1]='tcp://0.0.0.0:15991'
    if args.camera_unavailable:command+=['--argus-sensor-id','255']
    if args.resident_services:
        from common.config import load_config_bundle
        candidate=load_config_bundle(resolve_config_paths(root/'configs/base',
            [root/'configs/resident/perception.yaml']))
        native=candidate.mutable_copy()['deepstream']
        report['candidate_camera_config_digest']=candidate.digest
        report['candidate_camera_settings']={key:native[key] for key in ('argus_sensor_id','argus_sensor_mode',
            'argus_width','argus_height','argus_fps','argus_flip_method','argus_wb_mode')}
        for key,value in report['candidate_camera_settings'].items():
            command+=['--'+key.replace('_','-'),str(value)]
    if args.pose_loop:command[command.index('--duration-s')+1]='28'
    elif args.decode_return or args.resident_services:command[command.index('--duration-s')+1]='20'
    if args.coordinated_menu or args.resident_services:command+=['--resident-mode-connect','tcp://127.0.0.1:15989']
    try:
        if run(command)!=0:raise RuntimeError('pipeline returned failure')
    except Exception as exc:
        report['errors'].append(str(exc));report['passed']=False
    finally:
        if args.pose_loop:faulthandler.cancel_dump_traceback_later()
        thread.join(2)
        if pose_owners is not None:pose_owners.close()
        if services is not None:
            try:services.close()
            except Exception as exc:report['errors'].append(str(exc));report['passed']=False
        if decoder is not None:
            from tools.resident_return_decode import decode_window
            decoded=decoder.close();report['decoded_return']=decoded
            transitions=report['transitions']
            if len(transitions)>1:
                first=report['timing'].get('1',{})
                delay=first.get('commit_to_first_qualified_ms',first.get('first_observed_after_completion_ms'))
                if delay is not None:
                    window=decode_window(decoded['samples'],
                        start_ns=max(decoded['warm_ready_ns'] or 0,
                            transitions[0]['committed_ns']+int(max(150,delay+100)*1e6)),
                        end_ns=transitions[-1]['committed_ns']+500_000_000)
                    report['decoded_return']['warm_window']=window
                    report['decoded_return']['warm_drop_events']=[item for item in decoded['drop_events']
                        if window['window_start_ns']<=item['posted_ns']<=window['window_end_ns']]
                    if not window['passed']:report['errors'].append('decoded native return warm window failed')
                else:report['errors'].append('decoded window lacks qualified first source result')
            else:report['errors'].append('decoded window has no native transitions')
            if decoded['errors'] or decoded['decoder_rebuilt']:report['errors'].append('native return decoder fault/rebuild')
            if report['errors']:report['passed']=False
        if thread.is_alive():
            report['passed']=False;report['errors'].append('control fixture did not retire')
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],errors=report['errors'],frames=report['frames'])),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
