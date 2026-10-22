"""Bounded cross-host control-plane canary with explicitly software-only owners.

No native video, panel publisher, installed-unit operation or physical backend.
Run server on Jetson and PC on the host; the PC initiates every connection.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import socket
import time
import uuid


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role',choices=('server','pc'),required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--clock-endpoint',help='dedicated outbound clock lane, same PC process session')
    parser.add_argument('--duration-s',type=float,default=25)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--return-register',action='store_true',help='also verify TCP-peer-scoped PC return address, no video delivery')
    args=parser.parse_args(argv)
    if not 0<args.duration_s<=30:parser.error('duration must be (0,30s]')
    report=dict(passed=False,host=socket.gethostname(),python=platform.python_version(),
        role=args.role,physical=False,scope='outbound runtime protocol, software owners, actual clock exchanges',errors=[])
    try:
        if args.role=='pc':run_pc(args,report)
        else:run_server(args,report)
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    return 0 if report['passed'] else 1


def run_pc(args,report):
    from pc.runtime_pc_agent import RuntimePcAgent,local_return_receiver
    from pc.resident_sim import ResidentSimRenderer
    from pc.sim_camera import SimCamera
    owner=ResidentSimRenderer(SimCamera(160,90,renderer_name='cpu'),dict(single={},swarm={}))
    calls=[]
    def call(role,command,**kwargs):
        calls.append(dict(role=role,phase=command.phase,request_id=command.request_id))
        return owner.handle(command,now_ns=time.monotonic_ns())
    session=uuid.uuid4().hex
    agent=RuntimePcAgent(args.endpoint,'tcp://127.0.0.1:25562',call=call,session=session,
        allowed_roles={'renderer'} if args.clock_endpoint else {'renderer','clock'},
        return_receiver=local_return_receiver(args.endpoint,25596,25597) if args.return_register else None)
    timing=(None if not args.clock_endpoint else RuntimePcAgent(args.clock_endpoint,
        'tcp://127.0.0.1:25562',allowed_roles={'clock'},session=session))
    try:
        agent.start();deadline=time.monotonic()+args.duration_s
        if timing is not None:timing.start()
        while time.monotonic()<deadline:time.sleep(.02)
        report.update(calls=calls,session=agent.worker.session,polls=agent.worker.sequence,
            peer_seen=agent.last_reply_ns is not None,passed=len(calls)>=8,
            clock_peer_seen=None if timing is None else timing.last_reply_ns is not None)
    finally:
        if timing is not None:timing.close()
        agent.close()


def run_server(args,report):
    import zmq
    from common.config import load_config_bundle,resolve_config_paths
    from common.control import ControlConfig
    from common.runtime_state import RuntimeSelection
    from jetson.control.resident import ResidentControlProfile
    from jetson.control.resident_runtime import SoftwareControllerOwner
    from jetson.control.clock_poller import exchange_clock
    from jetson.deepstream.runtime_session import ResidentPerceptionSession
    from jetson.motion.runtime import SoftwareMotionOwner
    from jetson.runtime_pc_channel import RuntimePcChannel
    from jetson.runtime_pc_server import RuntimePcServer
    from jetson.runtime_transaction import RuntimeTransaction
    config=load_config_bundle(resolve_config_paths(Path(__file__).resolve().parents[1]/'configs/base')).mutable_copy()
    owners=dict(controller=SoftwareControllerOwner(ControlConfig.from_raw_config(config,(1280,720))),
        bridge=SoftwareMotionOwner(),perception=ResidentPerceptionSession(lambda selection,token:selection,lambda *args:None))
    channel=RuntimePcChannel(allowed_roles={'renderer'} if args.clock_endpoint else {'renderer','clock'})
    server=RuntimePcServer(channel,args.endpoint,
        clock_endpoint=None if args.clock_endpoint else 'tcp://127.0.0.1:25591')
    clock_channel=None if not args.clock_endpoint else RuntimePcChannel(allowed_roles={'clock'})
    timing=(None if clock_channel is None else RuntimePcServer(clock_channel,args.clock_endpoint,
        clock_endpoint='tcp://127.0.0.1:25591',expected_peer=lambda:channel.peer_session))
    context=zmq.Context()
    def call(role,command):
        if role=='renderer':return channel.call(role,command,timeout_s=.5,include_peer=True)
        return owners[role].handle(command,now_ns=time.monotonic_ns())
    transaction=RuntimeTransaction(call)
    try:
        server.start();deadline=time.monotonic()+args.duration_s
        if timing is not None:timing.start()
        while not channel.online() or clock_channel is not None and not clock_channel.online():
            if time.monotonic()>=deadline:raise TimeoutError('PC outbound peer unavailable')
            time.sleep(.01)
        registered_peer,registered_receiver=channel.registered_return()
        if args.return_register and registered_receiver is None:raise AssertionError('actual TCP peer return address was not registered')
        transitions=[]
        for source,scene,processing in (('sim','single','yolo'),('sim','swarm','roi'),
                ('camera','single','roi'),('sim','single','yolo'),('none','single','yolo')):
            started=time.monotonic_ns()
            state=transaction.transition(str(uuid.uuid4()),transaction.coordinator.revision,
                RuntimeSelection(source=source,scene=scene,processing=processing),
                ResidentControlProfile(source_clock='pc_monotonic' if source=='sim' else 'jetson_monotonic'),
                expected_session=transaction.coordinator.session)
            if state['error'] or state['selection']['source']!=source:raise RuntimeError(str(state))
            if not state['inhibited'] or not owners['bridge'].inhibited:raise AssertionError('shadow fixture granted motion')
            transitions.append(dict(source=source,scene=scene,processing=processing,
                elapsed_ns=time.monotonic_ns()-started,owners=state['owners']))
        samples=[]
        for _ in range(20):
            sample=exchange_clock(context,'tcp://127.0.0.1:25591')
            if sample is not None:samples.append(asdict(sample))
            time.sleep(.01)
        if len(samples)<10:raise AssertionError('insufficient actual timestamp exchanges')
        widths=[sample['offset_max_ns']-sample['offset_min_ns'] for sample in samples]
        if sorted(widths)[len(widths)//2]>15_000_000:
            raise AssertionError('clock proxy median uncertainty interval exceeds existing15ms policy')
        if server.errors:raise RuntimeError(str(server.errors))
        report.update(passed=True,transitions=transitions,clock_samples=samples,
            clock_width_median_ns=sorted(widths)[len(widths)//2],peer_session=channel.peer_session,
            clock_peer_session=None if clock_channel is None else clock_channel.peer_session,
            return_registration=None if registered_receiver is None else registered_receiver.model_dump())
    finally:
        if timing is not None:timing.close()
        server.close();context.term()


if __name__=='__main__':raise SystemExit(main())
