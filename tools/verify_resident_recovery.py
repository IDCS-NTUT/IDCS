"""Bounded software owner-restart canary, no video/GPIO/services/devices.

Fresh private ports; actual controller/bridge subprocesses. Perception is an
explicit empty in-process double. Camera+fake motion is a labelled diagnostic,
not a physical image loop. No target or synthetic armed panel is ever supplied.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    from common.runtime_ipc import OwnerCommand
    from common.runtime_rpc import LocalOwnerRpc
    from common.runtime_state import RuntimeSelection
    from jetson.control.resident import ResidentControlProfile
    from jetson.deepstream.runtime_session import ResidentPerceptionSession
    from jetson.runtime_transaction import RuntimeTransaction
    ports=set()
    def endpoint():
        while True:
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            if port not in ports:ports.add(port);return f'tcp://127.0.0.1:{port}'
    wire={name:endpoint() for name in ('bridge','controller','pose','intents','panel','snapshots')}
    children={};logs=[];report=dict(passed=False,physical=False,errors=[],restarts=[],wire=wire,
        scope='software owner lifecycle only; empty perception, no panel publisher/video/hardware')
    local=LocalOwnerRpc({name:wire[name] for name in ('bridge','controller')})
    perception=ResidentPerceptionSession(lambda selection,token:selection,lambda *args:None)
    def call(role,command):
        if role=='perception':return perception.handle(command,now_ns=time.monotonic_ns())
        return local(role,command)
    transaction=RuntimeTransaction(call)
    def status(role):return local(role,OwnerCommand(request_id=uuid.uuid4().hex,phase='status'),timeout_s=.2)
    def start(role,index):
        module='jetson.motion.runtime' if role=='bridge' else 'jetson.control.resident_runtime'
        extra=['--commands',wire[role],'--pose',wire['pose'],'--intents',wire['intents'],
            '--duration-s','25']
        if role=='controller':extra+=['--config',str(root/'configs/base'),
            '--panel',wire['panel'],'--snapshots',wire['snapshots']]
        stream=(args.output/f'{role}-{index}.log').open('w');logs.append(stream)
        children[role]=subprocess.Popen([sys.executable,'-m',module,*extra],cwd=root,
            env=dict(os.environ,IDCS_LIVE_CONFIG=str(args.output/'isolated-live.yaml')),
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            if children[role].poll() is not None:raise RuntimeError(role+' exited at startup')
            try:
                value=status(role)
                if value['real_capable'] is not False:raise AssertionError('not software-only')
                return value
            except TimeoutError:time.sleep(.01)
        raise TimeoutError(role+' startup deadline')
    def stop_child(role):
        child=children.get(role)
        if child is None:return
        if child.poll() is None:child.terminate()
        try:child.wait(3)
        except subprocess.TimeoutExpired:child.kill();child.wait(3)
    selection=RuntimeSelection(source='camera',backend='simulated',execution='active')
    profile=ResidentControlProfile()
    def transition():
        result=transaction.transition(str(uuid.uuid4()),transaction.coordinator.revision,selection,
            profile,expected_session=transaction.coordinator.session)
        if result['error'] or result['inhibited']:raise AssertionError(str(result))
        return result
    try:
        start('bridge',0);start('controller',0);state=transition()
        report['initial']=state
        for index,role in enumerate(('controller','bridge'),1):
            old=children[role].pid;old_epoch=state['token']['backend_epoch']
            stop_child(role);replacement=start(role,index)
            if replacement['pid']==old:raise AssertionError('fixture did not replace process')
            transaction.maintain()
            if not transaction.error or not transaction.coordinator.inhibited:
                raise AssertionError('replacement escaped monitor fence')
            bridge=status('bridge')
            if not bridge['inhibited'] or bridge['stopped'] is not True:
                raise AssertionError('fake bridge was not stopped on owner loss')
            # Monitoring alone remains faulted; only this deliberate fresh
            # transition may reconcile replacement software peers and recover.
            transaction.maintain()
            state=transition()
            if state['token']['backend_epoch']<=old_epoch:raise AssertionError('reused old control epoch')
            if state['owners'][role]!=replacement['pid']:raise AssertionError('replacement PID not bound')
            report['restarts'].append(dict(role=role,old_pid=old,new_pid=replacement['pid'],
                state=state,bridge_stopped_before_retry=bridge))
        report['passed']=True
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        transaction.coordinator.inhibited=True
        if all(name in children and children[name].poll() is None for name in ('controller','bridge')):
            report['shutdown_stop_errors']=transaction._stop(uuid.uuid4().hex)
        for role in ('controller','bridge'):stop_child(role)
        for stream in logs:stream.close()
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],errors=report['errors'],restarts=len(report['restarts']))))
    return 0 if report['passed'] and not report['errors'] else 1


if __name__=='__main__':raise SystemExit(main())
