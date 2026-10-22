"""Bounded isolated startup/config/console/recording test (POSIX).

No native video, serial, GPIO, service commands or armed publisher. Uses fresh
loopback ports and separate temporary config state for both logical hosts.
The only transition is Standby -> Standby (disabled/shadow), never a motor mode.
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


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if os.name!='posix':parser.error('run this IPC/process integration on Linux')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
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
    import yaml
    overlay=scratch/'ports.yaml'
    overlay.write_text(yaml.safe_dump(dict(net={
        'zmq_operator_command':wire['commands'],'zmq_operator_selection':wire['selection'],
        'zmq_operator_pc':wire['pc'],'zmq_config_link':wire['config'],'zmq_sim_activity':wire['activity'],
        'zmq_perception_v2':wire['perception'],'zmq_return_frame_identity':wire['roi']},
        operator=dict(state_file=str(scratch/'operator-state.json')))))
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
        start('operator','jetson.resident_operator',[*configs,'--controller-owner',wire['controller'],
            '--bridge-owner',wire['bridge'],'--perception-owner',wire['native'],'--pose',wire['pose'],
            '--snapshots',wire['snapshots'],
            '--mode-bind',wire['mode'],'--source-clock-bind',wire['clock'],'--pc-aux-bind',wire['aux'],
            '--recorder-owner',wire['record_jetson'],'--pc-clock-bind',wire['clock_peer']], 'jetson')
        start('pc','pc.mode_agent',[*configs,'--resident','--renderer-owner',wire['renderer'],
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
            if status['state']['runtime']['revision']!=1:raise AssertionError('recording changed runtime epoch')
            recording.append(aux)
        report.update(state=state,pids={name:child.pid for name,child in children.items()},wire=wire,
            recording=recording,
            shared_state={host:json.loads((scratch/host/'config-shared.json').read_text())
                for host in ('jetson','pc')},passed=True)
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        # Coordinator first: its stop receipts complete while consumers exist.
        for name in ('operator','pc','controller','bridge','recorder_jetson','recorder_pc'):
            child=children.get(name)
            if child is None:continue
            if child.poll() is None:child.terminate()
            try:code=child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill();code=child.wait(5);report['errors'].append(name+' shutdown required kill')
            if code!=0:report['errors'].append(f'{name} exit {code}')
        for log in logs.values():log.close()
        context.term()
        report['passed']=report['passed'] and not report['errors']
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],errors=report['errors'],scratch=str(scratch))))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
