"""Explicit PC-side sealed three-host resident maintenance runner.

check is read-only except retained evidence. activate requires the externally
approved exact grant and runs whole-cohort barriers; failures attempt scoped
rollback. No real/serial activation, discovery, GitHub access or source deletion.
Run only from the clean immutable PC candidate. Interrupted forward work may
only roll back, never blindly resume activation.

activate/rollback hold a maintenance lease on the Pi for their whole run
(rpi.display.maintenance): operator inputs are locked and the fault display
is suspended, and the lease expires by itself if this runner dies. --detach
runs the same action as a transient user systemd unit and follows its log,
so a lost terminal or agent session cannot stop a cutover half way.
"""
import argparse
import json
import os
from pathlib import Path
import selectors
import shlex
import subprocess
import sys
import time
import uuid

from tools.resident_cohort import Cohort,HOSTS,checked_grant
from tools.resident_file_transaction import digest,durable_json,safe_root
from tools.resident_host import Maintenance

TARGETS=dict(pc='local',jetson='192.168.0.5',pi='192.168.0.3')
LEASE_PATH='/home/idcs/.local/state/idcs/maintenance.json'  # rpi.display.maintenance, beside the fault log
LEASE_S=900  # longer than any cutover; a dead runner's lock lapses by then
SSH=['ssh','-i','/home/idcs/.ssh/id_ed25519_lan','-o','IPQoS=none','-o','BatchMode=yes','-o','ConnectTimeout=8']


def checked_plan(value,*,source):
    if (not isinstance(value,dict) or set(value)!={'version','grant','commit','source','nodes','sha256'}
            or value.get('version')!=1 or digest({key:item for key,item in value.items() if key!='sha256'})!=value['sha256']):
        raise ValueError('sealed exact three-host runner plan required')
    grant=checked_grant(value['grant']);source=Path(source)
    if (str(source)!=value['source'] or source.parent.name!='IDCS-releases'
            or source!=source.resolve(strict=True) or not source.is_absolute()):raise ValueError('exact immutable runner source required')
    import re
    if not isinstance(value['commit'],str) or not re.fullmatch('[0-9a-f]{40}',value['commit']):raise ValueError('full cohort commit required')
    if not isinstance(value['nodes'],dict) or set(value['nodes'])!=set(HOSTS):raise ValueError('all three explicit nodes required')
    root=source.parent.parent/'deployments/managed'/grant['cohort_id']
    for host,row in value['nodes'].items():
        if (not isinstance(row,dict) or set(row)!={'target','plan'} or row['target']!=TARGETS[host]
                or row['plan']!=str(root/host/'node-plan.json')):raise ValueError('node target/plan outside approved project hosts')
    return value


def host_command(plan,host,*,check=False):
    source=Path(plan['source']);project=source.parent.parent
    python=project/('venv/bin/python3' if host=='pc' else 'bin/python3')
    values=['/usr/bin/env','PYTHONPATH='+str(source),'IDCS_LIVE_CONFIG=/home/idcs/.config/idcs/live.yaml',
        str(python),'-m','tools.resident_host_server','--plan',plan['nodes'][host]['plan']]
    if check:values+=['--check']
    if host=='jetson':values=['sudo','-n',*values]
    if host=='pc':return values
    return [*SSH,'idcs@'+TARGETS[host],shlex.join(values)]


def lease_command(plan,action,*,now=None):
    """Write the Pi maintenance lease atomically; the payload goes on stdin."""
    payload=dict(type='maintenance_lease_v1',release=plan['grant']['cohort_id'],action=action,
        until_wall_s=round((time.time() if now is None else now)+LEASE_S,3))
    directory=os.path.dirname(LEASE_PATH)
    script=(f'umask 077 && mkdir -p {shlex.quote(directory)} && cat > {shlex.quote(LEASE_PATH)}.tmp '
            f'&& mv -f {shlex.quote(LEASE_PATH)}.tmp {shlex.quote(LEASE_PATH)}')
    return [*SSH,'idcs@'+TARGETS['pi'],script],json.dumps(payload)


def set_lease(plan,action):
    argv,payload=lease_command(plan,action)
    subprocess.run(argv,input=payload,text=True,check=True,capture_output=True,timeout=30)


def clear_lease():
    subprocess.run([*SSH,'idcs@'+TARGETS['pi'],'rm -f '+shlex.quote(LEASE_PATH)],
        check=True,capture_output=True,timeout=30)


def detached_command(plan_path,action,artifact,stamp):
    name=f'idcs-cutover-{action}-{stamp}'
    log=artifact/f'cutover-{action}-{stamp}.log';status=artifact/f'cutover-{action}-{stamp}.exit'
    argv=['systemd-run','--user','--quiet','--collect','--unit',name,'-p','WorkingDirectory='+os.getcwd(),
        '-p','StandardOutput=append:'+str(log),'-p','StandardError=append:'+str(log),
        '--setenv','IDCS_CUTOVER_STATUS='+str(status),
        sys.executable,'-u','-m','tools.resident_cutover','--plan',str(plan_path),'--action',action]
    return name,argv,log,status


def run_detached(plan_path,action,artifact,*,poll_s=.5):
    """Start the cutover as its own unit; follow its log until it writes its exit code."""
    name,argv,log,status=detached_command(plan_path,action,artifact,time.strftime('%Y%m%dT%H%M%S'))
    subprocess.run(argv,check=True)
    print(f'running detached as {name} (log {log}); stopping this terminal does not stop it',flush=True)
    offset=0
    while True:
        done=status.exists()
        if log.exists():
            with log.open('rb') as handle:
                handle.seek(offset);chunk=handle.read();offset+=len(chunk)
            if chunk:sys.stdout.write(chunk.decode(errors='replace'));sys.stdout.flush()
        if done:return int(status.read_text().strip() or 1)
        time.sleep(poll_s)


class JsonProcess:
    """Bounded line protocol; partial stdout is not a completed receipt."""
    def __init__(self,argv,*,cwd,stderr,timeout_s=30):
        self.process=subprocess.Popen(argv,cwd=cwd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr)
        self.buffer=b'';self.usable=True
        try:self.hello=self.receive(timeout_s)
        except BaseException:self.close();raise

    def receive(self,timeout_s):
        deadline=time.monotonic()+timeout_s
        selector=selectors.DefaultSelector();selector.register(self.process.stdout,selectors.EVENT_READ)
        try:
            while True:
                if b'\n' in self.buffer:
                    line,self.buffer=self.buffer.split(b'\n',1)
                    if len(line)>8_388_608:raise RuntimeError('host reply too large')
                    value=json.loads(line)
                    if not isinstance(value,dict):raise RuntimeError('host reply is not an object')
                    return value
                if len(self.buffer)>8_388_608:raise RuntimeError('host reply too large')
                remaining=deadline-time.monotonic()
                if remaining<=0 or not selector.select(remaining):raise TimeoutError('host response deadline; delivery unknown')
                chunk=os.read(self.process.stdout.fileno(),65_536)
                if not chunk:raise RuntimeError('host endpoint exited/EOF before complete receipt')
                self.buffer+=chunk
        except BaseException:self.usable=False;raise
        finally:selector.close()

    def call(self,request):
        if not self.usable or self.process.poll() is not None:raise RuntimeError('host endpoint is not reusable')
        print(request['phase']+'/'+request['host'],flush=True)
        try:
            self.process.stdin.write((json.dumps(request,allow_nan=False)+'\n').encode());self.process.stdin.flush()
            return self.receive(90)
        except BaseException:self.usable=False;raise

    def close(self):
        self.usable=False
        try:self.process.stdin.close()
        except (OSError,ValueError):pass
        try:self.process.wait(5)
        except subprocess.TimeoutExpired:
            # Drop this channel, never reuse an unknown delayed receipt. A
            # replacement server must obtain the same host-wide flock before
            # rollback can do anything, even if remote cleanup is still busy.
            self.process.terminate()
            try:self.process.wait(5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(5)
        self.process.stdout.close()


def connect(plan,host,artifact,*,retry=False):
    deadline=time.monotonic()+(90 if retry else 30);last=None
    while time.monotonic()<deadline:
        path=artifact/(host+'-channel-'+uuid.uuid4().hex+'.log')
        with path.open('xb') as log:
            try:
                remote=JsonProcess(host_command(plan,host),cwd=plan['source'],stderr=log)
                if remote.hello!=dict(type='resident-host-ready',host=host,cohort_id=plan['grant']['cohort_id'],
                        commit=plan['commit'],physical_authority=False):
                    remote.close();raise RuntimeError('foreign host session/source handshake')
                return remote
            except (RuntimeError,TimeoutError,OSError) as exc:
                last=exc
                if not retry:raise
        time.sleep(.2)
    raise RuntimeError('host maintenance session unavailable: '+str(last))


def main(argv=None):
    status=os.environ.get('IDCS_CUTOVER_STATUS')
    if status is None:return _main(argv)
    code=1
    try:
        code=_main(argv)
        return code
    finally:
        # Written last, even after a crash: the follower's only end signal.
        Path(status).write_text(str(code)+'\n')


def _main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--action',choices=('check','activate','rollback'),required=True)
    parser.add_argument('--detach',action='store_true',help='run activate/rollback as a user systemd unit')
    args=parser.parse_args(argv)
    if sys.platform!='linux':parser.error('run the sealed maintenance runner on the project PC Linux host')
    if args.plan.is_symlink():parser.error('linked runner plan refused')
    plan=checked_plan(json.loads(args.plan.read_text()),source=Path(__file__).resolve().parents[1])
    artifact=safe_root(args.plan.resolve().parent)
    expected=Path(plan['source']).parent.parent/'deployments/managed'/plan['grant']['cohort_id']/'cohort-plan.json'
    if args.plan.resolve()!=expected:parser.error('runner plan must live in exact retained cohort artifact')
    if args.detach:
        if args.action=='check':parser.error('--detach is for activate/rollback')
        return run_detached(args.plan.resolve(),args.action,artifact)
    if args.action in ('check','activate'):
        checks={}
        for host in HOSTS:
            result=subprocess.run(host_command(plan,host,check=True),cwd=plan['source'],text=True,capture_output=True,timeout=90)
            checks[host]=dict(code=result.returncode,stdout=result.stdout,stderr=result.stderr)
        durable_json(artifact/('preflight-'+uuid.uuid4().hex+'.json'),checks)
        if any(row['code'] for row in checks.values()):raise RuntimeError('read-only preflight refused; no service actions')
        if args.action=='check':print(json.dumps(dict(checked=True,service_actions=False)));return 0
    journal=artifact/'cohort-state.json';remotes={};cohort=None
    with Maintenance(artifact/'resident-maintenance.lock'):
        if journal.is_symlink():raise ValueError('linked cohort journal refused')
        previous=None if not journal.exists() else json.loads(journal.read_text())
        if args.action=='activate' and previous is not None:raise ValueError('existing cutover journal requires rollback, never forward replay')
        if args.action=='rollback' and previous is None:raise ValueError('no recorded cutover to restore')
        try:
            # Inputs locked before any service action. Activation needs it;
            # a rollback goes on without it rather than stay half switched.
            try:set_lease(plan,args.action)
            except (subprocess.SubprocessError,OSError) as exc:
                if args.action=='activate':raise RuntimeError('maintenance lock not set; no service actions: '+str(exc))
                print('maintenance lock not set: '+str(exc),flush=True)
            for host in HOSTS:remotes[host]=connect(plan,host,artifact,retry=args.action=='rollback')
            cohort=Cohort(remotes,plan['grant'],lambda state:durable_json(journal,state),previous=previous)
            try:result=cohort.activate() if args.action=='activate' else cohort.rollback()
            except Exception as failure:
                if args.action!='activate':raise
                durable_json(artifact/('activation-failure-'+uuid.uuid4().hex+'.json'),
                    dict(error=str(failure),cohort_state=cohort.state,physical_authority=False))
                print('activation refused: '+str(failure),flush=True)
                if cohort.state.get('mutations_started'):
                    for host in HOSTS:
                        remote=remotes[host]
                        if not remote.usable or remote.process.poll() is not None:
                            remote.close();remotes[host]=connect(plan,host,artifact,retry=True)
                    cohort.hosts=dict(remotes)
                result=cohort.rollback()
                print(json.dumps(dict(accepted=False,restored=result['status']=='restored',status=result['status'])),flush=True)
                return 1
            print(json.dumps(dict(accepted=result['status']=='accepted',status=result['status'],hardware_qualified=False)),flush=True)
            return 0
        finally:
            for remote in remotes.values():remote.close()
            try:clear_lease()
            except (subprocess.SubprocessError,OSError) as exc:
                print(f'maintenance lock not cleared ({exc}); it expires within {LEASE_S}s',flush=True)


if __name__=='__main__':raise SystemExit(main())
