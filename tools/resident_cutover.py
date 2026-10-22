"""Explicit PC-side sealed three-host resident maintenance runner.

check is read-only except retained evidence. activate requires the externally
approved exact grant and runs whole-cohort barriers; failures attempt scoped
rollback. No real/serial activation, discovery, GitHub access or source deletion.
Run only from the clean immutable PC candidate. Interrupted forward work may
only roll back, never blindly resume activation.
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
    return ['ssh','-i','/home/idcs/.ssh/id_ed25519_lan','-o','IPQoS=none','-o','BatchMode=yes',
        '-o','ConnectTimeout=8','idcs@'+TARGETS[host],shlex.join(values)]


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
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--action',choices=('check','activate','rollback'),required=True);args=parser.parse_args(argv)
    if sys.platform!='linux':parser.error('run the sealed maintenance runner on the project PC Linux host')
    if args.plan.is_symlink():parser.error('linked runner plan refused')
    plan=checked_plan(json.loads(args.plan.read_text()),source=Path(__file__).resolve().parents[1])
    artifact=safe_root(args.plan.resolve().parent)
    expected=Path(plan['source']).parent.parent/'deployments/managed'/plan['grant']['cohort_id']/'cohort-plan.json'
    if args.plan.resolve()!=expected:parser.error('runner plan must live in exact retained cohort artifact')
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


if __name__=='__main__':raise SystemExit(main())
