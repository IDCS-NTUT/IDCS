"""Four physical host wrapper around the established resident barriers.

PC-role ownership is sealed into each release. Full plans include both PCs.
The explicit laptop-absent plan runs each barrier on the three available hosts
with the prior PC selection sealed verbatim; the inactive desktop stays stopped. The
existing lifecycle proves fake-only Jetson ownership and never starts serial.
Snapshots are content sealed with a retained baseline commit and patch.
The original candidate6 operation did not authorize Git commits; a later source
commit still requires fresh per-host seals and capture. No automatic host failover.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

from common.pc_host import checked_selection
from tools.resident_file_transaction import digest, durable_json, record
from tools.resident_cohort import FORWARD, RESTORE
from tools.resident_cutover import JsonProcess, set_lease, clear_lease
from tools.resident_host import Host, Maintenance
from tools.resident_host_files import HostFiles
from tools.resident_manifest import ManifestPublisher
from tools.resident_service_lifecycle import ServiceLifecycle
from tools.resident_source_proof import hash_file
from tools.resident_config_readiness import ConfigProbe
from tools.resident_health import HostHealth
from tools.resident_host_server import review_config, previous_stability

HOSTS = ('jetson', 'desktop', 'laptop', 'pi')
ABSENT_APPROVALS = ('user:codex-pc-absent-20261118', 'user:claude-f5-baud-20261122')
# User 2026-11-24: "more flexibility, allow any host on a priority and not fixed setting" -- interim step: the
# desktop may be the active PC host while the offline laptop is deferred (priority desktop, then laptop).
DESKTOP_ACTIVE_APPROVAL = 'user:claude-pc-desktop-20261124'
# Full four-host (both PCs) cutovers. 2026-11-25: user asked for the laptop as active PC host
# ("test the entire suite of operations using the laptop as host").
FOUR_HOST_APPROVALS = ('user:codex-two-pc-hosts-20261117', 'user:codex-pi-laptop-20261118',
                       'user:claude-pc-laptop-20261125')


def desktop_active_deferred(value):
    return (value.get('deferred_pc') == 'laptop' and value['selection']['active_pc_host'] == 'desktop'
            and value['approval_ref'] == DESKTOP_ACTIVE_APPROVAL)
ABSENT_APPROVAL = ABSENT_APPROVALS[0]
PRESENT_HOSTS = ('jetson', 'desktop', 'pi')


def participants(plan):
    return PRESENT_HOSTS if plan.get('deferred_pc') == 'laptop' else HOSTS


def checked_plan(value):
    if digest({k:v for k,v in value.items() if k != 'sha256'}) != value.get('sha256'):
        raise ValueError('changed four-host plan')
    checked_selection(value['selection'])
    approval = value['approval_ref']
    deferred = 'deferred_pc' in value
    if deferred and desktop_active_deferred(value):
        pass
    elif deferred:
        if (value['deferred_pc'] != 'laptop' or approval not in ABSENT_APPROVALS
                or value['selection']['active_pc_host'] != 'laptop'
                or value['selection']['operation'] != 'pi-laptop-20261118-candidate6-sealed'):
            raise ValueError('deferred laptop requires the approved, unchanged candidate6 selection')
    elif approval not in FOUR_HOST_APPROVALS:
        raise ValueError('software-only handoff scope required')
    if value.get('version') != 1 or set(value.get('nodes', {})) != set(participants(value)):
        raise ValueError('exact explicit physical participants required')
    registry={'desktop':('local','/home/idcs'), 'laptop':('tankman@192.168.0.4','/home/tankman'),
              'jetson':('idcs@192.168.0.5','/home/idcs'), 'pi':('idcs@192.168.0.3','/home/idcs')}
    for name, node in value['nodes'].items():
        target,home=registry[name]
        if (node['target']!=target or node['config_dir']!=home+'/.config/idcs'
                or node['unit_dir']!=('/etc/systemd/system' if name=='jetson' else home+'/.config/systemd/user')):
            raise ValueError('physical host destination differs from handoff')
        if node['physical_host'] != name or node['enabled'] != (name not in ('desktop','laptop') or name == value['selection']['active_pc_host']):
            raise ValueError('active PC host membership differs')
        source = Path(node['package']['release_path'])
        if not source.is_absolute() or source.parent.name != 'IDCS-releases':
            raise ValueError('immutable per-host release required')
        if node['artifact'] != str(source.parent.parent/'deployments/managed'/value['operation']/name):
            raise ValueError('scoped node artifact required')
        if digest({k:v for k,v in node['package'].items() if k != 'package_sha256'}) != node['package']['package_sha256']:
            raise ValueError('changed node package')
    return value


class SnapshotSource:
    """Re-read executable/config bytes; separately review external native assets."""
    def __init__(self, node, selection):
        self.node, self.selection = node, selection
        self.source = Path(node['package']['release_path'])
        self._files = {}
        self._directories = None
        self._seen = {}
    def _stat(self, path):
        st=path.stat()
        identity=(st.st_dev,st.st_ino,st.st_mode,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        self._seen.setdefault(identity, time.monotonic_ns())
        return identity
    def _settled(self, identity):
        # Establish an unchanged interval on this process's monotonic clock.
        # A rebooted host may have an RTC behind the release's wall timestamps.
        # Never cache a newly observed identity, including quantized ctime.
        now = time.monotonic_ns()
        first = self._seen.setdefault(identity, now)
        return now-first > 2_000_000_000
    def _unchanged_hash(self,path,expected):
        # ctime and inode invalidate even an edit that preserves size/mtime.
        # A changed file is rehashed; a new process always starts with no cache.
        identity=self._stat(path)
        if self._files.get(str(path))!=identity or not self._settled(identity):
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise RuntimeError('sealed source/asset changed: '+str(path))
            if self._stat(path)!=identity:
                raise RuntimeError('source changed during integrity inspection')
            self._files[str(path)]=identity
    def __call__(self):
        n=self.node; source=self.source
        if source != source.resolve(strict=True):
            raise ValueError('linked candidate release')
        seal=json.loads((source/'deploy/source-seal.json').read_text())
        if digest(seal) != n['source_seal_sha256']:
            raise ValueError('source seal changed')
        if json.loads((source/'deploy/active-pc-host.json').read_text()) != self.selection:
            raise ValueError('active host selection differs')
        paths=seal['files']
        if self._directories is None or any(self._stat(Path(p))!=identity or not self._settled(identity) for p,identity in self._directories.items()):
            objects=list(source.rglob('*'))
            actual={p.relative_to(source).as_posix() for p in objects if p.is_file() and p.suffix in ('.py','.yaml','.yml','.service','.target','.json','.c','.cpp','.h') and '__pycache__' not in p.parts and '.git' not in p.parts}
            expected={p for p in paths if Path(p).suffix in ('.py','.yaml','.yml','.service','.target','.json','.c','.cpp','.h')}
            if actual-{'deploy/source-seal.json'} != expected:
                raise RuntimeError('unsealed executable/config source')
            self._directories={str(p):self._stat(p) for p in [source,*objects] if p.is_dir() and '__pycache__' not in p.parts and '.git' not in p.parts}
        for name,sha in paths.items():
            self._unchanged_hash(source/name,sha)
        for rows in n['assets'].values():
            for row in rows:
                path=Path(row['path'])
                if str(path.resolve(strict=True))!=row['resolved']:
                    raise RuntimeError('external asset target differs: '+str(path))
                self._unchanged_hash(path,row['sha256'])
        return True


class InactiveHost(Host):
    """An inactive PC cannot pass a phase by starting a parked sender."""
    def call(self, request):
        phase=request['phase']
        if phase not in ('start_new','verify_new','publish'):
            return super().call(request)
        self._request(request)
        life=self.lifecycle
        life.safety(allow_fake=False)
        life.verify_quiesced()
        self._files().verify(candidate=True)
        proof=dict(real_permission_absent=True,physical_authority=False,inactive_pc=True,
            old_owners_absent=True,new_owners_absent=True)
        if phase=='start_new':
            proof.update(fake_only=True,serial_inactive=True)
        elif phase=='verify_new':
            proof.update(owner_sources_match=True,stable=True,standby=True,authority_inhibited=True,commit=self.commit)
        else:
            # Publication is explicitly inactive, with no invented PID/readiness claims.
            publisher=self.publisher
            publication=publisher._publish(request['request_id'],dict(role='pc',status='inactive-pc-host',
                source=str(life.source),commit=self.commit,active_pc_host=self.active_pc_host,
                cohort_id=self.grant['cohort_id'],units={},hardware_qualified=False),before=publisher.plan['before'])
            proof.update(manifest_matches=publication['published'])
        reply={k:v for k,v in request.items() if k!='kind'}
        reply.update(ok=True,proof=proof)
        self.save(dict(request=request,state='complete',reply=reply,physical_authority=False))
        return reply


def previous_health(life, owners, *, status=None):
    """Fresh rollback source proof plus the previous PC renderer's actual RPC.

    A live PID can be hung in cleanup after a failed bind. Do not publish that
    as a healthy PC restoration; the private RPC must name the current owner.
    """
    proof=previous_stability(life,owners)
    if life.host=='pc' and 'idcs-sim-runtime.service' in owners:
        from common.runtime_rpc import LocalOwnerRpc
        from common.runtime_ipc import OwnerCommand
        status=status or LocalOwnerRpc({'renderer':'tcp://127.0.0.1:25562'})
        command=OwnerCommand(request_id=uuid.uuid4().hex,phase='status')
        reply=status('renderer',command)
        if (not isinstance(reply,dict) or reply.get('ok') is not True
                or reply.get('request_id')!=command.request_id or reply.get('owner')!='renderer'
                or reply.get('pid')!=owners['idcs-sim-runtime.service']['pid']):
            raise RuntimeError('previous PC renderer RPC/owner restoration unconfirmed')
        proof=dict(proof,renderer_rpc_confirmed=True)
    return proof


def compose(plan, name, maintenance):
    n=plan['nodes'][name]; package=n['package']; source=Path(package['release_path'])
    os.chdir(source); os.environ['IDCS_LIVE_CONFIG']=str(Path(n['config_dir'])/'live.yaml')
    os.environ['IDCS_PC_HOST_SELECTION']=str(source/'deploy/active-pc-host.json')
    artifact=Path(n['artifact']);artifact.mkdir(parents=True,exist_ok=True)
    events=artifact/'events';events.mkdir(exist_ok=True)
    logical='pi' if package['host']=='rpi' else package['host']
    grant=dict(cohort_id=plan['operation'],kind='software-only-maintenance-and-fake-unit-activation',
        approval_ref=plan['approval_ref'],packages={h:package['package_sha256'] if h==logical else '0'*64 for h in ('pc','jetson','pi')})
    src=SnapshotSource(n,plan['selection'])
    life=ServiceLifecycle(package,grant,src)
    files_path=artifact/'files'
    def files():
        if files_path.exists():
            return HostFiles(files_path)
        return HostFiles.prepare(package,files_path,unit_dir=Path(n['unit_dir']),config_dir=Path(n['config_dir']),
            overlay_after=n['overlay_after'],boot_links=n['boot_links'],unit_owner=tuple(n['unit_owner']))
    if (files_path/'host-files.json').exists():
        life.bind_files(files())
    archive=source.parent.parent/'deployments/resident-manifest-archives'/plan['operation']/name
    archive.parent.mkdir(parents=True,exist_ok=True)
    publisher=ManifestPublisher(archive) if archive.exists() else ManifestPublisher.prepare(archive,
        source.parent.parent/'deployments/managed',logical,grant,owner=tuple(n['manifest_owner']))
    # A re-staged release keeps its cohort name but gets new package hashes; an archive left by an earlier
    # attempt then refused every publish ('foreign/stale host verification', candidate50 2026-11-24). Refuse it
    # here, before any mutation, with the cause (clean_failed_release.sh moves archives aside).
    if publisher.grant!=grant:
        raise ValueError('manifest archive '+str(archive)+' belongs to an earlier staging of this cohort; move it aside')
    config=ConfigProbe(source,logical,Path(n['config_dir']),
        deferred_pc=name=='jetson' and plan.get('deferred_pc')=='laptop')
    health=HostHealth(life,config,'tcp://127.0.0.1:5590' if logical=='jetson' else 'tcp://192.168.0.5:5590',
        coordinator_source=plan['nodes']['jetson']['package']['release_path'])
    klass=Host if n['enabled'] else InactiveHost
    host=klass(life,grant,plan['baseline_commit'],prepare_files=files,publisher=publisher,readiness=health,
        previous_readiness=lambda owners:previous_health(life,owners),
        review=lambda:review_config(dict(package=package,overlay_after=n['overlay_after'])),
        maintenance_held=maintenance.held,save=lambda event:durable_json(events/(uuid.uuid4().hex+'.json'),event))
    host.active_pc_host=plan['selection']['active_pc_host']
    return host


def node_command(plan, name, action):
    n=plan['nodes'][name]; source=n['package']['release_path']
    values=['env','PYTHONPATH='+source,'PYTHONDONTWRITEBYTECODE=1',n['python'],'-u','-m','tools.pc_host_cutover',
        '--plan',n['plan_path'],'--node',name,'--action',action]
    if name=='jetson':values=['sudo','-n',*values]
    return values if n['target']=='local' else [*plan['ssh'],n['target'],shlex.join(values)]


def node_main(plan,name,action):
    n=plan['nodes'][name];source=Path(__file__).resolve().parents[1]
    if str(source)!=n['package']['release_path']:
        raise ValueError('wrong node source')
    if action=='check':
        SnapshotSource(n,plan['selection'])()
        os.environ['IDCS_PC_HOST_SELECTION']=str(source/'deploy/active-pc-host.json')
        os.environ['IDCS_LIVE_CONFIG']=str(Path(n['config_dir'])/'live.yaml');os.chdir(source)
        review_config(dict(package=n['package'],overlay_after=n['overlay_after']))
        print(json.dumps(dict(checked=True,host=name,service_actions=False)));return 0
    if action!='serve':raise ValueError('node supports check/serve only')
    with Maintenance(source.parent.parent/'deployments/managed/resident-maintenance.lock') as maintenance:
        host=compose(plan,name,maintenance)
        print(json.dumps(dict(ready=True,physical_host=name,plan_sha256=plan['sha256'])),flush=True)
        while True:
            line=sys.stdin.readline(8_388_609)
            if not line:return 0
            try:
                request=json.loads(line)
                if request['physical_host']!=name or request['plan_sha256']!=plan['sha256']:
                    raise ValueError('foreign physical host request')
                request={k:v for k,v in request.items() if k not in ('physical_host','plan_sha256')}
                reply=host.call(request)
            except Exception as e:reply=dict(ok=False,error=repr(e))
            print(json.dumps(reply),flush=True)


def verify_deferred_pc(plan, path):
    from tools.resident_readiness import operator_request

    state = operator_request('tcp://192.168.0.5:5590')['state']
    if desktop_active_deferred(plan):
        # The desktop's PC lanes may be online; the laptop stays absent. Motion state checks still apply.
        runtime = state.get('runtime') or {}
        selection = runtime.get('selection') or {}
        if (selection.get('backend') not in ('disabled', None) or runtime.get('busy') is not None
                or state.get('motors_live') is not False):
            raise RuntimeError('desktop-active cutover requires Standby with motors not live')
        return state
    previous_path = path.parent.parent / plan['selection']['operation'] / 'four-host-plan.json'
    previous = checked_plan(json.loads(previous_path.read_text()))
    if previous['selection'] != plan['selection']:
        raise RuntimeError('sealed PC selection differs from installed candidate6')
    runtime = state.get('runtime') or {}
    selection = runtime.get('selection') or {}
    if (state.get('pc_connected', state.get('pc_online')) is not False
            or state.get('clock_peer_online') is not False
            or (state.get('auxiliary') or {}).get('pc_online') is not False
            or selection.get('source') != 'none' or selection.get('backend') != 'disabled'
            or runtime.get('inhibited') is not True or runtime.get('busy') is not None
            or runtime.get('error') or state.get('motors_live') is not False):
        raise RuntimeError('deferred laptop requires inhibited Standby and all PC lanes offline')
    return state


def coordinate(plan,path,action):
    artifact=path.parent; journal=artifact/'four-host-state.json'
    hosts = participants(plan)
    deferred = hosts != HOSTS
    if deferred and action in ('check', 'activate'):
        durable_json(artifact / ('deferred-pc-' + action + '.json'), verify_deferred_pc(plan, path))
    if action=='check':
        results={}
        for name in hosts:
            q=subprocess.run(node_command(plan,name,'check'),text=True,capture_output=True,timeout=120)
            results[name]=dict(code=q.returncode,stdout=q.stdout,stderr=q.stderr)
        durable_json(artifact/('preflight-'+uuid.uuid4().hex+'.json'),results)
        if any(r['code'] for r in results.values()):raise RuntimeError('sealed participant preflight failed')
        print('sealed read-only preflight passed for: '+', '.join(hosts));return 0
    if action=='activate' and journal.exists():raise RuntimeError('journal exists; only explicit rollback may recover')
    if action=='rollback' and not journal.exists():raise RuntimeError('no operation to roll back')
    state=dict(plan_sha256=plan['sha256'],phase='prepared',mutations_started=False,receipts=[])
    if journal.exists():
        state=json.loads(journal.read_text())
        if state['plan_sha256']!=plan['sha256']:raise ValueError('journal plan differs')
    remotes={};logs=[]
    def save():durable_json(journal,state)
    def phase(phase,expected):
        state.update(phase=phase,inflight=None)
        if phase!='baseline':state['mutations_started']=True
        save()
        for name in hosts:
            n=plan['nodes'][name];role='pi' if n['package']['host']=='rpi' else n['package']['host']
            scope=f"{plan['operation']}:{phase}:{role}:{n['package']['package_sha256']}"
            request=dict(host=role,cohort_id=plan['operation'],package_sha256=n['package']['package_sha256'],
                kind='software-only-maintenance-and-fake-unit-activation',phase=phase,
                request_id=hashlib.sha256(scope.encode()).hexdigest())
            state['inflight']=name;save();print(phase+'/'+name,flush=True)
            reply=remotes[name].call(dict(request,physical_host=name,plan_sha256=plan['sha256']))
            if (reply.get('ok') is not True or any(reply.get(k)!=v for k,v in request.items() if k!='kind')
                    or any(reply.get('proof',{}).get(k) is not v for k,v in expected.items())):
                raise RuntimeError(phase+'/'+name+': '+str(reply)[:4000])
            state['receipts'].append(dict(physical_host=name,reply=reply));state['inflight']=None;save()
    lease_set=False
    try:
        set_lease({'grant':{'cohort_id':plan['operation']}},action);lease_set=True
        # All node locks remain held across every barrier, including rollback.
        for name in hosts:
            log=(artifact/(name+'-'+uuid.uuid4().hex+'.log')).open('xb');logs.append(log)
            channel=JsonProcess(node_command(plan,name,'serve'),cwd=plan['nodes']['desktop']['package']['release_path'],stderr=log,timeout_s=60)
            if channel.hello!=dict(ready=True,physical_host=name,plan_sha256=plan['sha256']):
                channel.close();raise RuntimeError('foreign node handshake')
            remotes[name]=channel
        try:
            for p,expected in (FORWARD if action=='activate' else RESTORE):
                if deferred and action=='activate' and p in ('quiesce_old', 'publish'):
                    durable_json(artifact / ('deferred-pc-before-' + p + '.json'), verify_deferred_pc(plan, path))
                phase(p,expected)
            state['status']='accepted' if action=='activate' else 'restored';save();return 0
        except BaseException as error:
            state.update(status='failed',error=repr(error));save()
            if action=='activate' and state['mutations_started']:
                # Reconnect broken channels only for rollback; never forward replay.
                for name,channel in list(remotes.items()):
                    if not channel.usable or channel.process.poll() is not None:
                        channel.close();log=(artifact/(name+'-restore-'+uuid.uuid4().hex+'.log')).open('xb');logs.append(log)
                        remotes[name]=JsonProcess(node_command(plan,name,'serve'),cwd=plan['nodes']['desktop']['package']['release_path'],stderr=log,timeout_s=90)
                for p,expected in RESTORE:phase(p,expected)
                state['status']='restored-after-failed-activation';save()
            raise
    finally:
        for channel in remotes.values():channel.close()
        for log in logs:log.close()
        if lease_set:clear_lease()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--action',choices=('check','serve','activate','rollback'),required=True)
    p.add_argument('--node',choices=HOSTS)
    a=p.parse_args();plan=checked_plan(json.loads(a.plan.read_text()))
    if a.node:return node_main(plan,a.node,a.action)
    return coordinate(plan,a.plan,a.action)

if __name__=='__main__':raise SystemExit(main())