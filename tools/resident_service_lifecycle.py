"""Scoped resident service operations, tested through injected OS responses.

No CLI/SSH/automatic deploy path. Construction requires a reviewed file adapter,
exact cohort/package grant and immutable-source verifier. The grant represents
external approval; creating a string locally is not approval to use this module.
Serial/real activation is never supported. Every operation rechecks actual OS
state; process or systemctl ACKs alone do not prove readiness.

The previous inventory is legacy (physical names inactive) or an installed
resident release, whose software controller/bridge run under the physical names.
Those previous owners are stopped/restarted only with the same proof required of
candidate fakes: exact recorded source/module, real permission absent and the
owner's own real_capable=False receipt. Serial/HIL are never stopped or started.
"""
from pathlib import Path
import os
import re
import subprocess
import time
import uuid

from common.config_presence import process_identity
from tools.resident_cohort import checked_grant
from tools.resident_topology import FAKE_OWNERS,ROLES,resident_fake_owner
from tools.resident_migration import capture_tree
from tools.resident_file_transaction import digest


PHYSICAL={'idcs-controller.service','idcs-bridge.service','idcs-serial.service','idcs-hil.target','idcs-hil-streamer.service'}
FAKE_MODULES=dict(FAKE_OWNERS)


def command(argv):
    result=subprocess.run(argv,text=True,capture_output=True,timeout=60)
    if result.returncode:raise RuntimeError('service command failed: '+repr(argv)+': '+result.stdout+result.stderr)
    return result.stdout


def process(pid):
    identity=process_identity(pid)
    if identity is None:return None
    root=Path('/proc')/str(pid)
    try:
        argv=(root/'cmdline').read_bytes().decode().split('\0')
        cwd=str((root/'cwd').resolve(strict=True))
        if process_identity(pid)!=identity:return None
        return dict(identity,argv=argv,cwd=cwd)
    except (OSError,UnicodeError):return None


def module_of(argv):
    from tools.runtime_process_guard import python_module
    return python_module(argv)


def probe_fake(name):
    from common.runtime_ipc import OwnerCommand
    from common.runtime_rpc import LocalOwnerRpc
    role='controller' if name=='idcs-controller.service' else 'bridge'
    endpoint='tcp://127.0.0.1:'+('25561' if role=='controller' else '25560')
    request=OwnerCommand(request_id=uuid.uuid4().hex,phase='status')
    reply=LocalOwnerRpc({role:endpoint})(role,request)
    if (not isinstance(reply,dict) or reply.get('ok') is not True or reply.get('phase')!='status'
            or reply.get('request_id')!=request.request_id):raise RuntimeError('foreign fake capability receipt')
    return reply


class ServiceLifecycle:
    def __init__(self,files,grant,source_check,*,run=command,read_process=process,fake_probe=probe_fake,
                 owner_scan=None,real_permission=Path('/run/idcs/real-bus-authorized'),
                 source=None,unit_tree=None,video_scan=None):
        # A package can be inspected/quiesced before the final config snapshot
        # is captured. Bind its concrete file adapter only after that barrier.
        self.files=None if isinstance(files,dict) else files
        self.package=files if isinstance(files,dict) else files.descriptor['package'];self.host=self.package['host']
        if digest({k:v for k,v in self.package.items() if k!='package_sha256'})!=self.package['package_sha256']:
            raise ValueError('migration package changed')
        role='pi' if self.host=='rpi' else self.host
        if self.host not in ROLES:raise ValueError('unknown host role')
        self.grant=checked_grant(grant)
        if self.grant['packages'][role]!=self.package['package_sha256']:raise ValueError('grant package differs')
        self.source=Path(self.package['release_path']) if source is None else Path(source)
        if str(self.source)!=self.package['release_path']:raise ValueError('source differs from reviewed package')
        self.source_check=source_check;self.run=run;self.read_process=read_process;self.fake_probe=fake_probe
        self.permission=Path(real_permission)
        # The sealed Jetson endpoint already runs as root. Nested sudo adds
        # credential/session overhead to every fresh OS proof (six per health
        # observation), without changing its authority. Keep sudo for callers
        # that still need it; PC/Pi continue to address only their user manager.
        self.ctl=((['systemctl'] if getattr(os,'geteuid',lambda:None)()==0 else
                   ['sudo','-n','systemctl']) if self.host=='jetson' else ['systemctl','--user'])
        destination=Path('/etc/systemd/system') if self.host=='jetson' else Path('/home/idcs/.config/systemd/user')
        self.unit_tree=unit_tree or (lambda:capture_tree(destination))
        if video_scan is None:
            from tools.run_visual_lock_trial_guard import video_owners
            video_scan=lambda:video_owners(role)
        self.video_scan=video_scan
        self.previous=self.package['topology']['rollback_inventory']['units']
        self.old=set(self.previous)
        self.new=set(self.package['desired_tree'])
        if any(not re.fullmatch(r'idcs-[a-z0-9-]+\.(service|target)',name) for name in self.old|self.new):
            raise ValueError('unexpected service inventory')
        self.modules={}
        for name,item in self.package['desired_tree'].items():
            import base64
            text=base64.b64decode(item['data']).decode()
            match=re.search(r'^ExecStart=.*? -m ([\w.]+)(?: |$)',text,re.M)
            if name.endswith('.service') and match:self.modules[name]=match[1]
        expected={name+'.service':record[0] for name,record in ROLES[self.host].items()}
        if self.modules!=expected:raise ValueError('candidate owner modules differ')
        # A changed target cannot silently pull serial or another physical unit.
        import base64
        target=base64.b64decode(self.package['desired_tree']['idcs-runtime.target']['data']).decode()
        wanted={word for line in target.splitlines() if line.startswith('Wants=') for word in line[6:].split()}
        if wanted!=set(expected)-{'idcs-serial.service'}:raise ValueError('software target membership differs')
        self.owner_scan=owner_scan
        if self.owner_scan is None:
            from tools.runtime_process_guard import find_module_owners
            self.owner_scan=find_module_owners
        # Previous resident software owners under physical names (13-to-13).
        self.previous_fake=set()
        for name,item in self.previous.items():
            if name not in PHYSICAL or item['state'].get('ActiveState')=='inactive':continue
            if (self.package['topology'].get('previous_topology')!='resident' or not resident_fake_owner(name,item['state'])
                    or item['state']['process_cwd']==str(self.source)):
                raise ValueError('previous physical-named owner is not a prior resident software owner: '+name)
            self.previous_fake.add(name)
        self.held=PHYSICAL-self.previous_fake  # never stopped or started here
        self.old_modules=set()
        for item in self.previous.values():
            self.old_modules.update(re.findall(r'^ExecStart=.*? -m ([\w.]+)(?: |$)',item['main_text'],re.M))

    def _source(self):
        # Verifier must re-read reviewed commit/clean/config/native/model data.
        # Its returned proof is deliberately strict, not a truthy cached object.
        if self.source_check() is not True:raise RuntimeError('immutable source proof refused')

    def bind_files(self,files):
        if files.descriptor['package']['package_sha256']!=self.package['package_sha256']:
            raise ValueError('file adapter package differs')
        self.files=files

    def _require_files(self):
        if self.files is None:raise RuntimeError('final quiesced file adapter not bound')

    def _reviewed_files(self):
        if self.files is None:
            if self.unit_tree()!=self.package['baseline_tree']:raise RuntimeError('unreviewed installed unit change')
        else:self.files.units._check_union()

    def _stop_reviewed(self,names):
        self._reviewed_files()
        expected_pids=set()
        for name in names:
            row=self.state(name)
            if not row['pid']:continue
            proc=row['process'];allowed=set()
            expected_pids.add(row['pid'])
            if name in self.modules:allowed.add((str(self.source),self.modules[name]))
            previous=self.previous.get(name,{}).get('state',{})
            if previous.get('process_cwd') and previous.get('process_cmdline'):
                allowed.add((previous['process_cwd'],module_of(previous['process_cmdline'].split())))
            if (proc['cwd'],module_of(proc['argv'])) not in allowed:
                raise RuntimeError('refuse to stop replaced/unreviewed owner: '+name)
        if {row['pid'] for row in self.video_scan()}-expected_pids:
            raise RuntimeError('unmanaged video fixture owner; do not stack service owners')

    def state(self,name):
        if name not in self.old|self.new|PHYSICAL:raise ValueError('unit outside scoped inventory')
        raw=self.run([*self.ctl,'show',name,'-p','ActiveState','-p','MainPID','-p','NRestarts'])
        row=dict(line.split('=',1) for line in raw.splitlines() if '=' in line)
        return self._state_row(name,row)

    def states(self,names):
        """One fresh OS query, not a cache, for an exact local unit set.

        Repeated readiness proofs must not spawn sudo/systemctl once per unit.
        Id is mandatory so reordered, missing or duplicate blocks fail closed.
        Process identities are still read and verified for every nonzero PID.
        """
        names=set(names)
        if not names<=self.old|self.new|PHYSICAL:raise ValueError('unit outside scoped inventory')
        if not names:return {}
        raw=self.run([*self.ctl,'show',*sorted(names),'-p','Id','-p','ActiveState','-p','MainPID','-p','NRestarts'])
        rows={}
        for block in raw.strip().split('\n\n'):
            row={}
            for line in block.splitlines():
                if '=' not in line:raise RuntimeError('malformed OS unit property')
                key,value=line.split('=',1)
                if key in row:raise RuntimeError('duplicate OS unit property')
                row[key]=value
            name=row.pop('Id',None)
            if name not in names or name in rows:raise RuntimeError('unexpected/duplicate OS unit identity')
            rows[name]=self._state_row(name,row)
        if set(rows)!=names:raise RuntimeError('incomplete OS unit query')
        return rows

    def _state_row(self,name,row):
        if row.get('ActiveState') not in ('inactive','active','failed','activating','deactivating'):
            raise RuntimeError('unqualified OS unit state: '+name)
        # Targets are grouping units, not processes: systemd legitimately omits
        # MainPID/NRestarts for them. A missing service PID remains an error.
        if name.endswith('.target'):
            if row.get('MainPID','0')!='0':raise RuntimeError('target unexpectedly claims a process')
            row['MainPID']='0'
        pid=row.get('MainPID')
        if not isinstance(pid,str) or not pid.isdigit():raise RuntimeError('actual MainPID missing: '+name)
        row['pid']=int(pid)
        row['process']=None if row['pid']==0 else self.read_process(row['pid'])
        if row['pid'] and (not isinstance(row['process'],dict) or row['process'].get('pid')!=row['pid']):
            raise RuntimeError('process identity unavailable/mismatched: '+name)
        return row

    def safety(self,*,allow_fake,allow_previous=False,require_source=True):
        if require_source:self._source()
        return self._safety_rows(self.states(self._physical_guards()),allow_fake=allow_fake,allow_previous=allow_previous)

    def _physical_guards(self):
        return (PHYSICAL-{'idcs-hil-streamer.service'} if self.host=='jetson' else
            {'idcs-hil-streamer.service'} if self.host=='pc' else set())

    def _safety_rows(self,rows,*,allow_fake,allow_previous=False):
        if set(rows)!=self._physical_guards():raise ValueError('complete fresh physical guard set required')
        try:self.permission.lstat()
        except FileNotFoundError:pass
        else:raise RuntimeError('real permission exists; software maintenance refused')
        for name,row in rows.items():
            if row['pid']==0 and row['ActiveState'] in ('inactive','failed'):continue
            sources=set()
            if allow_fake:sources.add(str(self.source))
            if allow_previous and name in self.previous_fake:sources.add(self.previous[name]['state']['process_cwd'])
            if (name not in FAKE_MODULES or not row['pid'] or row['process']['cwd'] not in sources
                    or module_of(row['process']['argv'])!=FAKE_MODULES[name]):
                raise RuntimeError('physical/unknown owner active; do not touch '+name)
            receipt=self.fake_probe(name)
            if (not isinstance(receipt,dict) or receipt.get('pid')!=row['pid']
                    or receipt.get('real_capable') is not False):raise RuntimeError('fake capability/PID proof differs: '+name)
        if self.owner_scan(['tools.serial_io_service','tools.resident_hil_serial','jetson.gimbal_bridge']):
            raise RuntimeError('unmanaged physical bus/bridge owner; software maintenance refused')
        return True

    def baseline(self):
        self.safety(allow_fake=False,allow_previous=True)
        if self.unit_tree()!=self.package['baseline_tree']:raise RuntimeError('baseline unit files changed')
        for name,item in self.previous.items():
            current=self.state(name);old=item['state']
            if (current['ActiveState']!=old['ActiveState'] or current['MainPID']!=old.get('MainPID','0')
                    or current.get('NRestarts','0')!=old.get('NRestarts','0')):
                raise RuntimeError('baseline owner changed: '+name)
            if current['pid'] and (current['process']['cwd']!=old['process_cwd']
                    or module_of(current['process']['argv'])!=module_of(old['process_cmdline'].split())):
                raise RuntimeError('baseline source changed: '+name)
        expected={int(item['state'].get('MainPID','0')) for item in self.previous.values()}
        if {row['pid'] for row in self.video_scan()}-expected:raise RuntimeError('unmanaged video owner at baseline')
        return True

    def _absent(self,names):
        for name in names:
            row=self.state(name)
            if row['pid'] or row['ActiveState'] not in ('inactive','failed'):raise RuntimeError('owner not quiesced: '+name)
        remaining=self.owner_scan(sorted((self.old_modules|set(self.modules.values()))-{'tools.serial_io_service'}))
        if remaining:raise RuntimeError('unmanaged scoped owner remains: '+repr(remaining))
        if self.video_scan():raise RuntimeError('unmanaged video fixture remains')
        return True

    def quiesce_old(self):
        self.safety(allow_fake=False,allow_previous=True)
        scoped=self.old-self.held
        if all(self.state(name)['pid']==0 and self.state(name)['ActiveState'] in ('inactive','failed') for name in scoped):
            return self._absent(scoped)
        names=[name for name,item in self.previous.items() if item['state']['ActiveState']=='active']
        if set(names)&self.held:raise RuntimeError('previous set would touch physical owners')
        # Refuse to stop a different replacement after the baseline barrier.
        self.baseline()
        self._stop_reviewed(names)
        if names:self.run([*self.ctl,'stop',*sorted(names)])
        return self._absent(scoped)

    def quiesce_all(self):
        # A failed candidate asset/source check must not prevent stopping its
        # exact reviewed owners for rollback. Permission, PID/module/source
        # paths, fake capability, unit inventory and unmanaged owners still
        # require current proof. This exception never authorizes new startup.
        self.safety(allow_fake=True,allow_previous=True,require_source=False)
        names=(self.old|self.new)-PHYSICAL
        if self.host=='jetson':names|=set(FAKE_MODULES)
        active=[name for name in names if self.state(name)['ActiveState'] not in ('inactive','failed') or self.state(name)['pid']]
        self._stop_reviewed(active)
        if active:self.run([*self.ctl,'stop',*sorted(active)])
        return self._absent(names)

    def reload(self,*,candidate):
        self._require_files()
        self.safety(allow_fake=False,require_source=candidate);self.files.verify(candidate=candidate)
        self._absent((self.old|self.new)-PHYSICAL)
        self.run([*self.ctl,'daemon-reload']);return True

    def start_new(self):
        self._require_files()
        if self.state('idcs-runtime.target')['ActiveState']=='active':
            self._candidate_static();self.verify_new();return True
        self.safety(allow_fake=False);self.files.verify(candidate=True)
        self._absent((self.old|self.new)-PHYSICAL)
        self.run([*self.ctl,'start','idcs-runtime.target'])
        return True  # ACK only; verify_new must prove actual ownership/readiness.

    def confirm_fake_startup(self,*,previous=False,clock=time.monotonic,wait=time.sleep):
        """Bounded RPC bind grace, not config/Standby/native readiness.

        Type=simple startup ACK may precede the private REP socket bind. Only
        transport timeout may be retried: wrong PID/capability/permission/source
        is an immediate refusal. This sends status only, never motion requests.
        """
        deadline=clock()+3
        while True:
            try:
                if previous:return self.safety(allow_fake=False,allow_previous=True,require_source=False)
                return self.safety(allow_fake=True)
            except TimeoutError:
                if clock()>=deadline:raise
                wait(.05)

    def verify_new(self):
        self._source()
        expected=self.new-{'idcs-runtime.target','idcs-serial.service'}
        rows=self.states(expected|self._physical_guards())
        self._safety_rows({name:rows[name] for name in self._physical_guards()},allow_fake=True)
        self._candidate_static()
        owners={}
        for name in expected:
            row=rows[name]
            proc=row['process']
            if (row['ActiveState']!='active' or not row['pid'] or row.get('NRestarts')!='0'
                    or proc['cwd']!=str(self.source) or module_of(proc['argv'])!=self.modules[name]):
                raise RuntimeError('candidate owner/source/restart differs: '+name)
            owners[name]=proc
        scanned=self.owner_scan(sorted((self.old_modules|set(self.modules.values()))-{'tools.serial_io_service'}))
        expected_pids={proc['pid'] for proc in owners.values()}
        if {row['pid'] for row in scanned}!=expected_pids:raise RuntimeError('duplicate/unmanaged candidate owner')
        if {row['pid'] for row in self.video_scan()}-expected_pids:raise RuntimeError('unmanaged video fixture overlaps candidate')
        return owners  # Health/Standby/config/decoded video are separate gates.

    def _candidate_static(self):
        self._require_files()
        if self.files.units.capture()!=self.files.units.descriptor['after']:
            raise RuntimeError('candidate unit/boot files changed')
        actual=self.files.config.capture();actual.pop('config-shared.json',None)
        if actual!=self.files.config.descriptor['after']:raise RuntimeError('candidate durable overlay changed')

    def start_previous(self):
        self._require_files()
        active=[name for name,item in self.previous.items() if item['state']['ActiveState']=='active']
        if active and all(self.state(name)['ActiveState']=='active' for name in active):
            self.verify_previous();return True
        self.safety(allow_fake=False,require_source=False);self.files.verify(candidate=False)
        self._absent((self.old|self.new)-PHYSICAL)
        names=[name for name,item in self.previous.items() if item['state']['ActiveState']=='active']
        if set(names)&self.held:raise RuntimeError('rollback cannot restore physical permission')
        if names:self.run([*self.ctl,'start',*sorted(names)])
        return True  # Not a readiness receipt; actual previous owners must be verified.

    def verify_previous(self):
        self.safety(allow_fake=False,allow_previous=True,require_source=False);self._require_files()
        if self.files.units.capture()!=self.files.units.descriptor['before']:
            raise RuntimeError('rollback unit files changed')
        actual=self.files.config.capture();actual.pop('config-shared.json',None)
        expected=dict(self.files.config.descriptor['before']);expected.pop('config-shared.json',None)
        if actual!=expected:raise RuntimeError('rollback durable overlay changed')
        owners={}
        for name,item in self.previous.items():
            row=self.state(name);old=item['state']
            if row['ActiveState']!=old['ActiveState']:raise RuntimeError('previous state differs: '+name)
            if row['pid']:
                proc=row['process'];old_module=module_of(old['process_cmdline'].split())
                if proc['cwd']!=old['process_cwd'] or module_of(proc['argv'])!=old_module:
                    raise RuntimeError('previous source/module differs: '+name)
                owners[name]=proc
        scanned=self.owner_scan(sorted((self.old_modules|set(self.modules.values()))-{'tools.serial_io_service'}))
        if {row['pid'] for row in scanned}!={proc['pid'] for proc in owners.values()}:
            raise RuntimeError('duplicate/unmanaged rollback owner')
        if {row['pid'] for row in self.video_scan()}-{proc['pid'] for proc in owners.values()}:
            raise RuntimeError('unmanaged video fixture overlaps rollback')
        return owners

    def verify_quiesced(self):
        self.safety(allow_fake=False,require_source=False)
        return self._absent((self.old|self.new)-PHYSICAL)

    def current_readiness_proof(self,expected):
        if self.host!='jetson':raise ValueError('private controller/bridge readiness is Jetson-local')
        current=self.verify_new()
        names=dict(operator='idcs-operator-agent.service',controller='idcs-controller.service',
            bridge='idcs-bridge.service',perception='idcs-perception.service')
        if not {'operator','controller','bridge'}<=set(expected) or set(expected)-set(names):
            raise ValueError('exact expected private owner identities required')
        for role,identity in expected.items():
            if any(current[names[role]].get(key)!=identity.get(key) for key in ('pid','start_ticks','boot_id','cwd')):
                raise RuntimeError('current local readiness owner differs: '+role)
        # verify_new rechecks real-permission absence and serial/physical owners.
        return dict(owners_match=True,real_permission_absent=True,serial_inactive=True)
