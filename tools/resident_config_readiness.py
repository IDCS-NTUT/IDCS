"""Read-only applied-config gate for a current resident software owner cohort.

No adoption, writes, restart, GPIO, source change or config command. Readiness
requires actual current local consumer receipts, not an agent's cached ACKs.
"""
import json
from pathlib import Path
import time

from common.config_presence import presence,valid_owner
from common.live_config import digest,flatten,read_overlay,runtime_bundle,unit_stacks
from common.shared_config import shared_keys
from tools.resident_migration import file_record


class ConfigProbe:
    def __init__(self,root,host,config_dir,*,clock=time.monotonic_ns,owner_check=valid_owner,
                 deferred_pc=False):
        if host not in ('pc','jetson','pi'):raise ValueError('explicit host required')
        self.root=Path(root);self.host=host;self.config_dir=Path(config_dir)
        role='rpi' if host=='pi' else host
        self.stacks={name:spec for name,spec in unit_stacks(root,role,topology='resident').items()
            if not name.endswith('/idcs-serial.service')}
        if deferred_pc and host!='jetson':raise ValueError('deferred PC proof is local to Jetson')
        self.deferred_pc=deferred_pc
        self.clock=clock;self.owner_check=owner_check

    def _read(self,path):
        if path.is_symlink():raise ValueError('linked config proof refused')
        value=json.loads(path.read_text())
        if not isinstance(value,dict):raise ValueError('config proof is not an object')
        return value

    def _owner(self,receipt,identity,module,now):
        owner=receipt.get('process_owner')
        if (presence(receipt,module=module,root=self.root,now_ns=now,owner_check=self.owner_check)!='active'
                or any(owner.get(key)!=identity.get(key) for key in ('pid','start_ticks','boot_id'))):
            raise RuntimeError('config receipt owner is not current: '+module)

    def collect(self,expected,*,check_current_os):
        """Caller supplies freshly inspected local service processes, no PID0."""
        if set(expected)!={name.split('/',1)[1] for name in self.stacks}:
            raise ValueError('complete local software config cohort required')
        if check_current_os(expected) is not True:raise RuntimeError('current config owner proof refused')
        path=self.config_dir/'live.yaml';before=file_record(path)
        if before is not None and before['kind']!='file':raise ValueError('linked config overlay refused')
        overlay=read_overlay(path)
        requested=digest(overlay);started=self.clock();receipts={};digests={}
        for name,spec in self.stacks.items():
            identity=expected[name.split('/',1)[1]]
            if identity.get('cwd')!=str(self.root):raise RuntimeError('config owner source differs')
            row=self._read(self.config_dir/'config-status'/(name.replace('/','--')+'.json'))
            self._owner(row,identity,spec['module'],self.clock())
            tick=row.get('owner_tick_monotonic_ns')
            if type(tick) is not int or not 0<=self.clock()-tick<=3_000_000_000:
                raise RuntimeError('config consumer owning loop is not progressing: '+name)
            applied=runtime_bundle(spec['paths'],overlay=overlay).digest
            if (row.get('unit')!=name or row.get('requested_digest')!=requested or row.get('config_digest')!=applied
                    or any(row.get(key) for key in ('pending_config_keys','restart_config_keys','config_error',
                        'config_notification_error','pending_selection_config_digest'))):
                raise RuntimeError('config snapshot unapplied or unhealthy: '+name)
            receipts[name]=row;digests[name]=applied
        projection=None
        if self.host!='pi':
            marker=self._read(self.config_dir/'config-shared.json')
            coordinator='idcs-pc-mode-agent.service' if self.host=='pc' else 'idcs-operator-agent.service'
            module='pc.mode_agent' if self.host=='pc' else 'jetson.resident_operator'
            if self.deferred_pc:
                # Shared state is durable transaction evidence. Its timestamp does not
                # refresh without a peer. The live coordinator receipt above still
                # requires freshness, the owning-loop tick and exact OS identity.
                owner = marker.get('process_owner')
                stamp = marker.get('updated_monotonic_ns')
                if (type(stamp) is not int or not 0 <= stamp <= self.clock()
                        or not isinstance(owner, dict)
                        or not self.owner_check(owner,module=module,root=self.root)
                        or any(owner.get(key)!=expected[coordinator].get(key)
                               for key in ('pid','start_ticks','boot_id'))):
                    raise RuntimeError('durable shared config owner is not current: '+module)
            else:
                self._owner(marker,expected[coordinator],module,self.clock())
            keys=shared_keys(self.root,topology='resident')
            projection={key:value for key,value in flatten(overlay).items() if key in keys}
            if (marker.get('topology')!='resident' or marker.get('keys')!=sorted(keys)
                    or marker.get('shared')!=projection
                    or any(marker.get(key) for key in ('prepared','decision','conflicts','recovery_error'))):
                raise RuntimeError('shared config projection or transaction state differs')
            hosts = marker.get('hosts',{})
            # A sealed cutover clears the previous shared marker. With no PC,
            # the new Jetson writes an empty bootstrap marker and the shared
            # defaults remain locally verified. A returning PC must reconcile
            # before its renderer lane advertises readiness.
            bootstrap = (self.deferred_pc and marker.get('ready') is False
                         and hosts == {} and projection == {})
            reconciled = (marker.get('ready') is True
                          and all(hosts.get(host,{}).get('state') in ('ready','committed')
                                  for host in ('pc','jetson')))
            if not (bootstrap or reconciled):
                raise RuntimeError('shared config is not reconciled')
        if file_record(path)!=before or check_current_os(expected) is not True:
            raise RuntimeError('config/owners changed during config collection')
        completed=self.clock()
        if not 0<=completed-started<=2_000_000_000:raise RuntimeError('config collection span unqualified')
        return dict(scope='local-applied-config-pc-deferred' if self.deferred_pc else 'applied-config-only',
            config_ready=True,overlay_digest=requested,
            config_digests=digests,shared_projection_digest=None if projection is None else digest(projection),
            receipts=receipts,verified_monotonic_ns=completed)
