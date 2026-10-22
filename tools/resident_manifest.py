"""Durable current-manifest publication; never motion or restart authority.

Archives the exact previous manifest. Current files use exact CAS and recover
through file transactions. Rollback publishes fresh, explicitly unverified
previous-owner metadata, never reinstates an old manifest's now-stale PIDs as
accepted. No host/network/service CLI is provided.
"""
import base64
import json
import os
from pathlib import Path
import re
import time

from tools.resident_file_transaction import (FileTransaction,digest,durable_json,record,safe_root,sha)
from tools.resident_cohort import checked_grant
from tools.resident_topology import ROLES


def file_value(payload,owner):
    raw=(json.dumps(payload,sort_keys=True,indent=2)+'\n').encode()
    return dict(kind='file',data=base64.b64encode(raw).decode(),sha256=sha(raw),mode=0o644,uid=owner[0],gid=owner[1])


class ManifestPublisher:
    def __init__(self,artifact,*,clock=time.monotonic_ns):
        self.artifact=safe_root(Path(artifact));self.clock=clock
        path=self.artifact/'manifest-plan.json'
        if path.is_symlink():raise ValueError('linked manifest plan')
        self.plan=json.loads(path.read_text())
        if digest({k:v for k,v in self.plan.items() if k!='sha256'})!=self.plan['sha256']:raise ValueError('manifest plan changed')
        self.root=safe_root(Path(self.plan['manifest_dir']));self.name=self.plan['name'];self.grant=checked_grant(self.plan['grant'])
        if self.name!=self.plan['host']+'-current.json' or self.plan['host'] not in ('pc','jetson','pi'):
            raise ValueError('unexpected current manifest name')
        if self.artifact.is_relative_to(self.root) or self.root.is_relative_to(self.artifact):
            raise ValueError('manifest artifact/destination trees must be disjoint')

    @classmethod
    def prepare(cls,artifact,manifest_dir,host,grant,*,owner,clock=time.monotonic_ns):
        grant=checked_grant(grant)
        if host not in ('pc','jetson','pi'):raise ValueError('unknown manifest host')
        if not isinstance(owner,tuple) or len(owner)!=2 or any(type(v) is not int or v<0 for v in owner):
            raise ValueError('explicit manifest UID/GID required')
        root=safe_root(Path(manifest_dir));artifact=Path(artifact)
        if (not artifact.is_absolute() or artifact!=artifact.resolve()
                or artifact.is_relative_to(root) or root.is_relative_to(artifact)):
            raise ValueError('canonical disjoint manifest artifact required')
        name=host+'-current.json';before=record(root/name)
        if before is not None and before['kind']!='file':raise ValueError('current manifest must be a regular file')
        plan=dict(version=1,host=host,grant=grant,manifest_dir=str(root),name=name,before=before,
            owner=list(owner),hardware_qualified=False)
        plan['sha256']=digest(plan)
        artifact.mkdir(mode=0o700,exist_ok=False);durable_json(artifact/'manifest-plan.json',plan)
        return cls(artifact,clock=clock)

    def _publish(self,operation_id,payload,*,before):
        if not isinstance(operation_id,str) or not re.fullmatch('[0-9a-f]{64}',operation_id):raise ValueError('scoped publication ID required')
        path=self.artifact/('publication-'+operation_id)
        value=file_value(payload,self.plan['owner'])
        if path.exists():
            transaction=FileTransaction(path)
            if (transaction.root!=self.root or transaction.managed_paths!=[self.name]
                    or transaction.descriptor['after']!={self.name:value}):raise ValueError('publication ID/body differs')
        else:
            current=record(self.root/self.name)
            if current!=before:raise RuntimeError('current manifest changed; refuse overwrite')
            transaction=FileTransaction.create(self.root,path,{} if before is None else {self.name:before},{self.name:value},
                namespace='explicit',managed_paths=[self.name],scope='manifest '+self.grant['cohort_id']+'/'+operation_id)
        transaction.apply()
        return dict(published=True,manifest_sha256=value['sha256'],operation_id=operation_id,hardware_qualified=False)

    def publish(self,operation_id,receipt,*,check_current_owners):
        """Only fresh host-local verified Standby; not video/motor acceptance."""
        expected={'host','cohort_id','package_sha256','source','commit','units','health','verified_monotonic_ns'}
        if not isinstance(receipt,dict) or set(receipt)!=expected:raise ValueError('exact verified host receipt required')
        host=self.plan['host'];stamp=receipt['verified_monotonic_ns']
        if (receipt['host']!=host or receipt['cohort_id']!=self.grant['cohort_id']
                or receipt['package_sha256']!=self.grant['packages'][host]
                or type(stamp) is not int or not 0<=self.clock()-stamp<=2_000_000_000
                or not isinstance(receipt['commit'],str) or not re.fullmatch('[0-9a-f]{40}',receipt['commit'])):
            raise ValueError('foreign/stale host verification')
        source=Path(receipt['source'])
        if not source.is_absolute() or source.parent.name!='IDCS-releases':raise ValueError('immutable source required')
        health=receipt['health']
        if (not isinstance(health,dict) or health.get('scope')!='standby-software-only'
                or health.get('inhibited') is not True or health.get('real_permission') is not False
                or health.get('serial_active') is not False or health.get('ready') is not True
                or health.get('config_ready') is not True or health.get('stable') is not True):
            raise ValueError('Standby/config/authority health proof missing')
        units=receipt['units']
        if not isinstance(units,dict) or not units:raise ValueError('actual owner rows required')
        role='rpi' if host=='pi' else host
        expected={name+'.service':value[0] for name,value in ROLES[role].items() if name!='idcs-serial'}
        if set(units)!=set(expected):raise ValueError('complete software owner cohort required')
        pids=set();boots=set()
        for name,row in units.items():
            if (not isinstance(name,str) or not name.startswith('idcs-') or not name.endswith('.service')
                    or not isinstance(row,dict) or type(row.get('pid')) is not int or row['pid']<=0
                    or type(row.get('start_ticks')) is not int or row['start_ticks']<0
                    or not isinstance(row.get('boot_id'),str) or not row['boot_id']
                    or row.get('cwd')!=str(source) or row.get('active') is not True or row.get('module')!=expected[name]):
                raise ValueError('owner identity/source proof missing')
            pids.add(row['pid']);boots.add(row['boot_id'])
        if len(pids)!=len(units) or len(boots)!=1:raise ValueError('duplicate/cross-boot owner cohort')
        if check_current_owners(receipt) is not True:raise RuntimeError('owner changed since verification')
        payload=dict(role=host,status='software-verified',qualification='standby only; video/physical acceptance separate',
            hardware_qualified=False,**receipt)
        return self._publish(operation_id,payload,before=self.plan['before'])

    def restore_unverified(self,operation_id,*,previous_units,check_current_owners,candidate_record=None):
        """Archive candidate, retain original backup; do not reuse old PID claims."""
        if not isinstance(previous_units,dict) or check_current_owners(previous_units) is not True:
            raise RuntimeError('previous owner source proof refused')
        before=self.plan['before']
        if candidate_record is not None:
            owned=False
            for path in self.artifact.iterdir():
                if not re.fullmatch('publication-[0-9a-f]{64}',path.name):continue
                transaction=FileTransaction(path)
                if (transaction.root==self.root and transaction.managed_paths==[self.name]
                        and transaction.descriptor['after'].get(self.name)==candidate_record):owned=True;break
            if not owned:raise ValueError('candidate manifest is not an owned publication; preserve external edit')
        original=None if before is None else json.loads(base64.b64decode(before['data']))
        payload=dict(role=self.plan['host'],status='restored-unverified',hardware_qualified=False,
            units=previous_units,previous_manifest=original,cohort_id=self.grant['cohort_id'],
            qualification='fresh rollback owners only; health/readiness verification still required')
        expected=before if candidate_record is None else candidate_record
        return self._publish(operation_id,payload,before=expected)
