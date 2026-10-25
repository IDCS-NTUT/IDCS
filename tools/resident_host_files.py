"""Concrete unit/config file adapter for an already-quiesced resident cohort.

No service/process/network API and no executable deployment CLI. The caller
must establish/hold whole-cohort maintenance quiescence and check immutable
source/native/model provenance. This adapter never infers that from files.
"""
import base64
import json
from pathlib import Path

from tools.resident_file_transaction import (FileTransaction,digest,durable_json,record,
    safe_root,snapshot,validate_record)


def content(item):
    return None if item is None else {key:value for key,value in item.items() if key not in ('uid','gid')}


def marker_data(item):
    if item is None:return {}
    if item.get('kind')!='file':raise ValueError('shared state must be an explicit regular file')
    value=json.loads(base64.b64decode(item['data'],validate=True))
    if not isinstance(value,dict):raise ValueError('shared state must be an object')
    return value


def marker_unresolved(value):
    return (any(value.get(key) for key in ('prepared','decision','conflicts','recovery_error'))
        or value.get('hosts',{}).get('pc',{}).get('state')=='prepare_unknown')


class HostFiles:
    """Two exact file transactions, not an installed-state or readiness claim."""
    def __init__(self,artifact):
        self.artifact=safe_root(Path(artifact));path=self.artifact/'host-files.json'
        if path.is_symlink():raise ValueError('linked host descriptor')
        self.descriptor=json.loads(path.read_text())
        if digest({key:value for key,value in self.descriptor.items() if key!='sha256'})!=self.descriptor['sha256']:
            raise ValueError('host file descriptor changed')
        self.units=FileTransaction(self.artifact/'units')
        self.config=FileTransaction(self.artifact/'config')
        if (self.units.descriptor['sha256']!=self.descriptor['unit_transaction']
                or self.config.descriptor['sha256']!=self.descriptor['config_transaction']):
            raise ValueError('host child transaction differs')

    @classmethod
    def prepare(cls,package,artifact,*,unit_dir,config_dir,overlay_after,boot_links,unit_owner):
        """Explicit overlay/boot policy; refuse unreviewed durable config drift.

        The old shared marker's transient host/status/ready fields may progress
        before quiescence. Capture its actual final bytes, but require the same
        reviewed shared values/topology and no pending decision or conflict.
        Preserve both the original package and the final cutover backup.
        """
        if digest({key:value for key,value in package.items() if key!='package_sha256'})!=package['package_sha256']:
            raise ValueError('migration package changed')
        if (not isinstance(unit_owner,tuple) or len(unit_owner)!=2
                or any(type(value) is not int or value<0 for value in unit_owner)):
            raise ValueError('explicit unit UID/GID required')
        if not isinstance(boot_links,dict):raise ValueError('explicit boot policy required, including empty policy')
        expected_link=('multi-user.target.wants/' if package['host']=='jetson' else 'default.target.wants/')+'idcs-runtime.target'
        if any(name!=expected_link or item!=dict(kind='symlink',target='../idcs-runtime.target')
                for name,item in boot_links.items()):raise ValueError('unreviewed resident boot link')
        unit_dir=safe_root(Path(unit_dir));config_dir=safe_root(Path(config_dir));artifact=Path(artifact)
        for field,name in (('live_overlay_path','live.yaml'),('shared_marker_path','config-shared.json')):
            value=package[field]
            if value is not None and Path(value)!=config_dir/name:raise ValueError('config destination differs from explicit package')
            if value is None and package['host']!='rpi':raise ValueError('explicit config paths required')
        before=snapshot(unit_dir,namespace='idcs_units')
        if {name:content(item) for name,item in before.items()}!=package['baseline_tree']:
            raise ValueError('installed unit bytes/modes/links differ from package')
        config_names=['live.yaml','config-shared.json']
        config_before=snapshot(config_dir,namespace='explicit',managed_paths=config_names)
        if content(config_before.get('live.yaml'))!=package['live_overlay_backup']:
            raise ValueError('live overlay differs from reviewed package')
        actual_marker=marker_data(config_before.get('config-shared.json'))
        reviewed_marker=marker_data(package['shared_marker_backup'])
        for value in (actual_marker,reviewed_marker):
            if marker_unresolved(value):
                raise ValueError('shared config transaction/conflict requires resolution before cutover')
        if (actual_marker.get('topology','legacy')!=reviewed_marker.get('topology','legacy')
                or actual_marker.get('shared',{})!=reviewed_marker.get('shared',{})):
            raise ValueError('shared values/topology differ from review')
        validate_record(overlay_after)
        if overlay_after is not None and overlay_after['kind']!='file':raise ValueError('overlay cannot be a link')
        if (not artifact.is_absolute() or artifact!=artifact.resolve()
                or any(artifact.is_relative_to(root) or root.is_relative_to(artifact) for root in (unit_dir,config_dir))):
            raise ValueError('host artifact must be canonical/disjoint from destinations')
        safe_root(artifact.parent)
        after={name:dict(item,uid=unit_owner[0],gid=unit_owner[1])
            for name,item in (package['desired_tree']|boot_links).items()}
        config_after={} if overlay_after is None else {'live.yaml':overlay_after}
        # Fresh resident peers must reconcile, never inherit legacy ready=True.
        artifact.mkdir(mode=0o700,exist_ok=False)
        durable_json(artifact/'prepare-intent.json',dict(package_sha256=package['package_sha256'],
            unit_dir=str(unit_dir),config_dir=str(config_dir),service_authority=False))
        units=FileTransaction.create(unit_dir,artifact/'units',before,after,
            namespace='idcs_units',scope='reviewed package '+package['package_sha256'])
        config=FileTransaction.create(config_dir,artifact/'config',config_before,config_after,
            namespace='explicit',managed_paths=config_names,scope='fresh resident reconciliation '+package['package_sha256'])
        descriptor=dict(version=1,package=package,host=package['host'],boot_links=boot_links,
            unit_transaction=units.descriptor['sha256'],config_transaction=config.descriptor['sha256'],
            service_authority=False,physical_authority=False)
        descriptor['sha256']=digest(descriptor);durable_json(artifact/'host-files.json',descriptor)
        return cls(artifact)

    def apply(self,*,fault=lambda component,stage,name:None):
        self.units.apply(fault=lambda stage,name:fault('units',stage,name))
        self.config.apply(fault=lambda stage,name:fault('config',stage,name))
        return self.verify(candidate=True)

    def verify(self,*,candidate):
        side='after' if candidate else 'before'
        if (self.units.capture()!=self.units.descriptor[side]
                or self.config.capture()!=self.config.descriptor[side]):raise RuntimeError('host file set differs')
        return dict(host=self.descriptor['host'],candidate=candidate,files_match=True,
            sha256=self.descriptor['sha256'],service_actions=False)

    def rollback(self,*,runtime_marker_sha256=None,fault=lambda component,stage,name:None):
        # A restarted resident config agent legitimately writes a new marker.
        # Never silently overwrite it: require caller's exact reviewed final
        # record hash under confirmed quiescence; archive it transactionally.
        if self.config.state()['phase']=='restored':
            # A previous source may have restarted before the cohort's final
            # publication, then advanced only transient peer status (legacy or
            # a previous resident release; the topology must not change).
            # Repeated whole-cohort rollback must archive those actual bytes,
            # not reject harmless progress or silently discard a user edit.
            actual_all=self.config.capture();baseline_all=self.config.descriptor['before']
            actual=actual_all.get('config-shared.json');baseline=baseline_all.get('config-shared.json')
            if ({key:item for key,item in actual_all.items() if key!='config-shared.json'}
                    !={key:item for key,item in baseline_all.items() if key!='config-shared.json'}
                    or self.units.capture()!=self.units.descriptor['before']):
                raise RuntimeError('restored durable config/unit drift; preserve external work')
            for path in self.artifact.glob('retired-restored-marker-*'):
                transaction=FileTransaction(path);descriptor=transaction.descriptor
                before=descriptor['before'].get('config-shared.json')
                after={} if baseline is None else {'config-shared.json':baseline}
                if (transaction.root!=self.config.root or transaction.managed_paths!=['config-shared.json']
                        or transaction.namespace!='explicit' or set(descriptor['before'])!={'config-shared.json'}
                        or before is None or descriptor['after']!=after
                        or descriptor['scope']!='retained restored marker '+digest(before)):
                    raise ValueError('restored marker archive differs')
                if actual==baseline and transaction.state()['phase']!='placed':transaction.apply()
            if actual!=baseline:
                current=marker_data(actual);original=marker_data(baseline)
                if (actual is None or runtime_marker_sha256!=digest(actual)
                        or marker_unresolved(current) or marker_unresolved(original)
                        or current.get('topology','legacy')!=original.get('topology','legacy')
                        or current.get('shared',{})!=original.get('shared',{})):
                    raise ValueError('restored marker change needs exact quiesced review and unchanged previous values')
                path=self.artifact/('retired-restored-marker-'+digest(actual))
                if path.exists():transaction=FileTransaction(path)
                else:transaction=FileTransaction.create(self.config.root,path,{'config-shared.json':actual},
                    {} if baseline is None else {'config-shared.json':baseline},namespace='explicit',
                    managed_paths=['config-shared.json'],scope='retained restored marker '+digest(actual))
                transaction.apply(fault=lambda stage,name:fault('restored-marker',stage,name))
        else:
            capture=self.artifact/'retired-resident-marker'
            actual=self.config.capture().get('config-shared.json')
            baseline=self.config.descriptor['before'].get('config-shared.json')
            if capture.exists():
                archived=FileTransaction(capture)
                descriptor=archived.descriptor;before=descriptor['before']
                if (archived.root!=self.config.root or archived.namespace!='explicit'
                        or archived.managed_paths!=['config-shared.json'] or set(before)!={'config-shared.json'}
                        or descriptor['after'] or marker_data(before['config-shared.json']).get('topology')!='resident'
                        or descriptor['scope']!='retained resident marker '+digest(before['config-shared.json'])):
                    raise ValueError('runtime marker archive differs')
                if actual!=baseline:archived.apply()
            elif actual is not None and actual!=baseline:
                if (runtime_marker_sha256 is None or digest(actual)!=runtime_marker_sha256
                        or marker_data(actual).get('topology')!='resident'):
                    raise ValueError('new runtime marker needs exact quiesced review before rollback')
                before={'config-shared.json':actual}
                archived=FileTransaction.create(self.config.root,capture,before,{},namespace='explicit',
                    managed_paths=['config-shared.json'],scope='retained resident marker '+runtime_marker_sha256)
                archived.apply()
        self.config.rollback(fault=lambda stage,name:fault('config',stage,name))
        self.units.rollback(fault=lambda stage,name:fault('units',stage,name))
        return self.verify(candidate=False)
