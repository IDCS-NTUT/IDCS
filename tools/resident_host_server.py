"""Explicit sealed-plan host endpoint for a resident maintenance cohort.

No discovery, implicit approval, real/serial support or automatic local rollback.
The three-host coordinator controls every barrier. stdin EOF releases the lock,
not permission to replay a partial cutover. --check is read-only preflight.
"""
import argparse
import base64
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

from common.live_config import runtime_bundle,unit_stacks
from tools.resident_cohort import checked_grant
from tools.resident_file_transaction import digest,durable_json,safe_root,validate_record
from tools.resident_host import Host,Maintenance
from tools.resident_host_files import HostFiles
from tools.resident_manifest import ManifestPublisher
from tools.resident_service_lifecycle import ServiceLifecycle
from tools.resident_source_proof import ImmutableSource,run
from tools.resident_config_readiness import ConfigProbe
from tools.resident_health import HostHealth


def checked_plan(value,*,source):
    fields={'version','grant','package','commit','assets','artifact','unit_dir','config_dir','manifest_dir',
        'overlay_after','boot_links','unit_owner','manifest_owner','sha256'}
    if (not isinstance(value,dict) or set(value)!=fields or value.get('version')!=1
            or digest({key:item for key,item in value.items() if key!='sha256'})!=value['sha256']):
        raise ValueError('sealed exact resident host plan required')
    plan=deepcopy(value);grant=checked_grant(plan['grant']);package=plan['package']
    if not isinstance(package,dict) or digest({key:item for key,item in package.items() if key!='package_sha256'})!=package.get('package_sha256'):
        raise ValueError('host package changed')
    host='pi' if package['host']=='rpi' else package['host'];source=Path(source)
    if host not in ('pc','jetson','pi') or grant['packages'][host]!=package['package_sha256']:
        raise ValueError('grant host/package differs')
    if (source.parent.name!='IDCS-releases' or not source.is_absolute() or str(source)!=package['release_path']
            or source!=source.resolve(strict=True)):
        raise ValueError('host endpoint must execute exact immutable candidate source')
    project=source.parent.parent
    expected=dict(artifact=project/'deployments/managed'/grant['cohort_id']/host,
        unit_dir=Path('/etc/systemd/system') if host=='jetson' else Path('/home/idcs/.config/systemd/user'),
        config_dir=Path('/home/idcs/.config/idcs'),manifest_dir=project/'deployments/managed')
    if any(plan[key]!=str(path) for key,path in expected.items()):raise ValueError('host plan destination differs from scoped project/user/system paths')
    if not isinstance(plan['commit'],str) or not re.fullmatch('[0-9a-f]{40}',plan['commit']):raise ValueError('full immutable commit required')
    for key in ('unit_owner','manifest_owner'):
        row=plan[key]
        if not isinstance(row,list) or len(row)!=2 or any(type(item) is not int or item<0 for item in row):
            raise ValueError('explicit UID/GID policy required')
    validate_record(plan['overlay_after'])
    if plan['overlay_after'] is not None and plan['overlay_after']['kind']!='file':raise ValueError('overlay cannot be a link')
    link=('multi-user.target.wants/' if host=='jetson' else 'default.target.wants/')+'idcs-runtime.target'
    if not isinstance(plan['boot_links'],dict) or any(name!=link or row!=dict(kind='symlink',target='../idcs-runtime.target')
            for name,row in plan['boot_links'].items()):raise ValueError('explicit software-only boot policy required')
    if not isinstance(plan['assets'],dict):raise ValueError('explicit external asset inventory required')
    return plan


def source_check(plan):
    source=plan['package']['release_path']
    # Jetson file transactions run as root; trust only this reviewed Git path,
    # never change global safe.directory or transmit identity/auth configuration.
    def git(argv):return run([argv[0],'-c','safe.directory='+source,*argv[1:]])
    return ImmutableSource(plan['package'],plan['commit'],plan['assets'],required_assets=set(plan['assets']),git=git)


def review_config(plan):
    import yaml
    item=plan['overlay_after']
    overlay={} if item is None else yaml.safe_load(base64.b64decode(item['data']))
    if not isinstance(overlay,dict):raise ValueError('proposed overlay must be an explicit mapping')
    source=Path(plan['package']['release_path']);role=plan['package']['host']
    # Validate EVERY candidate consumer/profile before any quiescence.
    digests={}
    for name,spec in unit_stacks(source,role,topology='resident').items():
        if name.endswith('/idcs-serial.service'):continue
        bundle=runtime_bundle(spec['paths'],overlay=overlay);digests[name]=bundle.digest
        if spec['module']=='jetson.deepstream.runtime':
            from jetson.deepstream.runtime import load_settings,build_pipeline_argv
            from jetson.deepstream.pipeline import run as validate_pipeline
            validate_pipeline(build_pipeline_argv(load_settings(bundle.data,base_dir=source),spec['paths']),validate_only=True)
        for variant,paths in spec.get('variants',{}).items():digests[name+':'+variant]=runtime_bundle(paths,overlay=overlay).digest
    return dict(config_reviewed=True,boot_reviewed=True,config_digests=digests)


def previous_stability(lifecycle,owners,*,clock=time.monotonic_ns,wait=time.sleep):
    """Fresh previous source/PID stability only, NOT restored video health."""
    started=clock();last=started;count=0
    while True:
        before=clock()
        if not 0<=before-last<=2_000_000_000:raise RuntimeError('previous owner observation gap')
        if lifecycle.verify_previous()!=owners:raise RuntimeError('previous owner changed during restore verification')
        now=clock()
        if not 0<=now-before<=2_000_000_000:raise RuntimeError('previous owner query exceeded deadline')
        count+=1;last=now
        if now-started>=3_000_000_000:
            if count<3:raise RuntimeError('insufficient previous owner observations')
            return dict(previous_sources_match=True,stable=True,samples=count,observed_ns=now-started,
                scope='previous-source-identity-only; restored video/physical health unverified')
        wait(.2)


def configure_environment(plan):
    # SSH/sudo may start in /home/idcs (or /root). Config consumers validate
    # checkout-relative model profiles under their declared WorkingDirectory.
    # This endpoint must establish that context itself, not inherit caller cwd.
    os.chdir(plan['package']['release_path'])
    os.environ['IDCS_LIVE_CONFIG']=str(Path(plan['config_dir'])/'live.yaml')


def manifest_archive_path(plan):
    project=Path(plan['package']['release_path']).parent.parent
    path=project/'deployments/resident-manifest-archives'/plan['grant']['cohort_id']/(
        'pi' if plan['package']['host']=='rpi' else plan['package']['host'])
    destination=Path(plan['manifest_dir'])
    if (path.is_relative_to(destination) or destination.is_relative_to(path)
            or path!=path.resolve()):raise ValueError('manifest archive must be canonical and outside current-manifest namespace')
    return path


def compose(plan,maintenance):
    artifact=safe_root(Path(plan['artifact']));events=artifact/'events';events.mkdir(mode=0o700,exist_ok=True)
    if events.is_symlink():raise ValueError('linked event journal refused')
    package=plan['package'];grant=plan['grant'];host='pi' if package['host']=='rpi' else package['host']
    manifest=manifest_archive_path(plan)
    # Never weaken the publisher/file transaction's disjoint-tree check.
    # Namespace root contains current files and cohort plans; archive elsewhere.
    parent=safe_root(Path(package['release_path']).parent.parent/'deployments')
    for part in manifest.parent.relative_to(parent).parts:
        parent=parent/part
        if not parent.exists():parent.mkdir(mode=0o700)
        safe_root(parent)
    publisher=(ManifestPublisher(manifest) if manifest.exists() else ManifestPublisher.prepare(manifest,
        Path(plan['manifest_dir']),host,grant,owner=tuple(plan['manifest_owner'])))
    if publisher.grant!=grant:raise ValueError('manifest grant differs')
    lifecycle=ServiceLifecycle(package,grant,source_check(plan))
    pointer=artifact/'files-current.json'
    def prepare_files():
        if pointer.exists():
            if pointer.is_symlink():raise ValueError('linked file transaction pointer')
            value=json.loads(pointer.read_text());path=Path(value['artifact'])
            if path.parent!=artifact or not re.fullmatch(r'files-[0-9a-f]{32}',path.name):raise ValueError('foreign file transaction pointer')
            files=HostFiles(path)
            if files.descriptor['sha256']!=value['sha256']:raise ValueError('file transaction pointer changed')
            return files
        path=artifact/('files-'+uuid.uuid4().hex)
        files=HostFiles.prepare(package,path,unit_dir=Path(plan['unit_dir']),config_dir=Path(plan['config_dir']),
            overlay_after=plan['overlay_after'],boot_links=plan['boot_links'],unit_owner=tuple(plan['unit_owner']))
        durable_json(pointer,dict(artifact=str(path),sha256=files.descriptor['sha256']))
        return files
    if pointer.exists():lifecycle.bind_files(prepare_files())
    config=ConfigProbe(lifecycle.source,host,Path(plan['config_dir']))
    health=HostHealth(lifecycle,config,'tcp://127.0.0.1:5590' if host=='jetson' else 'tcp://192.168.0.5:5590')
    def save(event):durable_json(events/(uuid.uuid4().hex+'.json'),event)
    return Host(lifecycle,grant,plan['commit'],prepare_files=prepare_files,publisher=publisher,readiness=health,
        previous_readiness=lambda owners:previous_stability(lifecycle,owners),review=lambda:review_config(plan),
        maintenance_held=maintenance.held,save=save)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--check',action='store_true');args=parser.parse_args(argv)
    if sys.platform!='linux':parser.error('actual resident host endpoint requires Linux')
    if args.plan.is_symlink():parser.error('linked node plan refused')
    plan=checked_plan(json.loads(args.plan.read_text()),source=Path(__file__).resolve().parents[1])
    if args.plan.resolve()!=Path(plan['artifact'])/'node-plan.json':parser.error('plan must live in its exact retained host artifact')
    configure_environment(plan)
    manifest_archive_path(plan)
    if args.check:
        source_check(plan)();reviewed=review_config(plan)
        print(json.dumps(dict(checked=True,commit=plan['commit'],host=plan['package']['host'],service_actions=False,**reviewed)))
        return 0
    with Maintenance(Path(plan['manifest_dir'])/'resident-maintenance.lock') as maintenance:
        host=compose(plan,maintenance)
        print(json.dumps(dict(type='resident-host-ready',host=host.host,cohort_id=plan['grant']['cohort_id'],
            commit=plan['commit'],physical_authority=False)),flush=True)
        while True:
            line=sys.stdin.readline(8_388_609)
            if not line:break
            try:
                if len(line)>8_388_608:raise ValueError('cohort request too large')
                reply=host.call(json.loads(line))
            except Exception as exc:reply=dict(ok=False,error=str(exc),physical_authority=False)
            print(json.dumps(reply),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
