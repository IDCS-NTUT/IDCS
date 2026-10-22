"""Read-only resident cutover capture and isolated filesystem rehearsal.

No systemctl/start/stop/install/enable path. Actual rollout requires the remaining
parity gates and explicit fake-unit activation approval. Archives never overwrite
an earlier receipt; old source/config/evidence/recordings are not removed.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import stat
import time

from tools.resident_topology import migration_plan
from tools.deployment import render_unit


def sha(value):return hashlib.sha256(value).hexdigest()


def file_record(path):
    """lstat: retain dangling links/masks and exact bytes, never follow a link."""
    try:info=path.lstat()
    except FileNotFoundError:return None
    if stat.S_ISLNK(info.st_mode):return dict(kind='symlink',target=os.readlink(path))
    if not stat.S_ISREG(info.st_mode):raise ValueError('unsupported unit/config object: '+str(path))
    raw=path.read_bytes()
    return dict(kind='file',data=base64.b64encode(raw).decode(),sha256=sha(raw),mode=stat.S_IMODE(info.st_mode))


def capture_tree(unit_dir):
    """Installed IDCS fragments/drop-ins/boot links only; no source traversal."""
    unit_dir=Path(unit_dir)
    if unit_dir.is_symlink() or not unit_dir.is_dir():raise ValueError('real unit directory required')
    result={}
    for path in sorted(unit_dir.iterdir()):
        name=path.name
        if name.startswith('idcs-'):
            if path.is_dir() and not path.is_symlink():
                if not name.endswith('.d'):raise ValueError('unknown IDCS unit directory: '+name)
                for drop in sorted(path.iterdir()):
                    result[drop.relative_to(unit_dir).as_posix()]=file_record(drop)
            else:result[name]=file_record(path)
        elif name.endswith(('.wants','.requires')):
            if path.is_symlink():raise ValueError('symlinked dependency directory requires manual review: '+name)
            if not path.is_dir():raise ValueError('dependency path is not a directory: '+name)
            for link in sorted(path.iterdir()):
                if link.name.startswith('idcs-'):
                    item=file_record(link)
                    if item['kind']!='symlink':raise ValueError('non-link boot dependency requires manual review')
                    result[link.relative_to(unit_dir).as_posix()]=item
    return result


def check_relative(name):
    value=PurePosixPath(name)
    if (value.is_absolute() or not value.parts or value.as_posix()!=name or any(part in ('..','.') for part in name.split('/'))
            or '\\' in name or '\x00' in name):raise ValueError('unsafe unit archive path')
    return value


def prepare_package(root,host,inventory,tree,*,release_path,shared_marker=None,live_overlay=None,reviewed_dropins=None):
    """Exact topology/config review artifact, not an executable rollout permit."""
    plan=migration_plan(root,host,inventory)
    known=set(inventory['units'])
    if {name for name in tree if '/' not in name}!=known:
        raise ValueError('captured fragments differ from installed inventory')
    release=PurePosixPath(release_path)
    if (not release.is_absolute() or release.parent.name!='IDCS-releases'
            or any(char.isspace() for char in release_path) or any(char in release_path for char in ('@','%','\\'))
            or '..' in release.parts):raise ValueError('explicit immutable release path required')
    reviews=reviewed_dropins or {}
    for name,item in tree.items():
        path=check_relative(name)
        if len(path.parts)>2:raise ValueError('nested installed unit object requires manual review')
        if len(path.parts)==2:
            parent=path.parts[0]
            if parent.endswith('.d'):
                if parent[:-2] not in known or reviews.get(name)!=sha(json.dumps(item,sort_keys=True).encode()):
                    raise ValueError('unreviewed drop-in: '+name)
            elif not parent.endswith(('.wants','.requires')) or path.name not in known:
                raise ValueError('unknown boot dependency: '+name)
        elif item['kind']!='file':
            # A mask/alias must be visible, not silently replaced by a file.
            raise ValueError('masked/aliased fragment requires explicit reconciliation: '+name)
        else:
            previous=inventory['units'][name]
            if base64.b64decode(item['data']).decode('utf-8')!=previous['main_text']:
                raise ValueError('fragment bytes differ from inventory: '+name)
    desired={name:dict(kind='file',data=base64.b64encode(render_unit(record['text'],release).encode()).decode(),
        sha256=sha(render_unit(record['text'],release).encode()),mode=0o644) for name,record in plan['desired'].items()}
    changes={name:dict(before=tree.get(name),after=desired.get(name)) for name in sorted(set(tree)|set(desired))}
    marker=None if shared_marker is None else file_record(Path(shared_marker))
    if marker is not None and marker['kind']!='file':raise ValueError('shared marker cannot be an alias/mask')
    overlay=None if live_overlay is None else file_record(Path(live_overlay))
    if overlay is not None and overlay['kind']!='file':raise ValueError('live overlay cannot be an alias/mask')
    package=dict(version=1,host=plan['host'],captured_ns=time.time_ns(),release_path=release_path,
        topology=plan,baseline_tree=tree,desired_tree=desired,changes=changes,
        shared_marker_backup=marker,shared_marker_migration='backup/review retained; both resident peers must reconcile fresh state',
        shared_marker_path=None if shared_marker is None else str(Path(shared_marker).resolve()),
        live_overlay_path=None if live_overlay is None else str(Path(live_overlay).resolve()),live_overlay_backup=overlay,
        config_paths_explicit=shared_marker is not None and live_overlay is not None,
        boot_policy='old links retained in archive; no new enablement or autostart is inferred',
        activation_ready=False,service_actions_executed=False,physical_activation=False)
    package['package_sha256']=sha(json.dumps(package,sort_keys=True,separators=(',',':')).encode())
    return package


def _write_record(root,name,record):
    """Only called inside a newly created rehearsal tree, not installed units."""
    path=root.joinpath(*check_relative(name).parts)
    parent=path.parent
    while parent!=root:
        if parent.is_symlink():raise ValueError('symlinked rehearsal parent')
        parent=parent.parent
    if file_record(path) is not None:raise ValueError('rehearsal target already exists')
    path.parent.mkdir(parents=True,exist_ok=True)
    if record['kind']=='symlink':path.symlink_to(record['target'])
    elif record['kind']=='file':
        raw=base64.b64decode(record['data'],validate=True)
        if sha(raw)!=record['sha256']:raise ValueError('archive content digest differs')
        with path.open('xb') as stream:stream.write(raw)
        path.chmod(record['mode'])
    else:raise ValueError('unknown archive object')


def rehearse(package,output,*,fail_after=None):
    """Fresh sandbox only. Retire by archiving; restore via compare-and-swap.

    No installed destination or process/service API exists here. All baseline,
    candidate and failed intermediate artifacts remain available for inspection.
    """
    if os.name!='posix':raise ValueError('POSIX filesystem rehearsal required; Windows supports package preparation only')
    body={k:v for k,v in package.items() if k!='package_sha256'}
    if sha(json.dumps(body,sort_keys=True,separators=(',',':')).encode())!=package['package_sha256']:
        raise ValueError('migration package changed')
    output=Path(output).resolve()
    if output.name in ('system','user') or 'systemd' in output.parts:raise ValueError('refuse installed unit destination')
    output.mkdir(parents=True,exist_ok=False)
    (output/'package.json').write_text(json.dumps(package,indent=2)+'\n')
    units=output/'sandbox';archive=output/'retired';candidate=output/'candidate'
    units.mkdir();archive.mkdir();candidate.mkdir();journal=[]
    for name,item in package['baseline_tree'].items():_write_record(units,name,item)
    error=None;applied=[];rollback_error=None
    try:
        for index,(name,change) in enumerate(package['changes'].items(),1):
            if file_record(units.joinpath(*check_relative(name).parts))!=change['before']:
                raise RuntimeError('rehearsal compare-and-swap failed: '+name)
            if change['before'] is not None:
                destination=archive.joinpath(*check_relative(name).parts);destination.parent.mkdir(parents=True,exist_ok=True)
                units.joinpath(*check_relative(name).parts).replace(destination)
            if change['after'] is not None:_write_record(units,name,change['after'])
            applied.append(name);journal.append(dict(phase='apply',path=name))
            if fail_after==index:raise RuntimeError('injected migration failure')
        if capture_tree(units)!=package['desired_tree']:raise RuntimeError('candidate tree differs')
    except Exception as exc:error=str(exc)
    finally:
        try:
            for name in reversed(applied):
                change=package['changes'][name];path=units.joinpath(*check_relative(name).parts)
                if file_record(path)!=change['after']:raise RuntimeError('rehearsal rollback drift: '+name)
                if change['after'] is not None:
                    saved=candidate.joinpath(*check_relative(name).parts);saved.parent.mkdir(parents=True,exist_ok=True)
                    path.replace(saved)
                if change['before'] is not None:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    archive.joinpath(*check_relative(name).parts).replace(path)
                journal.append(dict(phase='rollback',path=name))
        except Exception as exc:rollback_error=str(exc)
        restored=capture_tree(units)==package['baseline_tree']
        report=dict(passed=not rollback_error and restored and (error is None or error=='injected migration failure'),
            candidate_applied=error is None,error=error,baseline_restored=restored,journal=journal,
            rollback_error=rollback_error,
            package_sha256=package['package_sha256'],service_actions_executed=False,physical_activation=False)
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--host',choices=('pc','jetson','pi'),required=True)
    parser.add_argument('--inventory',type=Path,required=True,help='fresh read-only managed inventory')
    parser.add_argument('--unit-dir',type=Path,required=True,help='read-only capture path')
    parser.add_argument('--release-path',required=True)
    parser.add_argument('--shared-marker',type=Path)
    parser.add_argument('--live-overlay',type=Path)
    parser.add_argument('--dropin-review',type=Path,help='exact relative path -> object digest review mapping')
    parser.add_argument('--output',type=Path,required=True,help='fresh package artifact')
    parser.add_argument('--rehearsal',type=Path,help='optional fresh isolated tree; never installed units')
    args=parser.parse_args(argv)
    if args.rehearsal and os.name!='posix':parser.error('POSIX filesystem rehearsal required')
    if (args.output.resolve().is_relative_to(args.unit_dir.resolve())
            or 'systemd' in args.output.resolve().parts):parser.error('package artifact must be outside installed unit paths')
    package=prepare_package(args.root,args.host,json.loads(args.inventory.read_text()),capture_tree(args.unit_dir),
        release_path=args.release_path,shared_marker=args.shared_marker,
        live_overlay=args.live_overlay,
        reviewed_dropins=None if args.dropin_review is None else json.loads(args.dropin_review.read_text()))
    with args.output.open('x',encoding='utf-8') as stream:stream.write(json.dumps(package,indent=2)+'\n')
    result=None if args.rehearsal is None else rehearse(package,args.rehearsal)
    print(json.dumps(dict(package=str(args.output),package_sha256=package['package_sha256'],
        rehearsal=None if result is None else result['passed'],activation_ready=False)))
    return 0 if result is None or result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
