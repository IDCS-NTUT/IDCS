"""Crash-resumable file placement for the resident cutover, no service API.

This is the filesystem component, not permission to install/start a cohort.
Production callers must quiesce every host and preserve its boot/config policy
before placement. The standalone CLI only rehearses inside a fresh sandbox.
No source/recording tree is deleted. Complete before/after bytes, links and
ownership remain in the sealed descriptor even after successful rollback.
"""
import argparse
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import uuid

from tools.resident_migration import check_relative,file_record,sha


def digest(value):
    return sha(json.dumps(value,sort_keys=True,separators=(',',':')).encode())


def sync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def durable_json(path,value):
    """Atomic durable receipt, with a unique same-directory temporary file."""
    temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    raw=(json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
    with temporary.open('xb') as stream:
        stream.write(raw);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path);sync_dir(path.parent)


def record(path):
    item=file_record(path)
    if item is None:return None
    if os.listxattr(path,follow_symlinks=False):
        raise ValueError('extended attributes require a separately reviewed preservation adapter')
    info=path.lstat()
    return dict(item,uid=info.st_uid,gid=info.st_gid)


def validate_record(item):
    if item is None:return
    if not isinstance(item,dict) or type(item.get('uid')) is not int or type(item.get('gid')) is not int:
        raise ValueError('explicit POSIX ownership required')
    if item['uid']<0 or item['gid']<0:raise ValueError('invalid ownership')
    if item.get('kind')=='file':
        if set(item)!={'kind','data','sha256','mode','uid','gid'}:raise ValueError('unexpected file fields')
        raw=base64.b64decode(item['data'],validate=True)
        if sha(raw)!=item['sha256'] or type(item['mode']) is not int or not 0<=item['mode']<=0o777:
            raise ValueError('invalid file bytes/mode')
    elif item.get('kind')=='symlink':
        if set(item)!={'kind','target','uid','gid'} or not isinstance(item['target'],str) or not item['target'] or '\0' in item['target']:
            raise ValueError('invalid link')
    else:raise ValueError('unsupported filesystem object')


def safe_root(path):
    path=Path(path)
    if not path.is_absolute() or path==Path(path.anchor):raise ValueError('explicit non-root destination required')
    if path!=path.resolve(strict=True) or not path.is_dir():raise ValueError('real canonical destination directory required')
    return path


def safe_path(root,name):
    path=root.joinpath(*check_relative(name).parts)
    current=root
    for part in path.relative_to(root).parts[:-1]:
        current=current/part
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            raise ValueError('symlink/non-directory destination parent')
    return path


def managed_name(name,namespace):
    path=check_relative(name)
    if namespace in ('whole','explicit'):return path
    if namespace!='idcs_units':raise ValueError('unknown filesystem namespace')
    parts=path.parts
    if (len(parts)==1 and parts[0].startswith('idcs-')
            or len(parts)==2 and (parts[0].startswith('idcs-') and parts[0].endswith('.d')
                or parts[0].endswith(('.wants','.requires')) and parts[1].startswith('idcs-'))):return path
    raise ValueError('path outside IDCS unit namespace')


def snapshot(root,*,namespace='whole',managed_paths=None):
    """Exact non-directory objects; refuse special files and linked directories."""
    root=safe_root(root);result={}
    if namespace=='explicit':
        if not isinstance(managed_paths,(tuple,list)) or len(set(managed_paths))!=len(managed_paths):
            raise ValueError('exact explicit paths required')
        for name in managed_paths:
            item=record(safe_path(root,name))
            if item is not None:result[name]=item
        return result
    if managed_paths is not None:raise ValueError('explicit paths only allowed with explicit namespace')
    if namespace=='idcs_units':
        from tools.resident_migration import capture_tree
        return {name:record(root.joinpath(*check_relative(name).parts)) for name in capture_tree(root)}
    if namespace!='whole':raise ValueError('unknown filesystem namespace')
    for folder,dirs,files in os.walk(root,followlinks=False):
        for name in list(dirs):
            path=Path(folder)/name
            if path.is_symlink():
                result[path.relative_to(root).as_posix()]=record(path);dirs.remove(name)
        for name in files:
            path=Path(folder)/name
            result[path.relative_to(root).as_posix()]=record(path)
    return result


class FileTransaction:
    """Durable exact-CAS placement/rollback; injectable crash boundaries.

    State/progress is advisory. Recovery checks actual before/after objects even
    when a process died between rename and receipt. Unexpected external edits
    refuse overwrite, retaining the descriptor and partial evidence. No catch
    turns a failed operation into a completed rollout or automatic restart.
    """
    def __init__(self,artifact):
        if os.name!='posix':raise ValueError('POSIX durable placement required')
        self.artifact=safe_root(Path(artifact))
        descriptor_path=self.artifact/'descriptor.json'
        if descriptor_path.is_symlink():raise ValueError('linked descriptor')
        self.descriptor=json.loads(descriptor_path.read_text())
        body={key:value for key,value in self.descriptor.items() if key!='sha256'}
        if digest(body)!=self.descriptor.get('sha256'):raise ValueError('transaction descriptor changed')
        self.root=safe_root(Path(self.descriptor['destination']))
        self.namespace=self.descriptor.get('namespace','whole')
        self.managed_paths=self.descriptor.get('managed_paths')
        if self.namespace not in ('whole','idcs_units','explicit'):raise ValueError('unknown filesystem namespace')
        if self.namespace=='explicit':
            if (not isinstance(self.managed_paths,list) or not self.managed_paths
                    or len(set(self.managed_paths))!=len(self.managed_paths)):
                raise ValueError('exact explicit paths required')
            for name in self.managed_paths:safe_path(self.root,name)
        elif self.managed_paths is not None:raise ValueError('explicit paths only allowed with explicit namespace')
        if self.artifact.is_relative_to(self.root) or self.root.is_relative_to(self.artifact):
            raise ValueError('artifact/destination trees must be disjoint')
        self.staging=safe_root(self.artifact/'staging')
        if self.staging.stat().st_dev!=self.root.stat().st_dev:
            raise ValueError('atomic placement requires same-filesystem staging')
        expected={name:dict(before=self.descriptor['before'].get(name),after=self.descriptor['after'].get(name))
            for name in sorted(self.descriptor['before'].keys()|self.descriptor['after'].keys())
            if self.descriptor['before'].get(name)!=self.descriptor['after'].get(name)}
        if expected!=self.descriptor['changes']:raise ValueError('inconsistent transaction changes')
        for tree in (self.descriptor['before'],self.descriptor['after']):
            for name,item in tree.items():
                if self.managed_paths is not None and name not in self.managed_paths:raise ValueError('unreviewed explicit path')
                managed_name(name,self.namespace)
                safe_path(self.root,name);validate_record(item)
                if item is None:raise ValueError('snapshot must omit absent objects')
        for name,change in self.descriptor['changes'].items():
            safe_path(self.root,name)
            if set(change)!={'before','after'}:raise ValueError('unexpected change fields')
            validate_record(change['before']);validate_record(change['after'])

    @classmethod
    def create(cls,root,artifact,before,after,*,scope,namespace='whole',managed_paths=None):
        if os.name!='posix':raise ValueError('POSIX durable placement required')
        root=safe_root(Path(root));artifact=Path(artifact)
        if not artifact.is_absolute() or artifact!=artifact.resolve():raise ValueError('canonical absolute artifact directory required')
        parent=safe_root(artifact.parent)
        if root.stat().st_dev!=parent.stat().st_dev:raise ValueError('atomic placement requires same-filesystem staging')
        if artifact.is_relative_to(root) or root.is_relative_to(artifact):raise ValueError('artifact/destination trees must be disjoint')
        if not isinstance(scope,str) or not scope:raise ValueError('explicit review scope required')
        if namespace=='explicit':
            if not isinstance(managed_paths,(tuple,list)) or not managed_paths or len(set(managed_paths))!=len(managed_paths):
                raise ValueError('exact explicit paths required')
            managed_paths=list(managed_paths)
            for name in managed_paths:safe_path(root,name)
        elif managed_paths is not None:raise ValueError('explicit paths only allowed with explicit namespace')
        for tree in (before,after):
            for name,item in tree.items():
                if managed_paths is not None and name not in managed_paths:raise ValueError('unreviewed explicit path')
                managed_name(name,namespace)
                safe_path(root,name);validate_record(item)
                if item is None:raise ValueError('snapshot must omit absent objects')
        if snapshot(root,namespace=namespace,managed_paths=managed_paths)!=before:raise ValueError('destination differs from captured baseline')
        changes={name:dict(before=before.get(name),after=after.get(name))
            for name in sorted(before.keys()|after.keys()) if before.get(name)!=after.get(name)}
        descriptor=dict(version=1,destination=str(root),scope=scope,namespace=namespace,managed_paths=managed_paths,before=before,after=after,changes=changes,
            service_authority=False,physical_authority=False)
        descriptor['sha256']=digest(descriptor)
        artifact.mkdir(mode=0o700,exist_ok=False);sync_dir(artifact.parent)
        (artifact/'staging').mkdir(mode=0o700);sync_dir(artifact)
        durable_json(artifact/'descriptor.json',descriptor)
        durable_json(artifact/'state.json',dict(phase='prepared',inflight=None,completed=[]))
        return cls(artifact)

    def state(self):
        with self.lock():return self._load_state()

    def _load_state(self):
        path=self.artifact/'state.json'
        if path.is_symlink():raise ValueError('linked transaction state')
        try:value=json.loads(path.read_text())
        except FileNotFoundError:
            # Crash during preparation, after the sealed descriptor but before
            # the initial state receipt. Recover only while the target is still
            # EXACTLY its baseline; a missing cursor after mutation is unknown.
            if self.capture()!=self.descriptor['before']:
                raise RuntimeError('missing transaction state after possible target mutation')
            value=dict(phase='prepared',inflight=None,completed=[]);self.save(value)
        if (not isinstance(value,dict) or set(value)!={'phase','inflight','completed'}
                or value['phase'] not in ('prepared','applying','placed','restoring','restored')
                or not isinstance(value['completed'],list)
                or any(name not in self.descriptor['changes'] for name in value['completed'])
                or value['inflight'] is not None and value['inflight'] not in self.descriptor['changes']):
            raise ValueError('malformed transaction state')
        return value

    def save(self,state):durable_json(self.artifact/'state.json',state)

    def capture(self):return snapshot(self.root,namespace=self.namespace,managed_paths=self.managed_paths)

    @contextmanager
    def lock(self):
        import fcntl
        fd=os.open(self.artifact/'writer.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield
        finally:os.close(fd)

    def _parents(self,path):
        relative=path.parent.relative_to(self.root);current=self.root
        for part in relative.parts:
            current=current/part
            if not current.exists():
                current.mkdir(mode=0o755);sync_dir(current.parent)
            if current.is_symlink() or not current.is_dir():raise ValueError('destination parent changed')

    def _replace(self,name,expected,desired,*,fault):
        path=safe_path(self.root,name)
        if record(path)!=expected:raise RuntimeError('destination CAS differs: '+name)
        self._parents(path)
        # Stale temp objects are retained for inspection, never replayed as an
        # installed fragment. Unique names prevent reuse after a killed writer.
        temporary=self.staging/(uuid.uuid4().hex+'.tmp')
        if desired is not None:
            if desired['kind']=='file':
                raw=base64.b64decode(desired['data'],validate=True)
                with temporary.open('xb') as stream:
                    stream.write(raw);stream.flush()
                    os.fchown(stream.fileno(),desired['uid'],desired['gid'])
                    os.fchmod(stream.fileno(),desired['mode']);os.fsync(stream.fileno())
            else:
                temporary.symlink_to(desired['target'])
                os.chown(temporary,desired['uid'],desired['gid'],follow_symlinks=False)
            sync_dir(self.staging)
            fault('staged',name)
        # Recheck after writing; the final rename cannot overwrite a known
        # divergent edit observed during staging. Caller still needs the host
        # maintenance lock; this is not a hostile multi-writer lock protocol.
        if record(path)!=expected:raise RuntimeError('destination changed during staging: '+name)
        if desired is None:
            if expected is not None:path.unlink()
        else:temporary.replace(path)
        sync_dir(path.parent)
        if desired is not None:sync_dir(self.staging)
        fault('replaced',name)

    def _check_union(self):
        # No extra object may be silently adopted on a resumed transaction.
        actual=self.capture()
        if actual.keys()-self.descriptor['before'].keys()-self.descriptor['after'].keys():
            raise RuntimeError('unexpected destination objects')
        for name in self.descriptor['before'].keys()|self.descriptor['after'].keys():
            if actual.get(name) not in (self.descriptor['before'].get(name),self.descriptor['after'].get(name)):
                raise RuntimeError('destination drift: '+name)

    def apply(self,*,fault=lambda stage,name:None):
        with self.lock():return self._apply(fault=fault)

    def _apply(self,*,fault):
        state=self._load_state()
        if state['phase'] not in ('prepared','applying','placed'):raise ValueError('transaction cannot apply in this phase')
        self._check_union()
        state.update(phase='applying');self.save(state)
        for name,change in self.descriptor['changes'].items():
            current=record(safe_path(self.root,name))
            if current==change['after']:continue
            if current!=change['before']:raise RuntimeError('apply drift: '+name)
            state.update(inflight=name);self.save(state);fault('intent',name)
            self._replace(name,current,change['after'],fault=fault)
            state.update(inflight=None,completed=[*state['completed'],name]);self.save(state);fault('recorded',name)
        if self.capture()!=self.descriptor['after']:raise RuntimeError('placed snapshot differs')
        state.update(phase='placed',inflight=None);self.save(state)
        return dict(phase='placed',sha256=self.descriptor['sha256'],service_actions=False)

    def rollback(self,*,fault=lambda stage,name:None):
        with self.lock():return self._rollback(fault=fault)

    def _rollback(self,*,fault):
        state=self._load_state()
        if state['phase'] not in ('prepared','applying','placed','restoring','restored'):
            raise ValueError('transaction cannot restore in this phase')
        self._check_union()
        state.update(phase='restoring');self.save(state)
        for name,change in reversed(list(self.descriptor['changes'].items())):
            current=record(safe_path(self.root,name))
            if current==change['before']:continue
            if current!=change['after']:raise RuntimeError('rollback drift: '+name)
            state.update(inflight=name);self.save(state);fault('intent',name)
            self._replace(name,current,change['before'],fault=fault)
            state.update(inflight=None);self.save(state);fault('recorded',name)
        if self.capture()!=self.descriptor['before']:raise RuntimeError('restored snapshot differs')
        state.update(phase='restored',inflight=None);self.save(state)
        return dict(phase='restored',sha256=self.descriptor['sha256'],service_actions=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='fresh isolated rehearsal only')
    args=parser.parse_args(argv)
    if os.name!='posix':parser.error('POSIX filesystem required')
    package=json.loads(args.package.read_text())
    if digest({k:v for k,v in package.items() if k!='package_sha256'})!=package['package_sha256']:
        parser.error('migration package changed')
    output=args.output.resolve()
    if 'systemd' in output.parts or output.name in ('system','user'):parser.error('refuse installed unit destination')
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    destination=output/'sandbox';destination.mkdir()
    from tools.resident_migration import _write_record
    for name,item in package['baseline_tree'].items():_write_record(destination,name,item)
    before=snapshot(destination,namespace='idcs_units')
    after={name:dict(item,uid=os.getuid(),gid=os.getgid()) for name,item in package['desired_tree'].items()}
    transaction=FileTransaction.create(destination,output/'transaction',before,after,
        scope='sandbox-only migration package '+package['package_sha256'],namespace='idcs_units')
    placed=transaction.apply();restored=FileTransaction(output/'transaction').rollback()
    report=dict(passed=transaction.capture()==before,placed=placed,restored=restored,
        package_sha256=package['package_sha256'],service_actions=False,physical_authority=False,
        scope='fresh sandbox with caller ownership; not installed root ACL/boot/cohort acceptance')
    durable_json(output/'result.json',report);print(json.dumps(report));return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
