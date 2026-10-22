"""Read-only immutable source/unit/external-asset verification for cutover.

No stage/install/service action. A clean Git tree alone cannot prove external
engine/library links: their explicit reviewed targets and bytes are rechecked.
This is integrity/provenance, not native ABI, detector quality or performance.
"""
import base64
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess

from tools.deployment import render_unit
from tools.resident_file_transaction import digest
from tools.resident_topology import unit_files,validate_topology


def run(argv):
    result=subprocess.run(argv,capture_output=True,text=True,timeout=60)
    if result.returncode:raise RuntimeError('read-only source check failed: '+result.stderr)
    return result.stdout


def hash_file(path):
    path=Path(path);resolved=path.resolve(strict=True)
    if not resolved.is_file():raise ValueError('reviewed asset is not a regular file')
    fd=os.open(resolved,os.O_RDONLY|getattr(os,'O_NONBLOCK',0)|getattr(os,'O_NOFOLLOW',0))
    with os.fdopen(fd,'rb') as stream:
        before=os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):raise ValueError('reviewed asset changed to a nonregular file')
        hasher=hashlib.sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b''):hasher.update(chunk)
        after=os.fstat(stream.fileno())
    fields=('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')
    current=path.stat()
    # Windows fstat/stat expose different legacy ctime meanings on Python3.14
    # (observed fd=write time/path=creation time). Compare ctime across the same
    # open descriptor there; POSIX still requires ctime across fd and pathname.
    path_fields=fields if os.name!='nt' else fields[:-1]
    if (any(getattr(before,key)!=getattr(after,key) for key in fields)
            or any(getattr(after,key)!=getattr(current,key) for key in path_fields)
            or path.resolve(strict=True)!=resolved):raise RuntimeError('asset changed during read')
    return dict(resolved=str(resolved),sha256=hasher.hexdigest())


class ImmutableSource:
    def __init__(self,package,commit,assets,*,required_assets,git=run):
        if digest({k:v for k,v in package.items() if k!='package_sha256'})!=package['package_sha256']:
            raise ValueError('migration package changed')
        if not isinstance(commit,str) or not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('full reviewed commit required')
        source=Path(package['release_path'])
        if not source.is_absolute() or source.parent.name!='IDCS-releases':raise ValueError('explicit immutable release required')
        if not isinstance(assets,dict) or set(assets)!=set(required_assets):raise ValueError('exact explicit asset-role review required')
        if package['host']=='jetson' and not {'detector_engine','detector_parser','visual_lock_native','tracker_library'}<=set(assets):
            raise ValueError('Jetson engine/parser/ROI/tracker integrity reviews required')
        for role,rows in assets.items():
            if not isinstance(role,str) or not role or not isinstance(rows,list) or not rows:raise ValueError('nonempty reviewed asset role required')
            for row in rows:
                if (not isinstance(row,dict) or set(row)!={'path','resolved','sha256'}
                        or not isinstance(row['path'],str) or not Path(row['path']).is_absolute()
                        or not isinstance(row['resolved'],str) or not Path(row['resolved']).is_absolute()
                        or not isinstance(row['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',row['sha256'])):
                    raise ValueError('explicit resolved asset path/hash required')
        from copy import deepcopy
        self.package=deepcopy(package);self.source=source;self.commit=commit;self.assets=deepcopy(assets);self.git=git

    def __call__(self):
        source=self.source
        if source!=source.resolve(strict=True) or not source.is_dir():raise RuntimeError('immutable release is linked/unavailable')
        if self.git(['git','-C',str(source),'rev-parse','HEAD']).strip()!=self.commit:raise RuntimeError('release commit differs')
        if self.git(['git','-C',str(source),'status','--porcelain','--untracked-files=normal']).strip():
            raise RuntimeError('release source is not clean')
        validate_topology(source)
        host=self.package['host']
        desired={name:render_unit(text,source).encode() for name,text in unit_files(source,host,resident=True).items()}
        if set(desired)!=set(self.package['desired_tree']):raise RuntimeError('candidate unit inventory differs')
        for name,raw in desired.items():
            item=self.package['desired_tree'][name]
            if (item.get('kind')!='file' or item.get('mode')!=0o644 or item.get('sha256')!=hashlib.sha256(raw).hexdigest()
                    or base64.b64decode(item['data'],validate=True)!=raw):raise RuntimeError('candidate unit bytes differ: '+name)
        for role,rows in self.assets.items():
            for row in rows:
                actual=hash_file(row['path'])
                if actual!={key:row[key] for key in ('resolved','sha256')}:raise RuntimeError('reviewed external asset differs: '+role)
        return True
