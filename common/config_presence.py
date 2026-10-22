"""Read-only local config-consumer presence, never control/physical authority.

Receipt freshness alone is insufficient: bind the actual PID start, boot,
module argv and source cwd. Unsupported/missing process inspection is unknown,
not evidence that a service is absent. No signals (including kill(pid,0)).
"""
import os
from pathlib import Path


def process_identity(pid,*,proc=Path('/proc')):
    if type(pid) is not int or pid<=0:return None
    try:
        raw=(proc/str(pid)/'stat').read_text()
        tail=raw[raw.rindex(')')+2:].split()
        start_ticks=int(tail[19])
        boot=(proc/'sys/kernel/random/boot_id').read_text().strip()
        if not boot or start_ticks<0:return None
        return dict(pid=pid,start_ticks=start_ticks,boot_id=boot)
    except (OSError,ValueError,IndexError):return None


def receipt_owner(module,root):
    identity=process_identity(os.getpid())
    return None if identity is None else dict(identity,module=module,source_root=str(Path(root).resolve()))


def valid_owner(owner,*,module,root,proc=Path('/proc')):
    if not isinstance(module,str) or not isinstance(owner,dict) or owner.get('module')!=module:return False
    pid=owner.get('pid');identity=process_identity(pid,proc=proc)
    if identity is None or any(owner.get(key)!=value for key,value in identity.items()):return False
    try:
        expected=Path(root).resolve()
        if owner.get('source_root')!=str(expected) or (proc/str(pid)/'cwd').resolve(strict=True)!=expected:return False
        argv=(proc/str(pid)/'cmdline').read_bytes().split(b'\0')
        return any(value==b'-m' and index+1<len(argv) and argv[index+1]==module.encode()
            for index,value in enumerate(argv))
    except (OSError,ValueError):return False


def presence(receipt,*,module,root,now_ns,owner_check=valid_owner):
    if not isinstance(receipt,dict):return 'unknown'
    stamp=receipt.get('updated_monotonic_ns')
    if (type(stamp) is not int or type(now_ns) is not int or not 0<=now_ns-stamp<=3_000_000_000
            or not owner_check(receipt.get('process_owner'),module=module,root=root)):
        return 'unknown'
    return 'active'
