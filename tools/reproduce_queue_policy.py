"""CPU/socket-free queue-policy reproduction with retained provenance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    args=parser.parse_args()
    folder=args.evidence.resolve();folder.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    from common.encoded_queue import register
    from common.encoded_queue_native import load
    register();native=load()
    from gi.repository import Gst
    def git(*args):return subprocess.check_output(['git',*args],cwd=root,text=True).strip()
    selection=['tests/test_encoded_queue.py','tests/test_live_queue_policy.py','tests/test_queue_policy_native.py']
    command=[sys.executable,'-m','pytest','-q','-p','no:cacheprovider','--tb=short',*selection]
    provenance=dict(base_commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
        dirty=git('status','--short'),python=sys.version,platform=platform.platform(),
        gst=Gst.version_string(),native_library=native.source_path,
        native_sha256=hashlib.sha256(Path(native.source_path).read_bytes()).hexdigest(),
        native_source_sha256=hashlib.sha256((root/'common/native/encoded_queue.c').read_bytes()).hexdigest(),
        compiler=subprocess.check_output([os.environ.get('CC','cc'),'--version'],text=True).splitlines()[0],
        command=command,scope='offline CPU only, no sockets/GPU/services/devices',
        start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    environment=dict(os.environ,IDCS_QUEUE_EVIDENCE_DIR=str(folder),PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run(command,cwd=root,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (folder/'tests.log').write_text(result.stdout)
    provenance.update(exit_code=result.returncode,end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (folder/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(result.stdout,end='');print('Evidence:',folder)
    return result.returncode


if __name__=='__main__':raise SystemExit(main())
