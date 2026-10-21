"""Bounded, sequential native isolation cases; one GPU child at a time.

Run under tools.run_visual_lock_trial_guard. Stop at the first failed boundary
and preserve its stdout/JSON/return code. No service or motor operations here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


CASES=(
    ('synthetic-transport',('--no-tracker','--no-reset','--no-injection')),
    ('synthetic-tracker-images',('--no-reset','--no-injection')),
    ('synthetic-full',()),
    ('camera-transport',('--camera','--no-tracker','--no-reset','--no-injection')),
    ('camera-full',('--camera',)),
)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case',choices=[name for name,_ in CASES])
    args=parser.parse_args(argv)
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,started_wall_ns=time.time_ns(),cases=[])
    cases=CASES if args.case is None else tuple(case for case in CASES if case[0]==args.case)
    try:
        for name,options in cases:
            print('native isolation: '+name,flush=True)
            command=[sys.executable,'-m','tools.verify_resident_ingest',*options,
                '--output',str(args.output/(name+'.json'))]
            started=time.monotonic_ns()
            with (args.output/(name+'.log')).open('w') as log:
                try:
                    result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=25)
                    code=result.returncode
                except subprocess.TimeoutExpired:code=124
            report['cases'].append(dict(name=name,command=command,returncode=code,
                elapsed_ns=time.monotonic_ns()-started))
            print(f'native isolation: {name} returncode={code}',flush=True)
            if code!=0:return 1
        report['passed']=True
        return 0
    finally:
        report['finished_wall_ns']=time.time_ns()
        (args.output/'matrix.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':raise SystemExit(main())
