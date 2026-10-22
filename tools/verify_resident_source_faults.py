"""Bounded CPU-only input fault isolation, no GPU/camera/services/hardware.

Actual Gst bins and shared selector are exercised with absent and failing fake
camera branches. Does not qualify Argus, NVMM, inference or real camera recovery.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time


def exercise(Gst,camera):
    from jetson.deepstream.source_branches import NativeSourceBranches
    pipeline=Gst.parse_launch('input-selector name=source_selector sync-streams=true sync-mode=clock '
        '! identity name=shared ! fakesink name=decoded sync=false async=false '
        f'bin.( name=camera_ingest {camera} ! queue ) ! source_selector.sink_0 '
        'bin.( name=sim_ingest videotestsrc name=sim is-live=true pattern=ball '
        '! video/x-raw,width=320,height=240,framerate=30/1 ! queue ) ! source_selector.sink_1')
    faults=[];decoded=[];errors=[]
    owner=NativeSourceBranches(pipeline,Gst,on_fault=lambda source,reason:faults.append((source,reason)))
    shared=pipeline.get_by_name('shared')
    def on_frame(_pad,_info):
        decoded.append(time.monotonic_ns());return Gst.PadProbeReturn.OK
    shared.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,on_frame)
    selector=pipeline.get_by_name('source_selector')
    selector.set_property('active-pad',selector.get_static_pad('sink_1'))
    began=time.monotonic_ns()
    try:
        pipeline.set_state(Gst.State.PLAYING);owner.start()
        while time.monotonic_ns()-began<3_000_000_000:
            bus=pipeline.get_bus()
            message=bus.timed_pop_filtered(20*Gst.MSECOND,Gst.MessageType.ERROR|Gst.MessageType.EOS)
            if message is not None and not owner.handle_message(message):
                errors.append(str(message.parse_error()) if message.type==Gst.MessageType.ERROR else 'shared EOS')
        warm=[stamp for stamp in decoded if stamp>=began+500_000_000]
        gaps=[(right-left)/1e6 for left,right in zip(warm,warm[1:])]
        fps=(len(warm)-1)/((warm[-1]-warm[0])/1e9) if len(warm)>1 else 0
        gap=max(gaps,default=None)
        status=owner.status()
        passed=(not errors and faults and set(status['faults'])=={'camera'} and len(decoded)>=80
            and fps>=28 and gap is not None and gap<=100
            and shared==pipeline.get_by_name('shared') and pipeline.current_state==Gst.State.PLAYING)
        return dict(passed=bool(passed),camera=camera,decoded=len(decoded),warm_fps=fps,max_gap_ms=gap,
            errors=errors,faults=faults,status=status,decoded_local_monotonic_ns=decoded)
    finally:
        pipeline.set_state(Gst.State.NULL);owner.close();pipeline.get_state(Gst.SECOND)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--source-revision',required=True)
    args=parser.parse_args(argv);args.output.mkdir(parents=True,exist_ok=False)
    import gi
    gi.require_version('Gst','1.0')
    from gi.repository import Gst
    Gst.init(None)
    report=dict(passed=False,errors=[],scope=__doc__,host=platform.node(),native=Gst.version_string(),
        source_revision=args.source_revision,clock='host-local monotonic_ns',
        source_sha256={name:hashlib.sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest()
            for name in ('tools/verify_resident_source_faults.py','jetson/deepstream/source_branches.py')})
    try:
        report['phases']=[exercise(Gst,'filesrc location=/idcs-deliberately-absent-camera-fixture ! identity'),
            exercise(Gst,'videotestsrc is-live=true ! video/x-raw,framerate=30/1 ! identity error-after=30'),
            exercise(Gst,'videotestsrc is-live=true num-buffers=30 ! video/x-raw,framerate=30/1')]
        report['passed']=all(phase['passed'] for phase in report['phases'])
    except Exception as exc:report['errors'].append(str(exc))
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:([{k:v for k,v in phase.items() if k!='decoded_local_monotonic_ns'}
        for phase in value] if key=='phases' else value) for key,value in report.items()}))
    return 0 if report['passed'] and not report['errors'] else 1


if __name__=='__main__':raise SystemExit(main())
