"""Bounded actual native entry point + six CPU owners, Camera/shadow only.

Run under run_visual_lock_trial_guard on Jetson. Fresh isolated config/ports;
all return video stays loopback. Requires reviewed engine/parser/ROI artifacts
in the trial/release itself. No GPIO, serial, motion permission or armed panel.
Unlike the earlier pipeline wrapper, the GPU owner is the actual runtime module.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def isolated_overlay(*,registered_return=False):
    return dict(video=dict(active_profile='720p'),net=dict(rtp_port=15990,
        header_push='tcp://127.0.0.1:15991',zmq_perception_v2='tcp://127.0.0.1:15992',
        zmq_operator_selection='tcp://127.0.0.1:15980',
        zmq_visual_roi_seed='tcp://127.0.0.1:15995',zmq_return_frame_identity='tcp://127.0.0.1:15996',
        return_ip='127.0.0.1',return_mirror_ips=[],rtp_return_port=15997,
        return_rtcp_feedback_port=15998,return_rtcp_sender_report_port=15999),
        deepstream=dict(input_mode='resident',argus_flip_method=2,argus_wb_mode=3,
            resident=dict(owner_bind='tcp://127.0.0.1:15994',snapshot_bind='tcp://127.0.0.1:15993',
                mode_connect='tcp://127.0.0.1:15989',return_register=registered_return)))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--registered-return',action='store_true',help='qualify the production agent-registered receiver path')
    args=parser.parse_args(argv)
    if sys.platform!='linux':parser.error('Jetson Linux native integration required')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    from common.shutdown import install_signal_handlers
    from tools.runtime_process_guard import find_module_owners
    from tools.resident_source_proof import hash_file
    from common.config_presence import presence
    from common.config import resolve_config_paths
    from common.live_config import runtime_bundle
    from tools.resident_services_fixture import CameraServicesFixture
    stop=install_signal_handlers();native=None;services=None;decoder=None;log=None
    report=dict(passed=False,errors=[],scope='actual native Camera/shadow entry point, six CPU owners and loopback CPU return decode; not installed/Pi/motion/endurance acceptance')
    try:
        owners=find_module_owners(['jetson.deepstream.runtime','tools.verify_resident_pipeline',
            'tools.verify_resident_entrypoint','jetson.visual_lock.live_trial'])
        if owners:raise RuntimeError('preexisting native fixture owners; refuse to stack: '+repr(owners))
        try:Path('/run/idcs/real-bus-authorized').lstat()
        except FileNotFoundError:pass
        else:raise RuntimeError('real bus permission exists; refuse software test')
        if find_module_owners(['tools.serial_io_service','jetson.gimbal_bridge']):raise RuntimeError('physical writer present')
        report['assets']={str(path.relative_to(root)):hash_file(path) for path in (
            root/'assets/models/yolo/yolo26s_dataset3_sim_e30_736_grey1280x720.engine',
            root/'jetson/deepstream/libnvdsinfer_yolo26_parser.so',
            root/'build/visual-lock/libidcs_visual_lock.so',root/'build/visual-lock/libidcs_visual_lock_live_surface.so')}
        report['commit']=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
        report['dirty']=bool(subprocess.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=normal'],text=True).strip())
        import yaml
        overlay=args.output/'native-private.yaml';overlay.write_text(yaml.safe_dump(isolated_overlay(registered_return=args.registered_return)))
        paths=resolve_config_paths(root/'configs/base',[overlay]);bundle=runtime_bundle(paths,overlay={})
        report['native_config_digest']=bundle.digest
        services=CameraServicesFixture(args.output,owner='tcp://127.0.0.1:15994',snapshots='tcp://127.0.0.1:15993',
            mode='tcp://127.0.0.1:15989',roi='tcp://127.0.0.1:15995',registered_return=args.registered_return)
        env=dict(os.environ,IDCS_LIVE_CONFIG=str(args.output/'native-config/live.yaml'),IDCS_RUNTIME_TOPOLOGY='resident',
            PYTHONUNBUFFERED='1')
        command=[sys.executable,'-m','jetson.deepstream.runtime','--config',str(root/'configs/base'),
            '--config-extra',str(overlay),'--duration-s','25','--report',str(args.output/'native-pipeline.json')]
        report['command']=command;log=(args.output/'native.log').open('x')
        native=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        report['native_pid']=native.pid
        # CPU helpers were exec'd before any Gst/native initialization here.
        from tools.resident_return_decode import ReturnDecodeMonitor,decode_window
        decoder=ReturnDecodeMonitor();decoder.wait_warm(timeout_s=10)
        if stop.is_set():raise InterruptedError('native entrypoint test stopping')
        if native.poll() is not None:raise RuntimeError('native owner exited before warm return')
        services.ready(native.pid,decoder.warm_ready_ns)
        result=services.result();report['services']=result
        if not result.get('passed'):raise RuntimeError('actual resident service composition refused: '+repr(result.get('errors')))
        if args.registered_return:
            report['registered_return']=result['registered_return']
        receipt=json.loads((args.output/'native-config/config-status/local--jetson.deepstream.runtime.json').read_text())
        tick=receipt.get('owner_tick_monotonic_ns');now=time.monotonic_ns()
        if (presence(receipt,module='jetson.deepstream.runtime',root=root,now_ns=now)!='active'
                or receipt['process_owner']['pid']!=native.pid or type(tick) is not int or not 0<=now-tick<=3_000_000_000
                or receipt.get('config_digest')!=bundle.digest or receipt.get('config_error')
                or receipt.get('pending_config_keys') or receipt.get('restart_config_keys')):
            raise RuntimeError('actual native config/source/owning-loop receipt missing')
        report['native_config_receipt']=receipt
        transitions=result['transitions'];first=result['timing']['1']['first_observed_after_completion_ms']
        start=max(decoder.warm_ready_ns,transitions[0]['committed_ns']+int(max(150,first+100)*1e6))
        end=transitions[-1]['committed_ns']+500_000_000
        while time.monotonic_ns()<end:
            if stop.is_set():raise InterruptedError('entrypoint return window interrupted')
            time.sleep(.01)
        report['warm_window']=decode_window(decoder.samples,start_ns=start,end_ns=end)
        if not report['warm_window']['passed']:raise RuntimeError('actual entrypoint warm decoded return budget failed')
        report['passed']=True
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        if services is not None:
            try:services.close()
            except Exception as exc:report['errors'].append('services cleanup: '+str(exc))
        if decoder is not None:
            try:
                report['decoded_return']=decoder.close()
                if report['decoded_return']['errors'] or report['decoded_return']['decoder_rebuilt']:
                    report['errors'].append('decoder error/rebuild')
            except Exception as exc:report['errors'].append('decoder cleanup: '+str(exc))
        if native is not None:
            if native.poll() is None:native.terminate()
            try:report['native_exitcode']=native.wait(15)
            except subprocess.TimeoutExpired:
                native.kill();report['native_exitcode']=native.wait(5);report['errors'].append('native required kill')
            if report['native_exitcode']!=0:report['errors'].append('native exit '+str(report['native_exitcode']))
        if log is not None:log.close()
        report['passed']=report['passed'] and not report['errors']
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],errors=report['errors'],warm_window=report.get('warm_window'))),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
