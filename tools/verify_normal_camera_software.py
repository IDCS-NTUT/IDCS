"""Bounded deterministic normal-camera software replay; no hardware or GPU.

Synthetic image observations isolate timing/control/bridge behavior, not YOLO
quality or physical tracking. The full production assembler/PID/FF core is used.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict,replace
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import uuid
from common.config import load_config_bundle, resolve_config_paths
from common.control import ControlConfig, LaserMountConfig
from common.perception import PerceptionFrameV2, PerceptionSnapshotV2, PerceptionTrackV2, TargetSelectionV2
from common.runtime_state import RuntimeToken
from common.schemas import ManualControlState
from jetson.control.resident import ResidentControlProfile, ResidentController
from jetson.motion.backends import SimulatedBackend
from jetson.motion.bridge import ResidentMotionBridge


def run_replay(*, feedforward_scale=0., config=None, profile=None):
    profile=replace(profile or ResidentControlProfile(),feedforward_scale=feedforward_scale)
    if config is None:config=load_config_bundle(resolve_config_paths('configs/base')).mutable_copy()
    control=ControlConfig.from_raw_config(config,(1280,720))
    laser=LaserMountConfig.from_raw_config(config)
    token=RuntimeToken(coordinator_session='software-replay',source_session=uuid.uuid4().hex,
        source_generation=1,tracking_revision=0,backend_epoch=1,backend='simulated',profile_digest=profile.digest)
    controller=ResidentController(token,control,profile,active=True,laser_mount=laser)
    bridge=ResidentMotionBridge();bridge.switch(token,SimulatedBackend(),now_ns=10_000_000_000)
    history=[];trace=[];violations=[]
    for tick in range(600):
        now=10_000_000_000+tick*20_000_000
        pose=bridge.sample(now_ns=now)
        history.append(pose)
        if not 300<=tick<325:controller.pose(pose,now_ns=now)
        capture=history[max(0,tick-1)]
        captured_ns=capture.state.state_monotonic_ns
        world_yaw=.12+.04*math.sin((captured_ns-10_000_000_000)/1e9*.8)
        world_pitch=.08+.02*math.sin((captured_ns-10_000_000_000)/1e9*.6)
        cx=(control.cx_px+math.tan(world_yaw-capture.state.pan)*control.fx_px)/1280
        cy=(control.cy_px-math.tan(world_pitch-capture.state.tilt)*control.fy_px)/720
        frame=PerceptionFrameV2(tracker_session=token.source_session,frame_id=tick,
            source_time_ns=captured_ns,received_time_ns=now,observed_time_ns=now,
            source_clock_domain='jetson_monotonic',receive_clock_domain='jetson_monotonic',
            observation_clock_domain='jetson_monotonic',source_identity_verified=True,width=1280,height=720)
        snapshot=PerceptionSnapshotV2(sequence=tick,frame=frame,
            tracks=(PerceptionTrackV2(track_id=1,class_id='drone',confidence=1.,missed_frames=0,
                box=dict(x=cx-.025,y=cy-.025,w=.05,h=.05)),),
            selection=TargetSelectionV2(track_id=1,source_frame_id=tick,applied_frame_id=tick,
                selected_time_ns=now,selection_clock_domain='jetson_monotonic',policy='fixture'))
        if not 350<=tick<375:controller.observe(snapshot,now_ns=now)
        stop=100<=tick<125
        auto=not 200<=tick<225
        valid=not 250<=tick<275
        manual=400<=tick<425
        controller.panel(ManualControlState(src_ts_ms=0,source='private_software_fixture',active=manual,
            emergency=stop,control_cmd_enabled=auto,control_cmd_valid=valid,
            joystick_raw=(0,0),joystick_rate_cmd=(0.,0.)),now_ns=now)
        command,decision=controller.tick(now_ns=now)
        receipt=bridge.apply(command,now_ns=now)
        if not receipt.accepted:violations.append(dict(tick=tick,reason=receipt.reason))
        required_zero=stop or not auto or not valid or manual or 306<=tick<325 or 356<=tick<375
        rates=(command.intent.yaw_rate_rad_s,command.intent.pitch_rate_rad_s)
        if required_zero and any(abs(v)>1e-12 for v in rates):violations.append(dict(tick=tick,reason='nonzero during hold'))
        trace.append(dict(tick=tick,now_ns=now,source_time_ns=captured_ns,pose=[pose.state.pan,pose.state.tilt],
            raw_pointing_error_rad=[world_yaw-pose.state.pan,world_pitch-pose.state.tilt],
            command=list(rates),reason=command.intent.reason,ff_valid=decision.feedforward.valid,
            ff=list(decision.applied_feedforward_rad_s),hardware_available=pose.state.hardware_available))
    bridge.stop(now)
    errors=sorted(math.hypot(*row['raw_pointing_error_rad']) for row in trace[450:])
    return dict(passed=not violations,ticks=len(trace),clock='deterministic Jetson monotonic',
        scope='normal-camera contracts and stable fake motion; no learned detector/GPU/physical hardware',
        scenario='normal-camera-bearing-v1',seed=0,
        plant=dict(kind='stable-first-order-v1',response_s=.05,rate_limit=.8,
            yaw_bounds=[-math.pi,math.pi],pitch_bounds=[-.2,1.]),
        learned_model=None,token=token.model_dump(),profile=asdict(profile),
        profile_digest=profile.digest,violations=violations,
        tracking_error_p95_rad=errors[int(.95*len(errors))],ff_valid_ticks=sum(row['ff_valid'] for row in trace),trace=trace)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--feedforward-scale',type=float,default=0.)
    parser.add_argument('--config',default='configs/base')
    parser.add_argument('--profile',choices=('stable','configured'),default='stable')
    args=parser.parse_args(argv)
    if args.output.exists():parser.error('choose a new evidence path')
    config=load_config_bundle(resolve_config_paths(args.config)).mutable_copy()
    profile=(ResidentControlProfile.from_config(config,source_clock='jetson_monotonic')
        if args.profile=='configured' else ResidentControlProfile())
    report=run_replay(feedforward_scale=args.feedforward_scale,config=config,profile=profile)
    root=Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    config_json=json.dumps(config,sort_keys=True,default=str)
    # Include dirty and new source content, not just a clean HEAD identifier.
    files=git('ls-files','-c','-m','-o','--exclude-standard').splitlines()
    digest=hashlib.sha256()
    for name in sorted(set(files)):
        path=root/name
        if path.is_file():digest.update(name.encode()+b'\0'+path.read_bytes()+b'\0')
    report['provenance']=dict(commit=git('rev-parse','HEAD'),dirty=bool(git('status','--porcelain')),
        source_sha256=digest.hexdigest(),resolved_config=config,
        config_sha256=hashlib.sha256(config_json.encode()).hexdigest(),
        plant_sha256=hashlib.sha256(json.dumps(report['plant'],sort_keys=True).encode()).hexdigest(),
        host=platform.node(),platform=platform.platform(),python=platform.python_version(),
        output=str(args.output.resolve()),acceptance='zero injected-safety violations; metrics descriptive only')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trace','provenance')},indent=2))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
