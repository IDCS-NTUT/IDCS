"""Bounded native PC renderer/encoder canary, private loopback RTP only.

Does not start/stop services or contact Jetson/Pi. Check existing render owners
before invoking. This validates native renderer/encoder residency, not detector
quality, real camera source switching, cross-host clock accuracy or hardware.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import socket
import time
import uuid

from common.config import load_config_bundle,resolve_config_paths
from common.runtime_ipc import OwnerCommand
from common.runtime_state import RuntimeClockMapping,RuntimeSelection,RuntimeToken
from jetson.control.resident import ResidentControlProfile
from jetson.motion.backends import SimulatedBackend
from jetson.motion.bridge import ResidentMotionBridge
from pc.resident_sim import ResidentSimRenderer
from pc.sim_camera import SimCamera


def run_native(*,frames_per_phase=15):
    from pc.video_writer import Gst,create_video_writer_with_auto_encoder
    Gst.init(None)
    paths=resolve_config_paths('configs/base','configs/sim/v2_scene.yaml,configs/sim/renderer.yaml')
    config=load_config_bundle(paths).mutable_copy()
    swarm=load_config_bundle([*paths,*resolve_config_paths('configs/sim/swarm.yaml')]).mutable_copy()
    sim=config['sim']
    camera=SimCamera(640,360,renderer_name='opengl',renderer_opts=sim['renderer_opts'],camera=sim['camera'],
        fps_hz=30,scene=sim['scene'],threat_eval=config['threat_eval'])
    if getattr(camera._renderer,'_gl',None) is None:raise RuntimeError('native OpenGL unavailable')
    renderer=ResidentSimRenderer(camera,dict(single=sim['scene'],swarm=swarm['sim']['scene']))
    # An owned UDP socket reserves a private destination; this canary uses the
    # writer's encoded marker headers for identity evidence, not remote ingest.
    destination=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    destination.bind(('127.0.0.1',0))
    writer=None
    headers=[];trace=[];hashes=set();errors=[]
    try:
        writer,encoder=create_video_writer_with_auto_encoder(w=640,h=360,fps=30,br=2000,
            host='127.0.0.1',port=destination.getsockname()[1],verified_rtp_headers=True,
            continuous_clock=True)
        pipeline=writer._pipeline
        gpu=camera._renderer._gl
        bridge=ResidentMotionBridge()
        profile=ResidentControlProfile(source_clock='pc_monotonic')
        phase_index=0
        for scene,processing,source in (('single','yolo','sim'),('single','roi','sim'),
                ('swarm','roi','sim'),('swarm','yolo','camera'),('single','yolo','sim')):
            phase_index+=1
            token=RuntimeToken(coordinator_session='native-canary',source_session=uuid.uuid4().hex,
                source_generation=phase_index,tracking_revision=phase_index,backend_epoch=phase_index,
                backend='simulated',profile_digest=profile.digest)
            selection=RuntimeSelection(source=source,scene=scene,processing=processing,
                backend='simulated',execution='active')
            request=str(uuid.uuid4())
            renderer.handle(OwnerCommand(request_id=request,phase='prepare',token=token,
                selection=selection,profile=asdict(profile)),now_ns=time.monotonic_ns())
            renderer.handle(OwnerCommand(request_id=request,phase='commit',token=token),now_ns=time.monotonic_ns())
            bridge.switch(token,bridge.backend if bridge.backend.kind=='simulated' else SimulatedBackend(),
                now_ns=time.monotonic_ns())
            for frame_index in range(frames_per_phase):
                now=time.monotonic_ns()
                pose=bridge.sample(now_ns=now)
                pose=pose.model_copy(update={'clock_mapping':RuntimeClockMapping(offset_min_ns=0,offset_max_ns=0,
                    observed_jetson_ns=now,max_drift_ppm=0.)})
                accepted=renderer.pose(pose,now_ns=time.monotonic_ns())
                frame=renderer.frame(now_ns=time.monotonic_ns())
                if source=='sim':
                    if frame is None:
                        # First sample cannot bracket pose_delay_ns. It is an
                        # unpublished fixture warmup, not a missing source frame.
                        if frame_index!=0:errors.append('qualified SIM frame absent')
                    else:
                        frame_id,source_ns,image=frame
                        if not writer.write(image,frame_id=frame_id,source_time_ns=source_ns):
                            raise RuntimeError('encoder push failed')
                        hashes.add(hashlib.sha256(image.tobytes()).hexdigest())
                        trace.append(dict(phase=phase_index,scene=scene,processing=processing,
                            frame_id=frame_id,source_ns=source_ns,pose_accepted=accepted,
                            renderer_same=camera._renderer._gl is gpu,encoder_same=writer._pipeline is pipeline))
                elif frame is not None:errors.append('inactive SIM rendered a frame')
                while True:
                    header=writer.wait_identity_header(0)
                    if header is None:break
                    headers.append(header)
                time.sleep(1/30)
        deadline=time.monotonic()+2
        while len(headers)<len(trace) and time.monotonic()<deadline:
            header=writer.wait_identity_header(.05)
            if header is not None:headers.append(header)
        if len(headers)!=len(trace):errors.append('encoded frame identities missing')
        if len({header['rtp_ssrc'] for header in headers})!=1:errors.append('RTP session changed')
        if [h['frame_id'] for h in headers]!=[row['frame_id'] for row in trace]:errors.append('frame identity/order mismatch')
        phases={row['frame_id']:row['phase'] for row in trace}
        gap_pairs=[(first,second) for first,second in zip(headers,headers[1:])
            if phases[first['frame_id']]==3 and phases[second['frame_id']]==5]
        if not gap_pairs:errors.append('source pause was not exercised')
        for first,second in gap_pairs:
            rtp_delta=((second['rtp_timestamp']-first['rtp_timestamp'])&0xffffffff)/90_000
            source_delta=(second['source_time_ns']-first['source_time_ns'])/1e9
            if abs(rtp_delta-source_delta)>.1:errors.append('resident PTS did not preserve source pause')
        if not all(row['renderer_same'] and row['encoder_same'] and row['pose_accepted'] for row in trace):
            errors.append('resident owner or qualified pose changed unexpectedly')
        if len(hashes)<2:errors.append('rendered imagery did not vary')
        return dict(passed=not errors,errors=errors,encoder=encoder,frames=len(trace),
            unique_image_hashes=len(hashes),identity=writer.identity_report(),headers=headers,trace=trace,
            gl_renderer=camera._renderer._gl.info.get('GL_RENDERER'),
            host=platform.node(),python=platform.python_version(),
            scope='PC native OpenGL plus shared encoder; fake pose; private loopback; no services/motors/Jetson')
    finally:
        if writer is not None:writer.release()
        destination.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.output.exists():parser.error('choose a fresh evidence file')
    report=run_native()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trace','headers')},indent=2))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
