"""Bounded pose-driven textured PC source, for the isolated software loop only.

Uses the real resident renderer/encoder/clock/PC-agent contracts. Texture truth
is used for one initial seed and a read-only evaluation report, never published
as detections or fed into controller/estimator observations. No local plant.
"""
import argparse
import json
import math
from pathlib import Path
import time
import uuid


def target_angles(frame_id):
    t=(frame_id-1)/60.
    return .15+.035*math.sin(.7*t), .06+.025*math.sin(.5*t)


def projected_box(frame_id,control,pan=0.,tilt=0.):
    yaw,pitch=target_angles(frame_id)
    u=control.cx_px+control.yaw_sign*control.fx_px*math.tan(yaw-pan)
    v=control.cy_px+control.pitch_sign*control.fy_px*math.tan(pitch-tilt)
    return (u-40)/control.width,(v-50)/control.height,80/control.width,100/control.height


def seed_box(frame_id,control):
    x,y,_,_=projected_box(frame_id,control)
    return int(round(x*control.width)),int(round(y*control.height)),80,100


class PoseTextureCamera:
    """Only projects externally applied pose; intentionally not OpenGL fidelity proof."""
    def __init__(self,control):
        import numpy as np
        self.control=control;self.scene_generation=0;self.frame_id=0
        self.pan=self.tilt=self.pan_rate=self.tilt_rate=0.
        self.samples=[]
        self.texture=np.random.default_rng(37).integers(30,240,(100,80,3),dtype=np.uint8)
        yy,xx=np.indices((control.height,control.width))
        self.base=np.stack([((xx//16+yy//16)%2*50+30).astype(np.uint8)]*3,axis=2)

    def get_plant_model_info(self):return dict(mode='ideal')
    def prepare_scene(self,scene):return dict(scene)
    def apply_scene(self,scene):self.scene_generation+=1
    def apply_cam_state(self,*,pan,tilt,pan_rate,tilt_rate):
        self.pan,self.tilt,self.pan_rate,self.tilt_rate=pan,tilt,pan_rate,tilt_rate

    def next_frame(self):
        self.frame_id+=1
        box=projected_box(self.frame_id,self.control,self.pan,self.tilt)
        x=int(round(box[0]*self.control.width));y=int(round(box[1]*self.control.height))
        if not 0<=x<=self.control.width-80 or not 0<=y<=self.control.height-100:
            raise RuntimeError('fixture target left field of view')
        image=self.base.copy();image[y:y+100,x:x+80]=self.texture
        yaw,pitch=target_angles(self.frame_id)
        self.samples.append(dict(frame_id=self.frame_id,pc_ns=time.monotonic_ns(),pan=self.pan,
            tilt=self.tilt,pan_rate=self.pan_rate,tilt_rate=self.tilt_rate,
            true_yaw=yaw,true_pitch=pitch,error_rad=math.hypot(yaw-self.pan,pitch-self.tilt)))
        return True,image


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',choices=('192.168.0.5','127.0.0.1'),required=True)
    parser.add_argument('--duration-s',type=float,default=40)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if not 0<args.duration_s<=50:parser.error('duration must be (0,50s]')
    import zmq
    from common.config import load_config_bundle,resolve_config_paths
    from common.control import ControlConfig
    from common.runtime_frame_tags import CapturedFrameTags
    from common.source_frame_ids import SourceFrameIds
    from common.runtime_ipc import OwnerCommand
    from common.runtime_state import MotionPose
    from pc.resident_sim import ResidentSimRenderer
    from pc.runtime_pc_agent import RuntimePcAgent
    from pc.video_writer import Gst,create_video_writer_with_auto_encoder
    root=Path(__file__).resolve().parents[1]
    config=load_config_bundle(resolve_config_paths(root/'configs/base')).mutable_copy()
    control=ControlConfig.from_raw_config(config,(1280,720))
    camera=PoseTextureCamera(control)
    owner=ResidentSimRenderer(camera,dict(single={},swarm={}))
    epoch_ns=time.time_ns();owner.frame_ids=SourceFrameIds(start_time_ns=epoch_ns)
    wire_origin=epoch_ns//1000
    context=zmq.Context();sockets=[];writer=None;agents=[];tags=CapturedFrameTags()
    report=dict(passed=False,physical=False,local_plant=False,errors=[],samples=[],headers=0,
        wire_origin=wire_origin,pose_received=0,pose_rejected=[],
        scope='controlled texture, actual resident pose/encoding; no OpenGL or detector-quality qualification')
    def sock(kind,endpoint,bind=False):
        item=context.socket(kind);item.setsockopt(zmq.LINGER,0);item.setsockopt(zmq.RCVHWM,8)
        item.setsockopt(zmq.SNDHWM,8)
        if kind==zmq.SUB:item.setsockopt(zmq.SUBSCRIBE,b'')
        (item.bind if bind else item.connect)(endpoint);sockets.append(item);return item
    try:
        commands=sock(zmq.REP,'tcp://127.0.0.1:25587',True)
        pose=sock(zmq.SUB,f'tcp://{args.host}:25588')
        headers=sock(zmq.PUSH,f'tcp://{args.host}:15991')
        session=uuid.uuid4().hex
        for port,roles in ((25584,{'renderer'}),(25589,{'clock'})):
            agent=RuntimePcAgent(f'tcp://{args.host}:{port}','tcp://127.0.0.1:25587',
                allowed_roles=roles,session=session)
            agent.start();agents.append(agent)
        Gst.init(None)
        writer,encoder=create_video_writer_with_auto_encoder(w=1280,h=720,fps=60,br=4000,
            host=args.host,port=15990,verified_rtp_headers=True,continuous_clock=True)
        # Warm only codec/decoder negotiation until the first qualified pose.
        # No tag/identity is sent: these images MUST be rejected before native
        # inference/tracking/control admission, never counted as source evidence.
        warming=True
        deadline=time.monotonic()+args.duration_s;next_frame=time.monotonic_ns()
        while time.monotonic()<deadline:
            if commands.poll(1):
                try:
                    reply=owner.handle(OwnerCommand.model_validate_json(commands.recv()),now_ns=time.monotonic_ns())
                    reply['fixture_wire_origin']=wire_origin
                except (ValueError,RuntimeError) as exc:reply=dict(ok=False,error=str(exc))
                commands.send_json(reply)
            for _ in range(8):
                try:payload=pose.recv(zmq.NOBLOCK)
                except zmq.Again:break
                sample=MotionPose.model_validate_json(payload)
                report['pose_received']+=1
                now=time.monotonic_ns()
                if sample.state.hardware_available is True:raise AssertionError('fake bridge claimed physical availability')
                accepted=owner.pose(sample,now_ns=now)
                if not accepted and len(report['pose_rejected'])<24:
                    report['pose_rejected'].append(dict(pc_ns=now,token_matches=sample.token==owner.token,
                        pose_reason=owner.pose_reason,state_ns=sample.state.state_monotonic_ns,
                        mapping=None if sample.clock_mapping is None else sample.clock_mapping.model_dump()))
                if accepted and len(report['samples'])<2400:
                    from pc.resident_sim import pose_age_bounds
                    lower,upper=pose_age_bounds(sample,pc_now_ns=now,received_pc_ns=now)
                    report['samples'].append(dict(pc_ns=now,pose_age_min_ns=lower,pose_age_max_ns=upper,
                        mapping_width_ns=sample.clock_mapping.offset_max_ns-sample.clock_mapping.offset_min_ns,
                        pan=sample.state.pan,tilt=sample.state.tilt))
            now=time.monotonic_ns()
            if now>=next_frame:
                frame=owner.frame(now_ns=now)
                if frame is not None:
                    identity,stamp,image=frame;tags.remember(identity,stamp,owner.token)
                    if not writer.write(image,frame_id=identity,source_time_ns=stamp):
                        raise RuntimeError('fixture encoder stopped')
                    warming=False
                elif warming:
                    if not writer.write(camera.base,frame_id=0,source_time_ns=now):
                        raise RuntimeError('codec warm-up failed')
                next_frame=now+int(1e9/60)
            for _ in range(8):
                header=writer.wait_identity_header(0)
                if header is None:break
                header=tags.tag(header)
                if header is None:continue
                try:headers.send_json(header,flags=zmq.NOBLOCK);report['headers']+=1
                except zmq.Again:pass
        report.update(passed=bool(camera.samples),encoder=encoder,session=session,
            pose_reason=owner.pose_reason,frame_samples=camera.samples)
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        for agent in reversed(agents):agent.close()
        if writer is not None:writer.release()
        for item in sockets:item.close(0)
        context.term()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['passed'] and not report['errors'] else 1


if __name__=='__main__':raise SystemExit(main())
