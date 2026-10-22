"""Bounded PC-time RTP fixture, no controller/GPIO/GPU renderer.

Run under the PC scoped guard after checking owners. Uses the normal writer's
encoder and exact RTP identity with deterministic CPU-generated texture.
"""
import argparse
import json
from pathlib import Path
import time
import math
import threading


def target_left(frame_id):
    return 400+int(120*math.sin((frame_id-1)/60))


def seed_geometry(frame_id):
    return target_left(frame_id)+10,290,80,100


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',choices=('192.168.0.5','127.0.0.1'),required=True)
    parser.add_argument('--duration-s',type=float,default=35)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    if not 0<args.duration_s<=45:parser.error('duration must be (0,45s]')
    import numpy as np
    import zmq
    from pc.video_writer import Gst,create_video_writer_with_auto_encoder,ENCODER_CANDIDATES
    from pc.runtime_pc_agent import RuntimePcAgent
    from pc.resident_sim import ResidentSimRenderer
    from pc.sim_camera import SimCamera
    from common.runtime_frame_tags import CapturedFrameTags
    Gst.init(None)
    available=[item['name'] for item in ENCODER_CANDIDATES if Gst.ElementFactory.find(item['name']) is not None]
    if not available:raise RuntimeError('no fixture encoder installed')
    if args.check:print(json.dumps(dict(encoders=available)));return 0
    context=zmq.Context();headers=context.socket(zmq.PUSH)
    headers.setsockopt(zmq.LINGER,0);headers.setsockopt(zmq.SNDHWM,8)
    headers.connect(f'tcp://{args.host}:15991')
    writer=None;encoder=None;frames=sent=0;records=[]
    owner=ResidentSimRenderer(SimCamera(160,90,renderer_name='cpu'),dict(single={},swarm={}))
    lock=threading.Lock();tags=CapturedFrameTags()
    def call(role,command,**kwargs):
        with lock:return owner.handle(command,now_ns=time.monotonic_ns())
    agent=RuntimePcAgent(f'tcp://{args.host}:15988','tcp://127.0.0.1:15987',call=call)
    try:
        agent.start()
        writer,encoder=create_video_writer_with_auto_encoder(w=1280,h=720,fps=60,br=4000,
            host=args.host,port=15990,verified_rtp_headers=True,continuous_clock=True)
        yy,xx=np.indices((720,1280))
        base=np.stack([((xx//16+yy//16)%2*120+30).astype(np.uint8)]*3,axis=2)
        texture=np.random.default_rng(17).integers(30,240,(120,100,3),dtype=np.uint8)
        deadline=time.monotonic()+args.duration_s
        next_frame=time.monotonic()
        while time.monotonic()<deadline:
            now=time.monotonic()
            if now>=next_frame:
                image=base.copy();x=target_left(frames+1)
                image[280:400,x:x+100]=texture
                stamp=time.monotonic_ns();frames+=1
                with lock:token=owner.token
                tags.remember(frames,stamp,token)
                if not writer.write(image,frame_id=frames,source_time_ns=stamp):
                    raise RuntimeError('fixture writer failed')
                next_frame=max(next_frame+1/60,time.monotonic())
            for _ in range(8):
                header=writer.wait_identity_header(0)
                if header is None:break
                header=tags.tag(header)
                if header is None:continue
                try:headers.send_json(header,flags=zmq.NOBLOCK);sent+=1
                except zmq.Again:continue
                if len(records)<8:records.append(header)
            time.sleep(.001)
    finally:
        agent.close()
        if writer is not None:writer.release()
        headers.close(0);context.term()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(dict(frames=frames,headers=sent,samples=records,
            source_clock_domain='pc_monotonic',encoder=encoder,physical=False),indent=2)+'\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
