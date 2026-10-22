"""Bounded headless display contract/cost study; no video/GPU/panel/services.

Uses explicit synthetic atomic observations. Cost figures are CPU component
measurements, not decoded cadence, transit latency or Pi-device qualification
when run on another host. Render output contains no real/simulator target truth.
"""
import argparse
import json
from pathlib import Path
import platform
import time


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=120)
    parser.add_argument('--render',action='store_true',help='exercise actual OpenCV and Cairo HUD renderers headlessly')
    args=parser.parse_args(argv)
    if not 10<=args.samples<=1000:parser.error('samples must be [10,1000]')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    from common.runtime_display import RuntimeDisplayState
    from tests.test_runtime_display import fixture
    state,messages=fixture(sim=True)
    display=RuntimeDisplayState();assert display.on_agent(state,10.)
    wire={name:message.model_dump(mode='json') for name,message in messages.items()}
    adapter_ms=[];pc_ms=[];pi_ms=[];pc=None;pi=None;elements={}
    if args.render:
        import cv2
        import numpy as np
        import cairo
        from pc.v2_hud import V2HudRenderer
        from rpi.display.hud import PiHudRenderer
        from common.schemas import CamState
        pc=V2HudRenderer(hfov_deg=135,vfov_deg=73,authority_label='SIM-ONLY');pi=PiHudRenderer()
    for index in range(args.samples):
        now=10.+index/60;shift=index*20_000_000
        pose=wire['pose']['state'];pose['state_monotonic_ns']=1_000_000_000+shift
        pose['pan_sample_monotonic_ns']=pose['tilt_sample_monotonic_ns']=pose['state_monotonic_ns']
        pose['pan']=index*.0005;pose['tilt']=index*.0003
        telemetry=wire['diagnostics'];telemetry['observation']['sequence']=index+1
        telemetry['observation']['created_monotonic_ns']=1_000_000_000+shift
        telemetry['intent'].update(sequence=index+1,observation_sequence=index+1,
            issued_monotonic_ns=1_000_000_000+shift,valid_until_monotonic_ns=1_050_000_000+shift)
        telemetry['diagnostics'].update(intent_sequence=index+1,observation_sequence=index+1,
            created_monotonic_ns=1_000_000_000+shift)
        snapshot=wire['perception']['snapshot'];snapshot['sequence']=index+1
        snapshot['frame'].update(frame_id=index+1,observed_time_ns=998_000_000+shift,
            received_time_ns=995_000_000+shift,source_time_ns=10_000_000_000+shift)
        snapshot['selection'].update(source_frame_id=index+1,applied_frame_id=index+1,
            selected_time_ns=998_000_000+shift)
        payloads={name:json.dumps(value) for name,value in wire.items()}
        display.on_agent(state,now)
        start=time.perf_counter_ns()
        for name,payload in payloads.items():assert display.receive(name,payload,now)
        view=display.view(now)
        adapter_ms.append((time.perf_counter_ns()-start)/1e6)
        if args.render:
            frame=np.full((720,1280,3),32,dtype=np.uint8)
            snapshot,_=display.current('perception',now);diag,_=display.current('diagnostics',now)
            start=time.perf_counter_ns()
            report=pc.render(frame,snapshot=snapshot,cam_state=CamState.model_validate(view.pose),control_cmd=None,
                control_diagnostics=diag,cam_state_age_s=view.pose_age_s,diagnostics_age_s=view.diagnostics_age_s,
                perception_age_s=view.perception_age_s,processing_mode=view.processing_mode)
            pc_ms.append((time.perf_counter_ns()-start)/1e6)
            start=time.perf_counter_ns();images=pi.render(1280,720,view)
            pi_ms.append((time.perf_counter_ns()-start)/1e6)
            elements=dict(pc=list(report.elements),pi=list(pi.elements))
            assert {'attitude','tracking_error','source_status','feedforward_indicator'}<=set(report.elements)&set(pi.elements)
    if args.render:
        cv2.imwrite(str(args.output/'pc-hud.png'),frame)
        surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,1280,720);context=cairo.Context(surface)
        context.set_source_rgb(32/255,32/255,32/255);context.paint()
        for tile in images:
            data=bytearray(tile.data)
            image=cairo.ImageSurface.create_for_data(data,cairo.FORMAT_ARGB32,tile.width,tile.height,tile.stride)
            context.set_source_surface(image,tile.x,tile.y);context.paint()
        surface.write_to_png(str(args.output/'pi-hud.png'))
    def distribution(values):
        if not values:return None
        values=sorted(values)
        return dict(p50=values[len(values)//2],p95=values[min(len(values)-1,int(len(values)*.95))],
            maximum=values[-1],samples=len(values))
    report=dict(passed=True,host=platform.node(),python=platform.python_version(),physical=False,
        scope='CPU adapter/render cost only; one controlled target, no video/network/real panel',
        adapter_view_ms=distribution(adapter_ms),pc_render_ms=distribution(pc_ms),
        pi_render_ms=distribution(pi_ms),elements=elements)
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report));return 0


if __name__=='__main__':raise SystemExit(main())
