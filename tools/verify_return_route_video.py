"""Bounded CPU H264/RTCP route handoff with persistent encoder/decoders.

Loopback videotestsrc/OpenH264/CPU decode only, no camera/GPU/panel/control/services.
The protected mirror emulates a receiver, not Pi-device performance. Cold PC
receiver acquisition is distinct from continuing-mirror decoded gap/cadence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import socket
import time


def measurements(decoded, *, began, switched_ns, expiry_ns, route_expired):
    """Pure acceptance of actual decode receipts, not packet/sender counters."""
    warm=[stamp for stamp in decoded['mirror'] if began+1_000_000_000<=stamp<=began+6_500_000_000]
    gaps=[(right-left)/1e6 for left,right in zip(warm,warm[1:])]
    max_gap=max(gaps,default=None)
    warm_fps=(len(warm)-1)/((warm[-1]-warm[0])/1e9) if len(warm)>1 and warm[-1]>warm[0] else 0.
    first_pc2=None if not decoded['pc2'] or switched_ns is None else (decoded['pc2'][0]-switched_ns)/1e6
    quiet_pc1=switched_ns is not None and not any(stamp>switched_ns+250_000_000 for stamp in decoded['pc1'])
    quiet_pc2=expiry_ns is not None and not any(stamp>expiry_ns+250_000_000 for stamp in decoded['pc2'])
    monotonic=all(all(right>left for left,right in zip(values,values[1:])) for values in decoded.values())
    result=dict(decoded={name:len(values) for name,values in decoded.items()},
        protected_mirror_warm_fps=warm_fps,protected_mirror_max_gap_ms=max_gap,
        pc2_cold_first_decode_ms=first_pc2,old_pc_quiet=quiet_pc1,expired_pc_quiet=quiet_pc2)
    result['passed']=(monotonic and len(decoded['mirror'])>=190 and warm_fps>=28
        and max_gap is not None and max_gap<=100 and first_pc2 is not None and 0<=first_pc2<=1200
        and quiet_pc1 and quiet_pc2 and len(decoded['pc1'])>=25 and len(decoded['pc2'])>=25 and route_expired)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-revision',required=True,help='staged base revision; dirty source hashes recorded separately')
    parser.add_argument('--decoder',choices=('avdec_h264','openh264dec'),default='avdec_h264')
    args=parser.parse_args(argv)
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    import gi
    gi.require_version('Gst','1.0')
    from gi.repository import Gst
    from common.return_rtp import receiver_head,sender_tail,ReceiverRecovery,NativeReturnRoutes
    from common.runtime_return import ReturnReceiver,ReturnRouteOwner,ReturnRouteUpdate
    Gst.init(None)
    sockets=[];pipelines=[];recoveries={};decoded={name:[] for name in ('mirror','pc1','pc2')}
    report=dict(passed=False,errors=[],scope=__doc__,host=platform.node(),native=Gst.version_string(),
        source_revision=args.source_revision,python=platform.python_version(),clock='host-local monotonic_ns',
        scenario=dict(width=640,height=360,input_fps=30,frames=210,seed=None,pattern='ball',
            encoder='openh264enc',decoder=args.decoder,model=None,plant=None),
        source_sha256={name:hashlib.sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest()
            for name in ('tools/verify_return_route_video.py','common/return_rtp.py','common/runtime_return.py')})
    try:
        for _ in range(7):
            probe=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);probe.bind(('127.0.0.1',0));sockets.append(probe)
        ports=[probe.getsockname()[1] for probe in sockets]
        feedback=ports[-1]
        endpoints={name:ReturnReceiver(host='127.0.0.1',rtp_port=ports[index*2],report_port=ports[index*2+1])
            for index,name in enumerate(decoded)}
        for probe in sockets:probe.close()
        sockets=[]
        for name,endpoint in endpoints.items():
            rx=Gst.parse_launch(receiver_head(endpoint.rtp_port,20,feedback_host='127.0.0.1',
                feedback_port=feedback,sender_report_port=endpoint.report_port)+
                f'h264parse ! {args.decoder} ! fakesink name=decoded sync=false')
            def on_frame(_pad,_info,key=name):
                decoded[key].append(time.monotonic_ns());return Gst.PadProbeReturn.OK
            rx.get_by_name('decoded').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,on_frame)
            recoveries[name]=ReceiverRecovery(rx)
            pipelines.append(rx)
        mirror=endpoints['mirror']
        tx=Gst.parse_launch('videotestsrc name=source is-live=true num-buffers=210 pattern=ball ! '
            'video/x-raw,width=640,height=360,format=I420,framerate=30/1 ! '
            'openh264enc name=encoder gop-size=30 bitrate=1500000 complexity=low enable-frame-skip=false ! '
            'h264parse ! '+sender_tail(('127.0.0.1',),mirror.rtp_port,pay_name='pay',
                feedback_port=feedback,sender_report_port=mirror.report_port))
        pipelines.append(tx);encoder=tx.get_by_name('encoder')
        routes=ReturnRouteOwner(NativeReturnRoutes(tx,static_hosts=('127.0.0.1',),
            rtp_port=mirror.rtp_port,report_port=mirror.report_port).apply)
        for pipeline in pipelines:pipeline.set_state(Gst.State.PLAYING)
        began=time.monotonic_ns();next_update=began;revision=0;switched_ns=None;last_request=None;expiry_ns=None
        while time.monotonic_ns()-began<7_500_000_000:
            now=time.monotonic_ns();elapsed=(now-began)/1e9
            routes.poll(now)
            if elapsed<4 and now>=next_update:
                peer='pc1' if elapsed<2 else 'pc2'
                if peer=='pc2' and switched_ns is None:switched_ns=now
                revision+=1
                last_request=ReturnRouteUpdate(owner_session='video-canary',peer_session=peer,
                    sequence=revision,issued_ns=now,expires_ns=now+500_000_000,receiver=endpoints[peer])
                routes.update(last_request,now_ns=now);next_update=now+100_000_000
            if elapsed>=4 and expiry_ns is None:expiry_ns=last_request.expires_ns
            for pipeline in pipelines:
                bus=pipeline.get_bus()
                while True:
                    message=bus.pop_filtered(Gst.MessageType.ERROR|Gst.MessageType.ELEMENT)
                    if message is None:break
                    if message.type==Gst.MessageType.ERROR:raise RuntimeError(str(message.parse_error()))
                    if pipeline is not tx:
                        key=list(decoded)[pipelines.index(pipeline)]
                        recoveries[key].on_message(bus,message)
            time.sleep(.005)
        if encoder!=tx.get_by_name('encoder') or tx.current_state!=Gst.State.PLAYING:
            raise AssertionError('encoder owner/state changed')
        report.update(measurements(decoded,began=began,switched_ns=switched_ns,expiry_ns=expiry_ns,
            route_expired=routes.receiver is None))
        report.update(final_route=routes.status(),receiver={name:monitor.stats() for name,monitor in recoveries.items()},
            decoded_local_monotonic_ns=decoded,encoder_rebuilt=False,ports=ports)
        if not report['passed']:report['errors'].append('decoded route/cold-acquisition gate failed')
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        for monitor in recoveries.values():monitor.close()
        for pipeline in reversed(pipelines):pipeline.set_state(Gst.State.NULL);pipeline.get_state(Gst.SECOND)
        for probe in sockets:probe.close()
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key!='decoded_local_monotonic_ns'}))
    return 0 if report['passed'] and not report['errors'] else 1


if __name__=='__main__':raise SystemExit(main())
