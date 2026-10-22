"""Native multiudpsink route isolation, no camera/codec/GPU/services/hardware.

Uses arbitrary labelled UDP payloads, not RTP/video. Proves add/remove signals,
protected mirror delivery and expiry; does not qualify H264/RTCP or display gaps.
"""
import argparse
import json
from pathlib import Path
import platform
import socket
import time


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    import gi
    gi.require_version('Gst','1.0')
    from gi.repository import Gst
    from common.runtime_return import ReturnReceiver,ReturnRouteOwner,ReturnRouteUpdate
    from common.return_rtp import NativeReturnRoutes
    Gst.init(None)
    sockets={};pipeline=None
    report=dict(passed=False,host=platform.node(),errors=[],phases=[],scope=__doc__)
    try:
        for name in ('pi_rtp','pi_report','pc1_rtp','pc1_report','pc2_rtp','pc2_report'):
            channel=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            channel.bind(('127.0.0.1',0));channel.setblocking(False);sockets[name]=channel
        ports={name:channel.getsockname()[1] for name,channel in sockets.items()}
        pipeline=Gst.parse_launch('appsrc name=source is-live=true format=time ! tee name=branch '
            f'branch. ! queue ! multiudpsink name=return_udp clients="127.0.0.1:{ports["pi_rtp"]}" sync=false async=false '
            f'branch. ! queue ! multiudpsink name=return_reports clients="127.0.0.1:{ports["pi_report"]}" sync=false async=false')
        source=pipeline.get_by_name('source');source.set_property('caps',Gst.Caps.from_string('application/octet-stream'))
        native=NativeReturnRoutes(pipeline,static_hosts=('127.0.0.1',),
            rtp_port=ports['pi_rtp'],report_port=ports['pi_report'])
        routes=ReturnRouteOwner(native.apply)
        pipeline.set_state(Gst.State.PLAYING)
        deadline=time.monotonic()+5
        sent=0
        def update(index):
            now=time.monotonic_ns()
            value=ReturnReceiver(host='127.0.0.1',rtp_port=ports[f'pc{index}_rtp'],report_port=ports[f'pc{index}_report'])
            request=ReturnRouteUpdate(owner_session='native-canary',peer_session='pc'+str(index),
                sequence=index,issued_ns=now,expires_ns=now+500_000_000,receiver=value)
            routes.update(request,now_ns=now);return request
        def phase(label,active):
            nonlocal sent
            counts={name:0 for name in sockets}
            for index in range(20):
                if time.monotonic()>deadline:raise TimeoutError('native route test deadline')
                data=f'{label}:{index}'.encode()
                buffer=Gst.Buffer.new_allocate(None,len(data),None);buffer.fill(0,data)
                buffer.pts=buffer.dts=sent*10_000_000;sent+=1
                if source.emit('push-buffer',buffer)!=Gst.FlowReturn.OK:raise RuntimeError('native push refused')
                time.sleep(.003)
                for name,channel in sockets.items():
                    while True:
                        try:packet=channel.recv(1024)
                        except BlockingIOError:break
                        if packet.startswith(label.encode()+b':'):counts[name]+=1
            until=time.monotonic()+.05
            while time.monotonic()<until:
                for name,channel in sockets.items():
                    while True:
                        try:packet=channel.recv(1024)
                        except BlockingIOError:break
                        if packet.startswith(label.encode()+b':'):counts[name]+=1
                time.sleep(.002)
            expected={'pi_rtp','pi_report'}|({f'pc{active}_rtp',f'pc{active}_report'} if active else set())
            if any(counts[name]!=(20 if name in expected else 0) for name in counts):
                raise AssertionError(str(counts))
            report['phases'].append(dict(name=label,counts=counts))
        update(1);phase('pc1',1)
        request=update(2);phase('pc2',2)
        while time.monotonic_ns()<request.expires_ns:
            if time.monotonic()>deadline:raise TimeoutError('native expiry deadline')
            time.sleep(.005)
        routes.poll(time.monotonic_ns());phase('expired',None)
        assert source==pipeline.get_by_name('source') and pipeline.current_state==Gst.State.PLAYING
        report.update(passed=True,ports=ports,final_route=routes.status(),native_version=Gst.version_string())
    except Exception as exc:report['errors'].append(str(exc))
    finally:
        if pipeline is not None:pipeline.set_state(Gst.State.NULL);pipeline.get_state(Gst.SECOND)
        for channel in sockets.values():channel.close()
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report));return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
