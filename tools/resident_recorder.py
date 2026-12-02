"""Persistent read-only recorder owner with acknowledged on/off sessions.

Reuses the existing segment format/rotation/quota policy. Session toggles do
not restart the subscriber or suppress perception/control/status publications.
"""
from __future__ import annotations

import argparse
from collections import Counter,OrderedDict
import json
import os
import socket
import time
import uuid
import zmq
from common.zmq_keepalive import keepalive_context
from common.runtime_ipc import loopback_endpoint
from common.recording import RecordingCommand  # Re-export for existing callers.
from common.shutdown import install_signal_handlers
from tools.flight_recorder import RecorderConfig,SegmentWriter,decode,prune


class RecordingSessions:
    def __init__(self,config):
        self.config=config
        self.writer=None
        self.session=None
        self.revision=0
        self.counts=Counter()
        self.error=None
        self.receipts=OrderedDict()

    def status(self):
        # Query/command acknowledgement is not writer health. A latched disk
        # fault must remain visible without making its current revision/state
        # unreadable and preventing an explicit stop/restart after recovery.
        return dict(ok=True,pid=os.getpid(),healthy=self.error is None,recording=self.writer is not None,
            revision=self.revision,session=None if self.session is None else str(self.session),
            messages=dict(self.counts),error=self.error)

    def command(self,request:RecordingCommand):
        if request.on is None:return dict(self.status(),request_id=request.request_id)
        if request.request_id in self.receipts:
            body,reply=self.receipts[request.request_id]
            if body!=request:raise ValueError('recording request ID/body mismatch')
            return reply
        if request.expected_revision!=self.revision:raise ValueError('recording revision mismatch')
        if request.on and self.writer is None:
            try:
                self.config.root.mkdir(parents=True,exist_ok=True)
                session=self.config.root/(time.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex)
                session.mkdir()
                (session/'session.json').write_text(json.dumps(dict(started_wall=time.time(),
                    host=socket.gethostname(),started_monotonic_ns=time.monotonic_ns(),
                    started_wall_ns=time.time_ns(),streams=[s.__dict__ for s in self.config.streams]),indent=2))
                self.writer=SegmentWriter(session,self.config.segment_s)
            except OSError as exc:
                self.error=str(exc)
                raise
            self.session=session
            self.error=None
        elif not request.on:self.close()
        self.revision+=1
        reply=dict(self.status(),request_id=request.request_id)
        self.receipts[request.request_id]=(request,reply)
        while len(self.receipts)>128:self.receipts.popitem(last=False)
        return reply

    def append(self,stream,topic,message,*,now_ns,wall_ns):
        if self.writer is None:return False
        try:
            closed=self.writer.write(dict(rx_ns=now_ns,wall_ns=wall_ns,stream=stream,topic=topic,msg=message),now_ns/1e9)
            self.counts[stream]+=1
            if closed is not None:prune(self.config.root,self.config.max_total_bytes,keep=self.writer.path)
        except OSError as exc:
            self.error=str(exc)
            self.close()
            return False
        return True

    def close(self):
        writer,self.writer=self.writer,None
        if writer is not None:
            try:writer.close()
            except OSError as exc:self.error=str(exc)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--commands',type=loopback_endpoint,required=True)
    parser.add_argument('--duration-s',type=float)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    if args.duration_s is not None and not 0<args.duration_s<=3600:parser.error('duration must be (0,3600]')
    from common.live_config import runtime_bundle,resident_settings
    from pathlib import Path
    paths=[Path(args.config)];bundle=runtime_bundle(paths)
    config=RecorderConfig.from_mapping(bundle.mutable_copy())
    if args.check:print(json.dumps(dict(resident=True,starts_recording=False,device_access=False)));return 0
    owner=RecordingSessions(config);context=keepalive_context();sockets={}
    if config.auto_start:
        # Always-on flight data (user 2026-12-02: the yaw spins left no recording). The panel/UI toggle still works;
        # a recorder restart (crash, reboot) starts a fresh session instead of leaving nothing running.
        try:owner.command(RecordingCommand(request_id='boot-auto-start',on=True,expected_revision=0))
        except (ValueError,OSError) as exc:print(f'[recorder] auto start failed: {exc}',flush=True)
    settings=resident_settings('tools.resident_recorder',paths,bundle)
    commands=context.socket(zmq.REP);commands.setsockopt(zmq.LINGER,0)
    stop=install_signal_handlers();deadline=None if args.duration_s is None else time.monotonic()+args.duration_s
    try:
        commands.bind(args.commands)
        poller=zmq.Poller();poller.register(commands,zmq.POLLIN)
        for spec in config.streams:
            sub=context.socket(zmq.SUB);sub.setsockopt(zmq.LINGER,0);sub.setsockopt(zmq.RCVHWM,100_000)
            sub.setsockopt_string(zmq.SUBSCRIBE,spec.subscribe);sub.connect(spec.endpoint)
            sockets[sub]=spec.name;poller.register(sub,zmq.POLLIN)
        while not stop.is_set() and (deadline is None or time.monotonic()<deadline):
            settings.tick(engaged=owner.writer is not None)
            for sock,_ in poller.poll(20):
                if sock is commands:
                    try:reply=owner.command(RecordingCommand.model_validate_json(sock.recv()))
                    except (ValueError,OSError) as exc:reply=dict(ok=False,error=str(exc))
                    sock.send_json(reply)
                else:
                    for _ in range(64):
                        try:payload=sock.recv(zmq.NOBLOCK)
                        except zmq.Again:break
                        topic,message=decode(payload)
                        owner.append(sockets[sock],topic,message,now_ns=time.monotonic_ns(),wall_ns=time.time_ns())
    finally:
        owner.close()
        settings.close()
        for sock in sockets:sock.close(0)
        commands.close(0);context.term()
    return 0


if __name__=='__main__':raise SystemExit(main())
