"""Explicit default-off resident serial service, no automatic enable or homing.

Do not run during the wiring hold. Installation/physical startup needs separate
bench authority. No source/backend action starts this process. It listens with
no serial device open until a root-owned boot/session-scoped grant is supplied.
"""
import argparse
import json
from pathlib import Path
import time
import zmq

from common.config import resolve_config_paths
from common.live_config import runtime_bundle
from common.resident_hil import enabled, GrantReader
from common.runtime_ipc import loopback_endpoint
from common.serial_io.runtime_fence import SerialRuntimeLease,SerialRuntimeBatch
from common.shutdown import install_signal_handlers


def dispatch(owner,message):
    if not isinstance(message,dict) or set(message)!={'action','body'}:raise ValueError('strict serial request required')
    action,body=message['action'],message['body']
    if action=='status' and body is None:return owner.status()
    if action=='authorize' and isinstance(body,str):owner.authorize(body)
    elif action=='activate':owner.activate(SerialRuntimeLease.model_validate_json(json.dumps(body)))
    elif action=='renew':owner.renew(SerialRuntimeLease.model_validate_json(json.dumps(body)))
    elif action=='motion':owner.motion(SerialRuntimeBatch.model_validate_json(json.dumps(body)))
    elif action=='pause' and body is None:owner.pause()
    elif action=='resume' and body is None:
        # The pause reply no longer waits for the stop proof; resume collects it first (bounded), since
        # resume requires it. Only the deliberate re-arm pays this wait.
        deadline=time.monotonic()+.5
        while owner.runtime is not None and not owner.status()['stopped'] and time.monotonic()<deadline:
            if not owner.runtime.queue:owner.runtime.query_stopped()
            owner.tick()
        owner.resume()
    elif action=='stop' and body is None:owner.stop()
    elif action=='revoke' and isinstance(body,str) and len(body)<=512:owner.revoke(body)
    else:raise ValueError('unsupported resident serial action')
    if action in ('stop','revoke','authorize'):  # pause: proof gates resume, not the pause reply
        # Fence before waiting. Stops are first on the wire; no motion can be
        # admitted while collecting independent per-address F1 evidence.
        # Until proven or the deadline: missed F1 reads are re-queued (serial_runtime), so a count fixed at the
        # start ended the loop before the proof (rehearsal 2026-11-23).
        deadline=time.monotonic()+.5
        budget=0 if owner.runtime is None else len(owner.runtime.queue)  # authorize: its finite read budget
        while owner.runtime is not None and owner.runtime.queue and time.monotonic()<deadline:
            if action=='authorize':
                if budget<=0:break
                budget-=1
            elif owner.status()['stopped']:break
            owner.tick()
    return owner.status()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/base')
    parser.add_argument('--commands',type=loopback_endpoint,default='tcp://127.0.0.1:25576')
    parser.add_argument('--port',default='/dev/ttyCH341USB0')
    parser.add_argument('--baud',type=int,default=115200)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    config=runtime_bundle(resolve_config_paths(args.config)).mutable_copy()
    if not enabled(config):raise ValueError('resident_hil.enabled is OFF; no resident physical entry')
    if args.check:
        print(json.dumps(dict(real_capable=True,device_open=False,grant_required=True,
            serial_startup_writes=False,homing=False)));return 0
    return serve(port=args.port,baud=args.baud,commands=args.commands)


def serve(*,port,baud,commands='tcp://127.0.0.1:25576'):
    from jetson.motion.hil_serial import HilSerialOwner
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    # Marker/grant are read only, never created. Bus construction is lazy.
    owner=HilSerialOwner(capable=True,bus_factory=lambda:RS485Bus(port,
        baudrate=baud,timeout=.05,max_retries=5),  # 10 ms missed a yaw F1 reply right after F7 (bench 2026-11-23)
        grant_reader=GrantReader(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),clock=time.monotonic_ns)
    stop=install_signal_handlers()
    with zmq.Context() as context:
        with context.socket(zmq.REP) as socket:
            socket.setsockopt(zmq.LINGER,0);socket.setsockopt(zmq.MAXMSGSIZE,32768)
            socket.bind(commands)
            try:
                while not stop.is_set():
                    if socket.poll(1):
                        try:reply=dict(ok=True,state=dispatch(owner,socket.recv_json()))
                        except (ValueError,RuntimeError,OSError,TimeoutError) as exc:
                            if owner.runtime is not None:owner.revoke('serial RPC fault: '+str(exc))
                            reply=dict(ok=False,error=str(exc))
                        socket.send_json(reply)
                    owner.tick()
            finally:
                if owner.runtime is not None:
                    dispatch(owner,dict(action='revoke',body='serial shutdown'))
                    owner.runtime.bus.close()
    return 0


if __name__=='__main__':raise SystemExit(main())
