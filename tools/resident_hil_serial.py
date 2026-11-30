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
from common.resident_hil import enabled, ConfiguredGrantReader
from common.runtime_ipc import loopback_endpoint
from common.serial_io.runtime_fence import SerialRuntimeLease,SerialRuntimeBatch
from common.shutdown import install_signal_handlers


def _proof_wait_s():
    # Soft mode: a stop proof that never comes (a driver that keeps correcting) must not hold the bridge past
    # the coordinator's RPC deadline (bench 2026-11-24: 557 ms stall, 'bridge RPC deadline').
    from common import soft_check
    return .5 if soft_check.strict() else .15


def dispatch(owner,message):
    if not isinstance(message,dict) or set(message)!={'action','body'}:raise ValueError('strict serial request required')
    action,body=message['action'],message['body']
    if action=='status' and body is None:return owner.status()
    if action=='authorize' and isinstance(body,str):owner.authorize(body)
    elif action=='activate':owner.activate(SerialRuntimeLease.model_validate_json(json.dumps(body)))
    elif action=='renew':owner.renew(SerialRuntimeLease.model_validate_json(json.dumps(body)))
    elif action=='motion':owner.motion(SerialRuntimeBatch.model_validate_json(json.dumps(body)))
    elif action=='pause' and (body is None or body in ('hold-only',)):owner.pause(hold_only=body=='hold-only')
    elif action=='resume' and body is None:
        # The pause reply no longer waits for the stop proof; resume collects it first (bounded), since
        # resume requires it. Only the deliberate re-arm pays this wait.
        deadline=time.monotonic()+_proof_wait_s()
        if owner.runtime is not None and not owner.status()['stopped']:
            # Proof reads go first, not behind a feedback round (resume took 159 ms, rehearsal 2026-11-23).
            queued=[c for c in owner.runtime.queue if c.func=='F1']
            if not queued:
                owner.runtime.query_stopped()
                for _ in owner.runtime.fence.addresses:owner.runtime.queue.rotate(1)
        while owner.runtime is not None and not owner.status()['stopped'] and time.monotonic()<deadline:
            if not owner.runtime.queue:owner.runtime.query_stopped()
            owner.tick()
        owner.resume()
    elif action=='stop' and body is None:owner.stop()
    elif action=='release' and type(body) is int:owner.release(body)
    elif action=='yaw_home' and body in ('release','set_home'):owner.yaw_home(body)
    elif action=='pitch_level' and body is None:owner.pitch_level()
    elif action=='revoke' and isinstance(body,str) and len(body)<=512:owner.revoke(body)
    else:raise ValueError('unsupported resident serial action')
    if action in ('stop','revoke','authorize'):  # pause: proof gates resume, not the pause reply
        # Fence before waiting. Stops are first on the wire; no motion can be
        # admitted while collecting independent per-address F1 evidence.
        # Until proven or the deadline: missed F1 reads are re-queued (serial_runtime), so a count fixed at the
        # start ended the loop before the proof (rehearsal 2026-11-23).
        deadline=time.monotonic()+_proof_wait_s()
        budget=0 if owner.runtime is None else len(owner.runtime.queue)  # authorize: its finite read budget
        while owner.runtime is not None and owner.runtime.queue and time.monotonic()<deadline:
            if action=='authorize':
                if budget<=0:break
                budget-=1
            elif owner.status()['stopped']:break
            owner.tick()
    return owner.status()


def unused_pitch_addresses(data):
    """Pitch motors the configured envelope (resident_hil.envelope_file) does not drive: disabled at start."""
    from jetson.motion.hil_serial import HilSerialOwner
    from jetson.resident_operator import envelope_file
    try:
        used={int(a['address']) for a in json.loads(Path(envelope_file(data)).read_text())['axes']}
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f'[serial] boot: envelope unreadable ({exc!r}); pitch A left as is',flush=True);return ()
    return tuple(a for a in HilSerialOwner.UNUSED_PITCH_ADDRESSES if a not in used)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/base')
    parser.add_argument('--commands',type=loopback_endpoint,default='tcp://127.0.0.1:25576')
    parser.add_argument('--port',default='/dev/ttyCH341USB0')
    parser.add_argument('--baud',type=int,default=256000)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    config=runtime_bundle(resolve_config_paths(args.config)).mutable_copy()
    from common import hil_timing;hil_timing.configure(config)
    if not enabled(config):raise ValueError('resident_hil.enabled is OFF; no resident physical entry')
    if args.check:
        print(json.dumps(dict(real_capable=True,device_open=False,grant_required=True,
            serial_startup_writes=False,homing=False)));return 0
    return serve(port=args.port,baud=args.baud,commands=args.commands)


class StatusSnapshot:
    """Latest owner.status(), replaced whole after every bus step and action (reads need no lock)."""

    def __init__(self,owner):
        self.owner=owner;self.value=owner.status()

    def publish(self):
        self.value=self.owner.status()


def _soft_strict():
    from common import soft_check
    return soft_check.strict()


def serve(*,port,baud,commands='tcp://127.0.0.1:25576',bus_factory=None,on_rpc=None,owner_factory=None,stop_event=None,
          disable_at_start=()):
    """Bus thread (this one) owns the owner object, the RS485 bus and every state change; an RPC thread
    answers 'status' from the latest snapshot and hands every other action to the bus thread, which runs it
    between bus steps. Before (rehearsal 2026-11-23) one thread did both, so a status call waited for the
    current bus transaction (up to 73 ms) and the bridge's 50-100 ms safety windows tripped."""
    import queue,threading
    from jetson.motion.hil_serial import HilSerialOwner,resolve_rs485_port
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    # Marker/grant are read only, never created. Bus construction is lazy.
    if owner_factory is not None:owner=owner_factory()
    else:
        owner=HilSerialOwner(capable=True,bus_factory=bus_factory or (lambda:RS485Bus(resolve_rs485_port(port),
            baudrate=baud,timeout=.05,max_retries=5)),  # F1 reads: single tries, re-queued on a miss
            grant_reader=ConfiguredGrantReader(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),clock=time.monotonic_ns)
    if disable_at_start:owner.disable_at_start(tuple(disable_at_start))  # boot: pitch A off (event 2026-11-27)
    snapshot=StatusSnapshot(owner)
    plain_tick=owner.tick
    def tick():
        plain_tick();snapshot.publish()
    owner.tick=tick  # dispatch loops (stop/revoke/resume/authorize) also refresh the snapshot
    stop=stop_event if stop_event is not None else install_signal_handlers()
    requests=queue.Queue()

    replies=queue.Queue()  # (route, message, reply, started) from the bus thread
    # The bus thread writes one byte here after queuing a reply: the RPC thread sleeps in poll() on the socket
    # and this pipe instead of waking every 1 ms to check the queue (~28 % of the serial owner's samples,
    # py-spy bench 2026-11-24).
    import os
    wake_r,wake_w=os.pipe();os.set_blocking(wake_r,False);os.set_blocking(wake_w,False)
    def wake():
        try:os.write(wake_w,b'.')
        except BlockingIOError:pass  # pipe full: the RPC thread is already due to wake

    def rpc_thread():
        # ROUTER: requests are answered out of order, so status never waits behind an action that the
        # bus thread is still working on (a REP socket must answer before it can receive the next one).
        with zmq.Context() as context:
            with context.socket(zmq.ROUTER) as socket:
                socket.setsockopt(zmq.LINGER,0);socket.setsockopt(zmq.MAXMSGSIZE,32768)
                socket.bind(commands)

                def send(route,message,reply,started):
                    socket.send_multipart(route+[json.dumps(reply).encode()])
                    if on_rpc is not None:on_rpc(message,reply,started)
                poller=zmq.Poller();poller.register(socket,zmq.POLLIN);poller.register(wake_r,zmq.POLLIN)
                while not stop.is_set():
                    while True:
                        try:send(*replies.get_nowait())
                        except queue.Empty:break
                    events=dict(poller.poll(50))
                    if wake_r in events:
                        try:os.read(wake_r,4096)
                        except BlockingIOError:pass
                    if socket not in events:continue
                    frames=socket.recv_multipart();started=time.monotonic()
                    route,payload=frames[:-1],frames[-1]
                    try:message=json.loads(payload)
                    except ValueError:
                        send(route,None,dict(ok=False,error='strict serial request required'),started);continue
                    if isinstance(message,dict) and message.get('action')=='status' and message.get('body') is None \
                            and set(message)=={'action','body'}:
                        send(route,message,dict(ok=True,state=snapshot.value),started)
                    else:requests.put((route,message,started))

    from common.gc_watch import freeze_startup;freeze_startup('serial')
    worker=threading.Thread(target=rpc_thread,name='serial-rpc',daemon=True);worker.start()
    try:
        while not stop.is_set():
            # Wait for a request only when the bus has nothing queued: a 1 ms wait between every bus step cost
            # ~25% of the bus thread's throughput and staled feedback (headroom 2026-11-24).
            busy=owner.runtime is not None and bool(owner.runtime.queue)
            try:route,message,started=requests.get_nowait() if busy else requests.get(timeout=.001)
            except queue.Empty:message=None
            if message is not None:
                try:reply=dict(ok=True,state=dispatch(owner,message))
                except (ValueError,RuntimeError,OSError,TimeoutError) as exc:
                    if (message.get('action')=='motion' and isinstance(exc,ValueError)
                            and str(exc).endswith('scope/lease/timer invalid: expired')):
                        # Only stale (expired before it got here): refused, never written, no revoke (2026-11-24).
                        reply=dict(ok=False,error=str(exc),stale=True)
                    elif (message.get('action')=='renew' and isinstance(exc,ValueError)
                            and 'cannot be renewed' in str(exc) and not _soft_strict()):
                        # Soft mode: a lapsed lease is refused, nothing is written; the bridge re-activates the
                        # session next. Revoking here latched a 'serial RPC fault' (candidate48 bench 2026-11-24).
                        reply=dict(ok=False,error=str(exc))
                    else:
                        if owner.runtime is not None:owner.revoke('serial RPC fault: '+str(exc))
                        reply=dict(ok=False,error=str(exc))
                snapshot.publish();replies.put((route,message,reply,started));wake()
            owner.tick()
            from common.gc_watch import maybe_full_collect
            maybe_full_collect(owner.runtime is None or owner.runtime.fence.lease is None)
    finally:
        if owner.runtime is not None:
            dispatch(owner,dict(action='revoke',body='serial shutdown'))
            owner.runtime.bus.close()
        stop.set();wake();worker.join(1)
        os.close(wake_r);os.close(wake_w)
    return 0


if __name__=='__main__':raise SystemExit(main())
