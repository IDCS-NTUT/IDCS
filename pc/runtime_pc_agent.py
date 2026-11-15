"""PC-initiated resident runtime connection; embed in the PC mode-agent role.

No inbound PC listener, service action or motion authority. Native rendering
stays in its owner process. This agent only forwards narrow owner requests.
"""
import threading
import time

from common.runtime_rpc import LocalOwnerRpc
from pc.runtime_pc_worker import RuntimePcWorker


class RuntimePcAgent:
    def __init__(self,endpoint,renderer,*,call=None,interval_s=.005,allowed_roles=frozenset(('renderer','clock')),
                 session=None,return_receiver=None,real_capable=False):
        self.endpoint=endpoint
        if not .001<=interval_s<=.02:raise ValueError('PC polling interval must be [1,20]ms')
        self.interval_s=interval_s
        self.worker=RuntimePcWorker(call or LocalOwnerRpc(dict(renderer=renderer)),allowed_roles=allowed_roles,session=session,real_capable=real_capable)
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,name='resident-pc-outbound',daemon=True)
        self.config_ready=True
        self.renderer_capable=True
        self.return_receiver=return_receiver
        self.error=None
        self.last_reply_ns=None

    def start(self):self.thread.start()

    def run(self):
        import zmq
        from common.zmq_keepalive import keepalive_context
        context=keepalive_context();socket=None
        try:
            while not self.stop.is_set():
                try:
                    if socket is None:
                        if self.return_receiver is not None:
                            self.return_receiver=local_return_receiver(self.endpoint,
                                self.return_receiver.rtp_port,self.return_receiver.report_port)
                        socket=context.socket(zmq.REQ);socket.setsockopt(zmq.LINGER,0)
                        socket.setsockopt(zmq.SNDTIMEO,100);socket.setsockopt(zmq.MAXMSGSIZE,65536)
                        socket.connect(self.endpoint)
                    socket.send_string(self.worker.poll(config_ready=self.config_ready,
                        renderer_capable=self.renderer_capable,return_receiver=self.return_receiver).model_dump_json())
                    if not socket.poll(100):raise TimeoutError('resident coordinator did not reply')
                    reply=socket.recv_json()
                    if not reply.get('ok'):raise ValueError(str(reply.get('error')))
                    task=reply.get('task')
                    self.worker.accept(task)
                    self.error=None;self.last_reply_ns=time.monotonic_ns()
                    if (task is not None and task.get('role')=='clock'
                            or self.config_ready and self.renderer_capable
                            and (self.worker.allowed_roles==frozenset({'clock'}) or self.worker.active is None)):
                        # The server parks an empty poll up to 20 ms. Reissue
                        # immediately: no blind 5 ms gap between polls. While a
                        # local call runs (worker.active) the server answers at
                        # once, so keep the 5 ms interval for its receipt.
                        # Unready/error paths retain their existing backoff.
                        continue
                except (ValueError,RuntimeError,TimeoutError,zmq.ZMQError) as exc:
                    self.error=str(exc)
                    if socket is not None:socket.close(0);socket=None
                self.stop.wait(self.interval_s)
        finally:
            if socket is not None:socket.close(0)
            context.term()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(2)
        if self.thread.is_alive():raise RuntimeError('outbound PC thread did not retire')
        self.worker.close()


def local_return_receiver(endpoint,rtp_port,report_port):
    """OS-selected LAN address for the outbound link, not net.pc_bind_ip.

    UDP connect selects a local route without sending an application packet.
    The Jetson independently verifies this address against the TCP peer.
    """
    import socket
    from urllib.parse import urlsplit
    from common.runtime_return import ReturnReceiver
    parsed=urlsplit(endpoint)
    for family,kind,protocol,_name,address in socket.getaddrinfo(parsed.hostname,parsed.port,type=socket.SOCK_DGRAM):
        with socket.socket(family,kind,protocol) as probe:
            probe.connect(address)
            return ReturnReceiver(host=probe.getsockname()[0],rtp_port=rtp_port,report_port=report_port)
    raise RuntimeError('outbound PC route unavailable')


def run_configured(args,bundle,endpoint):
    """Resident variant of the existing PC-agent role, including config link.

    Managed config restarts are explicitly refused until the versioned unit
    migration is installed. Hot/durable config coordination is retained; this
    path never runs a legacy source-mode action or probes legacy active units.
    """
    import json
    from contextlib import contextmanager,ExitStack
    from pathlib import Path
    import zmq
    from common.zmq_keepalive import keepalive_context
    from common.config import resolve_config_paths
    from common.runtime_ipc import loopback_endpoint,tcp_endpoint
    from urllib.parse import urlsplit
    import uuid
    from common.shutdown import install_signal_handlers
    renderer=loopback_endpoint(args.renderer_owner)
    recorder=loopback_endpoint(args.recorder_owner)
    hostname=urlsplit(endpoint).hostname
    host='['+hostname+']' if ':' in hostname else hostname
    aux_endpoint=tcp_endpoint(args.aux_endpoint or f'tcp://{host}:25569')
    clock_endpoint=tcp_endpoint(args.clock_endpoint or f'tcp://{host}:25574')
    if args.check:
        print(json.dumps(dict(endpoint=endpoint,resident=True,actions=[],renderer_owner=renderer,
            inbound_pc_control=False,auxiliary_endpoint=aux_endpoint,clock_endpoint=clock_endpoint,
            return_registration=getattr(args,'return_register',False),recorder_owner=recorder,
            **bundle.provenance())))
        return 0
    from common.live_config import ConfigAgent,AgentChannel,LiveSettings,service_unit
    from common.shared_config import SharedConfigAgent,ConfigLink
    def no_service_action(*args,**kwargs):raise RuntimeError('resident PC agent cannot operate legacy service modes')
    @contextmanager
    def restart_guard():yield 'resident managed config restart requires completed unit migration'
    with ExitStack() as stack:
        context=keepalive_context();stack.callback(context.term)
        local=ConfigAgent(Path(__file__).resolve().parents[1],'pc',run=no_service_action,
            active=lambda:frozenset(),restart_guard=restart_guard,topology='resident')
        config=SharedConfigAgent(local)
        link=ConfigLink(context,str(bundle.data['net']['zmq_config_link']),config)
        stack.callback(link.close)
        channel=AgentChannel(context,config);stack.callback(channel.close)
        paths=resolve_config_paths(args.config,args.config_extra)
        settings=LiveSettings(paths,unit=service_unit('pc.mode_agent',paths,topology='resident'),
            apply=lambda _:None,initial_bundle=bundle,topology='resident')
        stack.callback(settings.close);settings.subscribe()
        session=uuid.uuid4().hex
        receiver=(local_return_receiver(endpoint,int(bundle.data['net']['rtp_return_port']),
            int(bundle.data['net'].get('return_rtcp_sender_report_port',5004)))
            if getattr(args,'return_register',False) else None)
        from common.resident_hil import enabled
        agent=RuntimePcAgent(endpoint,renderer,allowed_roles={'renderer'},session=session,return_receiver=receiver,
            real_capable=enabled(bundle.data))
        agent.config_ready=False
        stack.callback(agent.close);agent.start()
        auxiliary=RuntimePcAgent(aux_endpoint,renderer,
            call=LocalOwnerRpc(dict(recording=recorder,score=renderer)),allowed_roles={'recording','score'},session=session)
        auxiliary.config_ready=False
        stack.callback(auxiliary.close);auxiliary.start()
        clocks=RuntimePcAgent(clock_endpoint,renderer,allowed_roles={'clock'},session=session)
        clocks.config_ready=False
        stack.callback(clocks.close);clocks.start()
        stop=install_signal_handlers()
        deadline=None if args.duration_s is None else time.monotonic()+args.duration_s
        while not stop.is_set() and (deadline is None or time.monotonic()<deadline):
            channel.poll();settings.tick(engaged=False)
            agent.config_ready=bool(config.state.get('ready',False))
            auxiliary.config_ready=agent.config_ready
            clocks.config_ready=agent.config_ready
            stop.wait(.02)
    return 0
