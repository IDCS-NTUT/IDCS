"""Read-only private Standby protocol checks, not video/motion qualification.

Expected identities come from current local OS/source checks. Receipt arrival
does not make a stored frame/pose fresh; this checker accepts no frame/pose age
claim. It sends status only, never source/arming/service commands.
"""
import time
import uuid

from common.runtime_ipc import OwnerCommand,loopback_endpoint,tcp_endpoint
from common.runtime_state import RuntimeToken,RuntimeSelection
from common.runtime_rpc import LocalOwnerRpc


def operator_request(endpoint,command='status'):
    """Bounded current RPC, no cross-clock timestamp subtraction.

    The only mutation supported is the caller's explicit software-maintenance
    Standby request. It cannot select SIM, Camera, real or recording authority.
    """
    import zmq
    if command not in ('status','standby'):raise ValueError('status/explicit Standby only')
    endpoint=tcp_endpoint(endpoint)
    context=zmq.Context();socket=context.socket(zmq.REQ);socket.setsockopt(zmq.LINGER,0)
    socket.setsockopt(zmq.SNDTIMEO,300);socket.setsockopt(zmq.MAXMSGSIZE,1_048_576)
    try:
        socket.connect(endpoint)
        value=dict(type='OperatorCommand',command='status') if command=='status' else dict(
            type='OperatorCommand',command='set_mode',mode='standby')
        socket.send_json(value)
        if not socket.poll(500):raise TimeoutError('operator RPC deadline')
        reply=socket.recv_json()
        if not isinstance(reply,dict) or reply.get('ok') is not True:raise RuntimeError('resident operator reply refused')
        if command=='status' and not isinstance(reply.get('state'),dict):raise RuntimeError('resident status missing')
        return reply
    finally:socket.close(0);context.term()


def coordinator_identity(state,expected):
    owner=state.get('runtime_process_owner')
    if (not isinstance(owner,dict) or owner.get('module')!='jetson.resident_operator'
            or owner.get('source_root')!=expected['cwd']
            or any(owner.get(key)!=expected[key] for key in ('pid','start_ticks','boot_id'))):
        raise RuntimeError('coordinator endpoint process/source identity differs')


def standby_health(state,owners,expected):
    """Pure snapshot contract. Collection/fresh local PID checks stay explicit."""
    if set(expected)-{'operator','controller','bridge','perception'} or not {'operator','controller','bridge'}<=set(expected):
        raise ValueError('exact expected Standby owner identities required')
    if set(owners)!=set(expected)-{'operator'}:raise ValueError('required private owner proof missing')
    coordinator_identity(state,expected['operator'])
    runtime=state.get('runtime')
    if not isinstance(runtime,dict):raise RuntimeError('resident coordinator state missing')
    selection=RuntimeSelection.model_validate(runtime.get('selection'))
    token=RuntimeToken.model_validate(runtime.get('token'))
    if (selection.source!='none' or selection.backend!='disabled' or selection.execution!='shadow'
            or token.backend!='disabled' or token.coordinator_session!=runtime.get('coordinator_session')
            or runtime.get('inhibited') is not True or runtime.get('transition') is not None
            or runtime.get('busy') is not None or runtime.get('error') or state.get('busy') is not None):
        raise RuntimeError('runtime is not confirmed inhibited Standby')
    for role,reply in owners.items():
        if (not isinstance(reply,dict) or reply.get('ok') is not True or reply.get('owner')!=role
                or reply.get('phase')!='status' or reply.get('pid')!=expected[role]['pid']
                or reply.get('prepared') is not None or reply.get('fault')):
            raise RuntimeError(role+' status scope/health differs')
        value=reply.get('token')
        if value is not None:value=RuntimeToken.model_validate(value)
        if role in ('controller','bridge'):
            if reply.get('real_capable') is not False or value!=token:raise RuntimeError(role+' capability/applied token differs')
        elif value is not None and value!=token:raise RuntimeError('perception retains foreign applied epoch')
        if role=='perception' and reply.get('applying') is not False:raise RuntimeError('perception source application pending')
    bridge=owners['bridge']
    if (bridge.get('backend')!='disabled' or bridge.get('inhibited') is not True
            or bridge.get('stopped') is not True or bridge.get('permit_until_ns') is not None):
        raise RuntimeError('disabled bridge stop/inhibition not confirmed')
    return dict(scope='standby-owner-protocol-only',ready=True,inhibited=True,fake_only=True,bridge_stopped=True,
        qualification='owner/protocol Standby only; OS permission/serial, stability, config and video are separate checks',
        token=token.model_dump())


class StandbyProbe:
    def __init__(self,operator,owners,*,call=None,clock=time.monotonic_ns):
        self.operator=loopback_endpoint(operator)
        if not {'controller','bridge'}<=set(owners) or set(owners)-{'controller','bridge','perception'}:
            raise ValueError('explicit private owner endpoints required')
        endpoints={role:loopback_endpoint(value) for role,value in owners.items()}
        if len(set(endpoints.values())|{self.operator})!=len(endpoints)+1:raise ValueError('private endpoints must be distinct')
        self.owner_call=LocalOwnerRpc(endpoints) if call is None else call
        self.clock=clock

    def operator_status(self):
        return operator_request(self.operator)['state']

    def collect(self,expected,*,check_current_os):
        """No cached endpoint identity/health is allowed to stand for current OS."""
        started=self.clock()
        def os_proof():
            proof=check_current_os(expected)
            if (not isinstance(proof,dict) or any(proof.get(key) is not True for key in
                    ('owners_match','real_permission_absent','serial_inactive'))):
                raise RuntimeError('current OS/source/permission proof refused')
            return proof
        os_proof()
        first=self.operator_status();coordinator_identity(first,expected['operator'])
        owners={}
        for role in expected.keys()-{'operator'}:
            request=OwnerCommand(request_id=uuid.uuid4().hex,phase='status')
            reply=self.owner_call(role,request)
            if not isinstance(reply,dict) or reply.get('request_id')!=request.request_id:
                raise RuntimeError('foreign private status response')
            owners[role]=reply
        last=self.operator_status()
        if first.get('runtime')!=last.get('runtime'):
            # Runtime status contains live owner health/counters in some builds;
            # only immutable applied/transition state must stay identical.
            keys=('coordinator_session','revision','token','selection','inhibited','busy','transition','error')
            if any(first.get('runtime',{}).get(key)!=last.get('runtime',{}).get(key) for key in keys):
                raise RuntimeError('runtime changed during readiness collection')
        health=standby_health(last,owners,expected)
        current=os_proof()
        completed=self.clock()
        if not 0<=completed-started<=2_000_000_000:raise RuntimeError('Standby collection span unqualified')
        health.update(scope='standby-software-only',real_permission=False,serial_active=False,os_proof=current)
        return dict(health=health,operator=last,owners=owners,started_monotonic_ns=started,
            verified_monotonic_ns=completed)
