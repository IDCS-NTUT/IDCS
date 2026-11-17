"""Concrete software-only host readiness composition, no service/real commands.

PC/Pi inspect fresh coordinator protocol replies, not remote /proc or remote
clock age. Jetson's separate whole-cohort phase qualifies its local OS/private
owners. Standby readiness does not qualify video, GPU performance or motion.
"""
from copy import deepcopy
from pathlib import Path
import time
import uuid

from common.recording import RecordingCommand
from common.runtime_ipc import OwnerCommand,tcp_endpoint
from common.runtime_rpc import LocalOwnerRpc
from common.runtime_state import RuntimeSelection,RuntimeToken
from tools.resident_readiness import StandbyProbe,coordinator_identity,operator_request
from tools.resident_stability import observe


def parked_coordinator(state,source):
    if not isinstance(state,dict):raise RuntimeError('coordinator protocol state missing')
    owner=state.get('runtime_process_owner');runtime=state.get('runtime')
    if (not isinstance(owner,dict) or owner.get('module')!='jetson.resident_operator'
            or owner.get('source_root')!=str(source) or type(owner.get('pid')) is not int or owner['pid']<=0
            or type(owner.get('start_ticks')) is not int or owner['start_ticks']<0
            or not isinstance(owner.get('boot_id'),str) or not owner['boot_id'] or not isinstance(runtime,dict)):
        raise RuntimeError('coordinator protocol source/identity differs')
    selection=RuntimeSelection.model_validate(runtime.get('selection'));token=RuntimeToken.model_validate(runtime.get('token'))
    if (selection.source!='none' or selection.backend!='disabled' or selection.execution!='shadow'
            or token.backend!='disabled' or token.coordinator_session!=runtime.get('coordinator_session')
            or type(runtime.get('revision')) is not int or runtime['revision']<1
            or runtime.get('inhibited') is not True or runtime.get('transition') is not None
            or runtime.get('busy') is not None or state.get('busy') is not None or runtime.get('error')):
        raise RuntimeError('coordinator not confirmed in applied Standby')
    return dict(token=token.model_dump(),coordinator_owner=deepcopy(owner))


class HostHealth:
    def __init__(self,lifecycle,config,operator,*,renderer='tcp://127.0.0.1:25562',
                 recorder='tcp://127.0.0.1:25570',request=operator_request,call=None,
                 clock=time.monotonic_ns,wait=time.sleep,coordinator_source=None):
        self.life=lifecycle;self.config=config;self.operator=tcp_endpoint(operator)
        self.request=request;self.clock=clock;self.wait=wait
        if config.root!=lifecycle.source:raise ValueError('readiness config/source differs')
        self.local=LocalOwnerRpc(dict(renderer=renderer,recorder=recorder)) if call is None else call
        self.initialized=False
        self.coordinator_source=lifecycle.source if coordinator_source is None else Path(coordinator_source)

    def initialize_standby(self,owners):
        """Explicit maintenance-only software park, once; never auto-rearm."""
        if self.life.host!='jetson':raise ValueError('only local Jetson initializes Standby')
        state=self.request(self.operator)['state']
        coordinator_identity(state,owners['idcs-operator-agent.service'])
        try:parked_coordinator(state,self.coordinator_source)
        except RuntimeError:self.request(self.operator,'standby')
        self.initialized=True

    def once(self,expected):
        owners=self.life.verify_new()
        if owners!=expected:raise RuntimeError('host owner changed since qualification started')
        config=self.config.collect(owners,check_current_os=lambda rows:self.life.verify_new()==rows)
        state=self.request(self.operator)['state'];applied=parked_coordinator(state,self.coordinator_source)
        role=self.life.host
        if role=='jetson':
            names=dict(operator='idcs-operator-agent.service',controller='idcs-controller.service',
                bridge='idcs-bridge.service',perception='idcs-perception.service')
            private={name:owners[unit] for name,unit in names.items()}
            probe=StandbyProbe(self.operator,dict(controller='tcp://127.0.0.1:25561',
                bridge='tcp://127.0.0.1:25560',perception='tcp://127.0.0.1:25565'))
            proof=probe.collect(private,check_current_os=self.life.current_readiness_proof)
            if proof['health']['token']!=applied['token']:raise RuntimeError('coordinator changed during private proof')
        elif role=='pc':
            command=OwnerCommand(request_id=uuid.uuid4().hex,phase='status');reply=self.local('renderer',command)
            if (not isinstance(reply,dict) or reply.get('ok') is not True or reply.get('request_id')!=command.request_id or reply.get('owner')!='renderer'
                    or reply.get('phase')!='status' or reply.get('pid')!=owners['idcs-sim-runtime.service']['pid']
                    or reply.get('prepared') is not None or reply.get('local_plant') is not False):
                raise RuntimeError('current parked renderer proof refused')
            selection=reply.get('selection');token=reply.get('token')
            if ((selection is None)!=(token is None) or selection is not None and (
                    RuntimeSelection.model_validate(selection).source!='none'
                    or RuntimeToken.model_validate(token).backend!='disabled')):
                raise RuntimeError('renderer is not parked')
        if role in ('jetson','pc'):
            command=RecordingCommand(request_id=uuid.uuid4().hex);reply=self.local('recorder',command)
            unit='idcs-recorder.service' if role=='jetson' else 'idcs-pc-recorder.service'
            if (not isinstance(reply,dict) or reply.get('ok') is not True or reply.get('pid')!=owners[unit]['pid']
                    or reply.get('request_id')!=command.request_id or reply.get('healthy') is not True
                    or reply.get('recording') is not False or reply.get('error')):
                raise RuntimeError('current stopped recorder health refused')
        if self.life.verify_new()!=owners:raise RuntimeError('host owner changed during health collection')
        return dict(healthy=True,standby=True,real_permission_absent=True,serial_inactive=True,units=owners,
            config_digests=config['config_digests'],shared_projection_digest=config['shared_projection_digest'],
            applied=applied,config=config,coordinator_scope=('local OS/private protocol' if role=='jetson' else
                'fresh remote protocol; Jetson OS qualified separately by whole-cohort barrier'))

    def __call__(self,owners):
        deadline=self.clock()+30_000_000_000;last=None
        while self.clock()<deadline:
            try:
                if self.life.host=='jetson' and not self.initialized:self.initialize_standby(owners)
                self.once(owners);break
            except (RuntimeError,ValueError,TimeoutError,OSError) as exc:
                last=exc;self.wait(.1)
        else:raise RuntimeError('bounded host readiness unavailable: '+str(last))
        stability=observe(lambda:self.once(owners),clock=self.clock,wait=self.wait)
        return dict(scope='standby-software-only',ready=True,inhibited=True,real_permission=False,
            serial_active=False,config_ready=True,stable=True,stability=stability,
            qualification='Standby/config/local owner health only; video and physical acceptance separate')
