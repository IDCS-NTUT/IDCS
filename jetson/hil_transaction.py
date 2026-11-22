"""Opt-in runtime coordinator extension; never operates services or mints grants."""
import threading
import uuid

from common.runtime_ipc import OwnerCommand
from common.resident_hil import command_context
from jetson.runtime_coordinator import RuntimeCoordinator
from jetson.runtime_transaction import RuntimeTransaction,UnconfirmedSoftwareStop


class HilRuntimeTransaction(RuntimeTransaction):
    def __init__(self,call,*,serial,grant_reader,boot_id,clock,coordinator=None):
        super().__init__(call,clock=clock,coordinator=coordinator or RuntimeCoordinator(real_capable=True))
        self.serial=serial;self.grant_reader=grant_reader;self.boot_id=boot_id
        self.revoked=threading.Event();self.grant_id=None;self.real_in_flight=False
        self.hil_error=None
        self.preparing_since_ns=None
        self.bridge_status=None

    def _checked_call(self,owner,command,**kwargs):
        reply=super()._checked_call(owner,command,**kwargs)
        if owner=='bridge':self.bridge_status=(self.clock(),dict(reply))
        return reply

    def command(self,**values):
        if (values.get('token') is not None and values['token'].backend=='real'
                and values.get('phase') in ('commit','permit') and self.revoked.is_set()):
            raise ValueError('HIL revoked; explicit new authorization/action required')
        return OwnerCommand.model_validate(values,context=command_context(True))

    def check_grant(self,selection,profile):
        grant=self.grant_reader()
        bridge=self._call('bridge',OwnerCommand(request_id=str(uuid.uuid4()),phase='status'))
        serial=self.serial.status()
        grant.check(boot_id=self.boot_id,coordinator_session=self.coordinator.session,
            bridge_session=bridge.get('bridge_session'),serial_session=serial['serial_session'],
            now_ns=self.clock(),source=selection.source)
        if profile.digest not in grant.profile_digests:raise ValueError('hardware profile outside bench grant')
        if (profile.rate_limit>grant.envelope.rate_limit or profile.acceleration_limit>grant.envelope.acceleration_limit
                or profile.manual_acceleration_limit>grant.envelope.acceleration_limit):
            raise ValueError('hardware controller exceeds bench envelope')
        return grant

    def enable_request(self):
        # Explicit UI action only. Actual grant, handback and all owner gates
        # are rechecked by transition and independently by bridge/serial.
        self.revoked.clear();self.hil_error=None;self.error=None
        self.coordinator.inhibited=True

    def revoke(self,reason='explicit operator revoke'):
        self.revoked.set();self.coordinator.inhibited=True;self.hil_error=reason
        # Independent serial admission is withdrawn before waiting on another
        # owner. Do not send serial operations to an unrelated physical session.
        if self.grant_id is not None:
            try:self.serial.revoke(reason)
            except (OSError,ValueError,RuntimeError,TimeoutError):pass
        self.error=reason
        errors=self._stop(str(uuid.uuid4()))
        if self.real_in_flight:
            try:self._call('bridge',OwnerCommand(request_id=str(uuid.uuid4()),phase='abort'))
            except (OSError,ValueError,RuntimeError,TimeoutError) as exc:errors.append(str(exc))
        if errors:self.hil_error='STOP UNCONFIRMED: '+'; '.join(errors)
        return not errors

    def transition(self,request_id,expected_revision,selection,profile,*,expected_session):
        if selection.backend=='real':
            if self.revoked.is_set():raise ValueError('HIL revoked; choose Enable HIL explicitly')
            grant=self.check_grant(selection,profile)
            self.grant_id=grant.grant_id;self.real_in_flight=True
            self.preparing_since_ns=self.clock()
        result=super().transition(request_id,expected_revision,selection,profile,expected_session=expected_session)
        if result['error'] and self.real_in_flight:
            self.revoke('HIL transition failed: '+result['error'])
        elif selection.backend!='real':self.real_in_flight=False
        return self.status()

    def _recover_software(self,request_id):
        # Called only by an explicit operator transaction. Capability-enabled
        # owners never masquerade as fakes; every physical stop must be proven.
        receipts={}
        for owner in ('controller','bridge'):
            reply=self._call(owner,OwnerCommand(request_id=request_id,phase='stop'))
            if reply.get('inhibited') is not True or owner=='bridge' and reply.get('stopped') is not True:
                raise UnconfirmedSoftwareStop('explicit software recovery: STOP UNCONFIRMED')
            receipts[owner]=reply
        self.recovery=dict(software_only=True,request_id=request_id,observed_ns=self.clock(),
            stopped_owners={name:v['pid'] for name,v in receipts.items()})
        self.owners.clear();self.owner_sessions.clear()

    def maintain(self):
        real=self.coordinator.selection.backend=='real' or self.real_in_flight
        if real and not self.revoked.is_set() and self.error is None and self.coordinator.pending is None:
            try:
                proof=self._call('controller',OwnerCommand(request_id=str(uuid.uuid4()),phase='status'))
                if proof.get('hil_ready') is False:
                    if self.clock()-self.preparing_since_ns>=1_000_000_000:
                        self.revoke('HIL controller/source readiness deadline')
                    return
            except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
                self.revoke('HIL controller health: '+str(exc));return
        old_error=self.error
        super().maintain()
        if real and self.error is not None and self.error!=old_error:
            self.revoke('HIL owner/source/network fault: '+self.error)

    def status(self):
        result=super().status()
        bridge=self.bridge_status
        observed=None if bridge is None else bridge[0]
        current=None if bridge is None or not 0<=self.clock()-bridge[0]<100_000_000 else bridge[1]
        actual='unknown' if current is None else current.get('actual_backend','unknown')
        state='UNKNOWN' if current is None else dict(software='SOFTWARE',disabled='DISABLED',
            fault='FAULT / STOP UNCONFIRMED',ready='HIL READY',active='HIL ACTIVE').get(current.get('hil_state'),'UNKNOWN')
        if current is not None and current.get('inhibited') and state=='HIL READY':state='HIL PREPARING'
        result['hil']=dict(capable=True,revoked=self.revoked.is_set(),grant_id=self.grant_id,
            error=self.hil_error,actual_backend=actual,bridge_observed_ns=observed,
            slip_warnings=[] if current is None else list(current.get('slip_warnings') or []),
            state='FAULT / STOP UNCONFIRMED' if self.hil_error and 'STOP UNCONFIRMED' in self.hil_error else state)
        return result
