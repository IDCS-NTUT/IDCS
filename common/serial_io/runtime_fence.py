"""Pure resident serial admission/dispatch fence; no bus, socket or device I/O.

Explicit real permission is supplied by a separately authorized caller. This
module neither grants it nor treats queue ACKs or wire writes as proof of stop.
Firmware-status evidence must be built by the serial owner from actual replies.
Only the explicit default-off resident HIL composition accepts these contracts;
legacy unfenced producers cannot acquire resident dispatch authority.
"""
from common import hil_timing, soft_check
from dataclasses import dataclass
import hashlib
from typing import Annotated,Literal

from pydantic import Field,field_validator,model_validator
from common.runtime_state import RuntimeModel,RuntimeToken

Byte=Annotated[int,Field(ge=0,le=255)]
Address=Annotated[int,Field(ge=1,le=255)]


class SerialRuntimeLease(RuntimeModel):
    serial_session:str=Field(min_length=1,max_length=80)
    bridge_session:str=Field(min_length=1,max_length=80)
    token:RuntimeToken
    revision:int=Field(ge=1)
    issued_ns:int=Field(ge=0)
    expires_ns:int=Field(ge=0)
    addresses:tuple[Address,...]=Field(min_length=1,max_length=8)

    @model_validator(mode='after')
    def scoped(self):
        if self.token.backend!='real':raise ValueError('serial lease requires an explicitly real backend')
        # Mirrors the coordinator permit for real hardware (300 ms, common.runtime_ipc.permit_lease_ns).
        cap=hil_timing.limits().ns('permit_ms')  # = the coordinator permit
        if not 0<self.expires_ns-self.issued_ns<=cap:raise ValueError(f'serial permission lease exceeds {cap//1_000_000} ms')
        if len(set(self.addresses))!=len(self.addresses):raise ValueError('duplicate serial addresses')
        return self


class FirmwareStoppedSample(RuntimeModel):
    address:Address
    # Actual query start/completion, not bridge arrival or queue admission.
    query_started_ns:int=Field(ge=0)
    reply_completed_ns:int=Field(ge=0)
    status:Literal[1]  # Existing MKS F1 status: motor stopped.

    @field_validator('status',mode='before')
    @classmethod
    def actual_status_byte(cls,value):
        if type(value) is not int:raise ValueError('actual firmware status byte required')
        return value

    @model_validator(mode='after')
    def ordered(self):
        if self.reply_completed_ns<self.query_started_ns:raise ValueError('stop reply precedes query')
        return self


class SerialStoppedEvidence(RuntimeModel):
    type:Literal['SerialFirmwareStopped']='SerialFirmwareStopped'
    serial_session:str=Field(min_length=1,max_length=80)
    samples:tuple[FirmwareStoppedSample,...]=Field(min_length=1,max_length=8)


class TimedSerialWrite(RuntimeModel):
    """Self-terminating motion only: F6 with a firmware timer, or F5 with a bounded lead.

    F6 (246): speed mode; the payload's firmware timer bounds motion after the last write.
    F5 (245): absolute target by axis; the motor stops AT the target, so lead_ns -- the
    backend's declared rate x lead horizon -- bounds motion after the last write instead.
    No enable/home/parameter writes.
    """
    address:Address
    function:Literal[245,246]=246
    payload:tuple[Byte,...]=Field(min_length=7,max_length=7)
    lead_ns:int|None=Field(default=None,gt=0,le=1_000_000_000)

    @model_validator(mode='after')
    def timed(self):
        if self.function==246:
            if self.lead_ns is not None:raise ValueError('F6 is bounded by its firmware timer, not a lead')
            if self.payload[0]&0x70:raise ValueError('invalid F6 direction/speed bits')
            if ((self.payload[0]&15)<<8|self.payload[1])>3000:raise ValueError('F6 speed exceeds protocol maximum')
            if not any(self.payload[3:]):raise ValueError('resident serial motion must have a firmware timer')
        else:
            if self.lead_ns is None:raise ValueError('F5 motion requires a declared lead bound')
            if (self.payload[0]<<8|self.payload[1])>3000:raise ValueError('F5 speed exceeds protocol maximum')
        return self

    @property
    def runtime_ns(self):
        if self.function==245:return self.lead_ns
        return int.from_bytes(bytes(self.payload[3:]),'big')*10_000_000

    @property
    def wire_function(self):return format(self.function,'X')  # 'F5' / 'F6' 


class SerialRuntimeBatch(RuntimeModel):
    type:Literal['SerialRuntimeBatch']='SerialRuntimeBatch'
    version:Literal[1]=1
    serial_session:str=Field(min_length=1,max_length=80)
    bridge_session:str=Field(min_length=1,max_length=80)
    token:RuntimeToken
    sequence:int=Field(ge=1)
    issued_ns:int=Field(ge=0)
    expires_ns:int=Field(ge=0)
    writes:tuple[TimedSerialWrite,...]=Field(min_length=1,max_length=8)

    @model_validator(mode='after')
    def bounded(self):
        if self.token.backend!='real':raise ValueError('serial batch requires real scope')
        cap=hil_timing.limits().ns('dispatch_lease_ms')
        if not 0<self.expires_ns-self.issued_ns<=cap:raise ValueError(f'serial dispatch lease exceeds {cap//1_000_000} ms')
        if len({value.address for value in self.writes})!=len(self.writes):raise ValueError('duplicate batch address')
        return self


class SerialRuntimeOutcome(RuntimeModel):
    """Read-only terminal evidence; admission/ACK/physical stop stay distinct."""
    type:Literal['SerialRuntimeOutcome']='SerialRuntimeOutcome'
    version:Literal[1]=1
    clock_domain:Literal['jetson_monotonic']='jetson_monotonic'
    serial_session:str=Field(min_length=1,max_length=80)
    requested_serial_session:str=Field(min_length=1,max_length=80)
    bridge_session:str=Field(min_length=1,max_length=80)
    token:RuntimeToken
    batch_sequence:int=Field(ge=1)
    command_id:str=Field(min_length=1,max_length=160)
    address:Address
    event:Literal['wire_sent','wire_uncertain','write_failed','cancelled','superseded','preempted','stale']
    event_monotonic_ns:int=Field(ge=0)
    wire_completed_ns:int | None=Field(default=None,ge=0)
    reply_confirmed:bool | None=None
    reason:str | None=Field(default=None,max_length=512)

    @model_validator(mode='after')
    def actual_wire(self):
        if self.token.backend!='real':raise ValueError('serial outcome needs its actual requested real scope')
        if self.wire_completed_ns is not None and self.wire_completed_ns>self.event_monotonic_ns:
            raise ValueError('terminal serial event predates wire completion')
        if self.event=='wire_sent' and (self.wire_completed_ns is None
                or self.serial_session!=self.requested_serial_session):
            raise ValueError('wire_sent requires actual current-service wire completion')
        return self


@dataclass(frozen=True)
class SerialDispatchTicket:
    batch:SerialRuntimeBatch
    write:TimedSerialWrite


def runtime_command_ids(batch):
    """One pure CID construction shared by serial admission and real receipts."""
    scope=hashlib.sha256(batch.model_dump_json().encode()).hexdigest()[:20]
    return {write.address:f'resident:{scope}:{write.address}' for write in batch.writes}


class SerialEpochFence:
    """Explicit stop -> fresh epoch -> lease, then two independent checks.

    Timer ceiling is an explicit adapter parameter, NOT firmware qualification.
    Revocation returns no stopped claim. Cleanup permits only F7/empty payload
    to configured addresses, never another motion/enable/config command.
    """
    def __init__(self,serial_session,*,addresses,max_firmware_runtime_ns):
        if not serial_session or not 0<max_firmware_runtime_ns<=1_000_000_000:
            raise ValueError('explicit serial session/runtime ceiling required')
        self.serial_session=serial_session;self.addresses=frozenset(addresses)
        if not self.addresses or any(type(value) is not int or not 1<=value<=255 for value in self.addresses):
            raise ValueError('configured serial addresses required')
        self.max_firmware_runtime_ns=max_firmware_runtime_ns
        self.lease=None;self.inhibited=True
        self.latest_sequence=0;self.last_batch=None
        self.dispatched={};self.wire_completed={};self.retired=set()
        self.last_now_ns=-1
        self.in_flight=None;self.uncertain_wire=False

    def _time(self,now_ns):
        if type(now_ns) is not int or now_ns<0 or now_ns<self.last_now_ns:
            self.inhibited=True
            raise ValueError('serial fence clock invalid/regressed')
        self.last_now_ns=now_ns

    def poll(self,now_ns):
        self._time(now_ns)
        if self.lease is not None and now_ns>=self.lease.expires_ns:self.inhibited=True

    def _valid_lease(self,lease,now_ns):
        if (lease.serial_session!=self.serial_session or set(lease.addresses)!=self.addresses
                or not lease.issued_ns<=now_ns<lease.expires_ns):
            raise ValueError('serial lease session/addresses/time invalid')

    def activate(self,lease,*,stopped,now_ns):
        self.poll(now_ns);self.inhibited=True;self._valid_lease(lease,now_ns)
        if self.in_flight is not None or self.uncertain_wire:
            raise ValueError('in-flight/uncertain serial wire prevents epoch handover')
        if not isinstance(stopped,SerialStoppedEvidence) or stopped.serial_session!=self.serial_session:
            raise ValueError('actual serial firmware stop evidence required, not an admission ACK')
        samples={value.address:value for value in stopped.samples}
        if len(samples)!=len(stopped.samples) or set(samples)!=self.addresses:
            # Soft mode (user 2026-11-24): a motor whose driver never reports 'stopped' (yaw with an
            # uncalibrated encoder keeps correcting) must not block motion; the E-stop is the safety.
            soft_check.check('stop_evidence','every configured motor needs independent stopped evidence '
                             f'(have {sorted(samples)})')
        for address,value in samples.items():
            if (value.query_started_ns<=self.wire_completed.get(address,-1)
                    or not 0<=now_ns-value.query_started_ns<=hil_timing.limits().ns('stop_proof_valid_ms')
                    or value.reply_completed_ns>now_ns):
                soft_check.check('stop_evidence','stop evidence is stale/future or predates actual motion wire')
        old=self.lease
        if lease.token.coordinator_session in self.retired:raise ValueError('retired serial coordinator')
        if old is not None:
            if lease.token.coordinator_session==old.token.coordinator_session:
                if lease.token.backend_epoch<=old.token.backend_epoch:
                    # Soft mode: the SAME live session (identical token and bridge session) re-activates after
                    # the bridge held on a stop -- the bridge's retry (user 2026-11-24 'allow retry'). An older
                    # or foreign epoch is still refused.
                    if (soft_check.strict() or lease.token!=old.token
                            or lease.bridge_session!=old.bridge_session):
                        raise ValueError('fresh backend epoch required')
                    soft_check.check('epoch_reactivate','same session re-activated after a bridge hold')
            else:
                if len(self.retired)>=64:raise ValueError('serial coordinator retirement limit')
                self.retired.add(old.token.coordinator_session)
        self.lease=lease;self.inhibited=False
        self.latest_sequence=0;self.last_batch=None;self.dispatched.clear()

    def renew(self,lease,*,now_ns):
        self.poll(now_ns);self._valid_lease(lease,now_ns)
        old=self.lease
        if (self.inhibited or old is None or lease.token!=old.token
                or lease.bridge_session!=old.bridge_session or lease.revision<=old.revision
                or lease.issued_ns<old.issued_ns):
            raise ValueError('expired/foreign serial permission cannot be renewed')
        self.lease=lease

    def revoke(self,*,now_ns):
        self.poll(now_ns);self.inhibited=True  # Not a stop ACK or firmware-stop claim.

    def _check(self,batch,now_ns):
        self.poll(now_ns);lease=self.lease
        problems=[name for name,bad in (
            ('inhibited',self.inhibited),('no lease',lease is None),
            ('serial session',batch.serial_session!=self.serial_session),
            ('bridge session',lease is not None and batch.bridge_session!=lease.bridge_session),
            ('token',lease is not None and batch.token!=lease.token),
            ('not yet issued',now_ns<batch.issued_ns),
            ('expired',not now_ns<batch.expires_ns),
            ('outlives lease',lease is not None and batch.expires_ns>lease.expires_ns),
            ('addresses',{value.address for value in batch.writes}!=self.addresses),
            ('runtime',any(value.runtime_ns>self.max_firmware_runtime_ns for value in batch.writes))) if bad]
        if problems:
            raise ValueError('serial command scope/lease/timer invalid: '+', '.join(problems))

    def admit(self,batch,*,now_ns):
        self._check(batch,now_ns)
        if batch.sequence<=self.latest_sequence:raise ValueError('duplicate/backward serial batch')
        self.latest_sequence=batch.sequence;self.last_batch=batch
        return tuple(SerialDispatchTicket(batch,value) for value in batch.writes)

    def before_dispatch(self,ticket,*,now_ns):
        self._check(ticket.batch,now_ns)
        if self.in_flight is not None:raise ValueError('serial wire already in flight')
        batch,write=ticket.batch,ticket.write
        if (batch!=self.last_batch or write not in batch.writes
                or self.dispatched.get(write.address,0)>=batch.sequence):
            raise ValueError('obsolete/unadmitted/already-dispatched serial command')
        self.dispatched[write.address]=batch.sequence
        self.in_flight=ticket
        return write

    def record_wire_complete(self,ticket,*,completed_ns):
        # Preserve actual writes even if permission expired/revoked while the
        # bus was busy. This evidence can only make subsequent stops stricter.
        self._time(completed_ns)
        if ticket!=self.in_flight:raise ValueError('unrelated serial wire completion')
        self.wire_completed[ticket.write.address]=max(completed_ns,self.wire_completed.get(ticket.write.address,-1))
        self.in_flight=None

    def record_dispatch_failure(self,ticket,*,now_ns):
        self.poll(now_ns)
        if ticket!=self.in_flight:raise ValueError('unrelated serial dispatch failure')
        self.in_flight=None;self.uncertain_wire=True;self.inhibited=True

    def cleanup_allowed(self,address,function,payload):
        return (type(address) is int and address in self.addresses and type(function) is int
            and function==0xF7 and isinstance(payload,(tuple,list)) and not payload)
