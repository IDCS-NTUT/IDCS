"""Real-side asynchronous write receipt aggregation; no device/IPC/main.

This does not enable or construct a physical backend. Its caller must already
have separately authorized serial admission and a matching scoped batch.
"""
import hashlib

from common.serial_io.runtime_fence import SerialRuntimeOutcome,runtime_command_ids
from jetson.motion.backends import MotionSubmission,MotionApplication


class SerialMotionApplication:
    def __init__(self,command,batch,*,addresses):
        addresses=tuple(addresses)
        if (not addresses or len(addresses)>8 or len(set(addresses))!=len(addresses)
                or any(type(value) is not int or not 1<=value<=255 for value in addresses)
                or set(addresses)!={value.address for value in batch.writes}):
            raise ValueError('every configured motor must be in the serial application batch')
        if (command.token.backend!='real' or command.intent.mode!='live' or command.token!=batch.token
                or batch.issued_ns<command.intent.issued_monotonic_ns
                or batch.expires_ns>command.intent.valid_until_monotonic_ns):
            raise ValueError('serial application differs from intent scope/dispatch lease')
        self.batch=batch
        self.command_ids=runtime_command_ids(batch)
        self.submission=MotionSubmission(command.token,command.intent.sequence,
            hashlib.sha256(batch.model_dump_json().encode()).hexdigest())
        self.receipts={};self.fault=None;self.completed=False;self.dropped=False

    def observe(self,event,*,now_ns):
        if type(now_ns) is not int or now_ns<0:raise ValueError('actual local outcome receipt time required')
        if not isinstance(event,SerialRuntimeOutcome):raise ValueError('typed actual serial outcome required')
        batch=self.batch
        if (event.token!=batch.token or event.bridge_session!=batch.bridge_session
                or event.requested_serial_session!=batch.serial_session
                or event.batch_sequence!=batch.sequence):return None
        if event.event_monotonic_ns>now_ns:raise ValueError('serial outcome from future')
        if event.command_id!=self.command_ids.get(event.address):
            self.fault='serial command ID/address differs';return None
        previous=self.receipts.get(event.address)
        if previous is not None:
            if previous!=event:self.fault='contradictory serial terminal outcome'
            return None
        self.receipts[event.address]=event
        if (event.event=='cancelled' and event.wire_completed_ns is None
                and event.serial_session==batch.serial_session):
            # Cancelled in the queue (a stop/pause got there first) and never written: nothing moved, so the
            # batch is simply not applied, not a fault (rehearsal 2026-11-24, 1 in 8).
            self.dropped=True;return None
        if (event.event!='wire_sent' or event.serial_session!=batch.serial_session
                or event.wire_completed_ns is None or event.wire_completed_ns<batch.issued_ns):
            self.fault=('serial write not confirmed in current service session '
                f'(event {event.event}, session match {event.serial_session==batch.serial_session}, '
                f'wire {"none" if event.wire_completed_ns is None else "before issue" if event.wire_completed_ns<batch.issued_ns else "ok"})')
            return None
        if self.fault or self.completed or set(self.receipts)!=set(self.command_ids):return None
        self.completed=True
        return MotionApplication(self.submission,max(value.wire_completed_ns for value in self.receipts.values()))
