"""Injected resident serial queue component; no main, bus open or public RPC.

Software tests inject a fake bus. The default-off resident HIL serial owner
composes it only with a separately scoped bench grant.
It cannot enable, home, calibrate, write parameters or manufacture permission.
"""
from collections import deque
import time

from common.serial_io.runtime_fence import FirmwareStoppedSample,SerialStoppedEvidence,SerialEpochFence
from tools.serial_io_service import (SerialCommand,runtime_serial_commands,_process_command,
    _func_to_byte,_pop_next_command)


STOP_STATUS_BUDGET_MS=120.0


class ResidentSerialQueue:
    """All methods belong to the single serial-owner thread, never concurrent."""
    def __init__(self,bus,execution,*,addresses,max_firmware_runtime_ns,clock=time.monotonic_ns):
        self.bus,self.execution,self.clock=bus,execution,clock
        self.fence=SerialEpochFence(execution.service_epoch,addresses=addresses,
            max_firmware_runtime_ns=max_firmware_runtime_ns)
        self.queue=deque();self.stopped_samples={}

    def status_result(self,cmd,reply,*,reply_valid,query_started_ns,reply_completed_ns,wire_completed_ns):
        function=_func_to_byte(cmd.func)
        if function==0xF1:
            actual=getattr(self.bus,'last_tx_complete_monotonic_ns',None)
            if (reply_valid and reply==b'\x01' and type(actual) is int
                    and query_started_ns<=actual<=reply_completed_ns):
                self.stopped_samples[cmd.addr]=FirmwareStoppedSample(address=cmd.addr,
                    query_started_ns=query_started_ns,reply_completed_ns=reply_completed_ns,status=1)
            else:self.stopped_samples.pop(cmd.addr,None)
        elif function in (0xF5,0xF6,0xF7):self.stopped_samples.pop(cmd.addr,None)

    def activate(self,lease):
        now=self.clock();self.fence.revoke(now_ns=now)
        evidence=SerialStoppedEvidence(serial_session=self.fence.serial_session,
            samples=tuple(self.stopped_samples.values()))
        self.fence.activate(lease,stopped=evidence,now_ns=now)
        # Every old pending command gets a terminal receipt, never a silent
        # drop or a replay under the freshly bound motion generation.
        while self.queue:self.execution.terminal(self.queue.popleft(),'cancelled',reason='resident epoch changed')

    def renew(self,lease):self.fence.renew(lease,now_ns=self.clock())

    def motion(self,batch,*,expect_reply):
        commands=runtime_serial_commands(self.fence,batch,now_ns=self.clock(),expect_reply=expect_reply)
        # Latest-wins admission: only obsolete scoped motion is replaced.
        # Critical stop/query work is not displaced by a new tracking command.
        retained=deque()
        while self.queue:
            old=self.queue.popleft()
            if old.runtime_ticket is not None:self.execution.terminal(old,'superseded',reason='new resident batch')
            else:retained.append(old)
        self.queue=retained
        for command in commands:self.execution.admit(command);self.queue.append(command)

    def query_stopped(self):
        for address in sorted(self.fence.addresses):
            # One retry: a status read is harmless to repeat, and a missed reply must not void the stop proof.
            command=SerialCommand(cmd_id=f'resident-status:{address}:{self.clock()}',func='F1',addr=address,
                payload=(),expect_reply=True,expected_len=1,priority='normal',target='gimbal',timeout_ms=None,retry=1)
            self.execution.admit(command);self.queue.append(command)

    def standing_proof_ns(self,max_age_ns=200_000_000):
        """Earliest F1 query start of a complete, fresh stop proof taken after every motion write on each
        address (motion writes drop the samples; wire completion is recorded for motion only), else None."""
        now=self.clock();samples=self.stopped_samples;fence=self.fence
        if (set(samples)!=set(fence.addresses) or fence.in_flight is not None or fence.uncertain_wire
                or any(not (v.query_started_ns>fence.wire_completed.get(a,-1) and 0<=now-v.query_started_ns<=max_age_ns)
                       for a,v in samples.items())):
            return None
        return min(v.query_started_ns for v in samples.values())

    def request_stop(self):
        proof_ns=self.standing_proof_ns()
        self.fence.revoke(now_ns=self.clock())
        if proof_ns is not None:
            # Already proven stopped with no motion since: withdraw authority and cancel everything queued,
            # without a new F7. Its post-F7 silence (yaw) blocked the line ~150 ms, stale pose latched the
            # controller fault right after HIL READY (rehearsal 2026-11-23).
            self.fence.last_batch=None
            while self.queue:self.execution.terminal(self.queue.popleft(),'cancelled',reason='resident authority revoked')
            return dict(authority_revoked=True,stopped=True,proof_ns=proof_ns)
        self.interrupt_motion()
        return dict(authority_revoked=True,stopped=False)  # Enqueue is NOT physical stop proof.

    def interrupt_motion(self):
        """Cancel the admitted batch before ordinary panel authority changes.

        A live grant/lease may remain, but no old dispatch ticket survives.
        The serial owner separately blocks new motion until confirmed stop.
        """
        self.fence.last_batch=None
        while self.queue:self.execution.terminal(self.queue.popleft(),'cancelled',reason='resident authority revoked')
        self.stopped_samples.clear()
        for address in sorted(self.fence.addresses):
            command=SerialCommand(cmd_id=f'resident-stop:{address}:{self.clock()}',func='F7',addr=address,
                payload=(),expect_reply=False,expected_len=None,priority='critical',target='gimbal',timeout_ms=None,retry=0)
            self.execution.admit(command);self.queue.append(command)
        self.query_stopped()

    def tick(self):
        self.fence.poll(self.clock())
        if not self.queue:return False
        command=_pop_next_command(self.queue)
        try:
            # Stop-status reads (F1) get their own budget: 50 ms per attempt plus one retry. The default
            # 20 ms budget split over two attempts left 10 ms, and yaw stays silent briefly after an F7
            # (bench 2026-11-23). F1 only runs while stopping or proving a stop, never between motion writes.
            extra=dict(max_non_emergency_block_ms=STOP_STATUS_BUDGET_MS) if command.func=='F1' else {}
            _process_command(self.bus,command,None,execution=self.execution,runtime_fence=self.fence,
                on_wire_result=self.status_result,**extra)
        except Exception:
            self.fence.revoke(now_ns=self.clock())
            raise
        return True
