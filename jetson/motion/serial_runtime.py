"""Injected resident serial queue component; no main, bus open or public RPC.

Software tests inject a fake bus. The default-off resident HIL serial owner
composes it only with a separately scoped bench grant.
It cannot enable, home, calibrate, write parameters or manufacture permission.
"""
from common import hil_timing
from collections import deque
import time

from common.serial_io.runtime_fence import FirmwareStoppedSample,SerialStoppedEvidence,SerialEpochFence
from tools.serial_io_service import (SerialCommand,runtime_serial_commands,_process_command,
    _func_to_byte,_pop_next_command)




class ResidentSerialQueue:
    """All methods belong to the single serial-owner thread, never concurrent."""
    def __init__(self,bus,execution,*,addresses,max_firmware_runtime_ns,clock=time.monotonic_ns):
        self.bus,self.execution,self.clock=bus,execution,clock
        self.fence=SerialEpochFence(execution.service_epoch,addresses=addresses,
            max_firmware_runtime_ns=max_firmware_runtime_ns)
        self.queue=deque();self.stopped_samples={};self.f1_misses={};self.f1_last={}
        # Addresses with a stop in progress (interrupt_motion) whose F1 has not yet read 0x01, and the F7 re-sends
        # spent on each: a moving status after a stop re-sends F7 (bench 2026-11-30, see status_result).
        self.stop_pending=set();self.f7_resends={};self.f7_write_failed=set()

    @property
    def F7_RESEND_LIMIT(self):return hil_timing.tuning().f1_requeue_limit

    def status_result(self,cmd,reply,*,reply_valid,query_started_ns,reply_completed_ns,wire_completed_ns):
        function=_func_to_byte(cmd.func)
        if function==0xF1:
            self.f1_last[cmd.addr]=reply.hex() if reply_valid and isinstance(reply,(bytes,bytearray)) else 'invalid'
            actual=getattr(self.bus,'last_tx_complete_monotonic_ns',None)
            # Only 0x01 is stopped, in soft mode too. The soft-mode rule "any valid status counts as stopped"
            # (2026-11-24, for yaw's then-permanent 0x03; yaw reads 0x01 at rest since) took pitch B's 0x04 (full
            # speed) as a stop proof on 2026-11-30: request_stop skipped F7 and B ran on to its F5 limit target.
            moving=(reply_valid and isinstance(reply,(bytes,bytearray)) and len(reply)==1 and reply!=b'\x01')
            if moving:
                from common import soft_check
                soft_check.check('f1_moving',f'address {cmd.addr} F1 status 0x{reply.hex()}: not stopped'
                    +(' (a permanent 0x03 on yaw = encoder not calibrated, see runbook)' if reply==b'\x03' else ''))
                if cmd.addr in self.stop_pending:self._resend_f7(cmd.addr)
            if (reply_valid and reply==b'\x01' and type(actual) is int
                    and query_started_ns<=actual<=reply_completed_ns):
                self.stopped_samples[cmd.addr]=FirmwareStoppedSample(address=cmd.addr,
                    query_started_ns=query_started_ns,reply_completed_ns=reply_completed_ns,status=1)
                self.f1_misses.pop(cmd.addr,None);self.stop_pending.discard(cmd.addr);self.f7_resends.pop(cmd.addr,None)
            else:self.stopped_samples.pop(cmd.addr,None)
        elif function in (0xF5,0xF6,0xF7):self.stopped_samples.pop(cmd.addr,None)

    def _resend_f7(self,address):
        """A motor still moving after a stop gets F7 again (the first one may have been lost on the bus: F7 has no
        reply), ahead of the F1 re-read that tick() queues; bounded, then a warning."""
        sent=self.f7_resends.get(address,0)
        if sent>=self.F7_RESEND_LIMIT or address in self.f7_write_failed:
            from common import soft_check
            soft_check.check('stop_unconfirmed',f'address {address} still moving after {sent} F7 re-sends')
            return
        self.f7_resends[address]=sent+1
        self._queue_f7(address)

    def _queue_f7(self,address):
        command=SerialCommand(cmd_id=f'resident-stop:{address}:{self.clock()}',func='F7',addr=address,
            payload=(),expect_reply=False,expected_len=None,priority='critical',target='gimbal',timeout_ms=None,retry=0)
        self.execution.admit(command);self.queue.append(command)

    def activate(self,lease):
        now=self.clock();self.fence.revoke(now_ns=now)
        evidence=SerialStoppedEvidence(serial_session=self.fence.serial_session,
            samples=tuple(self.stopped_samples.values()))
        self.fence.activate(lease,stopped=evidence,now_ns=now)
        self.stop_pending=set();self.f7_resends={};self.f7_write_failed=set()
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
        # Motion goes ahead of queued status/feedback reads (emergency stops are still picked first by
        # _pop_next_command): FIFO left a batch ~21 ms behind a feedback round and its completion arrived
        # after the intent's validity (rehearsal 2026-11-23).
        for command in reversed(commands):self.execution.admit(command);retained.appendleft(command)
        self.queue=retained

    @property
    def F1_REQUEUE_LIMIT(self):return hil_timing.tuning().f1_requeue_limit

    def query_stopped(self):
        self.f1_misses.clear()
        for address in sorted(self.fence.addresses):self._queue_f1(address)

    def _queue_f1(self,address):
        # One attempt per bus step, at most STOP_STATUS_BUDGET_MS; misses are re-queued (status_result).
        command=SerialCommand(cmd_id=f'resident-status:{address}:{self.clock()}',func='F1',addr=address,
            payload=(),expect_reply=True,expected_len=1,priority='normal',target='gimbal',timeout_ms=None,retry=0)
        self.execution.admit(command);self.queue.append(command)

    def standing_proof_ns(self,max_age_ns=None):
        if max_age_ns is None:max_age_ns=hil_timing.limits().ns('stop_proof_valid_ms')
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

    def interrupt_motion(self,f7=True):
        """Cancel the admitted batch before ordinary panel authority changes.

        A live grant/lease may remain, but no old dispatch ticket survives.
        The serial owner separately blocks new motion until confirmed stop.
        """
        self.fence.last_batch=None
        while self.queue:self.execution.terminal(self.queue.popleft(),'cancelled',reason='resident authority revoked')
        self.stopped_samples.clear()
        # Every address must read 0x01 before the stop counts; a moving F1 meanwhile re-sends F7 (also after a
        # hold-only pause without F7: a moving motor there escalates to F7).
        self.stop_pending=set(self.fence.addresses);self.f7_resends={};self.f7_write_failed=set()
        for address in (sorted(self.fence.addresses) if f7 else ()):self._queue_f7(address)
        self.query_stopped()

    def _tick_frame(self,command):
        """Soft mode: the batch's F5 writes (up to 5 motors) leave as ONE 0xFC multi-command frame (manual 12.3):
        one transaction instead of one per motor, and every motor starts its move together (A/B pitch sync, bench
        2026-11-22). Admission, receipts and fence bookkeeping run per command exactly as before."""
        group=[command]
        while (self.queue and len(group)<5 and self.queue[0].func=='F5'
               and getattr(self.queue[0],'runtime_ticket',None) is not None):
            group.append(self.queue.popleft())
        proxy=_FrameBus(self.bus)
        try:
            for item in group:
                _process_command(proxy,item,None,execution=self.execution,runtime_fence=self.fence,
                    on_wire_result=self.status_result)
            proxy.flush()
        except Exception:
            self.fence.revoke(now_ns=self.clock())
            raise
        return True

    def tick(self):
        self.fence.poll(self.clock())
        if not self.queue:return False
        command=_pop_next_command(self.queue)
        if (command.func=='F5' and getattr(command,'runtime_ticket',None) is not None
                and hasattr(self.bus,'send_multi_command_frame')):
            from common import soft_check
            if not soft_check.strict() and hil_timing.tuning().motion_multi_frame:return self._tick_frame(command)
        try:
            # Stop-status reads (F1) get their own budget: 50 ms per attempt plus one retry. The default
            # 20 ms budget split over two attempts left 10 ms, and yaw stays silent briefly after an F7
            # (bench 2026-11-23). F1 only runs while stopping or proving a stop, never between motion writes.
            extra=dict(max_non_emergency_block_ms=hil_timing.tuning().f1_attempt_ms) if command.func=='F1' else {}
            before=self.stopped_samples.get(command.addr)
            execution=_F7Watch(self.execution,self.f7_write_failed,command.addr) if command.func=='F7' else self.execution
            _process_command(self.bus,command,None,execution=execution,runtime_fence=self.fence,
                on_wire_result=self.status_result,**extra)
            after=self.stopped_samples.get(command.addr)
            if (command.func=='F1' and (after is None or after is before)
                    and self.f1_misses.get(command.addr,0)<self.F1_REQUEUE_LIMIT):
                # A missed F1 (timeout or invalid) goes to the back of the queue instead of retrying inside this
                # bus step: the owner answers RPCs between attempts and other addresses are read meanwhile (yaw
                # ignores frames briefly after F7; in-step retries blocked status 73 ms, rehearsal 2026-11-23).
                self.f1_misses[command.addr]=self.f1_misses.get(command.addr,0)+1
                self._queue_f1(command.addr)
        except Exception:
            self.fence.revoke(now_ns=self.clock())
            raise
        return True


class _F7Watch:
    """Execution publisher proxy for one F7: the service swallows a failed write and only reports it as a terminal
    'write_failed'/'wire_uncertain'. Such an F7 is a serial fault (latched by the owner), not a frame lost on the
    line, so status_result must not re-send it."""
    FAILED=('write_failed','wire_uncertain')

    def __init__(self,execution,failed,address):self._execution,self._failed,self._address=execution,failed,address

    def terminal(self,command,event,*args,**kwargs):
        if event in self.FAILED:self._failed.add(self._address)
        return self._execution.terminal(command,event,*args,**kwargs)

    def __getattr__(self,name):return getattr(self._execution,name)


class _FrameBus:
    """Collects reply-less send_command() calls of one batch and sends them as a single 0xFC frame on flush()."""

    def __init__(self, bus):
        self.bus = bus
        self.commands = []
        self._serial = bus._serial
        self.last_tx_monotonic_ns = None
        self.last_tx_complete_monotonic_ns = None

    def send_command(self, addr, func, data=None, *, response_expected=True, expected_response_len=None, retries=None):
        if response_expected:
            raise ValueError('multi-command frames carry no replies')
        self.commands.append((int(addr), int(func), tuple(data or ())))
        self.last_tx_monotonic_ns = self.last_tx_complete_monotonic_ns = time.monotonic_ns()
        return b''

    def flush(self):
        if self.commands:
            self.bus.send_multi_command_frame(self.commands)
            self.commands = []
