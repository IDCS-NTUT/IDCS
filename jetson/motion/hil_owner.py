"""Default-off resident motion owner with latched physical fault recovery (R1)."""
import os
import uuid

_DIAG=bool(os.environ.get('IDCS_BRIDGE_SLOW_LOOP_MS'))  # bench diagnostics only

from common.resident_hil import HilPanelSample
from jetson.motion.hil_backend import RealMotionBackend
from jetson.motion.runtime import SoftwareMotionOwner
from jetson.motion.bridge import ApplyReceipt


class HilMotionOwner(SoftwareMotionOwner):
    def __init__(self,*,serial,grant_reader,boot_id,clock,simulated,session=None,imu=None):
        super().__init__(simulated)
        self.real_capable=True
        self.serial=serial;self.grant_reader=grant_reader;self.boot_id=boot_id;self.clock=clock
        self.session=session or uuid.uuid4().hex
        self.panel=None;self.panel_sequence=-1;self.grant=None;self.revoked=set()
        self.hil_state='software';self.hil_reason=None;self.deliberate=False
        self.prepared_backend=None
        self.bootstrap_checked=False
        self.bootstrap_probe_done=False
        self.paused=False
        self.imu=imu  # optional ImuSampler for coupling-slip warnings
        self.panel_drain=None  # runtime callback: read queued panel samples right before a freshness check
        self.last_slip_warnings=[]

    def _grant(self,token=None,source=None,serial_session=None):
        grant=self.grant_reader()
        if serial_session is None:serial_session=self.serial.status()['serial_session']
        grant.check(boot_id=self.boot_id,coordinator_session=grant.coordinator_session,
            bridge_session=self.session,serial_session=serial_session,
            now_ns=self.clock(),token=token,source=source)
        if grant.grant_id in self.revoked:raise ValueError('grant revoked; new bench authorization required')
        if (self.grant is not None and self.bridge.backend.kind=='real' and grant!=self.grant
                and self.hil_state not in ('disabled','software')):
            raise ValueError('active bench grant changed')
        return grant

    def _latest_panel(self):
        """Judge freshness on what has arrived, not on what was read before a blocking call (serial RPCs
        can wait tens of ms; rehearsal 2026-11-23: newest sample 111 ms old at the check)."""
        if self.panel_drain is not None:self.panel_drain()
        return self.clock()

    def _await_feedback(self,grant,polls=50,interval_s=.01):
        """Prepared means commit-ready: the serial owner establishes per-axis feedback only after the stop
        proof, and the commit requires it fresh. Rehearsal 2026-11-23: the commit arrived ~20-40 ms before
        it existed. Wait (bounded, ~0.5 s) for every grant axis instead of racing; refuse if it never comes."""
        import time as _time
        limit=grant.envelope.feedback_max_age_ns
        for _ in range(polls):
            feedback=self.serial.status().get('feedback') or {};now_ns=self.clock()
            if all(isinstance(feedback.get(str(a.address)),(list,tuple)) and len(feedback[str(a.address)])==3
                   and type(feedback[str(a.address)][0]) is int and 0<=now_ns-feedback[str(a.address)][0]<=limit
                   for a in grant.envelope.axes):
                return
            _time.sleep(interval_s)
        raise ValueError('motor feedback not established after the stop proof')

    def on_panels(self,samples,*,now_ns):
        """A drained batch in arrival order: every sample's content (E-stop, readable switches) and switch
        edges count; freshness is judged on the newest, since older ones are superseded, not stale."""
        for i,sample in enumerate(samples):
            self.on_panel(sample,now_ns=now_ns,newest=i==len(samples)-1)

    def on_panel(self,sample,*,now_ns,newest=True):
        if not isinstance(sample,HilPanelSample):raise ValueError('typed physical panel sample required')
        if (sample.sequence<=self.panel_sequence or sample.received_ns>now_ns
                or self.grant is not None and sample.panel_session!=self.grant.panel_session):
            if self.bridge.backend.kind=='real':self.revoke('panel replay/identity fault',now_ns)
            return False
        old=self.panel
        self.panel=sample;self.panel_sequence=sample.sequence
        if self.bridge.backend.kind=='real':
            if not (sample.safe(now_ns) if newest else sample.content_safe()):
                self.revoke('E-stop or unreadable/foreign panel' if not sample.content_safe()
                    else f'panel stale on arrival ({(now_ns-sample.received_ns)/1e6:.0f} ms)',now_ns)
            elif old is not None:
                authority_changed=(sample.manual!=old.manual or old.auto
                    and (not sample.auto_valid or not sample.auto))
                if authority_changed and not self.bridge.gate.stopped:
                    try:
                        self.bridge.activity.clear();self.bridge.pending_application=None
                        self.bridge.backend.pause();self.bridge.gate.mark_stopped();self.paused=True
                        self.deliberate=False;self.hil_state='ready'
                    except (OSError,ValueError,RuntimeError,TimeoutError):self.revoke('panel stop unconfirmed',now_ns)
                if (sample.auto_valid and sample.auto
                        and ((sample.manual and not old.manual)
                             or (old.auto_valid and not old.auto
                                 and (sample.manual or old.handback(now_ns))))):self.deliberate=True
        return True

    def revoke(self,reason,now_ns):
        # Admission is withdrawn before a possibly slow stop request.
        self.inhibited=True;self.permit_allowed=False;self.permit_until_ns=None;self.deliberate=False
        self.prepared=None;self.prepared_backend=None
        self.bridge.activity.clear();self.bridge.pending_application=None
        self.hil_reason=reason
        if self.grant is not None:self.revoked.add(self.grant.grant_id)
        try:self.serial.revoke(reason)
        except (OSError,ValueError,RuntimeError,TimeoutError):pass
        try:
            if not self.bootstrap_checked and not self.serial.status().get('stopped'):
                raise RuntimeError('physical stop unknown after restart')
            now_ns=self.clock()
            self.bridge.stop(now_ns)
            self.bridge.real_permit_until_ns=None
            self.hil_state='fault' if 'stall' in reason.lower() else 'disabled'
            if self.hil_state=='fault':self.bridge.fault=reason
        except (ValueError,RuntimeError,TimeoutError,OSError):
            self.hil_state='fault';self.bridge.fault='STOP UNCONFIRMED: '+reason
        return self.hil_state=='disabled'

    def poll(self,now_ns,reuse_status=False):
        if self.bridge.backend.kind!='real':
            if not self.bootstrap_checked:
                if self.bootstrap_probe_done:return
                self.bootstrap_probe_done=True
                try:
                    status=self.serial.status()
                    if not status.get('stopped'):
                        raise ValueError('serial survived bridge restart without stop proof')
                    # Status alone cannot authorize software recovery.
                    self.inhibited=True;self.hil_state='fault'
                    self.bridge.fault='restart needs explicit stopped recovery';return
                except (OSError,ValueError,RuntimeError,TimeoutError):
                    self.inhibited=True;self.hil_state='fault'
                    self.bridge.fault='STOP UNCONFIRMED at owner restart';return
            return super().poll(now_ns)
        if self.hil_state in ('disabled','fault'):return
        try:
            # One serial status RPC per loop: the grant check reuses the status just refreshed (each RPC
            # waits for the serial owner's current bus transaction; two per loop slowed the bridge so a
            # 100 ms coordinator permit arrived stale, rehearsal 2026-11-23).
            self.bridge.backend.refresh(reuse=reuse_status)
            self._grant(self.bridge.token,serial_session=self.bridge.backend.status_cache['serial_session'])
            now_ns=self._latest_panel()
            if self.hil_state in ('disabled','fault'):return  # a drained sample may have revoked
            if self.panel is None or not self.panel.safe(now_ns):
                age='none' if self.panel is None else f'{(now_ns-self.panel.received_ns)/1e6:.0f} ms'
                raise ValueError(f'panel link/E-stop freshness lost (newest sample age {age})')
            if self.permit_until_ns is not None and now_ns>=self.permit_until_ns:raise ValueError('coordinator permit expired')
            evidence=self.bridge.backend.completion(now_ns)
            if evidence is not None:
                receipt=self.bridge.confirm_application(evidence,now_ns=now_ns)
                if not receipt.applied:raise ValueError(receipt.reason)
                self.hil_state='ready' if self.bridge.gate.stopped else 'active'
            self.bridge.backend.sample(now_ns)
            if self.bridge.gate.watchdog_stop_required(now_ns=now_ns):raise ValueError('controller intent watchdog expired')
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:self.revoke(str(exc),now_ns)

    def apply(self,command,*,now_ns):
        receipt=self._apply(command,now_ns=now_ns)
        if _DIAG and not (receipt.accepted and 'queued' in str(receipt.reason)):
            print(f'[motion] intent seq {command.intent.sequence} {command.intent.reason}: '
                  f'{"accepted" if receipt.accepted else "REJECTED"} {receipt.reason} (hil {self.hil_state}, '
                  f'inhibited {self.inhibited}, paused {self.paused}, pending {self.bridge.pending_application is not None})',
                  flush=True)
        return receipt

    def _apply(self,command,*,now_ns):
        self.poll(now_ns,reuse_status=True)
        now_ns=self.clock()
        if self.bridge.backend.kind!='real':return super().apply(command,now_ns=now_ns)
        if self.hil_state not in ('ready','active') or self.inhibited:
            return ApplyReceipt(False,'HIL disabled/faulted')
        now_ns=self._latest_panel()
        if self.hil_state not in ('ready','active') or self.inhibited:
            return ApplyReceipt(False,'HIL disabled/faulted')
        intent=command.intent;sample=self.panel
        if sample is None or not sample.safe(now_ns):
            self.revoke('panel safety lost',now_ns);return ApplyReceipt(False,self.hil_reason)
        motion=bool(intent.yaw_rate_rad_s or intent.pitch_rate_rad_s)
        if intent.reason=='hil_source_fault':
            self.revoke('controller/source/clock fault',now_ns);return ApplyReceipt(False,self.hil_reason)
        allowed=(self.deliberate and sample.auto_valid and sample.auto
            and (sample.manual if intent.reason=='manual' else not sample.manual))
        if motion and not allowed:
            # FIRE CTRL gates every movement, including manual. Readability
            # is never inferred from a lamp; GPIO16 cannot authorize movement.
            if not self.bridge.gate.stopped:
                self.revoke('panel motion permission withdrawn',now_ns)
            return ApplyReceipt(False,'physical panel edge/permission required')
        if self.paused:
            if not motion:return ApplyReceipt(True,'panel paused; confirmed stopped')
            try:self.bridge.backend.resume();self.paused=False
            except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
                self.revoke(str(exc),now_ns);return ApplyReceipt(False,str(exc))
        try:
            receipt=self.bridge.apply(command,now_ns=now_ns)
            if not receipt.accepted:self.revoke(receipt.reason,now_ns)
            return receipt
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
            self.revoke(str(exc),now_ns);return ApplyReceipt(False,str(exc))

    def handle(self,command,*,now_ns):
        self.poll(now_ns)
        now_ns=self.clock()
        phase=command.phase
        if phase=='status':return self._status(super().handle(command,now_ns=now_ns))
        if phase in ('stop','abort') and self.bridge.backend.kind=='real':
            # Transaction quiesce retains the grant; explicit revoke/fault calls
            # revoke() instead. A following commit still needs all new receipts.
            self.inhibited=True;self.permit_allowed=False;self.permit_until_ns=None;self.deliberate=False
            try:self.bridge.stop(now_ns)
            except (OSError,ValueError,RuntimeError,TimeoutError):
                self.revoke('stop unconfirmed',now_ns);raise
            self.hil_state='disabled'
            if phase=='abort':self.revoke('transition aborted',now_ns)
            return self._status(dict(ok=True,owner='bridge',pid=__import__('os').getpid(),phase=phase,
                request_id=command.request_id,token=self.bridge.token.model_dump(),stopped=True,
                inhibited=True,fault=self.bridge.fault))
        real=command.token is not None and command.token.backend=='real'
        if phase=='prepare':
            if real:
                grant=self._grant(command.token,command.selection.source)
                now_ns=self._latest_panel()
                if self.panel is None or self.panel.panel_session!=grant.panel_session or not self.panel.handback(now_ns):
                    raise ValueError('fresh physical OFF/centred panel handback required')
                if self.bridge.backend.kind=='real':
                    self.inhibited=True;self.permit_allowed=False;self.deliberate=False;self.paused=False
                    self.bridge.stop(now_ns);self.hil_state='disabled'
                # A compatible fresh grant can follow a long software pause.
                # Refresh stop proof under the old fenced session first; an
                # unopened serial owner still cannot claim a physical stop.
                status=self.serial.status()
                if status.get('opened') and not self.serial.stop().get('stopped'):
                    raise ValueError('new HIL session stop unconfirmed')
                self.serial.authorize(grant.grant_id)
                proof=self.serial.stop()
                if not proof.get('stopped') or proof.get('uncertain'):
                    raise ValueError('unknown real stop requires bench recovery')
                self._await_feedback(grant)
                self.bootstrap_checked=True;self.bridge.fault=None;self.hil_state='disabled'
                self.grant=grant
                self.prepared_backend=RealMotionBackend(self.serial,grant,bridge_session=self.session,clock=self.clock,imu=self.imu)
            elif self.bridge.backend.kind=='real' or not self.bootstrap_checked:
                # Explicit software resume must prove stop again, never clear
                # uncertainty just because a new source was requested.
                proof=self.serial.stop()
                if (not proof.get('stopped') or self.grant is not None
                        and proof.get('serial_session')!=self.grant.serial_session):
                    raise ValueError('software resume: STOP UNCONFIRMED')
                if self.bridge.fault:
                    if self.serial.status().get('uncertain'):raise ValueError('uncertain wire requires bench recovery')
                    # Explicit software recovery only, after independently
                    # confirmed stop. A status/permit cannot reach this reset.
                    self.bridge.fault=None
                self.bootstrap_checked=True;self.hil_state='disabled'
            reply=super().handle(command,now_ns=now_ns)
            return self._status(reply)
        if phase=='commit' and real:
            if (self.prepared is None or self.prepared.request_id!=command.request_id
                    or self.prepared.token!=command.token or self.prepared_backend is None):
                raise ValueError('matching HIL preparation required')
            grant=self._grant(command.token,self.prepared.selection.source)
            self.prepared_backend.refresh()
            now_ns=self._latest_panel()
            if not self.panel.handback(now_ns):raise ValueError('panel changed during preparation')
            self.bridge.switch(command.token,self.prepared_backend,now_ns=now_ns,
                real_permit_until_ns=min(now_ns+100_000_000,grant.expires_ns))
            # Binding measured pose is not motion permission. First serial
            # admission follows every source/controller application receipt.
            self.bridge.real_permit_until_ns=None
            self.prepared=None;self.prepared_backend=None
            self.last_request=command.request_id;self.inhibited=True;self.permit_allowed=True
            self.paused=False
            self.permit_until_ns=None;self.last_permit_ns=-1;self.deliberate=False;self.hil_state='ready'
            return self._status(dict(ok=True,owner='bridge',pid=__import__('os').getpid(),phase=phase,
                request_id=command.request_id,token=self.bridge.token.model_dump(),stopped=True,
                inhibited=True,fault=None,prepared=None))
        if phase=='permit' and real:
            self._grant(command.token)
            if not self.permit_allowed or self.hil_state not in ('ready','active'):
                raise ValueError('revoked HIL cannot be rearmed by a permit')
            if (command.token!=self.bridge.token or not command.issued_ns<=now_ns<command.expires_ns
                    or command.issued_ns<=self.last_permit_ns):
                raise ValueError('stale, uncommitted or replayed HIL permit')
            self.bridge.backend.renew(now_ns,command.expires_ns)
            self.bridge.real_permit_until_ns=command.expires_ns
        reply=super().handle(command,now_ns=now_ns)
        if phase=='commit' and not real:
            self.hil_state='software';self.grant=None;self.hil_reason=None;self.deliberate=False;self.paused=False
        return self._status(reply)

    def _status(self,reply):
        backend=self.bridge.backend
        if getattr(backend,'kind',None)=='real':  # keep the session's warnings visible after it ends
            self.last_slip_warnings=list(getattr(backend,'slip_warnings',[]))
        return dict(reply,real_capable=True,bridge_session=self.session,boot_id=self.boot_id,
            slip_warnings=self.last_slip_warnings,
            # Read-only: the panel process's session, so a bench grant can be bound to it (tools/hil_grant_draft.py).
            panel_session=None if self.panel is None else self.panel.panel_session,
            imu_error=None if self.imu is None else self.imu.error,
            hil_state=self.hil_state,hil_reason=self.hil_reason,deliberate=self.deliberate,
            actual_backend=self.bridge.backend.kind,stopped=self.bridge.gate.stopped and self.hil_state!='fault')
