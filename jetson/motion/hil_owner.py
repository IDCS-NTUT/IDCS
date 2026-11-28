"""Default-off resident motion owner with latched physical fault recovery (R1)."""
from common import hil_timing, soft_check
import os
import uuid

_DIAG=bool(os.environ.get('IDCS_BRIDGE_SLOW_LOOP_MS'))  # bench diagnostics only
_PROFILE=bool(os.environ.get('IDCS_BRIDGE_PROFILE'));_PROFILE_STATS=[];_PROFILE_HANDLE=[]  # bench profiling only

from common.resident_hil import HilPanelSample
from jetson.motion.hil_backend import RealMotionBackend
from jetson.motion.runtime import SoftwareMotionOwner
from jetson.motion.bridge import ApplyReceipt,CONFIRMED_LATE


REPEAT_REVOKE_NS=1_000_000_000  # a repeated revoke re-contacts the serial owner at most this often


class HilMotionOwner(SoftwareMotionOwner):
    def __init__(self,*,serial,grant_reader,boot_id,clock,simulated,session=None,imu=None,status_poller=None):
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
        self.status_poller=status_poller
        self.panel_drain=None  # runtime callback: read queued panel samples right before a freshness check
        self.last_slip_warnings=[]
        self.serial_revoke_ns=None  # when the last revoke reached for the serial owner (repeat throttle)

    def _grant(self,token=None,source=None,serial_session=None):
        grant=self.grant_reader()
        if serial_session is None and self.status_poller is not None:
            # The serial session is fixed for the serial owner's lifetime: the poller's copy (<=30 ms) serves.
            latest=self.status_poller.latest(hil_timing.tuning().ns('poller_max_age_ms'))
            if latest is not None:serial_session=latest.get('serial_session')
        if serial_session is None:serial_session=self.serial.status()['serial_session']
        grant.check(boot_id=self.boot_id,coordinator_session=grant.coordinator_session,
            bridge_session=self.session,serial_session=serial_session,
            now_ns=self.clock(),token=token,source=source)
        if grant.grant_id in self.revoked:raise ValueError('grant revoked; new bench authorization required')
        from common.resident_hil import check_grant_timing;check_grant_timing(grant)
        # Soft mode: a re-issued panel-test grant (a serial/bridge restart changed a session) is accepted unless
        # the axes are moving (bench 2026-11-24: after a serial restart every enable failed this check).
        busy=('disabled','software') if soft_check.strict() else ('disabled','software','fault','ready')
        if (self.grant is not None and self.bridge.backend.kind=='real' and grant!=self.grant
                and self.hil_state not in busy):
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
                # Soft mode (user, event 2026-11-27): MANUAL <-> automatic with FIRE CTRL ON and readable before and
                # after keeps the arming and sends no stop: the last command runs until the new mode's first command
                # (the intent watchdog still stops the motors if none follows). FIRE CTRL off/unreadable, E-stop and
                # the link behave as before.
                manual_switch=(not soft_check.strict() and sample.manual!=old.manual
                               and old.auto and old.auto_valid and sample.auto and sample.auto_valid)
                authority_changed=((sample.manual!=old.manual and not manual_switch) or old.auto
                    and (not sample.auto_valid or not sample.auto))
                # Soft mode (bench 2026-11-25): FIRE CTRL that only became UNREADABLE (its lamp went dark) while ON, MANUAL
                # unchanged, holds the motors but keeps the arming: nobody can have disarmed without it then reading OFF
                # (checked below), and OFF->ON inside the gap is an arming gesture anyway. Reading OFF disarms.
                unreadable_only=(not soft_check.strict() and old.auto and old.auto_valid and not sample.auto_valid
                                 and sample.manual==old.manual)
                if getattr(self,'unreadable_hold',False) and sample.auto_valid:
                    self.unreadable_hold=False
                    if not sample.auto:self.deliberate=False
                if authority_changed and not self.bridge.gate.stopped:
                    try:
                        self.bridge.activity.clear();self.bridge.pending_application=None
                        self.bridge.backend.pause();self.bridge.gate.mark_stopped();self.paused=True
                        if unreadable_only and self.deliberate:self.unreadable_hold=True
                        else:self.deliberate=False
                        self.hil_state='ready'
                    except (OSError,ValueError,RuntimeError,TimeoutError):self.revoke('panel stop unconfirmed',now_ns)
                if (sample.auto_valid and sample.auto
                        and ((sample.manual and not old.manual)
                             or (old.auto_valid and not old.auto
                                 and (sample.manual or old.handback(now_ns))))):self.deliberate=True
        return True

    def revoke(self,reason,now_ns):
        # Admission is withdrawn before a possibly slow stop request.
        repeat=(self.inhibited and self.hil_state in ('disabled','fault') and self.serial_revoke_ns is not None
                and 0<=self.clock()-self.serial_revoke_ns<REPEAT_REVOKE_NS)
        self.inhibited=True;self.permit_allowed=False;self.permit_until_ns=None;self.deliberate=False
        # Soft mode keeps a pending preparation: a stale fault arriving between prepare and commit cleared it and
        # the commit failed 'matching HIL preparation required' (bench 2026-11-24, after a serial restart). The
        # commit re-checks the panel (E-stop) before anything moves.
        if soft_check.strict():self.prepared=None;self.prepared_backend=None
        self.bridge.activity.clear();self.bridge.pending_application=None
        if repeat:
            # Already revoked and the serial owner already asked: every further fault event re-sent the revoke
            # (750 ms timeout each when the serial owner is gone) and stalled this loop 1.5 s at a time, so the
            # bridge stopped answering and the session restart could not run (rehearsal 2026-11-24). Admission
            # stays withdrawn; the serial owner stops on its own when its permit lapses; retried after 1 s.
            return self.hil_state=='disabled'
        self.serial_revoke_ns=self.clock()
        self.hil_reason=reason
        # Soft mode (user 2026-11-24): a stop does not burn the grant; the operator re-enables from the menu.
        if self.grant is not None and soft_check.strict():self.revoked.add(self.grant.grant_id)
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

    def poll(self,now_ns,reuse_status=False,check_watchdog=True):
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
            collect=getattr(self.serial,'collect_async',None)
            if collect is not None:collect()  # replies to non-blocking motion sends; a refusal raises here
            self.bridge.backend.refresh(reuse=reuse_status)
            lost=getattr(self.bridge.backend,'stage_lost',None)
            if lost:
                # The yaw stage stopped following the motor (loose coupling/blocked stage, bench 2026-11-25): with the
                # CAMERA closing the loop the controller would keep winding the motor (28 deg .. 2.1 rad). Stop; one
                # Enable retries. SIM HIL renders from the motor encoder, so it cannot run away: warning only there.
                self.bridge.backend.stage_lost=None
                if getattr(self,'active_source',None)=='camera':
                    raise ValueError('yaw stage not following the motor -- motors stopped; check the coupling ('+lost+')')
                soft_check.check('stage_not_following','yaw stage not following the motor (SIM HIL: warning only): '+lost)
            self._grant(self.bridge.token,serial_session=self.bridge.backend.status_cache['serial_session'])
            now_ns=self._latest_panel()
            if self.hil_state in ('disabled','fault'):return  # a drained sample may have revoked
            if self.panel is None or not self.panel.safe(now_ns):
                age='none' if self.panel is None else f'{(now_ns-self.panel.received_ns)/1e6:.0f} ms'
                if self.panel is not None and not self.panel.content_safe():
                    self.link_only_revoke=False
                    raise ValueError(f'panel E-stop/safety state (sample age {age})')
                # Only the link went stale (E-stop itself not pressed): soft mode may resume without a new
                # arming gesture once the link is fresh again with FIRE CTRL still on (see the permit re-arm).
                self.link_only_revoke=True
                raise ValueError(f'panel link/E-stop freshness lost (newest sample age {age})')
            if self.permit_until_ns is not None and now_ns>=self.permit_until_ns:
                if soft_check.strict():raise ValueError('coordinator permit expired')
                # Soft mode: hold like the intent watchdog; the next permit/command continues (bench 2026-11-24).
                if not self.paused and not self.bridge.gate.stopped:
                    soft_check.check('permit_expired','coordinator permit expired -> motors held')
                    self.bridge.activity.clear();self.bridge.pending_application=None
                    self.bridge.backend.pause();self.bridge.gate.mark_stopped();self.paused=True
                self.permit_until_ns=None
            evidence=self.bridge.backend.completion(now_ns)
            for intent,completed_ns in getattr(self.bridge.backend,'take_superseded_applied',lambda:())():
                self.bridge._soft_mark_applied(intent,completed_ns)  # soft mode only (see the backend)
            if evidence is not None:
                receipt=self.bridge.confirm_application(evidence,now_ns=now_ns)
                if not receipt.applied and receipt.reason!=CONFIRMED_LATE:raise ValueError(receipt.reason)
                if receipt.applied:self.hil_state='ready' if self.bridge.gate.stopped else 'active'
            self.bridge.backend.sample(now_ns)
            # The intent watchdog is judged by the loop's own poll, after queued intents were read: checked here
            # while a fresh intent was in hand (apply) or waiting (a command handled first), it fired on the
            # previous intent's expiry (rehearsal 2026-11-23).
            if check_watchdog and self.bridge.gate.watchdog_stop_required(now_ns=now_ns):
                g=self.bridge.gate;permit=self.bridge.real_permit_until_ns
                message=('controller intent watchdog expired (last intent received '
                    f'{(now_ns-(g._last_received_ns or now_ns))/1e6:.1f} ms ago, valid until '
                    f'{((g._last_valid_until_ns or now_ns)-now_ns)/1e6:.1f} ms, permit until '
                    f'{None if permit is None else round((permit-now_ns)/1e6,1)} ms)')
                if soft_check.strict():raise ValueError(message)
                # Soft mode (user 2026-11-24: one dead-man -- commands stop, motors stop): hold like a panel
                # pause but keep the session and the arming; the next motion command resumes. A late command
                # (bus busier at 50 Hz writes) revoked the whole session mid-drive (bench, candidate42).
                if not self.paused and not self.bridge.gate.stopped:
                    soft_check.check('intent_watchdog',message+' -> motors held')
                    self.bridge.activity.clear();self.bridge.pending_application=None
                    self.bridge.backend.pause();self.bridge.gate.mark_stopped();self.paused=True
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:self.revoke(str(exc),now_ns)

    def apply(self,command,*,now_ns):
        if _PROFILE:
            import cProfile,pstats,io
            prof=cProfile.Profile();prof.enable()
            receipt=self._apply(command,now_ns=now_ns)
            prof.disable();_PROFILE_STATS.append(prof)
            if len(_PROFILE_STATS)==200:
                out=io.StringIO();stats=pstats.Stats(_PROFILE_STATS[0],stream=out)
                for extra in _PROFILE_STATS[1:]:stats.add(extra)
                stats.sort_stats('cumulative').print_stats(25);print(out.getvalue()[:6000],flush=True)
        else:receipt=self._apply(command,now_ns=now_ns)
        if _DIAG and not (receipt.accepted and 'queued' in str(receipt.reason)):
            print(f'[motion] intent seq {command.intent.sequence} {command.intent.reason}: '
                  f'{"accepted" if receipt.accepted else "REJECTED"} {receipt.reason} (hil {self.hil_state}, '
                  f'inhibited {self.inhibited}, paused {self.paused}, pending {self.bridge.pending_application is not None})',
                  flush=True)
        return receipt

    def _apply(self,command,*,now_ns):
        self.poll(now_ns,reuse_status=True,check_watchdog=False)
        now_ns=self.clock()
        if self.bridge.backend.kind!='real':return super().apply(command,now_ns=now_ns)
        if self.hil_state not in ('ready','active') or self.inhibited:
            return ApplyReceipt(False,'HIL disabled/faulted')
        now_ns=self._latest_panel()
        if self.hil_state not in ('ready','active') or self.inhibited:
            return ApplyReceipt(False,'HIL disabled/faulted')
        intent=command.intent;sample=self.panel
        if intent.valid_until_monotonic_ns<=now_ns:
            # Already expired on arrival: never acted on, but not a fault either; the intent watchdog stops
            # motion if no valid intent follows (an expired arrival revoked healthy sessions, 2026-11-24).
            return ApplyReceipt(False,'intent expired on arrival; ignored')
        if sample is None or not sample.safe(now_ns):
            self.revoke('panel safety lost',now_ns);return ApplyReceipt(False,self.hil_reason)
        motion=bool(intent.yaw_rate_rad_s or intent.pitch_rate_rad_s)
        if intent.reason=='hil_source_fault':
            self.revoke('controller/source/clock fault',now_ns);return ApplyReceipt(False,self.hil_reason)
        allowed=(self.deliberate and sample.auto_valid and sample.auto
            and (sample.manual if intent.reason=='manual' else not sample.manual))
        if (motion and not allowed and not soft_check.strict() and self.deliberate and sample.auto_valid
                and sample.auto and (intent.reason=='manual')!=bool(sample.manual)):
            # A command still in flight from the previous control mode right after a MANUAL switch: ignored, the
            # last accepted command keeps running until the new mode's first one (event 2026-11-27).
            return ApplyReceipt(False,'command from the previous control mode; ignored')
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
            if (not receipt.accepted and not soft_check.strict()
                    and str(receipt.reason).startswith(self.bridge.SOFT_RETRY_REASONS)):
                return receipt  # soft mode: the bridge holds and retries by itself (user 2026-11-24)
            if not receipt.accepted:self.revoke(receipt.reason,now_ns)
            return receipt
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
            self.revoke(str(exc),now_ns);return ApplyReceipt(False,str(exc))

    def handle(self,command,*,now_ns):
        if _PROFILE:
            import cProfile,pstats,io
            prof=cProfile.Profile();prof.enable()
            try:return self._handle(command,now_ns=now_ns)
            finally:
                prof.disable();_PROFILE_HANDLE.append(prof)
                if len(_PROFILE_HANDLE)==60:
                    out=io.StringIO();stats=pstats.Stats(_PROFILE_HANDLE[0],stream=out)
                    for extra in _PROFILE_HANDLE[1:]:stats.add(extra)
                    stats.sort_stats('cumulative').print_stats(22);print('[handle-profile]',out.getvalue()[:5000],flush=True)
        return self._handle(command,now_ns=now_ns)

    def _handle(self,command,*,now_ns):
        self.poll(now_ns,check_watchdog=False)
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
                if self.panel is None or self.panel.panel_session!=grant.panel_session or not self.panel.enable_ready(now_ns):
                    raise ValueError('fresh panel with E-stop released required')
                if self.bridge.backend.kind=='real':
                    self.inhibited=True;self.permit_allowed=False;self.deliberate=False;self.paused=False
                    self.bridge.stop(now_ns);self.hil_state='disabled'
                # A compatible fresh grant can follow a long software pause.
                # Refresh stop proof under the old fenced session first; an
                # unopened serial owner still cannot claim a physical stop.
                status=self.serial.status()
                if status.get('opened') and not self.serial.stop().get('stopped'):
                    soft_check.check('stop_proof','new HIL session stop unconfirmed')
                self.serial.authorize(grant.grant_id)
                proof=self.serial.stop()
                if not proof.get('stopped') or proof.get('uncertain'):
                    soft_check.check('stop_proof',f"unknown real stop requires bench recovery "
                                     f"(last F1 replies {proof.get('f1_last')})")
                self._await_feedback(grant)
                self.bootstrap_checked=True;self.bridge.fault=None;self.hil_state='disabled'
                self.grant=grant
                self.prepared_backend=RealMotionBackend(self.serial,grant,bridge_session=self.session,clock=self.clock,imu=self.imu,
                    status_poller=self.status_poller)
            elif self.bridge.backend.kind=='real' or not self.bootstrap_checked:
                # Explicit software resume must prove stop again, never clear
                # uncertainty just because a new source was requested.
                proof=self.serial.stop()
                never_opened=proof.get('opened') is False and not proof.get('uncertain')
                if not proof.get('stopped') and never_opened and not soft_check.strict():
                    # Soft mode, power-up (scripted full-workflow run 2026-11-24): the serial owner has not opened
                    # the bus since it started, so it commanded no motion in this boot (a service stop ends with its
                    # own revoke + stop; a power-up had the drivers unpowered). Refusing here blocked every software
                    # source and the restore-after-restart until a HIL enable opened the bus.
                    soft_check.check('resume_unopened','software resume with the serial bus never opened in this boot')
                elif (not proof.get('stopped') or self.grant is not None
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
            self.active_source=self.prepared.selection.source  # the stage-not-following stop is camera-only
            self.prepared_backend.refresh()
            now_ns=self._latest_panel()
            if not self.panel.enable_ready(now_ns):raise ValueError('panel changed during preparation')
            self.bridge.switch(command.token,self.prepared_backend,now_ns=now_ns,
                real_permit_until_ns=min(now_ns+hil_timing.limits().ns('permit_ms'),grant.expires_ns))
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
                now_panel=self._latest_panel()
                if (soft_check.strict() or self.panel is None or not self.panel.enable_ready(now_panel)
                        or self.bridge.backend.kind!='real'):
                    raise ValueError('revoked HIL cannot be rearmed by a permit')
                # Soft mode (nothing latches, user 2026-11-24): back to the state a commit leaves -- ready,
                # disarmed (the arming gesture is required again), drivers re-activated by renew() below.
                soft_check.check('permit_rearm',f'permit re-arms a revoked session ({self.hil_reason})')
                # A revoke caused ONLY by a stale panel link resumes armed when FIRE CTRL is still on (user
                # 2026-11-24: nothing latches; a 0.5 s stall otherwise needed a new gesture). After an E-stop or
                # any other cause the arming gesture is required again: an E-stop release never restarts motion.
                link_only=bool(getattr(self,'link_only_revoke',False) and 'freshness lost' in str(self.hil_reason)
                    and self.panel.auto_valid and self.panel.auto)
                self.link_only_revoke=False
                self.permit_allowed=True;self.inhibited=True;self.paused=False;self.deliberate=link_only
                self.permit_until_ns=None;self.hil_state='ready';self.bridge.fault=None
                self.bridge.backend.stop_requested=False;self.bridge.backend.activated=False
            if (command.token!=self.bridge.token or not command.issued_ns<=now_ns<command.expires_ns
                    or command.issued_ns<=self.last_permit_ns):
                raise ValueError('stale, uncommitted or replayed HIL permit')
            self.bridge.backend.renew(now_ns,command.expires_ns)
            self.bridge.real_permit_until_ns=command.expires_ns
            # Soft mode: a lapsed permit only held the motors; it must not refuse the next one (base owner keeps
            # 'previous permit lapsed' until a commit -- after a serial restart every permit failed, bench).
            if not soft_check.strict():self.lapsed_ns=None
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
