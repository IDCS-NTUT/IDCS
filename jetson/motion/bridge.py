"""Resident backend-neutral bridge. Real backend injection is explicit, never fallback."""
from __future__ import annotations

from common import hil_timing

from dataclasses import dataclass
from common.control_activity import IntentActivityMonitor
from common.runtime_state import MotionIntent, MotionPose, RuntimeToken
from common.schemas import CamState
from jetson.motion.backends import DisabledBackend, MotionBackend,MotionSubmission,MotionApplication,NoRetryFault
from jetson.motion.gate import LiveIntentGate


@dataclass(frozen=True)
class ApplyReceipt:
    accepted: bool
    reason: str
    applied: bool = False


CONFIRMED_LATE='write was in time; confirmation after validity (not counted)'


class ResidentMotionBridge:
    def __init__(self):
        self.backend: MotionBackend = DisabledBackend()
        self.token = None
        self.gate = LiveIntentGate(watchdog_ns=hil_timing.limits().ns('intent_ttl_ms'), future_tolerance_ns=0)
        self.activity = IntentActivityMonitor('sim')
        self.sequence = 0
        self.fault = None
        self.last_now_ns = -1
        self.real_permit_until_ns = None
        self.pending_application = None

    def _time(self, now_ns):
        if type(now_ns) is not int or now_ns < 0 or now_ns < self.last_now_ns:
            raise ValueError('bridge clock regressed or invalid')
        self.last_now_ns = now_ns

    def stop(self, now_ns):
        self._time(now_ns)
        self.activity.clear()
        self.pending_application=None
        evidence = self.backend.stop(now_ns)
        if not evidence.confirmed:
            self.fault = evidence.reason
            raise RuntimeError('unconfirmed backend stop: '+evidence.reason)
        self.gate.mark_stopped()

    def switch(self, token: RuntimeToken, backend: MotionBackend, *, now_ns: int,
               real_permit_until_ns: int | None = None):
        self._time(now_ns)
        if self.fault is not None: raise RuntimeError('bridge fault requires explicit recovery')
        if token.backend != backend.kind: raise ValueError('backend kind mismatch')
        if (self.token is not None and token.coordinator_session==self.token.coordinator_session
                and token.backend_epoch <= self.token.backend_epoch):
            raise ValueError('new backend epoch required')
        if backend.kind == 'real' and (real_permit_until_ns is None or real_permit_until_ns <= now_ns):
            raise ValueError('real backend needs explicit unexpired permission')
        self.stop(now_ns)
        try:
            backend.prepare(token, now_ns)
        except Exception as exc:
            self.fault = 'destination preparation failed: '+str(exc)
            raise
        self.backend, self.token = backend, token
        self.real_permit_until_ns = real_permit_until_ns if backend.kind == 'real' else None
        self.gate = LiveIntentGate(watchdog_ns=hil_timing.limits().ns('intent_ttl_ms'), future_tolerance_ns=0)
        self.activity = IntentActivityMonitor('gimbal' if backend.kind == 'real' else 'sim')

    SOFT_RETRY_NS = 300_000_000  # soft mode: a stopped real backend is re-armed at most this often
    # Soft-mode receipts that mean 'holding, the bridge retries by itself': the HIL owner must not revoke on them.
    SOFT_RETRY_REASONS = ('holding after a stop; retrying', 're-arming after a stop',
                          'backend application failed', 'backend completion failed')

    def _soft_failure(self, what, exc, now_ns):
        """Soft mode (nothing latches, user 2026-11-24 'fix it, allow retry'): log the cause, hold, retry."""
        from common import soft_check
        soft_check.check('bridge_retry', f'{what}: {exc} -- holding, retrying in {self.SOFT_RETRY_NS // 1_000_000} ms')
        self._soft_retry_ns = now_ns + self.SOFT_RETRY_NS

    def _soft_rearm(self, now_ns):
        """Soft mode: a stopped real backend (watchdog, permit gap, late completion, failed apply) is re-armed by
        the next command after the back-off; the next permit proves the stop and re-activates the drivers (the same
        path a fresh session takes). Before, stop_requested stayed set, every command failed with 'backend token
        revoked/differs', and that fault ended the session (bench 2026-11-24, 2 drops in one evening)."""
        backend = self.backend
        if backend.kind != 'real': return None
        if not getattr(backend, 'stop_requested', False):
            # Re-armed but not yet re-activated by a permit (stop proof + serial lease): hold until it is.
            if getattr(self, '_soft_retry_ns', None) is not None and not getattr(backend, 'activated', True):
                return ApplyReceipt(False, 'holding after a stop; retrying')
            return None
        if now_ns < getattr(self, '_soft_retry_ns', 0): return ApplyReceipt(False, 'holding after a stop; retrying')
        backend.stop_requested = False; backend.activated = False
        self._soft_retry_ns = now_ns + self.SOFT_RETRY_NS
        print('[bridge] soft retry: re-arming the real backend after a stop', flush=True)
        return ApplyReceipt(False, 're-arming after a stop')

    def apply(self, command: MotionIntent, *, now_ns: int) -> ApplyReceipt:
        self._time(now_ns)
        from common import soft_check
        if not soft_check.strict() and self.backend.kind == 'real' and command.token == self.token:
            if self.fault is not None and self.fault.startswith(('backend application failed', 'backend completion failed')):
                self.fault = None
            rearm = self._soft_rearm(now_ns)
            if rearm is not None: return rearm
        if self.fault is not None: return ApplyReceipt(False, self.fault)
        reason = None
        if command.token != self.token: reason = 'runtime token mismatch'
        elif self.backend.kind == 'disabled': reason = 'motion disabled'
        elif self.backend.kind == 'real' and (self.real_permit_until_ns is None or now_ns >= self.real_permit_until_ns):
            reason = 'real permission expired'
        elif command.intent.valid_until_monotonic_ns <= now_ns: reason = 'intent expired'
        if reason:
            self.stop(now_ns)
            return ApplyReceipt(False, reason)
        if self.backend.kind == 'real' and command.intent.valid_until_monotonic_ns > self.real_permit_until_ns:
            # Clamp to the coordinator permit instead of revoking: an intent issued just before a permit
            # renewal naturally reaches past it (rehearsal 2026-11-23). Motion stays inside the permit;
            # the serial lease bounds every actual write.
            command = command.model_copy(update={'intent': command.intent.model_copy(
                update={'valid_until_monotonic_ns': self.real_permit_until_ns})})
        verdict = self.gate.accept(command.intent, now_ns=now_ns)
        if not verdict.accepted:
            if verdict.stop_required: self.stop(now_ns)
            return ApplyReceipt(False, verdict.reason)
        try:
            submission=self.backend.apply(command, now_ns)
            if getattr(submission,'hold_unchanged',False) and self.backend.kind=='real':
                # The backend checked this tick and kept an identical, recent hold write (see hil_backend).
                self.gate.mark_command_sent(command.intent)
                self.activity.mark_applied(command.intent)
                return ApplyReceipt(True,'hold unchanged; not rewritten',True)
            if isinstance(submission,MotionSubmission):
                if (self.backend.kind!='real' or submission.token!=command.token
                        or submission.intent_sequence!=command.intent.sequence):
                    raise ValueError('backend submission scope differs')
                self.pending_application=(command,submission)
                if soft_check.strict():self.activity.clear()
                # Soft mode: keep the last CONFIRMED application visible (it still lapses at that intent's own
                # valid_until, ~50 ms). Clearing on every queue made the render pose read 'inactive' most of the
                # time at 50 Hz, so SIM HIL swarm never scored an aim dwell (bench 2026-11-24: 0 of 9 eliminated).
                return ApplyReceipt(True,'queued; awaiting actual backend completion')
            if submission is not None or self.backend.kind=='real':
                raise ValueError('real backend must return a scoped pending submission')
        except Exception as exc:
            self.stop(now_ns)
            if not soft_check.strict() and self.backend.kind == 'real' and not isinstance(exc, NoRetryFault):
                self._soft_failure('backend application failed', exc, now_ns)
                return ApplyReceipt(False, 'backend application failed: '+str(exc))
            self.fault = 'backend application failed: '+str(exc)
            return ApplyReceipt(False, self.fault)
        self.gate.mark_command_sent(command.intent)
        self.activity.mark_applied(command.intent)
        return ApplyReceipt(True, 'applied',True)

    def confirm_application(self,evidence:MotionApplication,*,now_ns:int)->ApplyReceipt:
        """No public RPC calls this; real-side composition must verify receipts.

        Late/foreign completion cannot relabel a new source, undo a stop, renew
        permission or refresh the intent watchdog. Queue ACK is not this type.
        """
        self._time(now_ns)
        pending=self.pending_application
        if not isinstance(evidence,MotionApplication) or pending is None:
            return ApplyReceipt(False,'no matching pending application')
        command,submission=pending
        if evidence.submission!=submission or command.token!=self.token or self.backend.kind!='real':
            return ApplyReceipt(False,'application scope differs')
        valid_until=None if self.real_permit_until_ns is None else min(command.intent.valid_until_monotonic_ns,self.real_permit_until_ns)
        if (self.fault is None and valid_until is not None and now_ns>=valid_until
                and command.intent.issued_monotonic_ns<=evidence.completed_ns<valid_until+hil_timing.tuning().ns('late_completion_grace_ms')):
            # The write reached the wire while valid; only the confirmation is late (bookkeeping latency;
            # it revoked healthy sessions, rehearsal 2026-11-23). Not counted as current application, but no
            # stop/fault: the next intent carries on and the watchdog still covers missing intents.
            self.pending_application=None
            self._soft_mark_applied(command.intent,evidence.completed_ns)
            return ApplyReceipt(False,CONFIRMED_LATE)
        problems=[name for name,bad in (('fault',self.fault is not None),('no permit',self.real_permit_until_ns is None),
            ('late',self.real_permit_until_ns is not None
                and now_ns>=min(command.intent.valid_until_monotonic_ns,self.real_permit_until_ns)),
            ('before issue',evidence.completed_ns<command.intent.issued_monotonic_ns),
            ('future',evidence.completed_ns>now_ns)) if bad]
        if problems:
            self.stop(now_ns)
            return ApplyReceipt(False,'application late/future/inhibited: '+', '.join(problems))
        self.pending_application=None
        self.gate.mark_command_sent(command.intent)
        if not self._soft_mark_applied(command.intent,evidence.completed_ns):self.activity.mark_applied(command.intent)
        return ApplyReceipt(True,'actual backend completion',True)

    def _soft_mark_applied(self,intent,completed_ns):
        """Soft mode: applied activity is timed from the actual wire completion and lasts one intent lifetime from
        there. Timed from issue, the window had mostly passed before the serial completion arrived, so the render
        pose read 'inactive' ~75 % of the time while tracking and SIM HIL swarm never scored an aim dwell
        (bench 2026-11-24). Evidence only: never command authority (control_activity)."""
        from common import soft_check
        if soft_check.strict() or self.backend.kind!='real':return False
        current=self.activity.intent
        if current is not None and current.sequence>intent.sequence:return True  # never regress to an older intent
        lifetime=intent.valid_until_monotonic_ns-intent.issued_monotonic_ns
        self.activity.mark_applied(intent.model_copy(update={
            'valid_until_monotonic_ns':max(intent.valid_until_monotonic_ns,completed_ns+lifetime)}))
        return True

    def reject_application(self,submission:MotionSubmission,reason:str,*,now_ns:int)->ApplyReceipt:
        self._time(now_ns)
        pending=self.pending_application
        if pending is None or pending[1]!=submission:
            return ApplyReceipt(False,'no matching pending application')
        self.stop(now_ns)
        from common import soft_check
        if not soft_check.strict() and self.backend.kind == 'real':
            self._soft_failure('backend completion failed', reason, now_ns)
            return ApplyReceipt(False,'backend completion failed: '+str(reason))
        self.fault='backend completion failed: '+str(reason)
        return ApplyReceipt(False,self.fault)

    def render_sample(self, state: MotionPose, *, now_ns: int) -> MotionPose:
        """The SIM renderer's pose: calculated from the step reads in HIL (flagged ``modelled``) when the backend's
        model is on, else the measured pose itself."""
        render = getattr(self.backend, 'render_pose', None)
        value = (None if self.backend.kind not in ('real', 'simulated') or render is None or self.fault is not None
                 else render(now_ns))
        if value is None:
            return state
        yaw, pitch, yaw_rate, pitch_rate = value
        # software SIM: the stage of the simulated mount (jetson.motion.stage_plant), a measured-like pose, unflagged
        return state.model_copy(update={'modelled': self.backend.kind == 'real', 'state': state.state.model_copy(update=dict(
            pan=yaw, tilt=pitch, pan_rate=yaw_rate, tilt_rate=pitch_rate, state_monotonic_ns=now_ns,
            pan_sample_monotonic_ns=now_ns, tilt_sample_monotonic_ns=now_ns))})

    def sample(self, *, now_ns: int) -> MotionPose | None:
        self._time(now_ns)
        permit_expired = (self.backend.kind == 'real' and self.real_permit_until_ns is not None
            and now_ns >= self.real_permit_until_ns)
        if self.gate.watchdog_stop_required(now_ns=now_ns) or permit_expired:
            self.stop(now_ns)
        pose = self.backend.sample(now_ns)
        if pose is None or self.token is None: return None
        self.sequence += 1
        return MotionPose(token=self.token, state=CamState(
            frame_id=self.sequence, src_ts_ms=0, state_monotonic_ns=now_ns,
            pan_sample_monotonic_ns=pose.sampled_ns if pose.yaw_sample_ns is None else pose.yaw_sample_ns,
            tilt_sample_monotonic_ns=pose.sampled_ns if pose.pitch_sample_ns is None else pose.pitch_sample_ns,
            pan=pose.yaw, tilt=pose.pitch, pan_rate=pose.yaw_rate, tilt_rate=pose.pitch_rate,
            home_pan=0., home_tilt=0., hardware_available=pose.hardware_available,
            control_activity=self.activity.sample(now_ns=now_ns, ready=self.fault is None)))
