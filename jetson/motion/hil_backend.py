"""Scoped real adapter: existing F6 codec, measured feedback, actual receipts.

No serial open, enables, sensor readers or GPIO. The injected sole serial owner
may be a deterministic fake or the separately authorized serial service.
"""
from common import hil_timing, soft_check
from common.blackbox import BlackBox
import math
import time
import json
import logging

from common.serial_io.runtime_fence import SerialRuntimeBatch,SerialRuntimeLease,TimedSerialWrite,SerialRuntimeOutcome
from jetson.control.stage_pose import StagePoseConfig
from jetson.motion.backends import NoRetryFault,PoseSample,StopEvidence
from jetson.motion.backlash import IMU_MAX_AGE_NS,YawBacklash
from jetson.motion.serial_application import SerialMotionApplication
from common.gimbal.slip_monitor import ImuMount,PitchSlipMonitor,YawSlipMonitor,imu_pitch_up_rad,imu_yaw_rate

_LOG=logging.getLogger(__name__)
PITCH_A_ADDRESS=2  # physical rule (bench 2026-11-22): +A counts = pitch DOWN
# Counts direction that physically raises pitch, per motor (A and B are mounted mirrored). Single-motor
# pitch (user 2026-11-23: B drives, A only shares parked holds) uses B alone.
PITCH_UP_COUNT_SIGN={2:-1,3:1}


class _HoldUnchanged:
    hold_unchanged=True


HOLD_UNCHANGED=_HoldUnchanged()


class _StageImuRates:
    """Rest-calibrated stage rates on the IMU clock, in the controller's axis frame."""

    SIGN_OPPOSITION_NS = 120_000_000

    def __init__(self, mount):
        self.config = StagePoseConfig(mount=mount)
        self.bias = (0., 0., 0.)
        self.bias_ready = False
        self.still_since = None
        self.still_positions = None
        self.last_ns = None
        self.tilt = None
        self.rates = None
        self.opposition = [None, None]
        self.sign_fault = False

    def update(self, imu, positions, encoder_rates, still):
        if imu is None:
            self.still_since = None
            self.opposition = [None, None]
            return None
        if self.last_ns == imu.t_ns:
            return self.rates
        if self.last_ns is not None and imu.t_ns < self.last_ns:
            return None

        cfg = self.config
        dt_ns = 0 if self.last_ns is None else imu.t_ns - self.last_ns
        self.last_ns = imu.t_ns
        if dt_ns > IMU_MAX_AGE_NS:
            self.still_since = None
            self.opposition = [None, None]
            dt_ns = 0
        dt = dt_ns / 1e9
        tilt = imu_pitch_up_rad(*imu.acc, cfg.mount)
        self.tilt = tilt if not dt else self.tilt + min(1., dt / cfg.tilt_tau_s) * (tilt - self.tilt)

        residual = tuple(value - bias for value, bias in zip(imu.gyro, self.bias))
        if not still or max(map(abs, residual)) > cfg.static_gyro_rad_s:
            self.still_since = None
        elif (self.still_since is None or any(abs(p - start) > cfg.static_encoder_rad
                                             for p, start in zip(positions, self.still_positions))):
            self.still_since = imu.t_ns
            self.still_positions = positions
            if not self.bias_ready:
                self.bias = imu.gyro
        else:
            weight = min(1., dt / cfg.bias_tau_s) if self.bias_ready else dt_ns / (imu.t_ns - self.still_since)
            self.bias = tuple(bias + weight * delta for bias, delta in zip(self.bias, residual))
            self.bias_ready |= imu.t_ns - self.still_since >= cfg.bias_ready_ns

        self.rates = None
        if not self.bias_ready or self.sign_fault:
            return None
        gx, gy, gz = (value - bias for value, bias in zip(imu.gyro, self.bias))
        rates = (cfg.yaw_sign * imu_yaw_rate(gx, gz, self.tilt, cfg.mount), cfg.pitch_sign * gy)
        for i, (stage_rate, motor_rate) in enumerate(zip(rates, encoder_rates)):
            if not self.opposes(stage_rate, motor_rate):
                self.opposition[i] = None
                continue
            direction = motor_rate > 0
            previous = self.opposition[i]
            if previous is None or previous[0] != direction:
                self.opposition[i] = (direction, imu.t_ns)
            elif imu.t_ns - previous[1] >= self.SIGN_OPPOSITION_NS:
                self.sign_fault = True
                axis = ('yaw', 'pitch')[i]
                soft_check.check('stage_imu_sign', f'{axis} stage IMU rate opposes encoder motion. IMU rate feedback disabled.')
                return None
        # Fall back on contradictory samples immediately. A sustained disagreement latches the fallback.
        if all(entry is None for entry in self.opposition):
            self.rates = rates
        return self.rates

    def opposes(self, stage_rate, motor_rate):
        threshold = self.config.sign_check_min_rate
        return (motor_rate is not None and abs(motor_rate) >= threshold
                and abs(stage_rate) >= threshold / 2 and stage_rate * motor_rate < 0)


class RealMotionBackend:
    ACTIVATION_STOP_WAIT_NS=150_000_000  # soft mode: wait this long for the stop proof before refusing
    kind='real'
    SENT_TARGET_REUSE_RAD=0.035  # 2 deg: beyond it the axis really moved (by hand, slip) -> measured position
    def _sent_targets(self):
        # Kept on the serial client: a new backend is built for every prepared session (hil_owner). The targets are
        # radians in the envelope frame: a changed axis zero (Operations > Pitch level) discards them, else a hold
        # could reuse an old-frame target up to SENT_TARGET_REUSE_RAD away (2026-11-30).
        store=self.serial.__dict__
        zeros=tuple((a.address,a.zero_rad) for a in self.grant.envelope.axes)
        if store.get('_idcs_sent_f5_zeros')!=zeros:
            store['_idcs_sent_f5_zeros']=zeros;store['_idcs_sent_f5_targets']={}
        return store.setdefault('_idcs_sent_f5_targets',{})
    @property
    def HOLD_REWRITE_NS(self):return hil_timing.tuning().ns('hold_rewrite_ms')
    @property
    def MOTION_REWRITE_NS(self):return hil_timing.tuning().ns('motion_rewrite_ms')
    @property
    def MOTION_REWRITE_RATE(self):return hil_timing.tuning().motion_rewrite_rate
    @property
    def ACCEL_JITTER_S(self):return hil_timing.tuning().accel_jitter_ms/1000
    @property
    def SERIAL_RENEW_MARGIN_NS(self):return hil_timing.tuning().ns('serial_renew_margin_ms')
    def __init__(self,serial,grant,*,bridge_session,clock,imu=None,status_poller=None):
        self.serial,self.grant,self.clock=serial,grant,clock
        self.status_poller=status_poller  # common.resident_hil_rpc.StatusPoller, or None (synchronous)
        self.bridge_session=bridge_session
        self.token=None;self.revision=0;self.sequence=0;self.pending=None
        self.last_rates=(0.,0.);self.last_command_ns=None
        self.stop_requested=False
        self.activated=False
        self.status_cache=None
        self.f5_null=None  # F5 coordinate check per activation: None, dict(ref,since), or 'verified'
        self.f5_ref=None;self.f5_ref_ns=None  # per-motor F5 reference position (rad), see _apply_f5
        self.twist_since=None  # start of the current above-steady dual-pitch twist, see _pitch_twist_fault
        # Coupling-slip warnings (never faults): encoders vs each other and vs the pitch-stage IMU.
        # imu: optional provider with latest(now_ns) -> ImuSample|None (jetson.motion.imu_sampler).
        self.imu=imu;self.imu_mount=ImuMount()
        tun=hil_timing.tuning()
        # Kept on the serial owner like the sent F5 targets: the gap's side and the learned width are physical
        # and outlive a session (a new backend per enable reset the estimate, bench 2026-11-25).
        def fresh(width):
            return YawBacklash(width,max_width_rad=tun.yaw_backlash_max_mrad/1000,
                takeup_rate_rad_s=tun.yaw_backlash_takeup_rad_s,adapt=tun.yaw_backlash_adapt and width>0,
                imu_gate=bool(width) and tun.yaw_imu_gate,breakaway_rad_s=tun.yaw_breakaway_rad_s,
                engage_samples=tun.yaw_engage_samples,stage_slope=tun.yaw_stage_slope,
                hold_rate_rad_s=tun.yaw_hold_rate_rad_s,min_breakaway_rate_rad_s=tun.yaw_min_breakaway_rate_rad_s)
        if soft_check.strict():
            self.yaw_backlash=fresh(0.0)  # strict mode: no compensation
        else:
            store=self.serial.__dict__
            self.yaw_backlash=store.get('_idcs_yaw_backlash') or fresh(tun.yaw_backlash_mrad/1000)
            store['_idcs_yaw_backlash']=self.yaw_backlash
        self._stage_imu=_StageImuRates(self.imu_mount)
        self._imu_yaw_rate=None;self._stage_rates=None;self._stage_imu_ns=None;self._backlash_imu_ns=None
        self.last_controller_rates=(0.,0.);self._ramped_rates=(0.,0.)
        # Black box (user 2026-12-02): commanded rates/targets and the stage IMU yaw rate for the last seconds. Dumped
        # when the serial owner reports a position jump, next to its own dump of the raw frames: together they say
        # whether the stage really spun (gyro) and what the driver was told (F5 frame) before the reading moved.
        self.blackbox=BlackBox('bridge');self._jump_seen=False;self._bb_imu_ns=None
        self.pitch_slip=PitchSlipMonitor();self.yaw_slip=YawSlipMonitor()
        self.slip_warnings=[];self.slip_error=None
        self.stage_lost=None  # hard slip (stage not following the motor): the motion owner revokes (bench 2026-11-25)
        self.refresh()

    @property
    def REFRESH_REUSE_NS(self):return hil_timing.tuning().ns('refresh_reuse_ms')
    @property
    def POLLER_MAX_AGE_NS(self):return hil_timing.tuning().ns('poller_max_age_ms')

    def refresh(self,reuse=False):
        # reuse=True (apply's pre-check): keep a status under 8 ms old. apply() and the loop's poll() both
        # refreshed, each RPC waiting for the serial owner's bus transaction, so controller intents (50 ms
        # TTL) expired (rehearsal 2026-11-23). The loop's own poll always refreshes.
        now=self.clock();last=getattr(self,'_refreshed_ns',None)
        if (reuse and last is not None and 0<=now-last<self.REFRESH_REUSE_NS
                and getattr(self,'status_cache',None) is not None):
            return
        if self.status_poller is not None:
            # Non-blocking: the background poller's newest status (request sent <=30 ms ago).
            value=self.status_poller.latest(self.POLLER_MAX_AGE_NS,now_ns=now)
            if value is not None:
                self.status_cache=value;self._refreshed_ns=now;self._check_serial_jump();return
        self.status_cache=self.serial.status();self._refreshed_ns=self.clock();self._check_serial_jump()

    def _check_serial_jump(self):
        """A new position-jump report from the serial owner dumps this side's black box (once per report). The first
        status adopts whatever the serial owner already holds: an old report must not dump again per new backend."""
        status=self.status_cache if isinstance(self.status_cache,dict) else {}
        jump=status.get('position_jump')
        seen=jump.get('wall_ns') if isinstance(jump,dict) else None
        if self._jump_seen is False:self._jump_seen=seen;return
        if seen is not None and seen!=self._jump_seen:
            self._jump_seen=seen
            self.blackbox.dump('serial owner reported: '+str(jump.get('message')),serial_jump=jump)

    def _lease(self,token,now_ns,expires_ns):
        self.revision+=1
        return SerialRuntimeLease(serial_session=self.grant.serial_session,bridge_session=self.bridge_session,
            token=token,revision=self.revision,issued_ns=now_ns,expires_ns=expires_ns,
            addresses=self.grant.envelope.addresses)

    def prepare(self,token,now_ns):
        if token.backend!='real':raise ValueError('real token required')
        from jetson.motion.render_model import RenderPoseModel
        tun=hil_timing.tuning()
        self.render_model=RenderPoseModel(accel_rad_s2=self.grant.envelope.acceleration_limit,
            horizon_ns=tun.ns('render_model_horizon_ms'),max_error_rad=tun.render_model_max_error_mrad/1000)
        from jetson.motion.stage_plant import StagePlant
        self.stage_plant=StagePlant.from_tuning(tun)  # SIM truth: the image shows the stage (sysid 2026-11-29)
        self.sample(now_ns)  # no pose substitution or unqualified origin
        self.token=token;self.stop_requested=False

    def renew(self,now_ns,expires_ns):
        if not self.activated:
            t0=self.clock();expires=min(expires_ns,self.grant.expires_ns)
            # A fresh stop request is confirmed only by the next F1 reads, so the first reply after an idle
            # lapse is usually 'not yet' and a single check refused the re-activation until a new Enable
            # (interruption test idle-rearm, 2026-11-25). Soft mode waits for the proof, bounded by the permit;
            # activation still requires a confirmed stop. Strict mode keeps the single check.
            wait_until=min(t0+self.ACTIVATION_STOP_WAIT_NS,expires)
            while not self.serial.stop().get('stopped'):
                if soft_check.strict() or self.clock()>=wait_until:raise ValueError('activation stop unconfirmed')
                time.sleep(0.01)
            t1=self.clock()
            if t1>=expires:
                raise ValueError(f'permit window elapsed before activation: arrived {(t0-now_ns)/1e6:.1f} ms '
                    f'after handling began, stop check {(t1-t0)/1e6:.1f} ms, {(t1-expires)/1e6:.1f} ms past expiry '
                    f'(window {(expires-now_ns)/1e6:.1f} ms)')
            self.serial.activate(self._lease(self.token,t1,expires))
            self.activated=True;self._serial_lease_until=expires
        else:
            # Renew the serial lease only when under 150 ms remain (permits arrive every ~50 ms with 300 ms):
            # a synchronous renew per permit cost ~7 ms of the motion loop each (rehearsal 2026-11-23). The serial
            # lease never extends beyond a granted permit.
            left=getattr(self,'_serial_lease_until',None)
            if left is not None and left-now_ns>self.SERIAL_RENEW_MARGIN_NS:return
            lease=self._lease(self.token,now_ns,min(expires_ns,self.grant.expires_ns))
            try:self.serial.renew(lease)
            except (ValueError,RuntimeError) as exc:  # the RPC client reports a refusal as RuntimeError
                if soft_check.strict() or 'cannot be renewed' not in str(exc):raise
                # Soft mode: the serial lease lapsed (permits late on a loaded Jetson; it ended a SIM HIL session,
                # bench 2026-11-24). Re-activate like a fresh session: prove the stop, then a new lease.
                soft_check.check('lease_reactivate',f'serial lease lapsed, re-activating: {exc}')
                self.activated=False;return self.renew(now_ns,expires_ns)
            self._serial_lease_until=lease.expires_ns

    def apply(self,command,now_ns):
        if command.token!=self.token or self.stop_requested:raise ValueError('backend token revoked/differs')
        if not any((command.intent.yaw_rate_rad_s,command.intent.pitch_rate_rad_s)) and any(self.last_controller_rates):
            # A zero command (controller hold, guard, stop) interrupted motion; the controller's ramp may resume
            # where it was, so resumed motion ramps up from zero at the envelope limit instead of faulting
            # (rehearsal 2026-11-23). A jump between two moving speeds without a zero still faults.
            self.ramp_from_hold=True
        pose=self._samples(now_ns)[0];envelope=self.grant.envelope  # motor space for the F5 logic
        rates=(command.intent.yaw_rate_rad_s,command.intent.pitch_rate_rad_s)
        if max(map(abs,rates))>envelope.rate_limit:
            soft_check.check('rate','rate exceeds approved envelope')
            rates=tuple(max(-envelope.rate_limit,min(envelope.rate_limit,r)) for r in rates)
        # Reject an acceleration violation rather than silently changing a demand.
        if self.last_command_ns is not None:
            # dt between the controller's own issue times (same host clock): the rates were ramped against
            # that cadence. Bridge receipt times jitter; two intents read 5 ms apart made a normal 2 rad/s^2
            # manual ramp look like 8 rad/s^2 (rehearsal 2026-11-23).
            issued=command.intent.issued_monotonic_ns;last_issued=getattr(self,'last_issued_ns',None)
            dt=((issued-last_issued) if last_issued is not None else (now_ns-self.last_command_ns))/1e9
            if dt<=0:
                soft_check.check('accel_dt','acceleration exceeds approved envelope');dt=0.
            # One controller tick (20 ms) of timing jitter: the controller ramps on its own tick clock and a
            # superseded intermediate intent shows up here as one tick of quantisation (0.12 vs 0.10 rad/s,
            # rehearsal 2026-11-23). The drivers' acceleration setting still bounds the physical ramp.
            step=envelope.acceleration_limit*(dt+self.ACCEL_JITTER_S)
            def too_fast(new,old):
                # Only speeding up is limited: slowing toward zero (a stop/hold) is always allowed; the drivers
                # decelerate at their own setting. A zero command after 0.3 rad/s was refused as 'acceleration'
                # and revoked the session (rehearsal 2026-11-23). A reversal may only build up within the limit.
                if new*old>=0 and abs(new)<=abs(old):return False
                if new*old<0:return abs(new)>step+1e-9
                return abs(new)-abs(old)>step+1e-9
            if (not getattr(self,'ramp_from_hold',False)
                    and any(too_fast(new,old) for new,old in zip(rates,self.last_controller_rates))):
                soft_check.check('accel',f'acceleration exceeds approved envelope (rates {tuple(round(r,4) for r in rates)} '
                    f'from {tuple(round(r,4) for r in self.last_controller_rates)} over {dt*1000:.1f} ms; '
                    f'limit {envelope.acceleration_limit} rad/s^2)')
            previous=self._ramped_rates
            if any(too_fast(new,old) for new,old in zip(rates,previous)):
                # Resume from a null/zero hold or continue a soft clamp using the unshaped ramp history.
                ramped=tuple(math.copysign(min(abs(new),step+(abs(old) if new*old>0 else 0.)),new)
                             if too_fast(new,old) else new for new,old in zip(rates,previous))
            else:
                ramped=rates
                if any(rates):self.ramp_from_hold=False
        else:
            # The first command gets at most one 20ms controller period.
            ramped=rates
            if max(map(abs,rates))>envelope.acceleration_limit*.02:
                soft_check.check('first_accel','first command exceeds approved acceleration')
                cap=envelope.acceleration_limit*.02
                ramped=tuple(max(-cap,min(cap,r)) for r in rates)
        self.last_controller_rates=rates
        self._ramped_rates=ramped
        rates,yaw_bound=self._shape_rates(ramped,pose,now_ns,manual=command.intent.reason=='manual')
        if envelope.actuation=='f5_lead':return self._apply_f5(command,rates,pose,now_ns,yaw_bound=yaw_bound)
        from common.gimbal.f6_speed import f6_level_for_rate,f6_level_speed_rad_s
        # Reserve the measured quantized pulse, which can be faster than a
        # small demand. Never use the unquantized request as a travel bound.
        positions=(pose.yaw,pose.pitch)
        feedback_age=max(now_ns-pose.yaw_sample_ns,now_ns-pose.pitch_sample_ns)/1e9
        yaw_cap=envelope.rate_limit
        if yaw_bound is not None:
            direction,endpoint=yaw_bound
            headroom=direction*(endpoint-pose.yaw)-envelope.rate_limit*feedback_age
            pulse_s=math.ceil(envelope.runtime_ms/10)*.01
            yaw_cap=min(yaw_cap,max(0.,headroom/pulse_s))
        caps=(yaw_cap,envelope.rate_limit)
        actual={a.address:a.motor_sign*f6_level_speed_rad_s(f6_level_for_rate(
            rates[a.axis=='pitch']*a.motor_sign,a.gear_ratio,caps[a.axis=='pitch']),a.gear_ratio)
            for a in envelope.axes}
        margin=envelope.stop_margin_rad+envelope.rate_limit*feedback_age
        for index,(low,high) in enumerate(((envelope.yaw_min,envelope.yaw_max),(envelope.pitch_min,envelope.pitch_max))):
            # Reserve a complete timed pulse inside travel. A velocity input
            # never gets an implicit move toward a missing/unknown limit.
            ends=[positions[index]+actual[a.address]*envelope.runtime_ms/1000
                for a in envelope.axes if (a.axis=='pitch')==bool(index)]
            if not low+margin<=positions[index]<=high-margin or any(not low+margin<=end<=high-margin for end in ends):
                raise ValueError('timed pulse would exceed approved travel')
        # Reuse the existing motor protocol implementation, lazily on opt-in.
        from common.gimbal.f6_speed import encode_timed_speed_payload
        writes=tuple(TimedSerialWrite(address=a.address,payload=encode_timed_speed_payload(
            rates[a.axis=='pitch']*a.motor_sign,acc=envelope.accel_byte,gear_ratio=a.gear_ratio,
            max_rate=caps[a.axis=='pitch'],runtime_ms=envelope.runtime_ms)) for a in envelope.axes)
        self.sequence+=1
        batch=SerialRuntimeBatch(serial_session=self.grant.serial_session,bridge_session=self.bridge_session,
            token=self.token,sequence=self.sequence,issued_ns=now_ns,
            expires_ns=min(command.intent.valid_until_monotonic_ns,self.grant.expires_ns),writes=writes)
        self._supersede_pending()
        self.pending=SerialMotionApplication(command,batch,addresses=envelope.addresses)
        self.pending.intent=command.intent
        self.moved_since_proof=getattr(self,'moved_since_proof',False) or any(rates)
        getattr(self.serial,'motion_async',self.serial.motion)(batch)  # non-blocking when available
        self.last_rates=rates;self.last_command_ns=now_ns;self.last_issued_ns=command.intent.issued_monotonic_ns
        return self.pending.submission

    def _shape_rates(self,rates,pose,now_ns,*,manual):
        if soft_check.strict():
            return rates,None
        tun=hil_timing.tuning()
        envelope=self.grant.envelope
        limit=envelope.rate_limit
        bl=self.yaw_backlash
        imu=self._stage_rates if not manual else None
        fresh_yaw=0<=now_ns-pose.yaw_sample_ns<=envelope.feedback_max_age_ns
        fresh_pitch=0<=now_ns-pose.pitch_sample_ns<=envelope.feedback_max_age_ns
        if manual:
            bl.reset_gate()  # manual travel can load either side of the coupling
        damped=list(rates)
        if imu is not None:
            for i,(rate,stage_rate,motor_rate,kd,encoder_fresh) in enumerate(zip(
                    rates,imu,(pose.yaw_rate,pose.pitch_rate),(tun.yaw_stage_kd_s,tun.pitch_stage_kd_s),
                    (fresh_yaw,fresh_pitch))):
                if rate and kd and encoder_fresh and not self._stage_imu.opposes(stage_rate,motor_rate):
                    direction=math.copysign(1.,rate)
                    # A counter-moving stage can add braking effort only if the motor confirms its direction.
                    if rate*stage_rate>=0 or (motor_rate*stage_rate>0
                            and abs(motor_rate)>=self._stage_imu.config.sign_check_min_rate):
                        damped[i]=direction*max(0.,min(limit,direction*(rate-kd*stage_rate)))
        # Shape yaw from the original demand so a damped zero can't hide a reversal or trigger the floor.
        imu_ns=self._stage_imu_ns if fresh_yaw else None
        yaw=bl.rate(rates[0],pose.yaw,limit,now_ns=now_ns,imu_sample_ns=imu_ns,
                    stage_rate=imu[0] if imu is not None else None)
        if yaw==rates[0]:
            yaw=damped[0]
        return (yaw,damped[1]),bl.windup_limit

    F5_NULL_CHECK_NS=150_000_000
    F5_NULL_TOLERANCE_COUNTS=10
    # Soft mode stops HIL beyond this: an F5 frame apart from the encoder defeats the travel limits (bench
    # 2026-11-26: yaw moved 1331 counts on a hold after the coupling repair, HIL stayed READY). Normal settling
    # stays well below (loaded pitch ~35 counts).
    F5_NULL_HARD_COUNTS=100
    F5_TRACK_RAD=0.035  # ~2 deg static allowance: loaded standing error was <= ~0.7 deg on the bench
    F5_TRACK_LAG_S=0.15  # plus |rate| x this: pitch starts ~35-60 ms late (bench 2026-11-22)

    def _apply_f5(self,command,rates,pose,now_ns,*,yaw_bound=None):
        """Streamed F5 lead targets; see common.gimbal.f5_position.

        Each motor keeps a REFERENCE position, initialised to its measured position at activation and
        advanced by the commanded rate x elapsed time; target = reference + rate x lead, both clamped
        inside the approved travel minus the stop/feedback-age margin. Zero rate latches the reference.
        Targets are never re-anchored to the encoder each tick: under load the driver's setpoint and
        its encoder differ by a standing offset, and re-anchoring integrates that offset into a creep
        (bench 2026-11-22: loaded pitch crept ~0.2 rad/s on 'hold = measured'; latched hold held still).
        A reference more than F5_TRACK_RAD from its encoder (stall, collision, slip) faults.
        The first commands after activation are a null move (target = the current 0x31
        reading, 1 RPM) for F5_NULL_CHECK_NS: if any motor moves, F5's coordinate frame does
        not match the feedback frame and the backend faults before any real motion.
        """
        from common.gimbal import f5_position as f5
        envelope=self.grant.envelope;feedback=self.status_cache['feedback']
        positions={a.address:float(feedback[str(a.address)][1]) for a in envelope.axes}
        feedback_age=max(now_ns-pose.yaw_sample_ns,now_ns-pose.pitch_sample_ns)/1e9
        # Soft mode: the fixed stop margin only (2 deg); rate_limit x feedback age added up to ~6 deg more and held
        # pitch well above its -10 deg limit on the bench (2026-11-24).
        margin=envelope.stop_margin_rad+(envelope.rate_limit*feedback_age if soft_check.strict() else 0.)
        limits={'yaw':(envelope.yaw_min+margin,envelope.yaw_max-margin),
                'pitch':(envelope.pitch_min+margin,envelope.pitch_max-margin)}
        for a in envelope.axes:
            low,high=limits[a.axis]
            if not low<=positions[a.address]<=high:
                soft_check.check('travel_margin','axis outside approved travel margin')  # targets still clamped
        lead_ns=envelope.runtime_ms*1_000_000
        if self.f5_null!='verified':
            if self.f5_null is None:
                self.f5_null=dict(ref=dict(positions),since=now_ns)
                self.f5_ref=dict(positions);self.f5_ref_ns=now_ns
                if not soft_check.strict():
                    # Hold the last target sent, not the measured position, when the motor is still near it: the
                    # loaded pitch settles ~0.8 deg past its F5 target, so seeding every session from the
                    # measured position ratcheted pitch up ~1.6 deg per revoke/enable (bench 2026-11-24).
                    sent=self._sent_targets()
                    for address,last in sent.items():
                        if address in self.f5_ref and abs(positions[address]-last)<=self.SENT_TARGET_REUSE_RAD:
                            self.f5_ref[address]=last
            tolerance={a.address:self.F5_NULL_TOLERANCE_COUNTS*abs(f5._scale(a)) for a in envelope.axes}
            moved={k:round((positions[k]-v)/abs(f5._scale(next(a for a in envelope.axes if a.address==k))),1)
                   for k,v in self.f5_null['ref'].items()}
            if any(abs(positions[k]-v)>tolerance[k] for k,v in self.f5_null['ref'].items()):
                soft_check.check('f5_null',f'F5 null move: a motor moved, F5 and feedback coordinates differ '
                                 f'(counts moved {moved})')
            far={k:m for k,m in moved.items() if abs(m)>self.F5_NULL_HARD_COUNTS}
            if far:
                names={a.address:a.axis for a in envelope.axes}
                axes=', '.join(f'{names.get(k,k)} {m:+.0f} counts' for k,m in far.items())
                fix=('Operations > Yaw home' if any(names.get(k)=='yaw' for k in far) else 're-level pitch')
                raise NoRetryFault(f'F5 position frame differs from the encoder ({axes} on hold) -- motors stopped; '
                                 f'fix: {fix}')
            if now_ns-self.f5_null['since']<self.F5_NULL_CHECK_NS:
                axis_rates={a.address:0. for a in envelope.axes};rates=(0.,0.)
                yaw_bound=None;self._ramped_rates=(0.,0.)
                self.ramp_from_hold=True  # the controller's ramp continues meanwhile; see apply()
            else:
                self.f5_null='verified'
                # Dual pitch: B follows A's reference in the shared axis frame, not its own reading.
                # Seeding each motor from its own reading preserved any A/B offset sitting in the
                # couplings' play, and offsets random-walked ~1.3 deg over a bench session (2026-11-23).
                pitch=[x for x in envelope.axes if x.axis=='pitch']
                if len(pitch)==2 and soft_check.strict():
                    lead=next((x for x in pitch if x.address==PITCH_A_ADDRESS),pitch[0])
                    for x in pitch:self.f5_ref[x.address]=self.f5_ref[lead.address]
                # Soft mode (user 2026-11-24): B (main) drives; A mirrors B's step-count position with its own
                # offset (each reference seeded from its own reading, both advanced by the same pitch rate). A's
                # chain shifts ~2.6 deg against B during motion (2026-11-23), so A is released at rest below.
        if self.f5_null=='verified':
            axis_rates={a.address:rates[a.axis=='pitch'] for a in envelope.axes}
            self._pitch_follower_release(rates,positions,now_ns)
        dt=max(0.,(now_ns-self.f5_ref_ns)/1e9);self.f5_ref_ns=now_ns
        writes=[]
        # Soft mode, user 2026-11-24: 'the target should be set at travel limit, so that no acceleration can trouble
        # the actual speed'. At >= 1 RPM the target is the travel limit in the direction of motion and only the
        # speed changes (a 100 ms lead made the loaded pitch brake for its target every tick: 0.07-0.11 of 0.20
        # rad/s through the stack vs 0.20 driven directly). Below 1 RPM (the F5 speed resolution) short-lead
        # targets step the position. NOTE: with limit targets a dead bridge leaves the motor running to the limit;
        # the declared lead_ns stays the envelope runtime (the fence's number), not the real bound.
        limit_mode=not soft_check.strict() and hil_timing.tuning().f5_limit_targets
        previous=getattr(self,'_limit_axis_moving',{})
        held_axes=set()  # axes whose sub-RPM target the command deadband kept
        moving_now={}
        for a in envelope.axes:
            rate=axis_rates[a.address];low,high=limits[a.axis]
            bound=yaw_bound if a.axis=='yaw' else None
            ref=min(high,max(low,self.f5_ref[a.address]+rate*dt));self.f5_ref[a.address]=ref
            if abs(ref-positions[a.address])>self.F5_TRACK_RAD+abs(rate)*self.F5_TRACK_LAG_S:
                soft_check.check('f5_divergence','F5 reference/encoder divergence (stall, collision or slip)')
            target=min(high,max(low,ref+rate*lead_ns/1e9))
            speed=f5.rate_to_rpm(a,rate) or 1  # zero rate: hold at the latched reference
            if limit_mode:
                moving_now[a.address]=f5.moving_rate(a,rate)  # >= one speed unit (1 RPM at 16, 1/8 at 128 microsteps)
                if moving_now[a.address]:
                    target=high if rate>0 else low
                elif previous.get(a.address) and not rate:
                    # Coming to rest from a limit-target move: hold where the motor is, not at the reference.
                    ref=self.f5_ref[a.address]=positions[a.address];target=ref
                elif rate and bound is None and not previous.get(a.address):
                    # Sub-RPM: a short-lead target within the command deadband of the last sent one is not sent.
                    db=hil_timing.tuning().command_deadband_mrad/1000.0
                    last_target=self._sent_targets().get(a.address)
                    if db>0 and last_target is not None and abs(target-last_target)<db:
                        target=last_target;held_axes.add(a.address)
            target_counts=f5.rad_to_counts(a,target)
            if bound is not None:
                direction,endpoint=bound
                # Bound the transmitted position too, including the limit-target shortcut and rounding.
                endpoint=max(low,min(high,endpoint))
                if direction*(f5.counts_to_rad(a,target_counts)-endpoint)>0:
                    target_counts=f5.rad_to_counts(a,endpoint)
                    if direction*(f5.counts_to_rad(a,target_counts)-endpoint)>0:
                        target_counts-=direction*a.feedback_sign
                    target=f5.counts_to_rad(a,target_counts)
                self.f5_ref[a.address]=min(ref,target) if direction>0 else max(ref,target)
            self._sent_targets()[a.address]=target  # survives sessions (see f5_null seeding)
            self.blackbox.record('cmd',addr=a.address,rate=round(rate,4),speed=speed,acc=envelope.accel_byte,
                target=round(target,5),limit_mode=limit_mode)
            writes.append(TimedSerialWrite(address=a.address,function=245,lead_ns=lead_ns,
                payload=f5.encode_payload(speed,envelope.accel_byte,target_counts)))
        # Every check above ran for this tick. An unchanged hold (zero rate, same targets) written <100 ms ago is
        # not rewritten: the drivers hold their last target, and 50 Hz hold writes left room for only 2-3
        # feedback reads per tick (per-axis feedback 65-78 ms apart, rehearsal 2026-11-23).
        payloads=tuple((w.address,tuple(w.payload)) for w in writes)
        if limit_mode:
            self._limit_axis_moving=moving_now
            last=getattr(self,'_last_limit_write',None)
            deadband_held=bool(held_axes) and all(not r or x.address in held_axes for r,x in
                                                    zip((axis_rates[x.address] for x in envelope.axes),envelope.axes))
            if (any(rates) and self.pending is None and last is not None and last[0]==payloads
                    and (0<=now_ns-last[1]<100_000_000 or deadband_held)):
                # Same speed, same limit targets: nothing to rewrite (keepalive every 100 ms).
                self.last_rates=rates;self.last_command_ns=now_ns;self.last_issued_ns=command.intent.issued_monotonic_ns
                return HOLD_UNCHANGED
            self._last_limit_write=(payloads,now_ns) if any(rates) else None
        last_hold=getattr(self,'_last_hold',None)
        # Also during the null check: its encoder comparison runs every tick above; resending the same null
        # target each tick only starved feedback after a re-arm.
        if (not any(rates) and self.pending is None and last_hold is not None
                and last_hold[0]==payloads and (0<=now_ns-last_hold[1]<self.HOLD_REWRITE_NS
                    # Soft mode: an unchanged hold is never re-sent -- each 100 ms resend made the loaded pitch
                    # driver hunt toward its target (7.5 Hz shake at rest, 3-6x the revoked level; bench 2026-11-24).
                    or not soft_check.strict())):
            self.last_rates=rates;self.last_command_ns=now_ns;self.last_issued_ns=command.intent.issued_monotonic_ns
            return HOLD_UNCHANGED
        # While moving, each F5 target already leads by runtime_ms (100 ms): rewrite after 40 ms, on a rate
        # change > 0.1 rad/s, or at once when starting/stopping. 50 Hz writes of two axes left feedback ~45 ms
        # apart per axis and its age crossed 100 ms during motion (rehearsal 2026-11-23).
        last_write=getattr(self,'_last_motion_write',None)
        if (yaw_bound is None and any(rates) and self.pending is None and last_write is not None and any(last_write[0])
                and 0<=now_ns-last_write[1]<self.MOTION_REWRITE_NS
                and max(abs(a-b) for a,b in zip(rates,last_write[0]))<=self.MOTION_REWRITE_RATE):
            self.last_rates=rates;self.last_command_ns=now_ns;self.last_issued_ns=command.intent.issued_monotonic_ns
            return HOLD_UNCHANGED
        self._last_hold=(payloads,now_ns) if not any(rates) else None
        self._last_motion_write=(tuple(rates),now_ns)
        self.sequence+=1
        batch=SerialRuntimeBatch(serial_session=self.grant.serial_session,bridge_session=self.bridge_session,
            token=self.token,sequence=self.sequence,issued_ns=now_ns,
            expires_ns=min(command.intent.valid_until_monotonic_ns,self.grant.expires_ns),writes=tuple(writes))
        self._supersede_pending()
        self.pending=SerialMotionApplication(command,batch,addresses=envelope.addresses)
        self.pending.intent=command.intent
        self.moved_since_proof=getattr(self,'moved_since_proof',False) or any(rates)
        getattr(self.serial,'motion_async',self.serial.motion)(batch)  # non-blocking when available
        self.last_rates=rates;self.last_command_ns=now_ns;self.last_issued_ns=command.intent.issued_monotonic_ns
        return self.pending.submission

    FOLLOWER_REST_NS=300_000_000      # pitch at rest this long after motion -> release the follower (A)
    FOLLOWER_REANCHOR_NS=150_000_000  # after a release A's reference follows its own reading this long

    def _pitch_follower_release(self,rates,positions,now_ns):
        """Soft-mode dual pitch: brief disable of the follower (A) at rest releases the strain between A and B
        (bench 2026-11-23: disable/enable resets stored A/B torque); A then holds where it settled."""
        envelope=self.grant.envelope
        pitch=[a.address for a in envelope.axes if a.axis=='pitch']
        if soft_check.strict() or len(pitch)!=2 or PITCH_A_ADDRESS not in pitch:return
        follower=PITCH_A_ADDRESS
        until=getattr(self,'_reanchor_until_ns',None)
        if until is not None:
            if now_ns<until:self.f5_ref[follower]=positions[follower];return
            self._reanchor_until_ns=None;self.f5_ref[follower]=positions[follower]
        if rates[1]:
            self._pitch_moved=True;self._pitch_rest_since=None;return
        if not getattr(self,'_pitch_moved',False):return
        rest=getattr(self,'_pitch_rest_since',None)
        if rest is None:self._pitch_rest_since=now_ns;return
        if now_ns-rest<self.FOLLOWER_REST_NS:return
        release=getattr(self.serial,'release',None)
        self._pitch_moved=False;self._pitch_rest_since=None
        if release is None:return
        try:release(follower)
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
            soft_check.check('follower_release',f'pitch follower release failed: {exc}');return
        self._reanchor_until_ns=self.clock()+self.FOLLOWER_REANCHOR_NS
        print(f'[pitch-follower] address {follower} released at rest (A-B offset before '
              f'{positions[follower]-positions[next(a for a in pitch if a!=follower)]:+.4f} rad)',flush=True)
        self._last_hold=None  # the next hold write carries A's new reference

    def _supersede_pending(self):
        """Soft mode: a write replaced before its confirmation arrived is kept (last 3) so its confirmation still
        counts as evidence of application. At 50 Hz each write was replaced before the serial status snapshot
        confirmed it, so only ~8 of 50 writes/s were ever marked applied and SIM HIL swarm never held an aim
        dwell (bench 2026-11-24). Evidence only: the current pending write and its handling are unchanged."""
        old=self.pending
        if old is None or soft_check.strict() or old.completed or old.fault:return
        superseded=getattr(self,'_superseded',None)
        if superseded is None:superseded=self._superseded=[]
        superseded.append(old);del superseded[:-3]

    def take_superseded_applied(self):
        """(intent, wire_completed_ns) of superseded writes confirmed since the last call."""
        done=getattr(self,'_superseded_done',None) or []
        self._superseded_done=[]
        return done

    def completion(self,now_ns):
        superseded=getattr(self,'_superseded',None)
        if superseded:
            for raw in self.status_cache['outcomes']:
                event=SerialRuntimeOutcome.model_validate_json(json.dumps(raw))
                for old in list(superseded):
                    try:evidence=old.observe(event,now_ns=now_ns)
                    except ValueError:evidence=None;old.fault='invalid outcome'
                    if old.fault or old.dropped:superseded.remove(old);continue
                    if evidence is not None:
                        superseded.remove(old)
                        if not hasattr(self,'_superseded_done'):self._superseded_done=[]
                        self._superseded_done.append((old.intent,evidence.completed_ns))
        if self.pending is None:return None
        status=self.status_cache
        for raw in status['outcomes']:
            event=SerialRuntimeOutcome.model_validate_json(json.dumps(raw))
            if (event.token==self.pending.batch.token and event.batch_sequence==self.pending.batch.sequence
                    and event.reply_confirmed is False):soft_check.check('reply','required motor command reply missing')
            evidence=self.pending.observe(event,now_ns=now_ns)
            if self.pending.fault:raise ValueError(self.pending.fault)
            if getattr(self.pending,'dropped',False):self.pending=None;return None  # never written
            if evidence is not None:
                self.pending=None;return evidence
        return None

    def sample(self,now_ns):
        """Published pose: yaw is the camera-stage estimate (motor minus lost motion, jetson.motion.backlash)."""
        return self._samples(now_ns)[1]

    def _samples(self,now_ns):
        # The owner refreshes before taking publication/decision time. A
        # synchronous status RPC here could acquire samples AFTER that time.
        status=self.status_cache
        if self.status_poller is not None:
            # The poller's newest status (request sent <=30 ms before now_ns, so it predates now_ns): freshness
            # no longer depends on how long the bridge's last loop iteration took (rehearsal 2026-11-23).
            value=self.status_poller.latest(self.POLLER_MAX_AGE_NS,now_ns=now_ns)
            if value is not None:status=self.status_cache=value
        if status.get('fault'):
            if soft_check.strict():raise ValueError('serial fault: '+str(status['fault']))
            soft_check.check('serial_fault',f"serial fault text present: {status['fault']}")
        if status['serial_session']!=self.grant.serial_session or status.get('uncertain'):
            raise ValueError('serial identity/physical state unknown')
        feedback=status['feedback'];envelope=self.grant.envelope
        values={};stamps={};rates={}
        for axis in envelope.axes:
            item=feedback.get(str(axis.address))
            stale=(isinstance(item,(list,tuple)) and len(item)==3 and type(item[0]) is int
                   and all(math.isfinite(v) for v in item[1:]) and not 0<=now_ns-item[0]<=envelope.feedback_max_age_ns)
            if stale and not soft_check.strict():
                # Soft mode: continue on the last known position (user 2026-11-24); real motion reached 100 ms
                # feedback age on the bench and stopped the session.
                soft_check.check('feedback_age',f'stale motor feedback axis {axis.address}: '
                                 f'{(now_ns-item[0])/1e6:.0f} ms')
            elif (not isinstance(item,(list,tuple)) or len(item)!=3 or type(item[0]) is not int
                    or not 0<=now_ns-item[0]<=envelope.feedback_max_age_ns
                    or not all(math.isfinite(v) for v in item[1:])):
                ages={k:(round((now_ns-v[0])/1e6,1) if isinstance(v,(list,tuple)) and v and type(v[0]) is int else None)
                      for k,v in feedback.items()}
                cached=getattr(self,'_refreshed_ns',None)
                raise ValueError(f'missing/stale independent motor feedback (axis {axis.address}; ages ms {ages}; '
                    f'status fetched {None if cached is None else round((now_ns-cached)/1e6,1)} ms ago)')
            values[axis.address]=item[1];stamps[axis.address]=item[0]
            rates[axis.address]=item[2]
        yaw=next(a for a in envelope.axes if a.axis=='yaw');pitch=[a for a in envelope.axes if a.axis=='pitch']
        if len(pitch)==2 and self._pitch_twist_fault(abs(values[pitch[0].address]-values[pitch[1].address]),now_ns):
            soft_check.check('dual_pitch','dual-pitch divergence')
        imu=self._read_imu(now_ns)
        self._slip_check(now_ns,values,yaw,pitch,imu)
        motor_yaw=values[yaw.address];motor_yaw_rate=rates[yaw.address];bl=self.yaw_backlash
        pitch_axis=pitch[0].address
        pitch_stamp=min(stamps[a.address] for a in pitch)
        motor_pitch_rate=rates[pitch_axis]
        strict=soft_check.strict()
        feedback_fresh={a:0<=now_ns-stamp<=envelope.feedback_max_age_ns for a,stamp in stamps.items()}
        self._stage_rates=None;self._stage_imu_ns=None
        if not strict:
            still=(all(feedback_fresh.values()) and not any(self.last_rates)
                   and max(map(abs,rates.values()))<bl.MOVE_RATE_RAD_S)
            self._stage_rates=self._stage_imu.update(imu,tuple(values.values()),
                (motor_yaw_rate if feedback_fresh[yaw.address] else None,
                 motor_pitch_rate if feedback_fresh[pitch_axis] else None),still)
            if self._stage_rates is not None:self._stage_imu_ns=imu.t_ns
        # Moves are segmented on the controller's commanded yaw rate: the step-count rate is a 20 ms finite
        # difference that flickers around zero at rest and split moves (no width measurement, bench 2026-11-25).
        if not strict:
            if bl.imu_gate:
                if self._stage_imu_ns is not None and self._stage_imu_ns!=self._backlash_imu_ns:
                    self._backlash_imu_ns=self._stage_imu_ns
                    bl.observe(self._stage_imu_ns,motor_yaw,self.last_rates[0],self._stage_rates[0],bias_corrected=True)
                elif self._stage_imu_ns is None:
                    bl.observe(now_ns,motor_yaw,self.last_rates[0],None,bias_corrected=True)
            else:
                bl.observe(now_ns,motor_yaw,self.last_controller_rates[0],self._imu_yaw_rate)
        stage_yaw=motor_yaw if strict else bl.stage(motor_yaw)
        d=(1 if motor_yaw_rate>0 else -1) if motor_yaw_rate else 0
        estimated_yaw_rate=0.0 if not strict and bl.fallback_remaining(d,motor_yaw)>1e-4 else motor_yaw_rate
        model=getattr(self,'render_model',None)
        if model is not None:
            commanded=getattr(self,'last_controller_rates',(0.,0.))
            truth=getattr(self,'stage_plant',None)
            if truth is not None and truth.enabled:  # predict the motor; render_pose maps it to the true stage
                model.observe('yaw',stamps[yaw.address],motor_yaw,motor_yaw_rate,commanded[0])
            else:
                model.observe('yaw',stamps[yaw.address],stage_yaw,estimated_yaw_rate,commanded[0])
            model.observe('pitch',stamps[pitch_axis],values[pitch_axis],motor_pitch_rate,commanded[1])
        motor=PoseSample(now_ns,motor_yaw,values[pitch_axis],motor_yaw_rate,motor_pitch_rate,True,
            stamps[yaw.address],pitch_stamp)
        stage_rates=self._stage_rates if self._stage_rates is not None else (estimated_yaw_rate,motor_pitch_rate)
        stage=PoseSample(now_ns,stage_yaw,values[pitch_axis],*stage_rates,True,
            stamps[yaw.address],pitch_stamp)
        return motor,stage

    def render_pose(self,now_ns):
        """Calculated (yaw, pitch, yaw_rate, pitch_rate) for the SIM renderer, or None (jetson.motion.render_model)."""
        model=getattr(self,'render_model',None)
        pose=None if model is None else model.pose(now_ns,getattr(self,'last_controller_rates',(0.,0.)))
        truth=getattr(self,'stage_plant',None)
        if pose is None or truth is None or not truth.enabled:return pose
        return truth.update(now_ns,pose[0],pose[1])

    def render_model_stats(self):
        model=getattr(self,'render_model',None)
        value=None if model is None else model.stats()
        if value is not None and self.yaw_backlash.enabled:value=dict(value,yaw_backlash=self.yaw_backlash.stats())
        return value

    def _read_imu(self,now_ns):
        try:
            imu=None if self.imu is None else self.imu.latest(now_ns)
            if (imu is not None and 0<=now_ns-imu.t_ns<=IMU_MAX_AGE_NS and len(imu.acc)==len(imu.gyro)==3
                    and all(math.isfinite(v) for v in (*imu.acc,*imu.gyro))):
                return imu
        except Exception as exc:  # noqa: BLE001 - a sensor failure falls back to the encoder
            if self.slip_error is None:_LOG.warning('stage IMU unavailable: %r',exc)
            self.slip_error=repr(exc)
        return None

    def _slip_check(self,now_ns,values,yaw,pitch,imu):
        # Warning-only: any failure here is recorded and must never affect motion.
        tun=hil_timing.tuning()
        if not tun.slip_monitor:
            self.stage_lost=None  # off (user 2026-11-26): no slip warnings, no yaw stage stop
        try:
            # axis value -> pitch-up radians, independent of the grant's chosen feedback sign
            ups=[PITCH_UP_COUNT_SIGN.get(x.address,-1)*x.feedback_sign*values[x.address] for x in pitch]
            # The yaw backlash width adapts from the stage IMU yaw rate (backlash.observe). It was computed only
            # inside the slip monitor, which is off since 2026-11-26, so the width never adapted (2026-11-30).
            if imu is not None:
                gx,gy,gz=imu.gyro
                self._imu_yaw_rate=imu_yaw_rate(gx,gz,sum(ups)/len(ups),self.imu_mount)
                box=getattr(self,'blackbox',None)
                if box is not None:  # evidence only: a recording problem must never disable the slip check
                    try:
                        if imu.t_ns!=getattr(self,'_bb_imu_ns',None):
                            self._bb_imu_ns=imu.t_ns
                            box.record('imu',imu_t_ns=imu.t_ns,gyro=[round(v,4) for v in imu.gyro],yaw_rate=self._imu_yaw_rate)
                    except Exception:  # noqa: BLE001
                        pass
            else:self._imu_yaw_rate=None
            if not tun.slip_monitor and not tun.coupling_warning:return
            t=now_ns/1e9;warnings=[]
            if imu is not None and tun.coupling_warning:
                # Warn-only loose pitch coupling (user 2026-11-29), independent of the slip monitor.
                if getattr(self,'pitch_coupling',None) is None:
                    from common.gimbal.slip_monitor import PitchCouplingMonitor
                    self.pitch_coupling=PitchCouplingMonitor(min_ratio=tun.coupling_min_ratio,
                        creep_rad=math.radians(tun.coupling_creep_deg))
                ax,ay,az=imu.acc
                for w in self.pitch_coupling.update(t,sum(ups)/len(ups),imu_pitch_up_rad(ax,ay,az,self.imu_mount)):
                    self.slip_warnings.append(w.message());_LOG.warning('COUPLING %s',w.message())
                del self.slip_warnings[:-8]
            if not tun.slip_monitor:return
            if imu is not None:
                ax,ay,az=imu.acc;gx,gy,gz=imu.gyro
                warnings+=self.pitch_slip.update(t,ups[0],ups[-1],imu_pitch_up_rad(ax,ay,az,self.imu_mount),
                    math.sqrt(gx*gx+gy*gy+gz*gz))
                warnings+=self.yaw_slip.update(t,values[yaw.address],self._imu_yaw_rate)
            elif len(pitch)==2:
                warnings+=self.pitch_slip.update(t,ups[0],ups[1])
            for w in warnings:
                self.slip_warnings.append(w.message());_LOG.warning('SLIP %s',w.message())
                if getattr(w,'hard',False):self.stage_lost=w.message()
            del self.slip_warnings[:-8]
        except Exception as exc:  # noqa: BLE001
            if self.slip_error is None:_LOG.warning('slip monitor disabled: %r',exc)
            self.slip_error=repr(exc)

    def _pitch_twist_fault(self,twist,now_ns):
        envelope=self.grant.envelope
        if envelope.pitch_divergence_hard_rad is None:return twist>envelope.pitch_divergence_rad
        if twist>envelope.pitch_divergence_hard_rad:return True
        if twist<=envelope.pitch_divergence_rad:
            self.twist_since=None;return False
        if self.twist_since is None:self.twist_since=now_ns
        return now_ns-self.twist_since>envelope.pitch_divergence_transient_ns

    @property
    def STOP_REUSE_NS(self):return hil_timing.tuning().ns('stop_reuse_ms')

    def stop(self,now_ns):
        # Repeated stops while already stopped (permit lapse, watchdog) re-used to call the serial owner every
        # bridge loop (40-64 ms each), which made the next permit arrive stale. Once confirmed, and with motion
        # blocked since (stop_requested), the confirmation is reused for up to 150 ms.
        last=getattr(self,'_stop_confirmed_ns',None)
        if self.stop_requested and last is not None and 0<=self.clock()-last<=self.STOP_REUSE_NS:
            return StopEvidence(True,'serial stopped')
        self.moved_since_proof=False
        self.stop_requested=True;self.activated=False;self.pending=None;self.last_rates=(0.,0.);self.last_command_ns=None
        self.last_controller_rates=self._ramped_rates=(0.,0.)
        self.last_issued_ns=None
        self.f5_null=None;self.f5_ref=None
        self._stop_confirmed_ns=None
        status=self.serial.stop()
        confirmed=(status.get('stopped') is True and status.get('serial_session')==self.grant.serial_session)
        if not confirmed and not soft_check.strict():
            # Soft mode: the stop was sent; its proof is a warning only (user 2026-11-24). A different serial
            # session means the serial owner restarted, which ended the old session's motion itself.
            soft_check.check('stop_proof',f"stop not confirmed (serial session "
                f"{'restarted' if status.get('serial_session')!=self.grant.serial_session else 'same'}, "
                f"last F1 replies {status.get('f1_last')})")
            confirmed=True
        if confirmed:self._stop_confirmed_ns=self.clock()
        return StopEvidence(confirmed,'serial stopped' if confirmed else 'STOP UNCONFIRMED')

    def pause(self):
        self.pending=None;self.last_rates=(0.,0.);self.last_command_ns=None;self.last_issued_ns=None
        self.last_controller_rates=self._ramped_rates=(0.,0.)
        self.f5_null=None;self.f5_ref=None
        # The stop goes to the drivers at once; its proof gates resume (serial resume requires it), not the
        # pause call. Waiting here blocked the bridge loop ~30 ms and staled feedback (rehearsal 2026-11-23).
        # F7 only if a moving command went out since the last proof; hold targets keep the motors put.
        self.serial.pause(hold_only=not getattr(self,'moved_since_proof',True))
        self.moved_since_proof=False

    def resume(self):self.serial.resume()
