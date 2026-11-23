"""Scoped real adapter: existing F6 codec, measured feedback, actual receipts.

No serial open, enables, sensor readers or GPIO. The injected sole serial owner
may be a deterministic fake or the separately authorized serial service.
"""
import math
import json
import logging

from common.serial_io.runtime_fence import SerialRuntimeBatch,SerialRuntimeLease,TimedSerialWrite,SerialRuntimeOutcome
from jetson.motion.backends import PoseSample,StopEvidence
from jetson.motion.serial_application import SerialMotionApplication
from common.gimbal.slip_monitor import ImuMount,PitchSlipMonitor,YawSlipMonitor,imu_pitch_up_rad,imu_yaw_rate

_LOG=logging.getLogger(__name__)
PITCH_A_ADDRESS=2  # physical rule (bench 2026-11-22): +A counts = pitch DOWN
# Counts direction that physically raises pitch, per motor (A and B are mounted mirrored). Single-motor
# pitch (user 2026-11-23: B drives, A only shares parked holds) uses B alone.
PITCH_UP_COUNT_SIGN={2:-1,3:1}


class RealMotionBackend:
    kind='real'
    def __init__(self,serial,grant,*,bridge_session,clock,imu=None):
        self.serial,self.grant,self.clock=serial,grant,clock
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
        self.pitch_slip=PitchSlipMonitor();self.yaw_slip=YawSlipMonitor()
        self.slip_warnings=[];self.slip_error=None
        self.refresh()

    REFRESH_REUSE_NS=8_000_000

    def refresh(self,reuse=False):
        # reuse=True (apply's pre-check): keep a status under 8 ms old. apply() and the loop's poll() both
        # refreshed, each RPC waiting for the serial owner's bus transaction, so controller intents (50 ms
        # TTL) expired (rehearsal 2026-11-23). The loop's own poll always refreshes.
        now=self.clock();last=getattr(self,'_refreshed_ns',None)
        if (reuse and last is not None and 0<=now-last<self.REFRESH_REUSE_NS
                and getattr(self,'status_cache',None) is not None):
            return
        self.status_cache=self.serial.status();self._refreshed_ns=self.clock()

    def _lease(self,token,now_ns,expires_ns):
        self.revision+=1
        return SerialRuntimeLease(serial_session=self.grant.serial_session,bridge_session=self.bridge_session,
            token=token,revision=self.revision,issued_ns=now_ns,expires_ns=expires_ns,
            addresses=self.grant.envelope.addresses)

    def prepare(self,token,now_ns):
        if token.backend!='real':raise ValueError('real token required')
        self.sample(now_ns)  # no pose substitution or unqualified origin
        self.token=token;self.stop_requested=False

    def renew(self,now_ns,expires_ns):
        if not self.activated:
            t0=self.clock()
            if not self.serial.stop().get('stopped'):raise ValueError('activation stop unconfirmed')
            t1=self.clock();expires=min(expires_ns,self.grant.expires_ns)
            if t1>=expires:
                raise ValueError(f'permit window elapsed before activation: arrived {(t0-now_ns)/1e6:.1f} ms '
                    f'after handling began, stop check {(t1-t0)/1e6:.1f} ms, {(t1-expires)/1e6:.1f} ms past expiry '
                    f'(window {(expires-now_ns)/1e6:.1f} ms)')
            self.serial.activate(self._lease(self.token,t1,expires))
            self.activated=True
        else:self.serial.renew(self._lease(self.token,now_ns,min(expires_ns,self.grant.expires_ns)))

    def apply(self,command,now_ns):
        if command.token!=self.token or self.stop_requested:raise ValueError('backend token revoked/differs')
        pose=self.sample(now_ns);envelope=self.grant.envelope
        rates=(command.intent.yaw_rate_rad_s,command.intent.pitch_rate_rad_s)
        if max(map(abs,rates))>envelope.rate_limit:raise ValueError('rate exceeds approved envelope')
        # Reject an acceleration violation rather than silently changing a demand.
        if self.last_command_ns is not None:
            dt=(now_ns-self.last_command_ns)/1e9
            if dt<=0 or any(abs(new-old)>envelope.acceleration_limit*dt+1e-9
                    for new,old in zip(rates,self.last_rates)):
                raise ValueError('acceleration exceeds approved envelope')
        elif any(rates):
            # The first command gets at most one 20ms controller period.
            if max(map(abs,rates))>envelope.acceleration_limit*.02:
                raise ValueError('first command exceeds approved acceleration')
        if envelope.actuation=='f5_lead':return self._apply_f5(command,rates,pose,now_ns)
        from common.gimbal.f6_speed import f6_level_for_rate,f6_level_speed_rad_s
        # Reserve the measured quantized pulse, which can be faster than a
        # small demand. Never use the unquantized request as a travel bound.
        actual={a.address:a.motor_sign*f6_level_speed_rad_s(f6_level_for_rate(
            rates[a.axis=='pitch']*a.motor_sign,a.gear_ratio,envelope.rate_limit),a.gear_ratio)
            for a in envelope.axes}
        positions=(pose.yaw,pose.pitch)
        feedback_age=max(now_ns-pose.yaw_sample_ns,now_ns-pose.pitch_sample_ns)/1e9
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
            max_rate=envelope.rate_limit,runtime_ms=envelope.runtime_ms)) for a in envelope.axes)
        self.sequence+=1
        batch=SerialRuntimeBatch(serial_session=self.grant.serial_session,bridge_session=self.bridge_session,
            token=self.token,sequence=self.sequence,issued_ns=now_ns,
            expires_ns=min(command.intent.valid_until_monotonic_ns,self.grant.expires_ns),writes=writes)
        self.pending=SerialMotionApplication(command,batch,addresses=envelope.addresses)
        self.serial.motion(batch)
        self.last_rates=rates;self.last_command_ns=now_ns
        return self.pending.submission

    F5_NULL_CHECK_NS=150_000_000
    F5_NULL_TOLERANCE_COUNTS=10
    F5_TRACK_RAD=0.035  # ~2 deg static allowance: loaded standing error was <= ~0.7 deg on the bench
    F5_TRACK_LAG_S=0.15  # plus |rate| x this: pitch starts ~35-60 ms late (bench 2026-11-22)

    def _apply_f5(self,command,rates,pose,now_ns):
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
        margin=envelope.stop_margin_rad+envelope.rate_limit*feedback_age
        limits={'yaw':(envelope.yaw_min+margin,envelope.yaw_max-margin),
                'pitch':(envelope.pitch_min+margin,envelope.pitch_max-margin)}
        for a in envelope.axes:
            low,high=limits[a.axis]
            if not low<=positions[a.address]<=high:raise ValueError('axis outside approved travel margin')
        lead_ns=envelope.runtime_ms*1_000_000
        if self.f5_null!='verified':
            if self.f5_null is None:
                self.f5_null=dict(ref=dict(positions),since=now_ns)
                self.f5_ref=dict(positions);self.f5_ref_ns=now_ns
            tolerance={a.address:self.F5_NULL_TOLERANCE_COUNTS*abs(f5._scale(a)) for a in envelope.axes}
            if any(abs(positions[k]-v)>tolerance[k] for k,v in self.f5_null['ref'].items()):
                raise ValueError('F5 null move: a motor moved, F5 and feedback coordinates differ')
            if now_ns-self.f5_null['since']<self.F5_NULL_CHECK_NS:
                axis_rates={a.address:0. for a in envelope.axes};rates=(0.,0.)
            else:
                self.f5_null='verified'
                # Dual pitch: B follows A's reference in the shared axis frame, not its own reading.
                # Seeding each motor from its own reading preserved any A/B offset sitting in the
                # couplings' play, and offsets random-walked ~1.3 deg over a bench session (2026-11-23).
                pitch=[x for x in envelope.axes if x.axis=='pitch']
                if len(pitch)==2:
                    lead=next((x for x in pitch if x.address==PITCH_A_ADDRESS),pitch[0])
                    for x in pitch:self.f5_ref[x.address]=self.f5_ref[lead.address]
        if self.f5_null=='verified':
            axis_rates={a.address:rates[a.axis=='pitch'] for a in envelope.axes}
        dt=max(0.,(now_ns-self.f5_ref_ns)/1e9);self.f5_ref_ns=now_ns
        writes=[]
        for a in envelope.axes:
            rate=axis_rates[a.address];low,high=limits[a.axis]
            ref=min(high,max(low,self.f5_ref[a.address]+rate*dt));self.f5_ref[a.address]=ref
            if abs(ref-positions[a.address])>self.F5_TRACK_RAD+abs(rate)*self.F5_TRACK_LAG_S:
                raise ValueError('F5 reference/encoder divergence (stall, collision or slip)')
            target=min(high,max(low,ref+rate*lead_ns/1e9))
            speed=f5.rate_to_rpm(a,rate) or 1  # zero rate: hold at the latched reference
            writes.append(TimedSerialWrite(address=a.address,function=245,lead_ns=lead_ns,
                payload=f5.encode_payload(speed,envelope.accel_byte,f5.rad_to_counts(a,target))))
        self.sequence+=1
        batch=SerialRuntimeBatch(serial_session=self.grant.serial_session,bridge_session=self.bridge_session,
            token=self.token,sequence=self.sequence,issued_ns=now_ns,
            expires_ns=min(command.intent.valid_until_monotonic_ns,self.grant.expires_ns),writes=tuple(writes))
        self.pending=SerialMotionApplication(command,batch,addresses=envelope.addresses)
        self.serial.motion(batch)
        self.last_rates=rates;self.last_command_ns=now_ns
        return self.pending.submission

    def completion(self,now_ns):
        if self.pending is None:return None
        status=self.status_cache
        for raw in status['outcomes']:
            event=SerialRuntimeOutcome.model_validate_json(json.dumps(raw))
            if (event.token==self.pending.batch.token and event.batch_sequence==self.pending.batch.sequence
                    and event.reply_confirmed is False):raise ValueError('required motor command reply missing')
            evidence=self.pending.observe(event,now_ns=now_ns)
            if self.pending.fault:raise ValueError(self.pending.fault)
            if evidence is not None:
                self.pending=None;return evidence
        return None

    def sample(self,now_ns):
        # The owner refreshes before taking publication/decision time. A
        # synchronous status RPC here could acquire samples AFTER that time.
        status=self.status_cache
        if status.get('fault'):raise ValueError('serial fault: '+str(status['fault']))
        if status['serial_session']!=self.grant.serial_session or status.get('uncertain'):
            raise ValueError('serial identity/physical state unknown')
        feedback=status['feedback'];envelope=self.grant.envelope
        values={};stamps={};rates={}
        for axis in envelope.axes:
            item=feedback.get(str(axis.address))
            if (not isinstance(item,(list,tuple)) or len(item)!=3 or type(item[0]) is not int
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
            raise ValueError('dual-pitch divergence')
        self._slip_check(now_ns,values,yaw,pitch)
        return PoseSample(now_ns,values[yaw.address],values[pitch[0].address],rates[yaw.address],rates[pitch[0].address],True,
            stamps[yaw.address],min(stamps[a.address] for a in pitch))

    def _slip_check(self,now_ns,values,yaw,pitch):
        # Warning-only: any failure here is recorded and must never affect motion.
        try:
            # axis value -> pitch-up radians, independent of the grant's chosen feedback sign
            ups=[PITCH_UP_COUNT_SIGN.get(x.address,-1)*x.feedback_sign*values[x.address] for x in pitch]
            imu=None if self.imu is None else self.imu.latest(now_ns)
            t=now_ns/1e9;warnings=[]
            if imu is not None:
                ax,ay,az=imu.acc;gx,gy,gz=imu.gyro
                warnings+=self.pitch_slip.update(t,ups[0],ups[-1],imu_pitch_up_rad(ax,ay,az,self.imu_mount),
                    math.sqrt(gx*gx+gy*gy+gz*gz))
                pitch_up=sum(ups)/len(ups)
                warnings+=self.yaw_slip.update(t,values[yaw.address],imu_yaw_rate(gx,gz,pitch_up,self.imu_mount))
            elif len(pitch)==2:
                warnings+=self.pitch_slip.update(t,ups[0],ups[1])
            for w in warnings:
                self.slip_warnings.append(w.message());_LOG.warning('SLIP %s',w.message())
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

    STOP_REUSE_NS=150_000_000

    def stop(self,now_ns):
        # Repeated stops while already stopped (permit lapse, watchdog) re-used to call the serial owner every
        # bridge loop (40-64 ms each), which made the next permit arrive stale. Once confirmed, and with motion
        # blocked since (stop_requested), the confirmation is reused for up to 150 ms.
        last=getattr(self,'_stop_confirmed_ns',None)
        if self.stop_requested and last is not None and 0<=self.clock()-last<=self.STOP_REUSE_NS:
            return StopEvidence(True,'serial stopped')
        self.stop_requested=True;self.activated=False;self.pending=None;self.last_rates=(0.,0.);self.last_command_ns=None
        self.f5_null=None;self.f5_ref=None
        self._stop_confirmed_ns=None
        status=self.serial.stop()
        confirmed=(status.get('stopped') is True and status.get('serial_session')==self.grant.serial_session)
        if confirmed:self._stop_confirmed_ns=self.clock()
        return StopEvidence(confirmed,'serial stopped' if confirmed else 'STOP UNCONFIRMED')

    def pause(self):
        self.pending=None;self.last_rates=(0.,0.);self.last_command_ns=None
        self.f5_null=None;self.f5_ref=None
        # The stop goes to the drivers at once; its proof gates resume (serial resume requires it), not the
        # pause call. Waiting here blocked the bridge loop ~30 ms and staled feedback (rehearsal 2026-11-23).
        self.serial.pause()

    def resume(self):self.serial.resume()
