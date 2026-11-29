"""Source-scoped controller composition for normal Camera and software SIM.

No transport or hardware driver imports. The service wrapper owns clocks and
I/O; this session uses the existing V2 assembler/PID/estimator, not a new PID.
"""
from __future__ import annotations
from common import hil_timing

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from common.control import ControlConfig, LaserMountConfig
from common.perception import PerceptionSnapshotV2
from common.runtime_state import MotionIntent, MotionPose, RuntimeToken
from common.schemas import ManualControlState
from common.runtime_telemetry import RuntimeControlTelemetry,RuntimeEngagement
from jetson.control_observation import ControlObservationAssembler
from jetson.control.pid import AxisPIDConfig, BasicPID
from jetson.control.timing import ClockBounds
from jetson.control.video_controller import VideoControllerCore, VideoControllerPolicy
from jetson.control.diagnostics import build_diagnostics
from jetson.control.engagement import EngagementMonitor


def _travel_bounds(raw, gimbal):
    if raw.get('travel_absolute') is not True:
        return {}
    def bound(key):
        value = gimbal.get(key)
        return None if value is None else float(value)
    return dict(travel_absolute=True, **{k: bound(k) for k in ('yaw_min_rad', 'yaw_max_rad', 'pitch_min_rad', 'pitch_max_rad')})


def _optional(value):
    return None if value is None else float(value)


@dataclass(frozen=True)
class ResidentControlProfile:
    yaw_kp: float = 2.5
    pitch_kp: float = 2.5
    rate_limit: float = .8
    acceleration_limit: float = 4.
    # Per-axis overrides of acceleration_limit (bench 2026-11-25: yaw stalls/loses steps above ~1 rad/s^2, while
    # pitch at 1 rad/s^2 over-runs its stops and limit-cycles). None = the shared acceleration_limit.
    yaw_acceleration_limit: float | None = None
    pitch_acceleration_limit: float | None = None
    # Soft error deadbands per axis (see AxisPIDConfig.deadband_rad); 0 = none.
    yaw_deadband_rad: float = 0.
    pitch_deadband_rad: float = 0.
    feedforward_scale: float = 0.
    predict: float = 0.
    max_travel_rad: float = 3.
    source_clock: str = 'jetson_monotonic'
    max_capture_age_ms: int = 150
    manual_rate_limit: float = .5
    manual_acceleration_limit: float = 2.
    coast_s: float | None = None
    idle_return_s: float | None = None
    idle_return_rate: float = .3
    feedforward_accel_sigma: float = .4
    # 'imu' = the feedforward's camera pose from the stage gyro (controller.camera.feedforward_pose_source, camera
    # source only, 2026-11-29); 'stage' = the pose the SIM renderer draws (SIM, SIM HIL since the SIM stage model:
    # the SIM image shows the stage, not the motor); 'encoder' = the motor encoders.
    feedforward_pose_source: str = 'encoder'
    # Absolute per-axis travel (user 2026-11-24: yaw free, pitch -10..45 deg) instead of the radius about the
    # start pose; a None bound is unbounded. From gimbal.{yaw,pitch}_{min,max}_rad when controller.travel_absolute.
    travel_absolute: bool = False
    yaw_min_rad: float | None = None
    yaw_max_rad: float | None = None
    pitch_min_rad: float | None = None
    pitch_max_rad: float | None = None

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name in ('source_clock', 'travel_absolute', 'feedforward_pose_source') or value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
        if self.source_clock not in ('jetson_monotonic', 'pc_monotonic'):
            raise ValueError('unsupported source clock')
        if self.feedforward_pose_source not in ('encoder', 'imu', 'stage'):
            raise ValueError("feedforward_pose_source must be 'encoder', 'imu' or 'stage'")
        if not (0 <= self.yaw_kp <= 20 and 0 <= self.pitch_kp <= 20):
            raise ValueError('PID gains must be in [0,20]')
        if not (0 < self.rate_limit <= 1 and 0 < self.acceleration_limit <= 20):
            raise ValueError('invalid rate/acceleration envelope')
        for value in (self.yaw_acceleration_limit, self.pitch_acceleration_limit):
            if value is not None and not 0 < value <= 20:
                raise ValueError('invalid per-axis acceleration limit')
        if not (0 <= self.yaw_deadband_rad <= .1 and 0 <= self.pitch_deadband_rad <= .1):
            raise ValueError('deadband must be in [0, 0.1] rad')
        if not (0 <= self.feedforward_scale <= 1 and 0 <= self.predict <= 1):
            raise ValueError('feedforward/prediction scales must be in [0,1]')
        if not (0 < self.max_travel_rad <= math.pi and 0 < self.max_capture_age_ms <= 250):
            raise ValueError('invalid travel/capture-age envelope')
        if not (0 < self.manual_rate_limit <= 1 and 0 < self.manual_acceleration_limit <= 20
                and 0 < self.idle_return_rate <= 1 and 0 < self.feedforward_accel_sigma <= 20):
            raise ValueError('invalid manual/return/estimator limits')
        for low, high in ((self.yaw_min_rad, self.yaw_max_rad), (self.pitch_min_rad, self.pitch_max_rad)):
            if low is not None and high is not None and not low < high:
                raise ValueError('travel bounds must be ordered')
        for name in ('coast_s', 'idle_return_s'):
            value = getattr(self, name)
            if value is not None and not 0 < value <= (2 if name == 'coast_s' else 60):
                raise ValueError(f'invalid {name}')

    @classmethod
    def from_config(cls, config, *, source_clock):
        raw=config['controller']
        return cls(yaw_kp=float(raw['yaw_kp']),pitch_kp=float(raw['pitch_kp']),
            rate_limit=float(raw['rate_limit_rad_s']),acceleration_limit=float(raw.get('accel_limit_rad_s2',3.5)),
            yaw_acceleration_limit=_optional(raw.get('yaw_accel_limit_rad_s2')),
            pitch_acceleration_limit=_optional(raw.get('pitch_accel_limit_rad_s2')),
            yaw_deadband_rad=float(raw.get('yaw_deadband_rad',0.)),pitch_deadband_rad=float(raw.get('pitch_deadband_rad',0.)),
            feedforward_scale=float(raw.get('feedforward_scale',0)),predict=float(raw.get('predict',0)),
            max_travel_rad=float(raw['max_travel_rad']),source_clock=source_clock,
            max_capture_age_ms=int(raw.get('max_capture_age_ms',150)),
            manual_rate_limit=float(raw.get('manual_rate_limit_rad_s',.5)),
            manual_acceleration_limit=float(raw.get('manual_accel_limit_rad_s2',2)),
            coast_s=raw.get('coast_s'),idle_return_s=raw.get('idle_return_s'),
            idle_return_rate=float(raw.get('idle_return_rate_rad_s',.3)),
            feedforward_accel_sigma=float(raw.get('feedforward_accel_sigma_rad_s2',.4)),
            feedforward_pose_source=str(raw.get('feedforward_pose_source','encoder')),
            **_travel_bounds(raw,config.get('gimbal') or {}))

    @classmethod
    def sim_hil_from_config(cls, config):
        """SIM HIL profile: the real-gimbal profile with the SIM feedforward pose source
        (controller.sim_hil_feedforward_pose_source; 'stage' = the rendered stage pose, 2026-11-29)."""
        from dataclasses import replace
        profile = cls.real_from_config(config, source_clock='pc_monotonic')
        return replace(profile, feedforward_pose_source=str(
            (config.get('controller') or {}).get('sim_hil_feedforward_pose_source', 'encoder')))

    @classmethod
    def real_from_config(cls, config, *, source_clock):
        """Profile for the REAL motors (camera real, SIM HIL): controller.hil_rate_limit_rad_s, when set, replaces
        rate_limit_rad_s (user 2026-11-25: automatic max 0.5 rad/s on the gimbal), which keeps capping the software
        SIM mount."""
        raw = dict(config['controller'])
        if raw.get('hil_rate_limit_rad_s') is not None:
            raw['rate_limit_rad_s'] = raw['hil_rate_limit_rad_s']
        return cls.from_config(dict(config, controller=raw), source_clock=source_clock)

    @classmethod
    def camera_from_config(cls, config):
        """Camera-source profile: controller.camera overrides the shared real-gimbal gains (bench 2026-11-25:
        pitch Kp 7, best in SIM HIL, oscillates on the camera loop, where stage slack is in the measurement)."""
        raw = dict(config['controller'])
        raw.update(raw.pop('camera', None) or {})
        return cls.real_from_config(dict(config, controller=raw), source_clock='jetson_monotonic')

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def core(self, *, active: bool):
        yaw = AxisPIDConfig(self.yaw_kp, 0., 0., 0., self.rate_limit,
                            self.acceleration_limit if self.yaw_acceleration_limit is None else self.yaw_acceleration_limit,
                            self.yaw_deadband_rad)
        pitch = AxisPIDConfig(self.pitch_kp, 0., 0., 0., self.rate_limit,
                              self.acceleration_limit if self.pitch_acceleration_limit is None else self.pitch_acceleration_limit,
                              self.pitch_deadband_rad)
        if self.source_clock not in ('jetson_monotonic', 'pc_monotonic'):
            raise ValueError('unsupported source clock')
        return VideoControllerCore(BasicPID(yaw, pitch), VideoControllerPolicy(
            feedforward_scale=self.feedforward_scale, predict=self.predict,
            live_authorized=active, max_travel_rad=self.max_travel_rad,
            travel_bounds_rad=((self.yaw_min_rad, self.yaw_max_rad), (self.pitch_min_rad, self.pitch_max_rad))
                if self.travel_absolute else None,
            max_capture_age_ns=self.max_capture_age_ms*1_000_000,
            manual_rate_limit_rad_s=min(self.manual_rate_limit,self.rate_limit),
            manual_accel_limit_rad_s2=self.manual_acceleration_limit,
            coast_ns=None if self.coast_s is None else int(self.coast_s*1e9),
            idle_return_after_ns=None if self.idle_return_s is None else int(self.idle_return_s*1e9),
            idle_return_rate_rad_s=min(self.idle_return_rate,self.rate_limit),
            feedforward_accel_sigma_rad_s2=self.feedforward_accel_sigma,
            source_clock_domain=self.source_clock,
            feedforward_pose_source=self.feedforward_pose_source))


class ResidentController:
    def __init__(self, token: RuntimeToken, control: ControlConfig,
                 profile: ResidentControlProfile, *, active: bool = False,
                 laser_mount: LaserMountConfig | None = None,config_digest:str | None=None):
        if token.profile_digest != profile.digest: raise ValueError('control profile mismatch')
        self.token, self.profile = token, profile
        self.assembler = ControlObservationAssembler(control, laser_mount=laser_mount)
        self.core = profile.core(active=active)
        self.last_snapshot_sequence = -1
        self.last_snapshot_time = -1
        self.last_pose_time = -1
        self.last_now_ns = -1
        self.clock_mapping = None
        self.config_digest=config_digest
        self.frame_size_px=control.frame_size
        self.engagement=EngagementMonitor()
        self.last_telemetry=None
        self.hil_ready=False
        self.hil_fault=None
        self._hil_last_on_time_ns=None
        self._hil_last_on_time_frame_id=None
        self._hil_invalid_since_ns=None
        self.hil_hold_reason=None

    @property
    def HIL_HOLD_GRACE_NS(self):return hil_timing.limits().ns('pose_hold_grace_ms')

    def observe(self, snapshot: PerceptionSnapshotV2, *, now_ns: int):
        frame = snapshot.frame
        if (frame.tracker_session != self.token.source_session
                or frame.source_clock_domain != self.profile.source_clock
                or snapshot.sequence <= self.last_snapshot_sequence
                or frame.source_time_ns <= self.last_snapshot_time):
            return False
        self.last_snapshot_sequence, self.last_snapshot_time = snapshot.sequence, frame.source_time_ns
        self.assembler.update_perception_snapshot(snapshot, received_at=now_ns/1e9)
        return True

    def pose(self, pose: MotionPose, *, now_ns: int):
        if pose.token != self.token: return False
        if pose.modelled:return False  # measured poses only; the calculated pose is for the SIM renderer
        if self.token.backend=='real' and pose.state.hardware_available is not True:return False
        samples = (pose.state.pan_sample_monotonic_ns, pose.state.tilt_sample_monotonic_ns)
        if (pose.state.state_monotonic_ns > now_ns
                or min(samples) <= self.last_pose_time
                or any(not 0 <= now_ns-t <= hil_timing.limits().ns('feedback_max_age_ms') for t in samples)):
            return False
        if not self.core.observe_cam_state(pose.state):return False
        self.last_pose_time = min(samples)
        self.assembler.update_cam_state(pose.state, received_at=min(samples)/1e9)
        if pose.clock_mapping is not None:
            mapping=pose.clock_mapping
            if 0<=now_ns-mapping.observed_jetson_ns<=150_000_000:
                self.clock_mapping=ClockBounds(mapping.offset_min_ns,mapping.offset_max_ns,
                    mapping.observed_jetson_ns,mapping.max_drift_ppm)
        return True

    def imu(self, sample, *, now_ns: int):
        """One stage-IMU sample (the motion owner's publication, same host clock); used only by a profile with
        feedforward_pose_source 'imu'. Samples from the future or older than 100 ms are ignored."""
        try:
            t_ns = int(sample['t_ns']); acc = sample['acc']; gyro = sample['gyro']
        except (KeyError, TypeError, ValueError):
            return False
        if not 0 <= now_ns - t_ns <= 100_000_000:
            return False
        return self.core.observe_imu(t_ns, acc, gyro)

    def stage_pose(self, pose, *, now_ns: int):
        """The SIM renderer's pose (bridge render stream: the camera stage of the SIM stage model); used only by a
        profile with feedforward_pose_source 'stage'. Same host clock; samples from the future or older than
        100 ms are ignored."""
        if pose.token != self.token:
            return False
        t_ns = pose.state.state_monotonic_ns
        if not 0 <= now_ns - t_ns <= 100_000_000:
            return False
        return self.core.observe_stage_pose(t_ns, pose.state.pan, pose.state.tilt)

    def panel(self, panel: ManualControlState, *, now_ns: int):
        if not panel.control_cmd_valid:
            panel = panel.model_copy(update={'control_cmd_enabled':False})
        self.assembler.update_manual_state(panel, received_at=now_ns/1e9)

    def tick(self, *, now_ns: int, clock: ClockBounds | None = None,
             allow_pose_clock:bool=True,clock_reason:str | None=None):
        if now_ns < self.last_now_ns: raise ValueError('controller clock regressed')
        self.last_now_ns = now_ns
        observation = self.assembler.build(now=now_ns/1e9)
        if self.profile.source_clock == 'jetson_monotonic':
            clock=ClockBounds.identity(now_ns);clock_reason='same_host'
        elif clock is None and allow_pose_clock:
            clock=self.clock_mapping
            clock_reason='pose_clock_mapping' if clock is not None else 'clock_unavailable'
        elif clock_reason is None:
            clock_reason='source_clock_mapping' if clock is not None else 'clock_unavailable'
        if self.token.backend=='real':
            from jetson.control.timing import FrameTimingEvidence,verify_frame_timing
            fields=(observation.source_time_ns,observation.frame_received_time_ns,observation.frame_observed_time_ns)
            reason='source timing unavailable'
            valid=False
            if all(v is not None for v in fields):
                verdict=verify_frame_timing(FrameTimingEvidence(frame_id=observation.source_frame_id,
                    identity_verified=observation.source_identity_verified is True,pc_source_ns=fields[0],
                    jetson_received_ns=fields[1],jetson_observed_ns=fields[2],jetson_decision_ns=now_ns),clock,
                    max_clock_sample_age_ns=150_000_000,max_capture_age_ns=self.profile.max_capture_age_ms*1_000_000)
                valid=verdict.valid and observation.gimbal.valid
                reason=verdict.reason if not verdict.valid else 'physical pose unavailable'
            if valid and self.hil_fault is None:
                self.hil_ready=True;self._hil_invalid_since_ns=None;self.hil_hold_reason=None
                if observation.source_frame_id != self._hil_last_on_time_frame_id:
                    self._hil_last_on_time_ns=now_ns
                    self._hil_last_on_time_frame_id=observation.source_frame_id
            elif self.hil_ready and self.hil_fault is None:
                coast_ns=None if self.profile.coast_s is None else int(self.profile.coast_s*1e9)
                late_grace=(all(v is not None for v in fields)
                    and verdict.capture_too_old and observation.gimbal.valid
                    and self.core.pid.frame_timing(observation,clock).capture_too_old
                    and coast_ns is not None and self._hil_last_on_time_ns is not None
                    and 0 <= now_ns-self._hil_last_on_time_ns <= coast_ns)
                if not late_grace:
                    # A short gap (a pause's F7 bus block, one late pose) holds at zero; only a gap longer than
                    # HIL_HOLD_GRACE_NS latches the fault (rehearsal 2026-11-23: one 60 ms pose gap ended the
                    # session). The bridge independently refuses motion on stale feedback.
                    # Only a stale physical pose holds (frame timing has its own coasting grace above; clock
                    # loss and other timing faults still latch at once).
                    from common import soft_check
                    if not soft_check.strict():
                        # Soft mode (nothing latches, user 2026-11-24): hold at zero rate until timing/pose is
                        # valid again, then resume. A 0.5 s controller stall latched 'capture too old' and ended
                        # the session (bench 2026-11-24); the SIM HIL clock-staleness latch was the same path.
                        if self.hil_hold_reason!=reason:soft_check.check('controller_hold',f'HIL hold: {reason}')
                        self.hil_hold_reason=reason
                    elif reason!='physical pose unavailable':self.hil_fault=reason
                    else:
                        if self._hil_invalid_since_ns is None:self._hil_invalid_since_ns=now_ns
                        if now_ns-self._hil_invalid_since_ns>self.HIL_HOLD_GRACE_NS:self.hil_fault=reason
                        else:self.hil_hold_reason=reason
        decision = self.core.decide(observation, clock)
        if self.token.backend=='real' and self.hil_fault is not None:
            decision=replace(decision,intent=decision.intent.model_copy(update={
                'yaw_rate_rad_s':0.,'pitch_rate_rad_s':0.,'reason':'hil_source_fault'}))
        elif self.token.backend=='real' and self.hil_hold_reason is not None:
            decision=replace(decision,intent=decision.intent.model_copy(update={
                'yaw_rate_rad_s':0.,'pitch_rate_rad_s':0.,'reason':'hil_source_hold'}))
        event=self.engagement.update(observation,decision.intent,
            steering_track_id=self.core.pid.track_id if decision.intent.reason=='coasting' else None)
        diagnostics=build_diagnostics(observation,decision,feedforward_scale=self.profile.feedforward_scale,
            created_monotonic_ns=now_ns,frame_size_px=self.frame_size_px,
            engagement=self.engagement.last,config_digest=self.config_digest)
        self.last_telemetry=RuntimeControlTelemetry(token=self.token,observation=observation,
            intent=decision.intent,diagnostics=diagnostics,clock_reason=clock_reason,
            engagement=None if event is None else RuntimeEngagement.model_validate(event))
        return MotionIntent(token=self.token, intent=decision.intent), decision
