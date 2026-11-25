"""Read-only panel indications; no GPIO, actuator commands or remote-clock maths."""

from dataclasses import dataclass
import json
import math

from common.perception import PerceptionSnapshotV2, perception_snapshot_from_json
from common.schemas import CamState
from common.control_activity import ActivityCache, ActivityEnvelope, SimActivityRelay


@dataclass(frozen=True)
class IndicatorState:
    fire_control_lamp: bool = False
    safety_lamp: bool = False
    yellow_light: bool = False
    red_light: bool = False  # fault pattern; E-stop lights red on its own


class _OffDelay:
    def __init__(self, delay_s: float):
        self.delay_s = delay_s
        self.on = False
        self.absent_since: float | None = None

    def update(self, present: bool, now_s: float) -> bool:
        if present:
            self.on, self.absent_since = True, None
        elif self.on:
            if self.absent_since is None:
                self.absent_since = now_s
            if now_s - self.absent_since >= self.delay_s:
                self.on = False
        return self.on

    def reset(self) -> None:
        self.on, self.absent_since = False, None


class RoiLampLease:
    """Short, loopback-only ROI display state; never switch authority."""

    def __init__(self, stale_s: float = 0.25):
        self.stale_s = stale_s
        self.received_s: float | None = None
        self.available = False
        self.roi_active = False
        self.resident_control = False

    def observe(self, payload: bytes | str, now_s: float) -> bool:
        try:
            message = json.loads(payload)
        except (TypeError, ValueError):
            return False
        if (not isinstance(message, dict) or message.get("type") != "roi_lamp_v1"
                or type(message.get("available")) is not bool
                or type(message.get("roi_active", False)) is not bool
                or type(message.get('resident_control',False)) is not bool):
            return False
        self.available = message["available"]
        self.roi_active = message.get("roi_active", False)
        self.resident_control = message.get('resident_control',False)
        self.received_s = now_s
        return True

    def live(self, now_s: float) -> bool:
        return (self.available and self.received_s is not None
                and 0 <= now_s - self.received_s < self.stale_s)

    def roi_active_live(self, now_s: float) -> bool:
        return (self.roi_active and self.received_s is not None
                and 0 <= now_s - self.received_s < self.stale_s)

    def resident_control_live(self, now_s: float) -> bool:
        return self.resident_control and self.roi_active_live(now_s)


class FaultLamp:
    """Red-light pattern from the display's fault board (loopback lease).

    The lights are relays, so patterns switch slowly (2026-10-28; a 4 Hz
    blink clicked nonstop):

    ack     blink 1 s on / 1 s off: a new fault; a joystick click acknowledges it
    active  0.3 s flash every 5 s: acknowledged, still present
    clear   off
    No fresh lease (display down, starting, link cut) shows the ``active``
    flash: the state is unknown, and a dark lamp must mean verified clear.

    ``quiet`` (display Faults > Panel lights: Quiet) holds the red fault
    pattern and the yellow light off while the lease is fresh; E-stop still
    lights red, and the lamps that share power with their switch contacts
    (safety, fire control) are never muted. A click
    is taken as an acknowledgement only from a fresh ``ack`` lease that has
    been showing for ``settle_s``, so a fault appearing just as the operator
    clicks for MANUAL does not swallow that click.
    """

    ACK_PERIOD_S = 2.0
    FLASH_PERIOD_S = 5.0
    FLASH_ON_S = 0.3

    def __init__(self, stale_s: float = 0.5, settle_s: float = 0.5):
        self.stale_s, self.settle_s = stale_s, settle_s
        self.received_s: float | None = None
        self.lamp = "unknown"
        self.ack_since: float | None = None
        self.acknowledged = 0  # clicks captured as acknowledgements
        self.quiet_requested = False

    def observe(self, payload: bytes | str, now_s: float) -> bool:
        try:
            message = json.loads(payload)
        except (TypeError, ValueError):
            return False
        if (not isinstance(message, dict) or message.get("type") != "fault_lamp_v1"
                or message.get("lamp") not in ("ack", "active", "clear")
                or type(message.get("quiet", False)) is not bool):
            return False
        self.quiet_requested = message.get("quiet", False)
        if message["lamp"] != "ack":
            self.ack_since = None
        elif self.ack_since is None or not self._fresh(now_s):
            self.ack_since = now_s
        self.lamp, self.received_s = message["lamp"], now_s
        return True

    def _fresh(self, now_s: float) -> bool:
        return self.received_s is not None and 0 <= now_s - self.received_s < self.stale_s

    def pattern(self, now_s: float) -> str:
        return self.lamp if self._fresh(now_s) else "unknown"

    def quiet(self, now_s: float) -> bool:
        """Red pattern and yellow muted; only while the display says so."""
        return self.quiet_requested and self._fresh(now_s)

    def red(self, now_s: float) -> bool:
        pattern = self.pattern(now_s)
        if pattern == "clear" or self.quiet(now_s):
            return False
        if pattern == "ack":
            return (now_s % self.ACK_PERIOD_S) < self.ACK_PERIOD_S / 2
        return (now_s % self.FLASH_PERIOD_S) < self.FLASH_ON_S

    def wants_click(self, now_s: float) -> bool:
        return (self.pattern(now_s) == "ack" and self.ack_since is not None
                and now_s - self.ack_since >= self.settle_s)


class RoiManualCapture:
    """Keep manual motion at zero while ROI owns the joystick.

    A lost display lease or a lock edge cannot resume a deflected joystick.
    The operator must return GPIO12 to a readable ON and centre the stick.
    """

    def __init__(self) -> None:
        self.holding = False

    def suppress(self, *, roi_active: bool, manual_active: bool,
                 fire_control_valid: bool, fire_control_on: bool,
                 joystick_rates: tuple[float, float]) -> bool:
        if roi_active and manual_active and (not fire_control_valid or not fire_control_on):
            self.holding = True
        elif (self.holding and manual_active and fire_control_valid and fire_control_on
              and joystick_rates == (0.0, 0.0)):
            self.holding = False
        return self.holding and manual_active


class RoiAutoBlock:
    """An ROI display session never grants automatic camera follow.

    After the session or its lease disappears, require a readable GPIO12 OFF
    before ordinary automatic control can be armed again.
    """

    def __init__(self) -> None:
        self.blocked = False

    def suppress(self, *, roi_active: bool, fire_control_valid: bool,
                 fire_control_on: bool, resident_control: bool = False) -> bool:
        if roi_active and not resident_control:
            self.blocked = True
        elif self.blocked and fire_control_valid and not fire_control_on:
            self.blocked = False
        return self.blocked


class PanelIndicators:
    """Lamp requests never depend on the lamp-powered GPIO12/16 contacts.

    Availability = a current detector registration or observed track, an ROI preview, or the local
    manual switch (user decision 2026-11-22): GPIO12 reads through this lamp, so without the manual
    exception FIRE CTRL was unreadable -- and manual could not move -- whenever no target was in view.
    Lighting the lamp grants nothing; movement still needs FIRE CTRL actually ON.
    Safety = applied live tracking/manual at an intent consumer, or local manual.
    Local receive watchdogs are indications, not qualified control timing.
    """

    def __init__(self, *, fire_control_off_delay_s: float = 1.0,
                 safety_off_delay_s: float = 1.0, perception_stale_s: float = 0.5,
                 hardware_stale_s: float = 0.5, control_stale_s: float = 0.5):
        values = (fire_control_off_delay_s, safety_off_delay_s,
                  perception_stale_s, hardware_stale_s, control_stale_s)
        if any(not math.isfinite(v) or v < 0 for v in values) or min(values[2:]) <= 0:
            raise ValueError("indicator delays must be finite/nonnegative; watchdogs must be positive")
        self.fire = _OffDelay(fire_control_off_delay_s)
        self.safety = _OffDelay(safety_off_delay_s)
        self.perception_stale_s, self.hardware_stale_s = values[2:4]
        self.gimbal_activity = ActivityCache("gimbal", control_stale_s)
        self.sim_activity = ActivityCache("sim", control_stale_s)
        self.safety_reason = "inactive"
        self._manual_was_active = False
        self._manual_off_at: float | None = None
        self._perception_rx: float | None = None
        self._hardware_rx: float | None = None
        self._snapshot: PerceptionSnapshotV2 | None = None
        self._source_times: dict[str, int] = {}
        self._hardware_stamp = -1
        self._hardware_session: str | None = None
        self._retired_hardware_sessions: set[str] = set()
        self._hardware_available = False
        self._fire_by_manual = False  # lamp currently held on only by the manual exception
        self._real_backend_rx: float | None = None  # newest resident pose from the real (HIL) backend

    def on_perception(self, payload: bytes | str, now_s: float) -> bool:
        snapshot = perception_snapshot_from_json(payload)
        domain, stamp = snapshot.frame.source_clock_domain, snapshot.frame.source_time_ns
        if stamp <= self._source_times.get(domain, -1):
            return False  # replayed/out-of-order packets cannot refresh the watchdog
        if self._snapshot and domain != self._snapshot.frame.source_clock_domain:
            self.fire.reset()
        self._source_times[domain] = stamp
        self._snapshot, self._perception_rx = snapshot, now_s
        seen = {t.track_id for t in snapshot.tracks if t.missed_frames == 0 and t.confidence > 0}
        available = bool(seen or any(d.confidence > 0 for d in snapshot.detections))
        # Observe every accepted absence, not just the latest state at a later tick.
        self.fire.update(available, now_s)
        return True

    def on_resident_hardware(self,payload,now_s):
        from common.runtime_state import MotionPose
        pose=MotionPose.model_validate_json(payload)
        accepted=self.on_hardware(pose.state.model_dump_json(),now_s)
        if accepted:
            # Real motors under a HIL session: keep the lamp-powered FIRE CTRL contact readable (see state()).
            self._real_backend_rx=now_s if pose.token.backend=='real' else None
        return accepted

    def on_hardware(self, payload: bytes | str, now_s: float) -> bool:
        state = CamState.model_validate_json(payload)
        stamp = state.state_monotonic_ns
        if stamp is None:
            return False
        activity = state.control_activity
        if activity is not None and activity.backend == "gimbal" and activity.session != self._hardware_session:
            if activity.session in self._retired_hardware_sessions:
                return False
            if self._hardware_session is not None:
                self._retired_hardware_sessions.add(self._hardware_session)
            self._hardware_session, self._hardware_stamp = activity.session, -1
        if stamp <= self._hardware_stamp:
            return False
        self._hardware_stamp, self._hardware_rx = stamp, now_s
        # Missing proof, synthetic pose, IMU-only state and explicit failure are off.
        self._hardware_available = state.hardware_available is True
        if activity is None:
            self.gimbal_activity.invalidate()
        else:
            self.gimbal_activity.accept(ActivityEnvelope(activity=activity), now_s)
        return True

    def on_sim_activity(self, payload: bytes | str, now_s: float) -> bool:
        relay = SimActivityRelay.model_validate_json(payload)
        if relay.activity is None:
            self.sim_activity.invalidate()
            return True
        return self.sim_activity.accept(relay.activity, now_s)

    def state(self, now_s: float, *, manual_active: bool = False, emergency: bool = False,
              roi_available: bool = False) -> IndicatorState:
        fresh = self._perception_rx is not None and 0 <= now_s - self._perception_rx < self.perception_stale_s
        if not fresh:
            self.fire.reset()
        elif self._snapshot is not None:
            seen = {t.track_id for t in self._snapshot.tracks if t.missed_frames == 0 and t.confidence > 0}
            self.fire.update(bool(seen or any(d.confidence > 0 for d in self._snapshot.detections)), now_s)
        # HIL exception (user 2026-11-25): while the real motors are under a HIL session the lamp stays on, so the
        # lamp-powered FIRE CTRL contact stays readable. Lit only from detections, the lamp flickered in automatic
        # YOLO; each dark moment made FIRE CTRL unreadable, the bridge withdrew the arming and a switch left ON
        # never re-armed ("UI armed, no movement"). Lamp only: FIRE CTRL must still read ON, OFF/E-stop stop.
        hil_live = (self._real_backend_rx is not None
                    and 0 <= now_s - self._real_backend_rx < self.hardware_stale_s)
        if (roi_available or hil_live) and not emergency:
            self.fire.update(True, now_s)
        elif not fresh:
            # ROI lamp availability is a separate short lease. Its expiry
            # must not preserve lamp power through the ordinary off-delay.
            self.fire.reset()
        target_lit = self.fire.on and not self._fire_by_manual
        if fresh and self._snapshot is not None:
            target_lit = target_lit or any(t.missed_frames == 0 and t.confidence > 0 for t in self._snapshot.tracks) \
                or any(d.confidence > 0 for d in self._snapshot.detections)
        target_lit = target_lit or ((roi_available or hil_live) and not emergency)
        if manual_active and not emergency:
            # Manual exception: keep the lamp-powered FIRE CTRL contact readable in manual.
            self.fire.update(True, now_s)
            self._fire_by_manual = not target_lit
        elif self._fire_by_manual and (emergency or target_lit):
            if emergency:
                self.fire.reset()
            self._fire_by_manual = False
        elif self._fire_by_manual and not self.fire.on:
            self._fire_by_manual = False
        hardware = (self._hardware_rx is not None
                    and 0 <= now_s - self._hardware_rx < self.hardware_stale_s
                    and self._hardware_available)
        sim_tracking = self.sim_activity.tracking(now_s)
        gimbal_tracking = hardware and self.gimbal_activity.tracking(now_s)
        local_manual_active = manual_active
        manual_active = (manual_active or self.sim_activity.manual(now_s)
                         or (hardware and self.gimbal_activity.manual(now_s)))
        if local_manual_active:
            self._manual_off_at = None
        elif self._manual_was_active:
            self._manual_off_at = now_s
        self._manual_was_active = local_manual_active
        manual_off_hold = (self._manual_off_at is not None
                           and 0 <= now_s - self._manual_off_at < self.safety.delay_s)
        control_fresh = self.sim_activity.fresh(now_s) or (hardware and self.gimbal_activity.fresh(now_s))
        if emergency:
            self.safety.reset()
            self.safety_reason = "emergency"
        elif manual_active or control_fresh or manual_off_hold:
            self.safety.update(manual_active or sim_tracking or gimbal_tracking, now_s)
            self.safety_reason = ("manual exception" if manual_active else "sim tracking" if sim_tracking
                else "gimbal tracking" if gimbal_tracking else "off-delay" if self.safety.on else "inactive")
        else:
            self.safety.reset()
            self.safety_reason = "no fresh actuator status"
        return IndicatorState(self.fire.on, self.safety.on, hardware)
