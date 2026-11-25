"""RPi runtime manual-control uplink for Jetson full-pipeline operation.

Reads joystick + switch IO on the Pi and publishes structured manual-control
state updates to Jetson over ZMQ so Jetson can arbitrate behavior.

Shared GPIO/ADC helpers live in ``rpi.manual_control``; neither module
publishes serial commands.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Mapping, Optional

import smbus  # type: ignore[import-not-found]
import zmq
from common.zmq_keepalive import keepalive_context

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.live_config import runtime_bundle, resident_settings, runtime_topology
from common.config import (  # noqa: E402
    ConfigError,
    resolve_config_paths,
)
from common.schemas import ManualControlState  # noqa: E402
from rpi.manual_control import JoystickCentre, ManualSwitchIO, map_value_to_rate, read_adc, resolve_gpio_config  # noqa: E402
from rpi.panel_indicators import (FaultLamp, PanelIndicators, RoiLampLease, RoiManualCapture,
                                  RoiAutoBlock)  # noqa: E402
from rpi.remote_panel import RemotePanelMerge  # noqa: E402


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _RuntimeSessionLock:
    def __init__(self, path: Path, *, log: logging.Logger) -> None:
        self._path = path
        self._log = log
        self._fd: int | None = None
        self._acquired = False

    def acquire(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                self._fd = os.open(str(self._path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                owner_pid = self._read_owner_pid()
                if owner_pid is not None and not _pid_is_running(owner_pid):
                    try:
                        self._path.unlink()
                    except FileNotFoundError:
                        continue
                    self._log.warning(
                        "removed stale runtime_control session lock %s owned by dead pid %s",
                        self._path,
                        owner_pid,
                    )
                    continue
                owner = str(owner_pid) if owner_pid is not None else "unknown"
                raise SystemExit(
                    "rpi.runtime_control already appears to be running "
                    f"(pid={owner}, lock={self._path}); stop the old session or remove a stale lock"
                )
            break

        os.write(self._fd, str(os.getpid()).encode("ascii"))
        os.close(self._fd)
        self._fd = None
        self._acquired = True
        self._log.info("runtime_control session lock acquired: %s", self._path)

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if not self._acquired:
            return
        try:
            current_pid = self._read_owner_pid()
            if current_pid == os.getpid():
                self._path.unlink()
        except FileNotFoundError:
            pass
        finally:
            self._acquired = False

    def _read_owner_pid(self) -> int | None:
        try:
            raw = self._path.read_text(encoding="ascii").strip()
            return int(raw)
        except (OSError, ValueError):
            return None




def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base", help="Base YAML config path")
    parser.add_argument(
        "--config-extra",
        default="",
        help="Comma-separated YAML configs merged over --config",
    )
    parser.add_argument(
        "--manual-state-endpoint",
        default=None,
        help="Override net.zmq_manual_state endpoint",
    )
    parser.add_argument(
        "--publish-hz",
        type=float,
        default=20.0,
        help="Manual state publish rate in Hz",
    )
    parser.add_argument(
        "--max-rate-rad-s",
        default=1.0,
        type=float,
        help="Clamp joystick output to this magnitude (rad/s)",
    )
    parser.add_argument(
        "--deadzone",
        default=20,
        type=int,
        help="Ignore joystick deltas smaller than this ADC count (20: the stick rests ~14-16 counts off 128, "
             "bench 2026-11-24; user: a small drift must not block operation)",
    )
    parser.add_argument(
        "--joystick-auto-centre",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Adopt the stick's still rest point as centre while it cannot command motion (MANUAL off or PC "
             "control); bench 2026-11-25: the rest point wanders past the deadzone",
    )
    parser.add_argument(
        "--invert-yaw",
        dest="invert_yaw",
        action="store_true",
        help="Invert yaw joystick sign",
    )
    parser.add_argument(
        "--no-invert-yaw",
        dest="invert_yaw",
        action="store_false",
        help="Disable yaw joystick inversion",
    )
    parser.add_argument(
        "--invert-pitch",
        dest="invert_pitch",
        action="store_true",
        help="Invert pitch joystick sign",
    )
    parser.add_argument(
        "--no-invert-pitch",
        dest="invert_pitch",
        action="store_false",
        help="Disable pitch joystick inversion",
    )
    parser.add_argument(
        "--switch-io",
        dest="switch_io",
        action="store_true",
        help="Enable RPi GPIO switch/emergency control",
    )
    parser.add_argument(
        "--no-switch-io",
        dest="switch_io",
        action="store_false",
        help="Disable RPi GPIO switch/emergency control",
    )
    parser.set_defaults(switch_io=True, invert_yaw=None, invert_pitch=None)
    parser.add_argument(
        "--session-lock-path",
        default="/tmp/idcs-rpi-runtime-control.pid",
        help="PID file used to prevent multiple runtime_control sessions",
    )
    parser.add_argument(
        "--switch-poll-dt-s",
        default=0.005,
        type=float,
        help="GPIO switch polling interval in seconds",
    )
    parser.add_argument(
        "--switch-debounce-s",
        default=0.05,
        type=float,
        help="Debounce interval reserved for GPIO switch handling in seconds",
    )
    parser.add_argument(
        "--panel-state-pub",
        default=None,
        help="local PUB endpoint for PanelState (joystick + input roles) used by the panel display; "
        "default rpi.operator_display.panel_state_endpoint, 'none' disables",
    )
    parser.add_argument(
        "--sim-panel-pub",
        default=None,
        help="read-only LAN PUB mirror of ManualControlState for software SIM; "
        "default rpi.runtime_control.sim_panel_pub_endpoint, 'none' disables",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser


def install_stop_event() -> Event:
    stop_event = Event()

    def _handler(signum, _frame):
        stop_event.set()
        return None

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    return stop_event


def _coerce_publish_period_s(rate_hz: float) -> float:
    if rate_hz <= 0:
        return 0.05
    return max(1.0 / rate_hz, 0.01)


def _load_local_bundle(
    config_paths: list[Path], *, log: logging.Logger
):
    """Load one immutable local snapshot; no network synchronization occurs."""

    try:
        bundle = runtime_bundle(config_paths, required_sections=("net", "rpi"))
    except ConfigError as exc:
        raise SystemExit(f"invalid local configuration: {exc}") from exc
    log.info("loaded immutable local config digest %s", bundle.digest)
    return bundle


def _load_local_config(config_paths: list[Path], *, log: logging.Logger) -> Mapping[str, Any]:
    return _load_local_bundle(config_paths,log=log).mutable_copy()


def _coerce_bool(name: str, raw: Any, *, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise SystemExit(f"rpi.runtime_control.{name} must be a boolean, got {raw!r}")


class _AdcReader:
    def __init__(self, bus: smbus.SMBus, *, poll_period_s: float, log: logging.Logger) -> None:
        self._bus = bus
        self._poll_period_s = max(float(poll_period_s), 0.01)
        self._log = log
        self._stop = Event()
        self._lock = Lock()
        self._latest: tuple[int, int] | None = None
        self._latest_mono: float | None = None
        self._last_error: str | None = None
        self._error_active = False
        self._last_error_log_mono = 0.0
        self._error_log_interval_s = 5.0
        self._thread = Thread(target=self._run, name="rpi-adc-reader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def snapshot(self, *, max_age_s=None) -> tuple[int, int, Optional[str]]:
        with self._lock:
            latest = self._latest
            latest_mono = self._latest_mono
            last_error = self._last_error

        if latest is None:
            return 128, 128, (f"adc_error:{last_error}" if last_error else "adc_unavailable")

        age_s = 0.0 if latest_mono is None else max(0.0, time.monotonic() - latest_mono)
        if age_s > (max(1.0, self._poll_period_s * 10.0) if max_age_s is None else max_age_s):
            return latest[0], latest[1], f"adc_stale:{age_s:.2f}s"
        if last_error:
            return latest[0], latest[1], f"adc_error:{last_error}"
        return latest[0], latest[1], None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                joy_x = read_adc(self._bus, 0)
                joy_y = read_adc(self._bus, 1)
                now = time.monotonic()
                if self._error_active:
                    self._log.info("ADC read recovered")
                    self._error_active = False
                with self._lock:
                    self._latest = (int(joy_x), int(joy_y))
                    self._latest_mono = now
                    self._last_error = None
            except OSError as exc:
                err = str(exc)
                now = time.monotonic()
                if (not self._error_active) or ((now - self._last_error_log_mono) >= self._error_log_interval_s):
                    self._log.warning("ADC read failed: %s", err)
                    self._last_error_log_mono = now
                self._error_active = True
                with self._lock:
                    self._last_error = err
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                now = time.monotonic()
                if (not self._error_active) or ((now - self._last_error_log_mono) >= self._error_log_interval_s):
                    self._log.warning("ADC reader error: %s", err)
                    self._last_error_log_mono = now
                self._error_active = True
                with self._lock:
                    self._last_error = err
            finally:
                time.sleep(self._poll_period_s)


def panel_state_message(state: ManualControlState, role_states: Mapping[str, bool], *,
                        max_rate_rad_s: float, input_validity: Mapping[str, bool] | None = None,
                        indicators: Mapping[str, bool] | None = None,
                        lamp_outputs: Mapping[str, bool | None] | None = None,
                        safety_reason: str | None = None,
                        joystick_rates: tuple[float, float] | None = None,
                        physical_manual_active: bool | None = None,
                        config_digest: str | None = None,
                        remote_panel: Mapping[str, Any] | None = None,
                        fault_ack: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """PanelState for the display: normalized yaw/pitch rates in [-1, 1].

    The rate command already carries the deadzone and configured motion
    inversion. Menu direction conversion belongs to PanelNavigator; this
    message preserves the manual motion sign (positive pitch means pitch up).
    """
    scale = max(float(max_rate_rad_s), 1e-9)
    # During ROI selection the controller-facing demand is zero, while the
    # local display still needs the sampled joystick deflection to move a box.
    yaw, pitch = state.joystick_rate_cmd if joystick_rates is None else joystick_rates
    return {
        "type": "PanelState",
        "version": 1,
        "config_digest": config_digest,
        "pending_config_keys": [],
        "mono_ns": time.monotonic_ns(),
        "manual_active": (state.active if physical_manual_active is None
                          else physical_manual_active),
        "emergency": state.emergency,
        "control_cmd_enabled": state.control_cmd_enabled,
        "fire_arm": state.fire_arm,
        "fire": state.fire,
        "joystick": [max(-1.0, min(1.0, yaw / scale)), max(-1.0, min(1.0, pitch / scale))],
        "inputs": {str(role): bool(value) for role, value in role_states.items()},
        "inputs_valid": dict(input_validity or {}),
        "indicators": dict(indicators or {}),
        "lamp_outputs": dict(lamp_outputs or {}),
        "safety_reason": safety_reason,
        "remote_panel": dict(remote_panel or {}),
        # Joystick clicks taken as fault acknowledgements: the display acts on
        # a count that grows within one session, never on a replayed message.
        "fault_ack": dict(fault_ack or {}),
    }


def _indicator_subscriber(ctx: zmq.Context, endpoint: str) -> zmq.Socket:
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt(zmq.RCVHWM, 1)
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect(endpoint)
    return sub


def _receive_indicator(sub: zmq.Socket, callback, now_s: float, log: logging.Logger) -> None:
    try:
        raw = sub.recv(flags=zmq.NOBLOCK)
    except zmq.Again:
        return
    try:
        callback(raw, now_s)
    except (ValueError, TypeError) as exc:
        log.debug("invalid indicator telemetry: %s", exc)


def main() -> int:
    args = build_arg_parser().parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("rpi.runtime_control")
    session_lock = _RuntimeSessionLock(Path(args.session_lock_path), log=log)
    session_lock.acquire()

    stop_event = install_stop_event()

    config_paths = resolve_config_paths(args.config, args.config_extra)
    bundle = _load_local_bundle(list(config_paths), log=log)
    cfg = bundle.mutable_copy()
    config_digest = bundle.digest
    from common.resident_hil import enabled
    hil_capable=enabled(cfg)
    hil_panel_session=uuid.uuid4().hex if hil_capable else None
    hil_sequence=0

    net_cfg = cfg.get("net") if isinstance(cfg, Mapping) else None
    if not isinstance(net_cfg, Mapping):
        raise SystemExit("config missing net section")

    endpoint = args.manual_state_endpoint or net_cfg.get("zmq_manual_state")
    if not endpoint:
        raise SystemExit("manual state endpoint not configured (net.zmq_manual_state)")

    rpi_cfg = cfg.get("rpi") if isinstance(cfg, Mapping) else None
    runtime_cfg_raw = rpi_cfg.get("runtime_control") if isinstance(rpi_cfg, Mapping) else None
    runtime_cfg = runtime_cfg_raw if isinstance(runtime_cfg_raw, Mapping) else {}
    from common.config_constants import RPI_RUNTIME_CONTROL_INDICATORS
    indicator_cfg = RPI_RUNTIME_CONTROL_INDICATORS
    if not isinstance(indicator_cfg, Mapping):
        raise SystemExit("rpi.runtime_control.indicators must be a mapping")
    indicators = PanelIndicators(**indicator_cfg)
    gpio_cfg_raw = rpi_cfg.get("gpio") if isinstance(rpi_cfg, Mapping) else None
    gpio_cfg = gpio_cfg_raw if isinstance(gpio_cfg_raw, Mapping) else None

    invert_yaw_cfg = _coerce_bool("invert_yaw", runtime_cfg.get("invert_yaw"), default=False)
    invert_pitch_cfg = _coerce_bool("invert_pitch", runtime_cfg.get("invert_pitch"), default=True)
    invert_yaw = bool(args.invert_yaw) if args.invert_yaw is not None else invert_yaw_cfg
    invert_pitch = bool(args.invert_pitch) if args.invert_pitch is not None else invert_pitch_cfg
    try:
        gpio_layout = resolve_gpio_config(gpio_cfg)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    adc_bus = smbus.SMBus(1)

    switch_io = ManualSwitchIO(
        enabled=args.switch_io,
        poll_dt=args.switch_poll_dt_s,
        debounce_s=args.switch_debounce_s,
        gpio_config=gpio_layout,
        log=log,
    )

    ctx = keepalive_context(instance=True)
    perception_sub = _indicator_subscriber(ctx, str(net_cfg["zmq_perception_v2"]))
    hardware_sub = _indicator_subscriber(ctx, str(net_cfg["zmq_gimbal_state"]))
    sim_activity_sub = _indicator_subscriber(ctx, str(net_cfg["zmq_sim_activity"]))
    display_cfg = rpi_cfg.get("operator_display") if isinstance(rpi_cfg, Mapping) else None
    roi_lamp_endpoint = display_cfg.get("roi_lamp_endpoint") if isinstance(display_cfg, Mapping) else None
    roi_lamp_sub = (_indicator_subscriber(ctx, str(roi_lamp_endpoint))
                    if roi_lamp_endpoint else None)
    roi_lamp = RoiLampLease()
    fault_lamp_endpoint = display_cfg.get("fault_lamp_endpoint") if isinstance(display_cfg, Mapping) else None
    fault_lamp_sub = (_indicator_subscriber(ctx, str(fault_lamp_endpoint))
                      if fault_lamp_endpoint else None)
    fault_lamp = FaultLamp() if fault_lamp_sub is not None else None
    fault_ack_session = uuid.uuid4().hex
    # PC panel, gated by the display (rpi.remote_panel); PC E-stop always counts.
    remote_endpoint = display_cfg.get("remote_panel_endpoint") if isinstance(display_cfg, Mapping) else None
    remote_sub = _indicator_subscriber(ctx, str(remote_endpoint)) if remote_endpoint else None
    remote = RemotePanelMerge()
    roi_capture = RoiManualCapture()
    roi_auto_block = RoiAutoBlock()
    push = ctx.socket(zmq.PUSH)
    push.setsockopt(zmq.SNDHWM, 1)
    push.setsockopt(zmq.LINGER, 0)
    push.connect(str(endpoint))

    # Local, read-only panel state for the operator display (rpi.operator_display):
    # normalized motion rates in [-1, 1] and every input role.
    panel_pub = None
    panel_endpoint = args.panel_state_pub or (
        display_cfg.get("panel_state_endpoint") if isinstance(display_cfg, Mapping) else None)
    if panel_endpoint and str(panel_endpoint).lower() != "none":
        panel_pub = ctx.socket(zmq.PUB)
        panel_pub.setsockopt(zmq.SNDHWM, 1)
        panel_pub.setsockopt(zmq.LINGER, 0)
        panel_pub.bind(str(panel_endpoint))

    # This is a read-only mirror of the same sampled Pi state. PC SIM may
    # consume it, but the Pi still sends its normal state to Jetson unchanged.
    sim_panel_pub = None
    sim_panel_endpoint = args.sim_panel_pub or runtime_cfg.get("sim_panel_pub_endpoint")
    if sim_panel_endpoint and str(sim_panel_endpoint).lower() != "none":
        sim_panel_pub = ctx.socket(zmq.PUB)
        sim_panel_pub.setsockopt(zmq.SNDHWM, 1)
        sim_panel_pub.setsockopt(zmq.LINGER, 0)
        sim_panel_pub.bind(str(sim_panel_endpoint))

    publish_period_s = _coerce_publish_period_s(float(args.publish_hz))
    adc_reader = _AdcReader(adc_bus, poll_period_s=min(0.05, publish_period_s), log=log)
    settings = (resident_settings('rpi.runtime_control',config_paths,bundle)
                if runtime_topology()=='resident' else None)

    merged_manual = merged_emergency = False

    def capture_fault_ack(role: str) -> bool:
        # A click acknowledges only while the red light asks for it, manual is
        # off (checked by the latch) and no E-stop is engaged.
        return (role == "control_switch" and fault_lamp is not None
                and not (switch_io.emergency or merged_emergency)
                and fault_lamp.wants_click(time.monotonic()))

    switch_io.latch_capture = capture_fault_ack
    try:
        adc_reader.start()
        switch_io.setup()
        log.info("publishing ManualControlState to %s @ %.1f Hz", endpoint, 1.0 / publish_period_s)
        log.info(
            "joystick inversion resolved: yaw=%s pitch=%s",
            invert_yaw,
            invert_pitch,
        )
        log.info("GPIO layout resolved: inputs=%s outputs=%s", gpio_layout["inputs"], gpio_layout["outputs"])

        switch_state: dict[str, bool] = {
            "active": False,
            "active_changed": False,
            "emergency": False,
            "emergency_entered": False,
            "emergency_exited": False,
            "control_cmd_enabled": False,
            "control_cmd_changed": False,
        }
        next_publish_tick = time.monotonic()
        next_switch_tick = next_publish_tick
        last_log = 0.0
        last_effective_manual_active = False
        last_effective_control_on = False
        last_emergency = False
        stick_centre = JoystickCentre()
        physical_stick_in_use = True  # until the first merge says otherwise: never adopt mid-motion at start

        while not stop_event.is_set():
            # Receipt describes the original GPIO/ADC snapshot. No hot keys are
            # supported here: changed wiring/inversion stays restart-required.
            if settings is not None:settings.tick(engaged=True)
            now_loop = time.monotonic()
            if now_loop >= next_switch_tick:
                _receive_indicator(perception_sub, indicators.on_perception, now_loop, log)
                _receive_indicator(hardware_sub, indicators.on_resident_hardware if hil_capable else indicators.on_hardware, now_loop, log)
                _receive_indicator(sim_activity_sub, indicators.on_sim_activity, now_loop, log)
                if roi_lamp_sub is not None:
                    _receive_indicator(roi_lamp_sub, roi_lamp.observe, now_loop, log)
                if fault_lamp_sub is not None:
                    _receive_indicator(fault_lamp_sub, fault_lamp.observe, now_loop, log)
                if remote_sub is not None:
                    _receive_indicator(remote_sub, lambda raw, _now: remote.observe(raw, time.monotonic_ns()),
                                       now_loop, log)
                switch_io.set_indicators(replace(indicators.state(now_loop,
                    manual_active=merged_manual,  # last merged value (20 Hz)
                    emergency=switch_io.emergency or merged_emergency,
                    roi_available=roi_lamp.live(now_loop)),
                    red_light=fault_lamp is not None and fault_lamp.red(now_loop)))
                switch_io.quiet_lights = fault_lamp is not None and fault_lamp.quiet(now_loop)
                switch_state = switch_io.update()
                next_switch_tick = now_loop + switch_io.poll_dt

            if now_loop < next_publish_tick:
                sleep_s = min(next_publish_tick - now_loop, max(0.0, next_switch_tick - now_loop))
                if sleep_s > 0:
                    time.sleep(sleep_s)
                continue

            joy_x, joy_y, note = adc_reader.snapshot(max_age_s=.1) if hil_capable else adc_reader.snapshot()

            if args.joystick_auto_centre and stick_centre.update(
                    (joy_x, joy_y), time.monotonic(), adapt=note is None and not physical_stick_in_use):
                log.info("joystick centre -> (%.1f,%.1f) (rest point adopted; nominal 128)",
                         stick_centre.x, stick_centre.y)
            yaw_rate = map_value_to_rate(
                joy_x, deadzone=args.deadzone, max_rad_s=args.max_rate_rad_s, center=stick_centre.x
            )
            pitch_rate = map_value_to_rate(
                joy_y, deadzone=args.deadzone, max_rad_s=args.max_rate_rad_s, center=stick_centre.y
            )
            if invert_yaw:
                yaw_rate *= -1.0
            if invert_pitch:
                pitch_rate *= -1.0

            merged = remote.merge(
                time.monotonic_ns(),
                manual=bool(switch_io.ready and switch_state.get("active", False)),
                emergency=bool(switch_state.get("emergency", False)),
                auto=bool(switch_state.get("control_cmd_enabled", False)),
                auto_valid=bool(switch_io.input_validity.get("fire_control", False)),
                safety=bool(switch_io.role_states.get("safety", False)),
                safety_valid=bool(switch_io.input_validity.get("safety", False)),
                fire=bool(switch_io.role_states.get("fire", False)),
                joystick=(float(yaw_rate), float(pitch_rate)),
                max_rate_rad_s=args.max_rate_rad_s,
                hardware_live=bool(switch_io.indicators.yellow_light),
            )
            merged_manual, merged_emergency = merged.manual, merged.emergency
            # The physical stick commands motion only in MANUAL while the PC does not hold control.
            physical_stick_in_use = bool(merged.manual and not merged.status["in_control"])
            yaw_rate, pitch_rate = merged.joystick
            sampled_rates = (float(yaw_rate), float(pitch_rate))
            manual_active = merged.manual
            emergency_entered = merged.emergency and not last_emergency
            emergency_exited = last_emergency and not merged.emergency
            last_emergency = merged.emergency
            role_states = dict(switch_io.role_states, control_switch=merged.manual, emergency=merged.emergency,
                               fire_control=merged.auto, safety=merged.safety, fire=merged.fire)
            input_validity = dict(switch_io.input_validity)
            if merged.status["in_control"]:
                input_validity.update(fire_control=True, safety=True)
            roi_active = roi_lamp.roi_active_live(now_loop)
            capturing_joystick = roi_capture.suppress(
                roi_active=roi_active,
                manual_active=manual_active,
                fire_control_valid=merged.auto_valid,
                fire_control_on=merged.auto,
                joystick_rates=sampled_rates,
            )
            if capturing_joystick:
                yaw_rate = pitch_rate = 0.0
            effective_manual_active = manual_active and not capturing_joystick
            effective_manual_changed = effective_manual_active != last_effective_manual_active
            last_effective_manual_active = effective_manual_active
            auto_blocked = roi_auto_block.suppress(
                roi_active=roi_active,
                resident_control=roi_lamp.resident_control_live(now_loop),
                fire_control_valid=merged.auto_valid,
                fire_control_on=merged.auto,
            )
            effective_control_on = merged.auto and not auto_blocked
            effective_control_changed = effective_control_on != last_effective_control_on
            last_effective_control_on = effective_control_on

            payload = ManualControlState(
                src_ts_ms=int(time.time() * 1000),
                source="rpi.runtime_control",
                active=effective_manual_active,
                emergency=merged.emergency,
                active_changed=effective_manual_changed,
                emergency_entered=emergency_entered,
                emergency_exited=emergency_exited,
                control_cmd_enabled=effective_control_on,
                control_cmd_changed=effective_control_changed,
                control_cmd_valid=merged.auto_valid,
                fire_arm=merged.safety,
                fire=merged.fire,
                joystick_raw=(int(joy_x), int(joy_y)),
                joystick_rate_cmd=(float(yaw_rate), float(pitch_rate)),
                serial_local_mode=False,
                note=note,
            )

            if hil_capable:
                hil_sequence+=1
                payload=payload.model_copy(update={'hil':dict(panel_session=hil_panel_session,sequence=hil_sequence,
                    emergency=merged.emergency,emergency_valid=bool(switch_io.ready and switch_io.input_validity.get('emergency',False)),
                    # FIRE CTRL and manual as merged: the PC panel's while it holds control (user 2026-11-23:
                    # the PC and physical panels back each other up, real motors included). The physical
                    # E-stop must stay readable either way; either E-stop stops.
                    auto=bool(role_states.get('fire_control',False)),
                    auto_valid=bool(input_validity.get('fire_control',False)),
                    manual=bool(role_states.get('control_switch',False)),
                    manual_valid=bool(merged.status['in_control'] or (switch_io.ready
                        and switch_io.input_validity.get('control_switch',False))),
                    centred=note is None and all(abs(v)<1e-9 for v in sampled_rates),
                    joystick_valid=note is None,pc_override=bool(merged.status['in_control']))})
            try:
                push.send_string(payload.model_dump_json(exclude_none=True), flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
            if sim_panel_pub is not None:
                try:
                    sim_panel_pub.send_string(payload.model_dump_json(exclude_none=True), flags=zmq.NOBLOCK)
                except zmq.Again:
                    pass
            if panel_pub is not None:
                panel_pub.send_string(json.dumps(panel_state_message(
                    payload, role_states, max_rate_rad_s=args.max_rate_rad_s,
                    input_validity=input_validity,
                    indicators=asdict(switch_io.indicators), lamp_outputs=switch_io.lamp_outputs(),
                    safety_reason=indicators.safety_reason,
                    joystick_rates=sampled_rates,
                    physical_manual_active=manual_active,
                    config_digest=config_digest,
                    remote_panel=merged.status,
                    fault_ack=None if fault_lamp is None else dict(
                        session=fault_ack_session,
                        count=switch_io.captured_presses.get("control_switch", 0),
                        lamp=fault_lamp.pattern(now_loop), quiet=fault_lamp.quiet(now_loop)))))

            now = time.monotonic()
            if (
                payload.emergency
                or payload.active_changed
                or payload.emergency_entered
                or payload.emergency_exited
                or payload.control_cmd_changed
                or (now - last_log) >= 1.0
            ):
                last_log = now
                log.info(
                    "manual state active=%s emergency=%s cmd_enabled=%s joy=(%d,%d) rate=(%.3f,%.3f)%s",
                    payload.active,
                    payload.emergency,
                    payload.control_cmd_enabled,
                    payload.joystick_raw[0],
                    payload.joystick_raw[1],
                    payload.joystick_rate_cmd[0],
                    payload.joystick_rate_cmd[1],
                    f" note={payload.note}" if payload.note else "",
                )

            next_publish_tick += publish_period_s
            if next_publish_tick < time.monotonic():
                next_publish_tick = time.monotonic()

    except Exception as exc:  # noqa: BLE001
        log.error("runtime control failed: %s", exc)
        return 1
    finally:
        adc_reader.stop()
        switch_io.cleanup()
        perception_sub.close(0)
        hardware_sub.close(0)
        sim_activity_sub.close(0)
        if roi_lamp_sub is not None:
            roi_lamp_sub.close(0)
        if fault_lamp_sub is not None:
            fault_lamp_sub.close(0)
        if remote_sub is not None:
            remote_sub.close(0)
        if panel_pub is not None:
            panel_pub.close(0)
        if sim_panel_pub is not None:
            sim_panel_pub.close(0)
        session_lock.release()
        try:
            push.close(0)
        except Exception:
            pass
        if settings is not None:settings.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
