"""Panel display fault monitor: what the red light and the alert bar report.

The display already hears every link the operator depends on, so it owns the
fault board (``common.faults``). Each tick it turns link freshness, the Jetson
coordinator's state and the hosts' service reports (``repair_hub``) into
conditions and events, publishes the lamp pattern to ``rpi.runtime_control``
(which drives the red light), and takes joystick clicks that runtime control
captured as acknowledgements.

Acknowledgement starts the repair of what was acknowledged. Each fault has a
ladder of fixes (``LADDERS``); the first runs at once, and while the fault is
still present when that fix had time to work, the next one runs by itself:
reconnect the Pi's links, reopen a failed video receiver, restart one service
through that host's restart helper, return the software mode that a restart
lost. A hardware backend is never restored automatically, and the motor path
is never restarted (``tools.resident_repair.NEVER``).

A restart is a response, not a fault: a deliberate restart (new PID, systemd
restart count unchanged) or a coordinator update only goes to the history.
A crash (systemd restart count grew), a service that gave up restarting, a
Jetson reboot, and the mode a restart lost are faults.

The last coordinator identity and applied mode are kept in ``state_path``, so
a Jetson reboot is seen even when the display restarted too.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from common.faults import Fault, FaultBoard

log = logging.getLogger(__name__)

STARTUP_GRACE_S = 10.0  # links may be silent while everything starts
SETTLE_S = 5.0  # a source needs this long after a transition before silence counts
RESTART_SETTLE_S = 5.0  # a restarted coordinator reconnects its peers in this time
RESTORE_TIMEOUT_S = 180.0  # a restore the coordinator has not applied by then is abandoned
DEBOUNCE_S = 1.0  # what the display passes to its FaultBoard
TEXT_MAX = 120  # the screens wrap long lines (rpi.display.render._wrap)

# Seconds a fix gets before the next one on the ladder runs.
WAIT_S = {"reconnect": 10.0, "video": 10.0, "restart": 45.0, "source": 45.0, "restore": None, "retry": 10.0}

# Fault id (or the part before ":") -> fixes, in order.
LADDERS: dict[str, list[tuple]] = {
    "jetson_link": [("reconnect",), ("restart", "jetson", "idcs-operator-agent.service")],
    "video": [("reconnect",), ("restart", "jetson", "idcs-perception.service"), ("source",)],
    "video_receiver": [("video",), ("restart", "pi", "idcs-operator-display.service")],
    "perception": [("reconnect",), ("restart", "jetson", "idcs-perception.service")],
    "return_route": [("restart", "jetson", "idcs-perception.service")],
    "pc_link": [("restart", "pc", "idcs-pc-mode-agent.service")],
    "clock_link": [("restart", "pc", "idcs-sim-runtime.service")],
    # A refused switch is retried first (the stream may just have been late);
    # then whatever feeds it is restarted, then Jetson perception, whose SIM
    # decoder stayed silent on 2026-10-28 until perception restarted.
    "source_stalled": [("retry",), ("source",), ("retry",), ("restart", "jetson", "idcs-perception.service"),
                       ("retry",)],
    "recorder_jetson": [("restart", "jetson", "idcs-recorder.service")],
    "recorder_pc": [("restart", "pc", "idcs-pc-recorder.service")],
    "mode_lost": [("restore",)],
}
HELPER_HOSTS = ("jetson", "pc")



def _source_stalled(text: str) -> bool:
    """A selected input that delivers no frames: stalled, or quarantined after its sender restarted."""
    return "not progressing" in text or "quarantined" in text

def _short(text: Any) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= TEXT_MAX else text[:TEXT_MAX - 3] + "..."


def unit_label(unit: str) -> str:
    return unit.removeprefix("idcs-").removesuffix(".service").replace("-", " ").upper()


def mode_label(applied: Mapping) -> str:
    source = "SIM" if applied.get("source") == "sim" else "CAMERA"
    processing = applied.get("processing")
    return source + (f"/{processing.upper()}" if processing in ("yolo", "roi") else "")


@dataclass
class Repairs:
    """What the display can do; the monitor decides when."""

    reconnect: Callable[[], None] = lambda: None
    retry_video: Callable[[], bool] = lambda: False
    set_mode: Callable[[str, str | None], None] = lambda mode, scene: None
    set_processing: Callable[[str], None] = lambda mode: None
    notice: Callable[[str], None] = lambda text: None


@dataclass
class FaultMonitor:
    board: FaultBoard
    state_path: Path | None = None
    repairs: Repairs = field(default_factory=Repairs)
    started_s: float = field(default_factory=time.monotonic)
    hub: Any = None  # rpi.display.repair_hub.RepairHub; None: no service reports or restarts
    _owner: dict | None = None
    _applied: dict | None = None  # last applied software selection before a restart
    _restore: dict | None = None  # waiting for the coordinator to accept it
    _lost: dict | None = None  # the mode a restart lost, until it runs again
    _requested: dict | None = None  # the last software selection the coordinator was asked for
    _settle_until_s: float = 0.0
    _selection: dict = field(default_factory=dict)
    _settled_key: tuple | None = None
    _settled_since: float = 0.0
    _message: str | None = None
    _rpc_failures: dict = field(default_factory=dict)
    _ack_session: str | None = None
    _ack_count: int = 0
    _ladders: dict = field(default_factory=dict)  # fault id -> {step, next_s}
    _requests: dict = field(default_factory=dict)  # restart request id -> fault id
    _recent: dict = field(default_factory=dict)  # fix -> monotonic time it last ran
    _units: dict = field(default_factory=dict)  # (host, unit) -> last reported row
    _maintenance_release: str | None = None
    maintenance: dict | None = None  # rpi.display.maintenance lease while a release installs

    def __post_init__(self) -> None:
        stored = self._load()
        self._owner = stored.get("owner") if isinstance(stored.get("owner"), dict) else None
        self._applied = stored.get("applied") if isinstance(stored.get("applied"), dict) else None

    # --- inputs ----------------------------------------------------------------

    def set_maintenance(self, lease: dict | None, now_s: float) -> None:
        """Suspend faults and fixes while a release installs; settle again after."""
        if lease is None and self.maintenance is not None:
            # Services were stopped and started on purpose: links get the
            # startup grace, half-debounced conditions start over, and unit
            # PIDs are a new baseline (install restarts are not news).
            self._maintenance_release = self.maintenance.get("release")
            self.started_s = now_s
            self.board._pending.clear()
            self._units.clear()
            self._settled_key = None
        self.maintenance = lease

    def evaluate(self, status, now_s: float, wall_s: float, *, video_recovery: Mapping | None = None) -> None:
        if self.maintenance is not None:
            if self.hub is not None:
                self.hub.poll()  # keep draining reports; none is evaluated
            return
        grace = now_s - self.started_s < STARTUP_GRACE_S
        agent_fresh = status._agent_recent(now_s)
        self.board.condition(
            "jetson_link", not agent_fresh and not grace,
            "JETSON NOT ANSWERING", now_s=now_s, wall_s=wall_s, severity="critical", host="jetson",
            hint="Jetson power and network; idcs-operator-agent")
        self.board.condition(
            "panel_link", not status.panel.live(now_s) and not grace,
            "PANEL INPUTS SILENT", now_s=now_s, wall_s=wall_s, severity="critical", host="pi",
            hint="idcs-manual on the Pi (not restarted automatically: panel and E-stop path)")
        if agent_fresh:
            self._agent_faults(status.agent_state, now_s, wall_s)
        else:
            self._settled_key = None  # a returning coordinator's sources settle again
        expected = agent_fresh and self._source_expected(status.agent_state, now_s)
        failed = dict(video_recovery or {}).get("state") == "failed"
        self.board.condition(
            "video", expected and not failed and not status.video.live(now_s),
            "VIDEO LOST", now_s=now_s, wall_s=wall_s, severity="critical", host="jetson",
            hint="return video from the Jetson; idcs-perception")
        self.board.condition(
            "video_receiver", failed, "VIDEO RECEIVER FAILED", now_s=now_s, wall_s=wall_s,
            severity="critical", host="pi", hint="Pi video receiver; Operations > Reconnect video")
        self.board.condition(
            "perception", expected and not status.perception.live(now_s),
            "NO PERCEPTION DATA", now_s=now_s, wall_s=wall_s, severity="fault", host="jetson",
            hint="idcs-perception on the Jetson")
        if self.hub is not None:
            self.hub.poll()
            self._services(status, agent_fresh, grace, now_s, wall_s)
        self._escalate(now_s, wall_s)

    def on_panel(self, panel: Mapping, wall_s: float, now_s: float | None = None) -> bool:
        """True when runtime control captured a new acknowledgement click."""
        ack = panel.get("fault_ack")
        if not isinstance(ack, Mapping) or not isinstance(ack.get("session"), str):
            return False
        count = ack.get("count")
        if type(count) is not int:
            return False
        if ack["session"] != self._ack_session or self.maintenance is not None:
            # Runtime control (re)started, or inputs are locked: new baseline,
            # so a click during an install is never counted afterwards.
            self._ack_session, self._ack_count = ack["session"], count
            return False
        if count <= self._ack_count:
            return False
        self._ack_count = count
        self.acknowledge(wall_s, source="joystick", now_s=now_s)
        return True

    def acknowledge(self, wall_s: float, *, source: str, retry_active: bool = False,
                    now_s: float | None = None) -> list[Fault]:
        now_s = time.monotonic() if now_s is None else now_s
        if self.maintenance is not None:
            return []  # inputs are locked while a release installs
        fresh = self.board.acknowledge(wall_s=wall_s, source=source)
        targets = list(fresh)
        if retry_active:  # menu: also retry what was acknowledged before and is still present
            for fault in self.board.faults():
                if fault.active and fault not in targets:
                    self._ladders.pop(fault.id, None)  # start its ladder again
                    targets.append(fault)
        for fault in targets:
            if fault.id in self._ladders:
                continue  # a recurrence while its fixes are still running
            if not fault.active:
                # Recovered, or an event: nothing is broken now. (2026-11-01: an
                # acknowledgement restarted Jetson perception for a return-route
                # fault that had recovered ten minutes earlier.)
                continue
            if self.ladder(fault.id):
                self._advance(fault, now_s, wall_s)
            elif fault.active:
                self.board.resolution(fault.id, "no automatic fix; see Check", wall_s=wall_s)
        return fresh

    def banner(self) -> str | None:
        """The board's top fault, naming what acknowledging it will do.

        "CLICK TO ACK" becomes "CLICK: RESTART PERCEPTION" (the PC shows K)
        when the click starts a fix; a recovered fault or one with no fix
        keeps the plain acknowledgement.
        """
        banner = self.board.banner()
        faults = self.board.faults()
        if banner is None or not banner.endswith(" - CLICK TO ACK") or not faults[0].active:
            return banner
        action = self.ack_action(faults[0])
        return banner if action is None else banner.removesuffix(" - CLICK TO ACK") + " - CLICK: " + action.upper()

    def ack_action(self, fault: Fault) -> str | None:
        """What acknowledging this active fault would do first, or None (no side effects)."""
        if fault.id in self._ladders:
            return None  # its fixes are already running
        for step in self.ladder(fault.id):
            kind = step[0]
            if kind == "reconnect":
                return "reconnect"
            if kind == "video":
                return "reopen video"
            if kind == "restart":
                return "restart " + unit_label(step[2])
            if kind == "retry" and self._requested is not None:
                return "ask for " + mode_label(self._requested) + " again"
            if kind == "source":
                sim = "sim" in (self._selection.get("source"), (self._requested or {}).get("source"),
                                (self._applied or {}).get("source"))
                if sim:
                    return "restart SIM RUNTIME"
                if fault.id != "video":
                    return "restart PERCEPTION"
            if kind == "restore":
                restore = self._restore
                if restore is not None and restore.get("stage") == "pending":
                    return "restore"  # the fault text already names the mode
                return None
        return None

    def lamp_message(self) -> dict:
        faults = self.board.faults()
        message = dict(type="fault_lamp_v1", lamp=self.board.lamp(), count=len(faults),
                       unacknowledged=sum(not f.acked for f in faults))
        if self.maintenance is not None:
            message["lamp"] = "clear"  # nothing can be acknowledged during an install
        return message

    # --- repairs ---------------------------------------------------------------------

    def ladder(self, fault_id: str) -> list[tuple]:
        kind, _, rest = fault_id.partition(":")
        if kind == "unit_failed":
            host, _, unit = rest.partition(":")
            report = None if self.hub is None else self.hub.report(host)
            return [("restart", host, unit)] if report is not None and unit in report.restartable else []
        return LADDERS.get(kind, [])

    def _advance(self, fault: Fault, now_s: float, wall_s: float) -> None:
        state = self._ladders.setdefault(fault.id, dict(step=0, next_s=None))
        steps = self.ladder(fault.id)
        while state["step"] < len(steps):
            step = steps[state["step"]]
            state["step"] += 1
            outcome = self._run(step, fault, now_s, wall_s)
            if outcome is None:
                continue  # does not apply here; try the next fix
            text, wait = outcome
            self.board.resolution(fault.id, text, wall_s=wall_s)
            state["next_s"] = None if wait is None else now_s + wait
            return
        state["next_s"] = None
        self.board.resolution(fault.id, "automatic fixes used up; " + (fault.hint or "needs attention"),
                              wall_s=wall_s)

    def _escalate(self, now_s: float, wall_s: float) -> None:
        for fault_id in list(self._ladders):
            fault = self.board.get(fault_id)
            if fault is None or not fault.active:
                del self._ladders[fault_id]  # fixed, or gone from the board
                continue
            due = self._ladders[fault_id]["next_s"]
            if due is not None and now_s >= due and fault.acked:
                self._advance(fault, now_s, wall_s)
        if self.hub is not None:
            for reply in self.hub.take_replies():
                fault_id = self._requests.pop(reply.get("request_id"), None)
                if fault_id is None or reply.get("ok"):
                    continue
                unit = unit_label(str(reply.get("unit")))
                if reply.get("limit"):
                    self._ladders.pop(fault_id, None)
                    self.board.resolution(fault_id, f"{unit} restarted twice already; needs attention",
                                          wall_s=wall_s)
                else:
                    self.board.resolution(fault_id, _short(f"{unit} not restarted: {reply.get('error')}"),
                                          wall_s=wall_s)
                    if fault_id in self._ladders:
                        self._ladders[fault_id]["next_s"] = now_s  # go on with the next fix

    def _run(self, step: tuple, fault: Fault, now_s: float, wall_s: float) -> tuple[str, float | None] | None:
        kind = step[0]
        if kind == "source":  # whatever feeds the frames: the SIM renderer or the camera pipeline
            sim = "sim" in (self._selection.get("source"), (self._requested or {}).get("source"),
                            (self._applied or {}).get("source"))
            step = ("restart", "pc", "idcs-sim-runtime.service") if sim else (
                ("restart", "jetson", "idcs-perception.service") if fault.id != "video" else None)
            if step is None:
                return None
            kind = "restart"
        recent = self._recent.get(step)
        wait = WAIT_S[kind]
        if recent is not None and wait is not None and now_s - recent < wait:
            return "fix already running for another fault", wait - (now_s - recent)
        self._recent[step] = now_s
        if kind == "reconnect":
            self.repairs.reconnect()
            return "links reopened, waiting for data", wait
        if kind == "video":
            retried = self.repairs.retry_video()
            return ("video receiver restarted" if retried
                    else "receiver running; waiting for the Jetson stream"), wait
        if kind == "restore":
            return self._start_restore(), wait
        if kind == "retry":
            requested = self._requested
            if requested is None:
                return None
            self.repairs.set_mode(requested["source"],
                                  requested.get("scene") if requested["source"] == "sim" else None)
            return f"asked for {mode_label(requested)} again", wait
        if kind == "restart":
            _, host, unit = step
            if self.hub is None:
                return f"cannot restart {unit_label(unit)}: no restart helpers", 0.0
            request_id, error = self.hub.restart(host, unit, fault.id)
            if error is not None:
                return _short(f"cannot restart {unit_label(unit)}: {error}"), 0.0
            self._requests[request_id] = fault.id
            return f"restarting {unit_label(unit)} on the {host.upper() if host == 'pc' else host.title()}", wait
        return None

    def _start_restore(self) -> str:
        restore = self._restore
        if restore is None or restore.get("stage") != "pending":
            if self._lost is not None and self._lost.get("backend") != "simulated":
                return "hardware modes are not restored automatically; choose it in the menu"
            return "nothing to restore"
        restore["stage"] = "mode"
        label = "Simulator" if restore["source"] == "sim" else "Camera"
        self.repairs.set_mode(restore["source"], restore.get("scene") if restore["source"] == "sim" else None)
        self.repairs.notice(f"Restoring {label} after the restart")
        return f"restoring {mode_label(restore)}"

    @staticmethod
    def _pc_required(state: Mapping) -> bool:
        runtime = state.get("runtime") or {}
        selection = runtime.get("selection") or {}
        requested = runtime.get("requested") or {}
        if runtime:
            return selection.get("source") == "sim" or requested.get("source") == "sim"
        return str(state.get("mode", "")).startswith("sim")

    # --- service reports ------------------------------------------------------------

    def _services(self, status, agent_fresh: bool, grace: bool, now_s: float, wall_s: float) -> None:
        state = status.agent_state
        pc_offline = state.get("pc_connected", state.get("pc_online")) is False
        for host in HELPER_HOSTS:
            # An absent PC needs no repair helper.
            host_up = agent_fresh and (host == "jetson" or not pc_offline)
            self.board.condition(
                f"helper_{host}", host_up and not grace and self.hub.report(host) is None,
                f"{host.upper() if host == 'pc' else host.title()} RESTART HELPER NOT CONNECTED",
                now_s=now_s, wall_s=wall_s, severity="warning", host=host,
                hint=f"idcs-repair on the {host}; automatic restarts there are unavailable")
        for host, report in list(self.hub.reports.items()):
            if self.hub.report(host) is None or (host == "pc" and pc_offline and not self._pc_required(state)):
                continue
            for unit, row in report.units.items():
                if not isinstance(row, Mapping):
                    continue
                previous = self._units.get((host, unit))
                self._units[(host, unit)] = dict(row)
                label = unit_label(unit)
                prefix = "" if host == "jetson" else f"{host.upper()} "
                if previous is not None:
                    before, after = previous.get("restarts"), row.get("restarts")
                    if type(before) is int and type(after) is int and after > before:
                        self.board.event(f"crash:{host}:{unit}", f"{prefix}{label} CRASHED", now_s=now_s,
                                         wall_s=wall_s, host=host,
                                         hint=f"systemd restarted it; journalctl -u {unit}")
                        self.board.resolution(f"crash:{host}:{unit}", "restarted automatically", wall_s=wall_s)
                    elif row.get("pid") and previous.get("pid") and row.get("pid") != previous.get("pid"):
                        self.board.info(f"restart:{host}:{unit}", f"{prefix}{label} restarted",
                                        wall_s=wall_s, host=host)
                restartable = unit in report.restartable
                self.board.condition(
                    f"unit_failed:{host}:{unit}", row.get("active") == "failed",
                    f"{prefix}{label} STOPPED (gave up restarting)", now_s=now_s, wall_s=wall_s,
                    severity="critical", host=host,
                    hint=(f"restarted on acknowledge; journalctl -u {unit}" if restartable
                          else f"restart it by hand after checking it: {unit}"))

    # --- coordinator state ---------------------------------------------------------

    def _agent_faults(self, state: Mapping, now_s: float, wall_s: float) -> None:
        self._restart(state.get("runtime_process_owner"), state, now_s, wall_s)
        settling = now_s < self._settle_until_s  # a restarted coordinator is still reconnecting
        runtime = state.get("runtime") if isinstance(state.get("runtime"), Mapping) else {}
        selection = runtime.get("selection") if isinstance(runtime.get("selection"), Mapping) else {}
        self._selection = dict(selection)
        requested = next((runtime[key] for key in ("requested", "last_requested")
                          if isinstance(runtime.get(key), Mapping)), None)
        if requested is not None:
            # Only software selections are asked for again: a hardware backend
            # is never started by an automatic fix, and Standby needs no retry.
            retryable = (requested.get("source") in ("camera", "sim")
                         and requested.get("backend") in ("simulated", "disabled"))
            self._requested = dict(source=requested["source"], scene=requested.get("scene"),
                                   processing=requested.get("processing"),
                                   backend=requested.get("backend")) if retryable else None
        error = runtime.get("error")
        # A quarantined input (e.g. the SIM decoder after the renderer restarted or moved to another PC) needs the
        # same ladder as a stalled one, ending in a Jetson perception restart (bench 2026-11-25).
        stalled = bool(error) and _source_stalled(str(error))
        self.board.condition("source_stalled", stalled and not settling, "INCOMING SOURCE NOT PROGRESSING",
                             now_s=now_s, wall_s=wall_s, host="jetson",
                             hint="the SIM renderer on the PC, the camera, or Jetson perception")
        self.board.condition("runtime_error", bool(error) and not stalled and not settling,
                             _short(f"RUNTIME: {error}"), now_s=now_s, wall_s=wall_s, host="jetson")
        config_error = state.get("config_error") or state.get("config_notification_error")
        self.board.condition("config_error", bool(config_error), _short(f"CONFIG: {config_error}"),
                             now_s=now_s, wall_s=wall_s, severity="warning", host="jetson",
                             hint="restarting reloads the same config; fix the key in Settings")
        pc_required = self._pc_required(state)
        if "pc_online" in state:
            self.board.condition("pc_link", pc_required and state.get("pc_online") is False and not settling, "PC NOT ANSWERING",
                                 now_s=now_s, wall_s=wall_s, severity="critical", host="pc",
                                 hint="PC power and network; idcs-runtime.target on the PC")
        if "clock_peer_online" in state:
            self.board.condition("clock_link", pc_required and state.get("clock_peer_online") is False and not settling,
                                 "PC CLOCK LINK DOWN", now_s=now_s, wall_s=wall_s, host="pc",
                                 hint="clock responder in idcs-sim-runtime on the PC")
        route = state.get("return_route") if isinstance(state.get("return_route"), Mapping) else None
        if route is not None:
            receipt = route.get("receipt") if isinstance(route.get("receipt"), Mapping) else {}
            problem = route.get("error") or receipt.get("fault") or (receipt.get("ok") is False and "refused")
            self.board.condition("return_route", bool(problem) and not settling,
                                 _short(f"RETURN VIDEO ROUTE: {problem}"),
                                 now_s=now_s, wall_s=wall_s, host="jetson")
        auxiliary = state.get("auxiliary") if isinstance(state.get("auxiliary"), Mapping) else {}
        hosts = auxiliary.get("hosts") if isinstance(auxiliary.get("hosts"), Mapping) else {}
        for host, value in hosts.items():
            if not isinstance(value, Mapping):
                continue
            problem = value.get("error") or (value.get("healthy") is False and "unhealthy")
            # Older agents represent an absent optional recorder as this error.
            if host == "pc" and not pc_required and state.get("pc_online") is False and problem == "PC offline":
                problem = None
            self.board.condition(f"recorder_{host}", bool(problem) and not settling,
                                 _short(f"{str(host).upper()} RECORDER: {problem}"),
                                 now_s=now_s, wall_s=wall_s, host=str(host))
        self._rpc(runtime, now_s, wall_s)
        message = state.get("message")
        if isinstance(message, str) and message != self._message:
            if self._message is not None and " failed" in message:
                if _source_stalled(message):
                    self.board.event("source_stalled:mode", _short(message.upper()), now_s=now_s,
                                     wall_s=wall_s, host="jetson", hint="the SIM renderer on the PC, or the camera")
                else:
                    self.board.event("mode_failed", _short(message.upper()), now_s=now_s, wall_s=wall_s,
                                     host="jetson")
            self._message = message
        self._remember_applied(runtime, state)
        self._continue_restore(runtime, state, now_s)
        lost = self._lost
        self.board.condition(
            "mode_lost", lost is not None, f"MODE LOST IN RESTART: was {mode_label(lost or {})}",
            now_s=now_s, wall_s=wall_s, host="jetson",
            hint=("restored on acknowledge" if (lost or {}).get("backend") == "simulated"
                  else "hardware modes are not restored automatically; choose it in the menu"))

    def _restart(self, owner: Any, state: Mapping, now_s: float, wall_s: float) -> None:
        if not isinstance(owner, Mapping) or not owner.get("boot_id"):
            return
        current = {key: owner.get(key) for key in ("boot_id", "pid", "start_ticks", "source_root")}
        previous = self._owner
        maintenance_release, self._maintenance_release = self._maintenance_release, None
        if previous == current:
            return
        self._owner = current
        self._settle_until_s = now_s + RESTART_SETTLE_S
        if previous is not None:
            runtime = state.get("runtime") if isinstance(state.get("runtime"), Mapping) else {}
            selection = runtime.get("selection") if isinstance(runtime.get("selection"), Mapping) else {}
            planned_park = False
            if previous.get("boot_id") != current["boot_id"]:
                # Nobody reboots the Jetson as a fix: power loss or a crash.
                self.board.event("jetson_restart", "JETSON REBOOTED", now_s=now_s, wall_s=wall_s,
                                 severity="critical", host="jetson",
                                 hint="unexpected reboot: power supply or reset; see the fault log")
            elif previous.get("source_root") != current["source_root"]:
                release = Path(str(current["source_root"])).name
                planned_park = (maintenance_release in (release, release + "-sealed")
                                and self._parked(runtime, selection))
                self.board.info("coordinator_restart", f"Jetson updated to {release}", wall_s=wall_s,
                                host="jetson")
            else:
                self.board.info("coordinator_restart", "Jetson coordinator restarted", wall_s=wall_s,
                                host="jetson")
            if planned_park:
                self._applied = self._lost = self._restore = None
            else:
                self._plan_restore(selection)
        self._save()

    @staticmethod
    def _parked(runtime: Mapping, selection: Mapping) -> bool:
        revision = runtime.get("revision")
        return (selection.get("source") == "none" and selection.get("backend") == "disabled"
                and runtime.get("inhibited") is True and type(revision) is int and revision > 0
                and not runtime.get("transition") and not runtime.get("error"))

    def _plan_restore(self, selection: Mapping) -> None:
        applied = self._applied
        lost = applied is not None and selection.get("source") == "none"
        self._lost = dict(applied) if lost else None
        self._restore = dict(applied, stage="pending") if lost and applied.get("backend") == "simulated" else None

    def _remember_applied(self, runtime: Mapping, state: Mapping) -> None:
        selection = runtime.get("selection") if isinstance(runtime.get("selection"), Mapping) else {}
        if state.get("busy") is not None or runtime.get("busy") is not None:
            return
        if selection.get("source") not in ("camera", "sim"):
            requested = runtime.get("last_requested") or {}
            if (self._applied is not None and self._lost is None and requested.get("source") == "none"
                    and self._parked(runtime, selection)):
                self._applied = None
                self._save()
            return
        if self._restore is None:
            self._lost = None  # a mode runs again
        applied = dict(source=selection.get("source"), scene=selection.get("scene"),
                       processing=state.get("processing_mode"), backend=selection.get("backend"))
        if self._restore is None and applied != self._applied:
            self._applied = applied
            self._save()

    def _rpc(self, runtime: Mapping, now_s: float, wall_s: float) -> None:
        timing = runtime.get("rpc_timing") if isinstance(runtime.get("rpc_timing"), Mapping) else {}
        session = runtime.get("coordinator_session")
        for name, value in timing.items():
            if not isinstance(value, Mapping) or type(value.get("failures")) is not int:
                continue
            key = (session, name)
            previous = self._rpc_failures.get(key)
            self._rpc_failures[key] = value["failures"]
            if previous is not None and value["failures"] > previous:
                self.board.event(f"rpc_{name}", _short(f"JETSON {name.upper()} FAILED: {value.get('last_error')}"),
                                 now_s=now_s, wall_s=wall_s, host="jetson")

    def _source_expected(self, state: Mapping, now_s: float) -> bool:
        runtime = state.get("runtime") if isinstance(state.get("runtime"), Mapping) else {}
        selection = runtime.get("selection") if isinstance(runtime.get("selection"), Mapping) else {}
        source = selection.get("source") if runtime else state.get("mode")
        busy = state.get("busy") or runtime.get("busy")
        key = (source, busy, (runtime.get("token") or {}).get("source_session") if runtime else None)
        if key != self._settled_key:
            self._settled_key, self._settled_since = key, now_s
        return (source not in (None, "none", "standby", "unknown") and not busy
                and now_s - self._settled_since >= SETTLE_S)

    def _continue_restore(self, runtime: Mapping, state: Mapping, now_s: float) -> None:
        restore = self._restore
        if restore is None:
            return
        selection = runtime.get("selection") if isinstance(runtime.get("selection"), Mapping) else {}
        if restore.get("stage") == "pending":
            if selection.get("source") not in (None, "none"):
                self._restore = None  # the operator chose a mode before acknowledging
                self._remember_applied(runtime, state)
            return
        if now_s - restore.setdefault("since_s", now_s) > RESTORE_TIMEOUT_S:
            self.repairs.notice("Restore after restart did not complete; choose the mode in the menu")
            self._restore = None
            return
        if state.get("busy") is not None or runtime.get("busy") is not None:
            return
        if selection.get("source") != restore["source"]:
            return  # still applying, or refused (the refusal shows as a notice)
        if restore["stage"] == "mode":
            processing = restore.get("processing")
            if processing in ("yolo", "roi") and state.get("processing_mode") != processing:
                restore["stage"] = "processing"
                self.repairs.set_processing(processing)
                return
        self.repairs.notice("Restored the mode from before the restart")
        self._restore = None
        self._remember_applied(runtime, state)

    # --- persistence -----------------------------------------------------------------

    def _load(self) -> dict:
        if self.state_path is None:
            return {}
        try:
            stored = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return {}
        return stored if isinstance(stored, dict) else {}

    def _save(self) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(owner=self._owner, applied=self._applied), indent=1))
            temporary.replace(self.state_path)
        except OSError as exc:
            log.warning("could not save %s: %s", self.state_path, exc)

    # --- presentation ------------------------------------------------------------

    def history_lines(self, count: int = 12) -> list[str]:
        lines = []
        for record in reversed(self.board.log.tail(count)):
            stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(float(record.get("wall_s", 0))))
            lines.append(_short(f"{stamp} {record.get('action', '?'):<12} {record.get('text', '')}"))
        return lines or ["No faults recorded."]
