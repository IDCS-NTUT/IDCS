"""Panel display fault monitor: what the red light and the alert bar report.

The display already hears every link the operator depends on, so it owns the
fault board (``common.faults``). Each tick it turns link freshness and the
Jetson coordinator's state into conditions and events, publishes the lamp
pattern to ``rpi.runtime_control`` (which drives the red light), and takes
joystick clicks that runtime control captured as acknowledgements.

Acknowledgement starts the automatic repair of what was acknowledged, where
the Pi can repair it: reconnect its links, reopen a failed video receiver, and
return the software (SIM/camera) mode that was running before a Jetson
restart. A hardware backend is never restored automatically.

The last coordinator identity and applied mode are kept in ``state_path``, so
a Jetson restart is seen even when the display restarted too.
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
RESTORE_TIMEOUT_S = 90.0  # a restore the coordinator has not applied by then is abandoned
TEXT_MAX = 56

# Fault ids -> how the Pi repairs them after acknowledgement.
REPAIRS = {
    "jetson_link": "reconnect",
    "video": "video",
    "perception": "reconnect",
    "jetson_restart": "restore",
    "coordinator_restart": "restore",
}


def _short(text: Any) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= TEXT_MAX else text[:TEXT_MAX - 3] + "..."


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
    _owner: dict | None = None
    _applied: dict | None = None  # last applied software selection before a restart
    _restore: dict | None = None  # waiting for the coordinator to accept it
    _settled_key: tuple | None = None
    _settled_since: float = 0.0
    _message: str | None = None
    _rpc_failures: dict = field(default_factory=dict)
    _ack_session: str | None = None
    _ack_count: int = 0

    def __post_init__(self) -> None:
        stored = self._load()
        self._owner = stored.get("owner") if isinstance(stored.get("owner"), dict) else None
        self._applied = stored.get("applied") if isinstance(stored.get("applied"), dict) else None

    # --- inputs ----------------------------------------------------------------

    def evaluate(self, status, now_s: float, wall_s: float, *, video_recovery: Mapping | None = None) -> None:
        grace = now_s - self.started_s < STARTUP_GRACE_S
        agent_fresh = status._agent_recent(now_s)
        self.board.condition(
            "jetson_link", not agent_fresh and not grace,
            "JETSON NOT ANSWERING", now_s=now_s, wall_s=wall_s, severity="critical", host="jetson",
            hint="Jetson power and network; idcs-operator-agent")
        self.board.condition(
            "panel_link", not status.panel.live(now_s) and not grace,
            "PANEL INPUTS SILENT", now_s=now_s, wall_s=wall_s, severity="critical", host="pi",
            hint="idcs-manual on the Pi")
        if agent_fresh:
            self._agent_faults(status.agent_state, now_s, wall_s)
        else:
            self._settled_key = None  # a returning coordinator's sources settle again
        expected = agent_fresh and self._source_expected(status.agent_state, now_s)
        recovery = dict(video_recovery or {})
        failed = recovery.get("state") == "failed"
        self.board.condition(
            "video", (expected and not status.video.live(now_s)) or failed,
            "VIDEO RECEIVER FAILED" if failed else "VIDEO LOST", now_s=now_s, wall_s=wall_s,
            severity="critical", host="pi" if failed else "jetson",
            hint="return video from the Jetson; Operations > Reconnect video")
        self.board.condition(
            "perception", expected and not status.perception.live(now_s),
            "NO PERCEPTION DATA", now_s=now_s, wall_s=wall_s, severity="fault", host="jetson",
            hint="idcs-perception on the Jetson")

    def on_panel(self, panel: Mapping, wall_s: float) -> bool:
        """True when runtime control captured a new acknowledgement click."""
        ack = panel.get("fault_ack")
        if not isinstance(ack, Mapping) or not isinstance(ack.get("session"), str):
            return False
        count = ack.get("count")
        if type(count) is not int:
            return False
        if ack["session"] != self._ack_session:  # runtime control (re)started: new baseline
            self._ack_session, self._ack_count = ack["session"], count
            return False
        if count <= self._ack_count:
            return False
        self._ack_count = count
        self.acknowledge(wall_s, source="joystick")
        return True

    def acknowledge(self, wall_s: float, *, source: str, retry_active: bool = False) -> list[Fault]:
        fresh = self.board.acknowledge(wall_s=wall_s, source=source)
        targets = list(fresh)
        if retry_active:  # menu: also retry what was acknowledged before and is still present
            targets += [f for f in self.board.faults() if f.active and f not in targets]
        self._repair(targets, wall_s)
        return fresh

    def lamp_message(self) -> dict:
        faults = self.board.faults()
        return dict(type="fault_lamp_v1", lamp=self.board.lamp(), count=len(faults),
                    unacknowledged=sum(not f.acked for f in faults))

    # --- coordinator state ---------------------------------------------------------

    def _agent_faults(self, state: Mapping, now_s: float, wall_s: float) -> None:
        self._restart(state.get("runtime_process_owner"), state, now_s, wall_s)
        runtime = state.get("runtime") if isinstance(state.get("runtime"), Mapping) else {}
        error = runtime.get("error")
        self.board.condition("runtime_error", bool(error), _short(f"RUNTIME: {error}"),
                             now_s=now_s, wall_s=wall_s, host="jetson")
        config_error = state.get("config_error") or state.get("config_notification_error")
        self.board.condition("config_error", bool(config_error), _short(f"CONFIG: {config_error}"),
                             now_s=now_s, wall_s=wall_s, severity="warning", host="jetson")
        if "pc_online" in state:
            self.board.condition("pc_link", state.get("pc_online") is False, "PC NOT ANSWERING",
                                 now_s=now_s, wall_s=wall_s, severity="critical", host="pc",
                                 hint="PC power and network; idcs-runtime.target on the PC")
        if "clock_peer_online" in state:
            self.board.condition("clock_link", state.get("clock_peer_online") is False, "PC CLOCK LINK DOWN",
                                 now_s=now_s, wall_s=wall_s, host="pc")
        route = state.get("return_route") if isinstance(state.get("return_route"), Mapping) else None
        if route is not None:
            receipt = route.get("receipt") if isinstance(route.get("receipt"), Mapping) else {}
            problem = route.get("error") or receipt.get("fault") or (receipt.get("ok") is False and "refused")
            self.board.condition("return_route", bool(problem), _short(f"RETURN VIDEO ROUTE: {problem}"),
                                 now_s=now_s, wall_s=wall_s, host="jetson")
        auxiliary = state.get("auxiliary") if isinstance(state.get("auxiliary"), Mapping) else {}
        hosts = auxiliary.get("hosts") if isinstance(auxiliary.get("hosts"), Mapping) else {}
        for host, value in hosts.items():
            if not isinstance(value, Mapping):
                continue
            problem = value.get("error") or (value.get("healthy") is False and "unhealthy")
            self.board.condition(f"recorder_{host}", bool(problem),
                                 _short(f"{str(host).upper()} RECORDER: {problem}"),
                                 now_s=now_s, wall_s=wall_s, host=str(host))
        self._rpc(runtime, now_s, wall_s)
        message = state.get("message")
        if isinstance(message, str) and message != self._message:
            if self._message is not None and " failed" in message:
                self.board.event("mode_failed", _short(message.upper()), now_s=now_s, wall_s=wall_s,
                                 host="jetson")
            self._message = message
        self._remember_applied(runtime, state)
        self._continue_restore(runtime, state, now_s)

    def _restart(self, owner: Any, state: Mapping, now_s: float, wall_s: float) -> None:
        if not isinstance(owner, Mapping) or not owner.get("boot_id"):
            return
        current = {key: owner.get(key) for key in ("boot_id", "pid", "start_ticks", "source_root")}
        previous = self._owner
        if previous == current:
            return
        self._owner = current
        if previous is not None:
            runtime = state.get("runtime") if isinstance(state.get("runtime"), Mapping) else {}
            selection = runtime.get("selection") if isinstance(runtime.get("selection"), Mapping) else {}
            if previous.get("boot_id") != current["boot_id"]:
                self.board.event("jetson_restart", "JETSON RESTARTED", now_s=now_s, wall_s=wall_s,
                                 severity="critical", host="jetson",
                                 hint="unexpected reboot: power supply or reset; see the fault log")
                self._plan_restore(selection)
            elif previous.get("source_root") != current["source_root"]:
                release = Path(str(current["source_root"])).name
                self.board.event("coordinator_restart", _short(f"JETSON UPDATED: {release}"),
                                 now_s=now_s, wall_s=wall_s, severity="warning", host="jetson")
                self._plan_restore(selection)
            else:
                self.board.event("coordinator_restart", "JETSON COORDINATOR RESTARTED", now_s=now_s,
                                 wall_s=wall_s, host="jetson", hint="idcs-operator-agent restarted or crashed")
                self._plan_restore(selection)
        self._save()

    def _plan_restore(self, selection: Mapping) -> None:
        applied = self._applied
        if (applied is not None and selection.get("source") == "none"
                and applied.get("backend") == "simulated"):
            self._restore = dict(applied, stage="pending")
        else:
            self._restore = None

    def _remember_applied(self, runtime: Mapping, state: Mapping) -> None:
        selection = runtime.get("selection") if isinstance(runtime.get("selection"), Mapping) else {}
        if (state.get("busy") is not None or runtime.get("busy") is not None
                or selection.get("source") not in ("camera", "sim")):
            return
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

    # --- repairs ---------------------------------------------------------------------

    def _repair(self, faults: list[Fault], wall_s: float) -> None:
        done = set()
        for fault in faults:
            kind = REPAIRS.get(fault.id)
            if kind is None:
                if fault.active:
                    self.board.resolution(fault.id, "no automatic fix on the Pi; see Check", wall_s=wall_s)
                continue
            if kind in done:
                continue
            done.add(kind)
            if kind == "reconnect":
                self.repairs.reconnect()
                self.board.resolution(fault.id, "links reopened, waiting for data", wall_s=wall_s)
            elif kind == "video":
                retried = self.repairs.retry_video()
                self.board.resolution(fault.id, "video receiver restarted" if retried
                                      else "receiver running; waiting for the Jetson stream", wall_s=wall_s)
            elif kind == "restore":
                self._start_restore(fault, wall_s)

    def _start_restore(self, fault: Fault, wall_s: float) -> None:
        restore = self._restore
        if restore is None or restore.get("stage") != "pending":
            self.board.resolution(fault.id, "nothing to restore", wall_s=wall_s)
            return
        restore["stage"] = "mode"
        label = "Simulator" if restore["source"] == "sim" else "Camera"
        self.repairs.set_mode(restore["source"], restore.get("scene") if restore["source"] == "sim" else None)
        self.repairs.notice(f"Restoring {label} after the restart")
        self.board.resolution(fault.id, f"restoring {label}", wall_s=wall_s)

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
