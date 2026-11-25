"""What the panel display knows about the system, and how fresh it is.

Each input is a *link* (video frames, perception snapshots, controller
diagnostics, panel state) with a last-seen time and a rate. A link is live
while its last message is younger than ``STALE_S``. Nothing here talks to a
socket: the app feeds messages in, the renderer and menu pages read out.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Mapping
from common.video_health import ReturnVideoHealth

STALE_S = 1.0


@dataclass
class Link:
    last_s: float | None = None
    count: int = 0
    _times: deque = field(default_factory=lambda: deque(maxlen=120))

    def mark(self, now_s: float) -> None:
        self.last_s = now_s
        self.count += 1
        self._times.append(now_s)

    def live(self, now_s: float) -> bool:
        return self.last_s is not None and now_s - self.last_s <= STALE_S

    def age_s(self, now_s: float) -> float | None:
        return None if self.last_s is None else now_s - self.last_s

    def rate_hz(self, now_s: float, window_s: float = 1.0) -> float:
        recent = [t for t in self._times if now_s - t <= window_s]
        if len(recent) < 2:
            return 0.0
        return (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6)


@dataclass(frozen=True)
class TrackRow:
    track_id: int
    class_id: str
    confidence: float
    missed_frames: int
    selected: bool
    distance_m: float | None
    box: tuple[float, float, float, float] | None = None  # normalized x, y, w, h
    rank: int | None = None  # Planner rank, never a renamed tracker ID.

    def display_name(self, multiple: bool) -> str:
        return (f"R{self.rank} " if multiple and self.rank is not None else "") + self.class_id


@dataclass
class SystemStatus:
    video: Link = field(default_factory=Link)
    perception: Link = field(default_factory=Link)
    controller: Link = field(default_factory=Link)
    panel: Link = field(default_factory=Link)
    video_size: tuple[int, int] | None = None
    tracks: tuple[TrackRow, ...] = ()
    selected_id: int | None = None
    perception_session: str | None = None
    controller_reason: str | None = None
    panel_state: Mapping = field(default_factory=dict)
    selection_policy: str | None = None
    agent: Link = field(default_factory=Link)
    agent_state: Mapping = field(default_factory=dict)
    notice: str | None = None
    notice_until_s: float = 0.0
    engaged_track_id: int | None = None
    engaged_until_s: float = 0.0
    _engaged_ns: int | None = None
    video_health: ReturnVideoHealth = field(default_factory=ReturnVideoHealth)

    def on_video_frame(self, now_s: float) -> None:
        self.video.mark(now_s)
        self.video_health.mark(now_s)

    def on_snapshot(self, snapshot: Mapping, now_s: float) -> None:
        """A PerceptionSnapshotV2 as decoded JSON (only the fields shown are read).

        Plain JSON, not the validated model: full validation at 60 snapshots/s
        held the interpreter long enough on the Pi to starve the per-frame
        video callbacks (13 fps displayed of 30).
        """
        self.perception.mark(now_s)
        selection = snapshot.get("selection") or {}
        selected = selection.get("track_id")
        assessments = {a.get("track_id"): a for a in snapshot.get("assessments") or ()}
        self.perception_session = (snapshot.get('frame') or {}).get('tracker_session')
        tracks = [t for t in snapshot.get("tracks") or () if isinstance(t, Mapping)]
        self.selected_id = selected
        self.selection_policy = selection.get("policy")
        self.tracks = tuple(
            TrackRow(int(t.get("track_id", -1)), str(t.get("class_id", "")), float(t.get("confidence", 0.0)),
                     int(t.get("missed_frames", 0)), t.get("track_id") == selected,
                     assessments.get(t.get("track_id"), {}).get("distance_m"), _box(t.get("box")),
                     assessments.get(t.get("track_id"), {}).get("engagement_rank"))
            # By id, so a list cursor stays on the same track as tracks come and go.
            for t in sorted(tracks, key=lambda t: t.get("track_id", -1))
        )

    @property
    def locked(self) -> bool:
        return self.selection_policy == "operator_lock"

    def on_diagnostics(self, diagnostics: Mapping, now_s: float) -> None:
        """ControlDiagnostics as decoded JSON."""
        self.controller.mark(now_s)
        self.controller_reason = str(diagnostics.get("reason") or "?")
        engaged_ns = diagnostics.get("engaged_monotonic_ns")
        if engaged_ns is not None and engaged_ns != self._engaged_ns:
            if self._engaged_ns is not None or self.controller.count > 1:
                self.engaged_track_id = diagnostics.get("engaged_track_id")
                self.engaged_until_s = now_s + 3.0
            self._engaged_ns = engaged_ns

    def on_agent(self, state: Mapping | None, now_s: float) -> None:
        if state is not None:
            self.agent.mark(now_s)
            self.agent_state = dict(state)

    def target_rows(self, now_s: float) -> tuple[TrackRow, ...]:
        """Actual control-source catalog, not detector IDs from another producer."""
        if "target_catalog" not in self.agent_state:
            return self.tracks if self.perception.live(now_s) else ()  # old display-only peer
        envelope = self.agent_state.get("target_catalog")
        if (not envelope or self.agent.last_s is None
                or now_s - self.agent.last_s + float(envelope.get("age_ms", 0)) / 1000 >= .5):
            return ()
        catalog = envelope["catalog"]
        selected = catalog.get("selected_id")
        # Presentation-only join to a fresh, matching visual producer. Never
        # borrow detector rank/range for SIM truth or a different tracker session.
        visual = {row.track_id: row for row in self.tracks} if (self.perception_session and self.perception.live(now_s)
            and catalog.get('source') == 'camera' and catalog.get('session') == self.perception_session) else {}
        sim_ranges = ({assessment['track_id']: assessment.get('distance_m')
                       for assessment in catalog.get('assessments', ())
                       if isinstance(assessment, Mapping) and isinstance(assessment.get('track_id'), int)}
                      if catalog.get('source') == 'sim' else {})
        # Resident SIM catalog is the actual visual selector's own snapshot,
        # unlike the legacy SIM truth catalog. Use its annotations directly;
        # never join a truth ID to a separately received visual tracker ID.
        sim_ranks = ({a['track_id']:a.get('engagement_rank')
                      for a in catalog.get('assessments', ()) if isinstance(a, Mapping)}
                     if catalog.get('source') == 'sim'
                     and catalog.get('policy') in ('swarm_planner','operator_lock') else {})
        return tuple(TrackRow(t["track_id"], t["class_id"], t["confidence"], t.get("missed_frames", 0),
            t["track_id"] == selected, visual[t['track_id']].distance_m if t['track_id'] in visual
            else sim_ranges.get(t['track_id']),
            _box(t.get("box")), visual[t['track_id']].rank if t['track_id'] in visual else sim_ranks.get(t['track_id']))
            for t in sorted(catalog.get("tracks", ()), key=lambda t: t["track_id"]))

    def hud_source_session(self) -> str:
        """Pose/HUD producer identity is independent of the target-lock producer."""
        catalog = ((self.agent_state.get('target_catalog') or {}).get('catalog') or {})
        if self.agent_state.get('mode') == 'sim':
            if 'sim_hud_session' in self.agent_state:
                return self.agent_state.get('sim_hud_session') or ''
            # Backward-compatible Single SIM only; never substitute a visual
            # detector session for the simulator pose session in Swarm.
            return catalog.get('session','') if catalog.get('source')=='sim' else ''
        return catalog.get('session','')

    def show_notice(self, text: str, now_s: float, duration_s: float = 4.0) -> None:
        self.notice = text
        self.notice_until_s = now_s + duration_s

    def current_notice(self, now_s: float) -> str | None:
        return self.notice if self.notice and now_s < self.notice_until_s else None

    def on_panel(self, panel: Mapping, now_s: float) -> None:
        self.panel.mark(now_s)
        self.panel_state = dict(panel)

    # --- derived state for the display -------------------------------------

    def panel_mode(self, now_s: float) -> str:
        """E-STOP > SAFE (FIRE CTRL off/unreadable) > MANUAL > ARMED."""
        if not self.panel.live(now_s):
            return "NO PANEL"
        panel = self.panel_state
        if panel.get("emergency"):
            return "E-STOP"
        # MANUAL decides the joystick's role even while SAFE (on: gimbal; off: menu navigation), so the label always
        # carries it (user 2026-11-25: 'SAFE' alone hid it). The colour keys on the first word.
        manual = bool(panel.get("manual_active"))
        if (not panel.get("control_cmd_enabled")
                or (panel.get('inputs_valid') or {}).get('fire_control') is False):
            return "SAFE · MANUAL" if manual else "SAFE · MENU"
        mode = "MANUAL" if manual else "ARMED"
        # Real motors: the bridge decides arming (deliberate FIRE CTRL OFF->ON edge). When it has withdrawn it, the
        # switches still read ARMED/MANUAL but every command is refused: say so (bench 2026-11-25).
        hil = ((self.agent_state or {}).get('runtime') or {}).get('hil') or {}
        if (self._agent_recent(now_s) and hil.get('state') in ('HIL READY', 'HIL ACTIVE')
                and hil.get('armed') is False):
            return "RE-ARM · MANUAL" if manual else "RE-ARM"
        return mode

    def fire_text(self, now_s: float) -> str:
        """GPIO16 enables a screen-only fire-button indication."""
        if not self.panel.live(now_s):
            return "fire --"
        panel = self.panel_state
        if (panel.get('inputs_valid') or {}).get('safety') is False:
            return 'fire --'
        if panel.get("emergency") or not panel.get("fire_arm"):
            return "fire off"
        return "FIRE BUTTON" if panel.get("fire") else "fire ready"

    def estop_text(self, now_s: float) -> str:
        if (not self.panel.live(now_s) or 'emergency' not in self.panel_state
                or (self.panel_state.get('inputs_valid') or {}).get('emergency') is False):
            return 'E-stop ?'
        return 'E-stop ON' if self.panel_state.get('emergency') else 'E-stop clear'

    def alerts(self, now_s: float) -> list[str]:
        """Conditions the operator must see without opening the menu."""
        alerts = []
        video_warning = self.video_health.warning(now_s)
        remote = (self.panel_state.get("remote_panel") or {}) if self.panel.live(now_s) else {}
        if self.panel.live(now_s) and self.panel_state.get("emergency"):
            alerts.append("EMERGENCY STOP" if not remote.get("estop") else "PC EMERGENCY STOP")
        elif (self.panel.live(now_s) and self.panel_state.get("fire_arm")
              and self.panel_state.get("fire")):
            alerts.append("FIRE BUTTON")
        if not self.video.live(now_s):
            alerts.append("NO VIDEO" if self.video.last_s is None else "VIDEO LOST")
        else:
            if video_warning == 'LOW VIDEO FPS':
                alerts.append(video_warning)
        if self.engaged_track_id is not None and now_s < self.engaged_until_s:
            alerts.append("ENGAGE")
        if self.recording_alert(now_s):
            alerts.append(self.recording_alert(now_s))
        if remote.get("in_control"):
            alerts.append("PC PANEL IN CONTROL")  # the physical switches are not in use
        elif remote.get("pending"):  # given back by the PC: these switches must match first
            alerts.append("TAKE BACK: " + ", ".join(str(item) for item in remote["pending"]))
        return alerts

    def targets_text(self, now_s: float) -> str:
        if not self.perception.live(now_s):
            return "no perception"
        text = f"{len(self.tracks)} trk"
        if self.selected_id is not None:
            text += f"  {'LOCK' if self.locked else 'sel'}"
            row = next((r for r in self.tracks if r.track_id == self.selected_id), None)
            if len(self.tracks) > 1 and row is not None and row.rank is not None:
                text += f" R{row.rank}"
        return text

    def agent_text(self, now_s: float, *, include_source=True, include_recording=True) -> str | None:
        """Short system state for the status bar: mode, REC."""
        if not self._agent_recent(now_s):
            return "agent --"
        state = self.agent_state
        hil=(state.get('runtime') or {}).get('hil') or {}
        parts = [str(state.get("busy") or state.get("mode") or "?")] if include_source else []
        if not include_source and state.get('busy'):
            parts.append('TRANSITION')
        if state.get("mode") in ("camera_visual_lock","sim_visual_lock") or state.get("visual_lock") is True:
            parts.append("VISUAL LOCK")
        elif state.get("selection_mode"):
            parts.append("OPERATOR TARGET" if state["selection_mode"] == "operator" else "PLANNER")
        if hil.get('capable') is True:
            backend=str(hil.get('actual_backend') or 'UNKNOWN').upper()
            parts.append(backend+': '+str(hil.get('state') or 'HIL UNKNOWN'))
            slips=hil.get('slip_warnings') or []
            if slips:  # coupling slip: maintenance needed (see common/gimbal/slip_monitor.py)
                parts.append('SLIP: '+str(slips[-1]).split(':',1)[0])
        return " ".join(parts + ([self.recording_indicator(now_s)[0]] if include_recording else []))

    def recording_indicator(self, now_s: float) -> tuple[str, str]:
        """(text, level) for the coordinator's confirmed recording state.

        level: 'on' (red dot), 'off', 'unknown' (not yet confirmed) or 'fault'
        (a recorder disagrees, is unhealthy or unreachable while recording).
        """
        if not self._agent_recent(now_s):
            return 'REC ?', 'unknown'
        state = self.agent_state
        auxiliary = state.get('auxiliary') if isinstance(state.get('auxiliary'), Mapping) else {}
        hosts = auxiliary.get('hosts') if isinstance(auxiliary.get('hosts'), Mapping) else {}
        recording = state.get('recording')
        if recording is True:
            faulty = sorted(host for host, value in hosts.items()
                            if isinstance(value, Mapping) and (value.get('healthy') is False or value.get('error')))
            return ('REC FAULT: ' + ', '.join(faulty), 'fault') if faulty else ('\u25cf REC', 'on')
        if recording is False:
            return 'REC OFF', 'off'
        if auxiliary.get('busy') == 'recording':
            return 'REC ...', 'unknown'
        on = sorted(host for host, value in hosts.items() if isinstance(value, Mapping) and value.get('recording'))
        if on:  # some recorder is writing while the set is not confirmed
            return 'REC PARTIAL: ' + ', '.join(on) + ' on', 'fault'
        return 'REC ?', 'unknown'

    def recording_alert(self, now_s: float) -> str | None:
        text, level = self.recording_indicator(now_s)
        return text if level == 'fault' else None

    def _agent_recent(self, now_s: float) -> bool:
        # The agent is polled every 2 s, so it is live for longer than a stream.
        return self.agent.last_s is not None and now_s - self.agent.last_s <= 5.0

    def controller_text(self, now_s: float) -> str:
        if not self.controller.live(now_s):
            return "ctrl --"
        return f"ctrl {self.controller_reason}"

    def link_lines(self, now_s: float) -> list[str]:
        def line(name: str, link: Link, unit: str = "Hz") -> str:
            age = link.age_s(now_s)
            if age is None:
                return f"{name:<12}never received"
            state = "ok" if link.live(now_s) else f"stale {age:.0f}s"
            return f"{name:<12}{state:<10}{link.rate_hz(now_s):5.1f} {unit}"

        agent_age = self.agent.age_s(now_s)
        agent = ("never answered" if agent_age is None
                 else "ok" if self._agent_recent(now_s) else f"stale {agent_age:.0f}s")
        return [
            ('Video       never received' if self.video.last_s is None else
             f'Video       {"ok" if self.video.live(now_s) else "stale"}  age {self.video.age_s(now_s):.1f}s'),
            line("Perception", self.perception),
            line("Controller", self.controller),
            line("Panel", self.panel),
            f"{'Agent':<12}{agent}",
        ]

    @staticmethod
    def _remote_text(remote: Mapping) -> str:
        if remote.get("in_control"):
            text = "in control"
        elif remote.get("connected"):
            text = f"connected, not in control ({remote.get('reason') or '?'})"
        else:
            text = "off"
        if remote.get("pending"):
            text += "; take back: " + ", ".join(str(item) for item in remote["pending"])
        return text + (", E-STOP" if remote.get("estop") else "")

    def panel_lines(self, now_s: float) -> list[str]:
        if not self.panel.live(now_s):
            return ["Panel silent."]
        panel = self.panel_state
        inputs = panel.get("inputs") or {}
        validity = panel.get("inputs_valid") or {}
        indicators = panel.get("indicators") or {}

        def on(value: object) -> str:
            return "on" if value else "off"

        def permission(key: str, role: str) -> str:
            suffix = " [input unreadable]" if validity.get(role) is False else ""
            return on(panel.get(key)) + suffix

        x, y = panel.get("joystick") or (0.0, 0.0)
        return [
            f"Fire control {permission('control_cmd_enabled', 'fire_control')}",
            f"Safety      {permission('fire_arm', 'safety')}",
            *([f"Safety lamp {panel['safety_reason']}"] if panel.get("safety_reason") else []),
            f"Manual      {on(panel.get('manual_active'))}",
            f"E-stop      {on(panel.get('emergency'))}",
            f"PC panel    {self._remote_text(panel.get('remote_panel') or {})}",
            f"Fire button {on(panel.get('fire'))}",
            *([f"Lamps fire control:{on(indicators.get('fire_control_lamp'))} "
               f"safety:{on(indicators.get('safety_lamp'))} hw:{on(indicators.get('yellow_light'))}"]
              if indicators else []),
            f"Joystick    {float(x):+.2f} {float(y):+.2f}",
            *(f"  {role:<10}{'unreadable (lamp off/settling)' if validity.get(role) is False else on(value)}"
              for role, value in sorted(inputs.items())),
        ]

    def track_lines(self, now_s: float) -> list[str]:
        if not self.perception.live(now_s):
            return ["No perception data."]
        if not self.tracks:
            return ["No tracks."]
        lines = []
        for row in self.tracks:
            mark = ("L" if self.locked else ">") if row.selected else " "
            state = "coast" if row.missed_frames else "seen"
            distance = f"{row.distance_m:.1f} m" if row.distance_m is not None else "      -"
            lines.append(f"{mark} {row.display_name(len(self.tracks)>1):<12}{row.confidence:4.2f}  {state:<6}{distance}")
        return lines


def _box(raw: object) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, Mapping):
        return None
    try:
        return (float(raw["x"]), float(raw["y"]), float(raw["w"]), float(raw["h"]))
    except (KeyError, TypeError, ValueError):
        return None
