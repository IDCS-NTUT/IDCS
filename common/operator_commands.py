"""Operator commands from the panel screen and the selection they produce.

Two plain-JSON messages:

``OperatorCommand`` (panel display REQ -> ``jetson.operator_agent`` REP)::

    {"type": "OperatorCommand", "command": "status"}
    {"type": "OperatorCommand", "command": "lock", "track_id": 12}
    {"type": "OperatorCommand", "command": "release"}
    {"type": "OperatorCommand", "command": "target_classes", "classes": ["drone"]}
    {"type": "OperatorCommand", "command": "set_mode", "mode": "camera"}
    {"type": "OperatorCommand", "command": "recording", "on": true}
    {"type": "OperatorCommand", "command": "clear_swarm_score", "source_session": "sim-session"}

    reply: {"type": "OperatorReply", "ok": bool, "message": str, "state": {...}}

``OperatorSelection`` (agent PUB -> DeepStream target selector, loopback),
republished at a steady rate so a restarted subscriber converges::

    {"type": "OperatorSelection", "version": 1, "sequence": n,
     "lock_track_id": 12 | null, "target_classes": ["drone"]}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

COMMANDS = ("hil_enable", "hil_revoke", "hil_panel_test", "yaw_home", "pitch_level", "status", "lock", "release", "selection_mode", "target_classes", "set_mode", "recording", "clear_swarm_score")


class CommandError(ValueError):
    pass


@dataclass(frozen=True)
class OperatorCommand:
    command: str
    track_id: int | None = None
    classes: tuple[str, ...] = ()
    mode: str | None = None
    on: bool | None = None
    source: str | None = None
    source_session: str | None = None
    scene: str | None = None

    def to_json(self) -> str:
        payload: dict[str, Any] = {"type": "OperatorCommand", "command": self.command}
        if self.command == "lock":
            payload["track_id"] = self.track_id
            payload["source"] = self.source
            payload["source_session"] = self.source_session
        elif self.command == "target_classes":
            payload["classes"] = list(self.classes)
        elif self.command in ("set_mode", "selection_mode", "hil_enable", "yaw_home"):
            payload["mode"] = self.mode
            if self.command == "set_mode" and self.scene is not None:
                payload["scene"] = self.scene
        elif self.command == "recording":
            payload["on"] = self.on
        elif self.command == 'clear_swarm_score':
            payload['source_session'] = self.source_session
        return json.dumps(payload)


def parse_command(raw: bytes | str) -> OperatorCommand:
    try:
        message = json.loads(raw)
    except ValueError as exc:
        raise CommandError(f"not JSON: {exc}") from exc
    if not isinstance(message, Mapping) or message.get("type") != "OperatorCommand":
        raise CommandError("not an OperatorCommand")
    command = message.get("command")
    if command not in COMMANDS:
        raise CommandError(f"unknown command {command!r}")
    if command == "lock":
        track_id = message.get("track_id")
        if not isinstance(track_id, int) or isinstance(track_id, bool) or track_id < 0:
            raise CommandError("lock needs a non-negative integer track_id")
        source, session = message.get("source"), message.get("source_session")
        if (source is None) != (session is None) or (source is not None and
                (source not in ("camera", "sim") or not isinstance(session, str) or not 1 <= len(session) <= 80)):
            raise CommandError("lock needs a matching source and source_session")
        return OperatorCommand(command, track_id=track_id, source=source, source_session=session)
    if command == "selection_mode":
        mode = message.get("mode")
        if mode not in ("planner", "operator"):
            raise CommandError("selection_mode must be planner or operator")
        return OperatorCommand(command, mode=mode)
    if command == 'yaw_home':
        step=message.get('mode')
        if step not in ('release','set_home'):raise CommandError('yaw_home needs release or set_home')
        return OperatorCommand(command,mode=step)
    if command == 'hil_enable':
        mode=message.get('mode')
        if mode not in ('camera','sim'):raise CommandError('HIL enable needs explicit camera or sim source')
        return OperatorCommand(command,mode=mode)
    if command == "target_classes":
        classes = message.get("classes")
        if (not isinstance(classes, list) or not classes
                or not all(isinstance(c, str) and c.strip() for c in classes)):
            raise CommandError("target_classes needs a non-empty list of class names")
        return OperatorCommand(command, classes=tuple(sorted({c.strip().lower() for c in classes})))
    if command == "set_mode":
        mode = message.get("mode")
        if not isinstance(mode, str) or not mode:
            raise CommandError("set_mode needs a mode name")
        scene = message.get("scene")
        if scene is not None and (mode != "sim" or scene not in ("single", "fast", "swarm")):
            raise CommandError("scene must be single, fast or swarm with Simulator mode")
        return OperatorCommand(command, mode=mode, scene=scene)
    if command == "recording":
        on = message.get("on")
        if not isinstance(on, bool):
            raise CommandError("recording needs on: true or false")
        return OperatorCommand(command, on=on)
    if command == 'clear_swarm_score':
        session = message.get('source_session')
        if not isinstance(session, str) or not 1 <= len(session) <= 80:
            raise CommandError('score reset needs simulator source_session')
        return OperatorCommand(command, source_session=session)
    return OperatorCommand(command)


@dataclass(frozen=True)
class OperatorSelection:
    sequence: int
    lock_track_id: int | None
    target_classes: tuple[str, ...]
    selection_mode: str = "planner"
    source: str = "camera"
    source_session: str = ""
    authority_session: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "type": "OperatorSelection", "version": 1, "sequence": self.sequence,
            "lock_track_id": self.lock_track_id, "target_classes": list(self.target_classes),
            "selection_mode": self.selection_mode, "source": self.source,
            "source_session": self.source_session, "authority_session": self.authority_session,
        })


def parse_selection(raw: bytes | str) -> OperatorSelection | None:
    """The selection, or None for anything malformed (the subscriber keeps its last)."""
    try:
        message = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(message, Mapping) or message.get("type") != "OperatorSelection":
        return None
    lock = message.get("lock_track_id")
    classes = message.get("target_classes")
    sequence = message.get("sequence")
    if lock is not None and (not isinstance(lock, int) or isinstance(lock, bool) or lock < 0):
        return None
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        return None
    if not isinstance(sequence, int):
        return None
    mode = message.get("selection_mode", "operator" if lock is not None else "planner")
    source = message.get("source", "camera")
    session = message.get("source_session", "")
    authority = message.get("authority_session", "")
    if (mode not in ("planner", "operator") or source not in ("camera", "sim")
            or not isinstance(session, str) or len(session) > 80
            or not isinstance(authority, str) or len(authority) > 80
            or isinstance(sequence, bool) or sequence < 0):
        return None
    return OperatorSelection(sequence, lock, tuple(c.strip().lower() for c in classes if c.strip()),
                             mode, source, session, authority)
