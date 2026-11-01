"""Maintenance lease: operator inputs are locked while a release installs.

``tools.resident_cutover`` writes the lease on the Pi before it stops any
service and removes it when it is done; it expires by itself if the cutover
dies, so a crashed install cannot leave the display locked. The lease is a
file beside the fault log, so a display restarted by the install reads it
again at once.

While it is live the display ignores menu keys (Pi keyboard, panel
navigation, PC keys) and fault acknowledgements (joystick click, PC K, menu),
raises no faults and runs no automatic fixes; the Pi and PC show INSTALLING.
E-stop and the panel's safety path are not software inputs of the display and
stay live.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LEASE_TYPE = "maintenance_lease_v1"
LEASE_NAME = "maintenance.json"
MAX_LEASE_S = 1800.0  # a lease further ahead than this is not believed
ACTIONS = {"activate": "INSTALLING", "rollback": "ROLLING BACK"}


def lease_path(fault_log: str | Path) -> Path:
    return Path(fault_log).with_name(LEASE_NAME)


def read_lease(path: Path | None, now_wall_s: float) -> dict[str, Any] | None:
    """The live lease, or None (missing, unreadable, malformed or expired)."""
    if path is None:
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict) or value.get("type") != LEASE_TYPE:
        return None
    until, release, action = value.get("until_wall_s"), value.get("release"), value.get("action")
    if (type(until) not in (int, float) or not now_wall_s < until <= now_wall_s + MAX_LEASE_S
            or not isinstance(release, str) or not 0 < len(release) <= 80 or action not in ACTIONS):
        return None
    return dict(release=release, action=action, until_wall_s=float(until))


def banner(lease: dict[str, Any]) -> str:
    return f"{ACTIONS[lease['action']]} {lease['release']}: INPUTS LOCKED"
