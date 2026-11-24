"""Turn the resident HIL capability on or off for one bench session, without touching the sealed release.

`enable` adds a systemd drop-in to each participating unit that appends configs/bench/hil_session.yaml
(resident_hil.enabled: true) to its --config-extra, reloads systemd and restarts the units that run;
`disable` removes every drop-in (the units are then exactly the sealed ones again) and restarts them.
`status` reports drop-ins, unit state and, on the Jetson, the motion owner's capability.

Jetson (system units, run with sudo): idcs-bridge, idcs-controller, idcs-operator-agent, idcs-perception,
idcs-serial (the serial unit is only restarted if it already runs). Pi (user units): idcs-manual (panel
runtime). PC (user units): idcs-pc-mode-agent, idcs-sim-runtime (SIM renderer).
The capability grants nothing by itself: movement still needs the serial service, the root-owned real-bus
marker and grant, and the physical panel's deliberate FIRE CTRL edge (docs/sim_hil_runsheet.md).
`disable` refuses while the motion owner reports a ready or active HIL session (revoke first).
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

OVERLAY = "configs/bench/hil_session.yaml"
DROPIN = "50-hil-session.conf"
UNITS = {"jetson": ("idcs-bridge", "idcs-controller", "idcs-operator-agent", "idcs-perception", "idcs-serial"),
         "pi": ("idcs-manual",),
         "pc": ("idcs-pc-mode-agent", "idcs-sim-runtime")}
EXTRA_FLAGS = ("--config-extra", "--extra-config")  # pc.sim_runtime spells it --extra-config


def compose_exec(exec_line: str, overlay: str = OVERLAY) -> str:
    """The unit's ExecStart with the overlay added to --config-extra (appended if absent)."""
    args = shlex.split(exec_line)
    if overlay in " ".join(args):
        raise ValueError("overlay already present")
    for i, arg in enumerate(args):
        for flag in EXTRA_FLAGS:
            if arg == flag and i + 1 < len(args):
                args[i + 1] = args[i + 1] + "," + overlay if args[i + 1] else overlay
                return shlex.join(args)
            if arg.startswith(flag + "="):
                value = arg.split("=", 1)[1]
                args[i] = flag + "=" + (value + "," + overlay if value else overlay)
                return shlex.join(args)
    return shlex.join(args + ["--config-extra", overlay])


# Perception added 2026-11-24 (user: "allow higher priority"): SIM HIL frames reached the controller ~44 ms
# older than in software SIM while the other control units ran at raised priority and perception did not.
PRIORITY_UNITS = ("idcs-bridge", "idcs-controller", "idcs-serial", "idcs-operator-agent", "idcs-perception")


def _tuning_nice():
    """resident_hil.tuning.nice from the installed configuration (default -10)."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from common import hil_timing
        from common.config import load_config_bundle, resolve_config_paths
        root = Path(__file__).resolve().parents[1]
        _, tun = hil_timing.from_config(load_config_bundle(resolve_config_paths(str(root / "configs/base"))).mutable_copy())
        return int(tun.nice)
    except Exception:  # noqa: BLE001 - the drop-in must still be writable; fall back to the default
        from common.hil_timing import HilTuning
        return HilTuning().nice


# Core split on the 6-core Jetson (bench 2026-11-24, user: 'six cores, not enough?'): everything at the same raised
# priority woke together at every frame/tick and ~17 threads competed for 6 cores, so perception dropped frames
# (50 fps, frame age p95 166 ms). Perception on cores 0-2, the HIL stack on 3-5: 59 fps, p95 103-153 ms, none over
# 175 ms; SIM HIL swarm scored again. (Perception 0-3 / stack 4-5 starved the stack.)
CPU_AFFINITY = {"idcs-perception": "0-2", "idcs-bridge": "3-5", "idcs-controller": "3-5", "idcs-serial": "3-5",
                "idcs-operator-agent": "3-5"}


def dropin_text(exec_line: str, unit: str = "") -> str:
    # Control-path units get CPU priority during the session: 20-60 ms scheduling stalls on the loaded
    # Jetson (perception ~1.2 cores) tripped 50-100 ms safety windows (rehearsal 2026-11-23).
    nice = f"Nice={_tuning_nice()}\n" if unit in PRIORITY_UNITS else ""
    if unit in CPU_AFFINITY:nice += f"CPUAffinity={CPU_AFFINITY[unit]}\n"
    # The serial owner starts without the real-bus marker (user 2026-11-24: the guided panel test is the grant;
    # the serial owner opens the bus only for that grant). Strict mode still needs the marker: GrantReader.
    unit_section = "[Unit]\nConditionPathExists=\n" if unit == "idcs-serial" else ""
    return ("# tools/hil_session.py: HIL session (persists across power cycles); `hil_session.py disable` removes it.\n"
            + unit_section + "[Service]\n" + nice + "ExecStart=\nExecStart=" + compose_exec(exec_line) + "\n")


TARGET = "idcs-runtime.target"
TARGET_DROPIN_TEXT = ("# tools/hil_session.py: the serial owner starts with the runtime at every power-up.\n"
                      "[Unit]\nWants=idcs-serial.service\n")


def main_exec_line(unit_cat: str) -> str:
    """First ExecStart= of the unit file itself (before any drop-in) from `systemctl cat`."""
    for line in unit_cat.splitlines():
        if line.startswith("# /") and ".service.d/" in line:
            break
        if line.startswith("ExecStart=") and line != "ExecStart=":
            return line[len("ExecStart="):]
    raise ValueError("no ExecStart in the unit file")


class Host:
    def __init__(self, role, run=subprocess.run):
        self.role, self.run = role, run
        self.user = role in ("pi", "pc")
        self.base = (Path.home() / ".config/systemd/user") if self.user else Path("/etc/systemd/system")

    def sc(self, *args, check=True):
        cmd = ["systemctl"] + (["--user"] if self.user else []) + list(args)
        return self.run(cmd, check=check, capture_output=True, text=True)

    def dropin(self, unit):
        return self.base / f"{unit}.service.d" / DROPIN

    def target_dropin(self):
        return self.base / f"{TARGET}.d" / DROPIN

    def active(self, unit):
        return self.sc("is-active", unit, check=False).stdout.strip() == "active"


def owner_capable():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.hil_grant_draft import owner_status
    return owner_status()


def main(argv=None, host=None, owner=owner_capable):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=("enable", "disable", "status"))
    p.add_argument("--role", choices=tuple(UNITS), required=True)
    a = p.parse_args(argv)
    h = host or Host(a.role)
    units = UNITS[a.role]
    if a.action == "disable" and a.role == "jetson":
        try:
            st = owner()
        except Exception as exc:  # noqa: BLE001 - an unanswering motion owner is what this restart recovers
            # Rehearsal 2026-11-24: a wedged bridge made the documented recovery (this restart) abort. The
            # restart is fail-safe: the serial owner stops the motors itself when the bridge's permit lapses.
            print(f"motion owner not answering ({exc!r}); restarting the session units", file=sys.stderr)
            st = {}
        if st.get("hil_state") in ("ready", "active"):
            raise SystemExit(f"refused: HIL session {st.get('hil_state')}; revoke first")
        # A latched fault (stop unconfirmed) is cleared by exactly this restart: the documented recovery.
    changed = []
    for unit in units:
        f = h.dropin(unit)
        if a.action == "enable" and not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(dropin_text(main_exec_line(h.sc("cat", unit).stdout), unit))
            changed.append(unit)
        elif a.action == "disable" and f.exists():
            f.unlink()
            try: f.parent.rmdir()
            except OSError: pass
            changed.append(unit)
    if a.role == "jetson":
        t = h.target_dropin()
        if a.action == "enable" and not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True); t.write_text(TARGET_DROPIN_TEXT); changed.append(TARGET)
        elif a.action == "disable" and t.exists():
            t.unlink()
            try: t.parent.rmdir()
            except OSError: pass
            changed.append(TARGET)
    if changed:
        h.sc("daemon-reload")
        for unit in changed:
            if unit == TARGET:
                continue
            if h.active(unit) or unit != "idcs-serial":
                h.sc("try-restart", unit)
    if a.role == "jetson" and a.action == "enable":
        h.sc("start", "idcs-serial", check=False)   # every power-up: via the target drop-in
    if a.role == "jetson" and a.action == "disable" and "idcs-serial" in changed:
        h.sc("stop", "idcs-serial", check=False)    # sealed state: the serial owner is not running
    report = {u: dict(dropin=h.dropin(u).exists(), active=h.active(u)) for u in units}
    if a.role == "jetson":
        try:
            st = owner(); report["motion_owner"] = {k: st.get(k) for k in ("real_capable", "hil_state", "stopped")}
        except Exception as exc:  # noqa: BLE001 - reported, the restart may still be in progress
            report["motion_owner"] = dict(error=repr(exc))
    print(json.dumps(dict(action=a.action, changed=changed, units=report), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
