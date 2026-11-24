import json
from types import SimpleNamespace

import pytest

from tools import hil_session as hs


def test_compose_appends_or_extends_config_extra():
    assert hs.compose_exec("/py -m jetson.motion.runtime --config configs/base --pose-export tcp://0.0.0.0:5558") \
        == "/py -m jetson.motion.runtime --config configs/base --pose-export tcp://0.0.0.0:5558 --config-extra configs/bench/hil_session.yaml"
    assert hs.compose_exec("/py -m tools.serial_io_service --config configs/base --config-extra configs/bench/uncoupled.yaml") \
        .endswith("--config-extra configs/bench/uncoupled.yaml,configs/bench/hil_session.yaml")
    with pytest.raises(ValueError):
        hs.compose_exec("/py x --config-extra configs/bench/hil_session.yaml")


def test_main_exec_line_ignores_dropins():
    cat = "# /etc/systemd/system/u.service\n[Service]\nExecStartPre=/g\nExecStart=/py -m a --config c\n" \
          "# /etc/systemd/system/u.service.d/50-hil-session.conf\n[Service]\nExecStart=\nExecStart=/py -m a --config c --config-extra x\n"
    assert hs.main_exec_line(cat) == "/py -m a --config c"


class FakeHost:
    def __init__(self, tmp, active=("idcs-bridge", "idcs-controller", "idcs-operator-agent")):
        self.base = tmp; self.calls = []; self.act = set(active)

    def dropin(self, unit): return self.base / f"{unit}.service.d" / hs.DROPIN
    def target_dropin(self): return self.base / f"{hs.TARGET}.d" / hs.DROPIN
    def active(self, unit): return unit in self.act

    def sc(self, *args, check=True):
        self.calls.append(args)
        out = "# /etc/systemd/system/x.service\nExecStart=/py -m m --config configs/base\n" if args[0] == "cat" else ""
        return SimpleNamespace(stdout=out)


def test_enable_then_disable_leaves_no_dropin_and_restarts_only_running_serial(tmp_path, capsys):
    h = FakeHost(tmp_path)
    ok = lambda: dict(real_capable=True, hil_state="disabled", stopped=True)
    assert hs.main(["enable", "--role", "jetson"], host=h, owner=ok) == 0
    assert all(h.dropin(u).exists() for u in hs.UNITS["jetson"])
    assert "--config-extra configs/bench/hil_session.yaml" in h.dropin("idcs-bridge").read_text()
    restarted = [c[1] for c in h.calls if c[0] == "try-restart"]
    assert "idcs-serial" not in restarted and "idcs-bridge" in restarted
    assert hs.main(["disable", "--role", "jetson"], host=h, owner=ok) == 0
    assert not any(h.dropin(u).exists() for u in hs.UNITS["jetson"])


def test_disable_refused_during_a_live_session(tmp_path):
    h = FakeHost(tmp_path)
    hs.main(["enable", "--role", "jetson"], host=h, owner=lambda: {})
    with pytest.raises(SystemExit):
        hs.main(["disable", "--role", "jetson"], host=h, owner=lambda: dict(real_capable=True, hil_state="active"))
    assert h.dropin("idcs-bridge").exists()


def test_disable_allowed_from_latched_fault(tmp_path):
    h = FakeHost(tmp_path)
    hs.main(["enable", "--role", "jetson"], host=h, owner=lambda: {})
    assert hs.main(["disable", "--role", "jetson"], host=h,
                   owner=lambda: dict(real_capable=True, hil_state="fault", stopped=False)) == 0


def test_sim_runtime_extra_config_spelling_and_every_capability_reader_covered():
    assert hs.compose_exec("/py -m pc.sim_runtime --config configs/base --extra-config a.yaml,b.yaml --x 1") \
        == "/py -m pc.sim_runtime --config configs/base --extra-config a.yaml,b.yaml,configs/bench/hil_session.yaml --x 1"
    units = {u for us in hs.UNITS.values() for u in us}
    # Every service whose module reads resident_hil.enabled (bench 2026-11-23: perception was missed).
    assert {"idcs-perception", "idcs-sim-runtime", "idcs-pc-mode-agent", "idcs-bridge", "idcs-controller",
            "idcs-operator-agent", "idcs-serial", "idcs-manual"} <= units


def test_disable_restarts_when_the_motion_owner_does_not_answer(tmp_path):
    """Rehearsal 2026-11-24: a wedged bridge made the documented recovery restart abort."""
    h = FakeHost(tmp_path)
    hs.main(["enable", "--role", "jetson"], host=h, owner=lambda: {})
    def wedged():
        raise TimeoutError("Resource temporarily unavailable")
    assert hs.main(["disable", "--role", "jetson"], host=h, owner=wedged) == 0
    assert not h.dropin("idcs-bridge").exists()
    assert "idcs-bridge" in [c[1] for c in h.calls if c[0] == "try-restart"]


def test_perception_runs_at_raised_priority_in_the_session(tmp_path):
    """User 2026-11-24: 'allow higher priority' -- perception joins the control units."""
    h = FakeHost(tmp_path)
    hs.main(["enable", "--role", "jetson"], host=h, owner=lambda: {})
    assert "Nice=" in h.dropin("idcs-perception").read_text()
    assert "Nice=" in h.dropin("idcs-bridge").read_text()


def test_session_starts_the_serial_owner_at_every_power_up_without_the_marker(tmp_path):
    """User 2026-11-24: after power-up nothing but the panel test is needed; no agent-run serial/marker steps."""
    h = FakeHost(tmp_path)
    hs.main(["enable", "--role", "jetson"], host=h, owner=lambda: {})
    serial = h.dropin("idcs-serial").read_text()
    assert "[Unit]\nConditionPathExists=\n" in serial
    assert h.target_dropin().read_text().endswith("Wants=idcs-serial.service\n")
    assert ("start", "idcs-serial") in [c[:2] for c in h.calls]
    hs.main(["disable", "--role", "jetson"], host=h, owner=lambda: {})
    assert not h.target_dropin().exists() and not h.dropin("idcs-serial").exists()
    assert ("stop", "idcs-serial") in [c[:2] for c in h.calls]


def test_session_dropins_split_cores_between_perception_and_the_hil_stack():
    """Bench 2026-11-24: perception on cores 0-2, the HIL stack on 3-5 (frame age p95 166 -> 103-153 ms)."""
    from tools.hil_session import dropin_text
    line = "/usr/bin/python3 -m x --config configs/base"
    assert "CPUAffinity=0-2\n" in dropin_text(line, "idcs-perception")
    for unit in ("idcs-bridge", "idcs-controller", "idcs-serial", "idcs-operator-agent"):
        assert "CPUAffinity=3-5\n" in dropin_text(line, unit)
    assert "CPUAffinity" not in dropin_text(line, "idcs-sim-runtime")   # PC/Pi units are not pinned
