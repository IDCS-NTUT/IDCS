"""Offline wire contracts: fake time/bytes and private PTYs, never real serial."""
import errno
import json
import os
from pathlib import Path
import select
import threading
import time
from unittest.mock import Mock

import pytest

from tools import rs485_first_contact as diagnostic


def reply(address, function, value=0):
    size = diagnostic.READS[function][1]
    raw = bytes((0xFB, address, function)) + value.to_bytes(size, "big", signed=function not in (0xF1, 0x3E))
    return raw + bytes((sum(raw) & 255,))


class FakeChannel:
    def __init__(self, fault=None):
        self.now = 0
        self.writes = []
        self.pending = b""
        self.fault = fault
        self.number = 0

    def drain(self):
        return b"stale" if self.fault == "stale" else b""

    def write(self, frame, deadline_ns):
        self.writes.append(frame)
        self.now += 100
        self.number += 1
        address, function = frame[1:3]
        value = 1 if function == 0xF1 else 0 if function == 0x3E else -10
        self.pending = reply(address, function, value)
        if address != 2:
            return
        if self.fault == "silent" or self.fault == "intermittent" and self.number > 12:
            self.pending = b""
        elif self.fault == "corrupt":
            self.pending = self.pending[:-1] + bytes((self.pending[-1] ^ 1,))
        elif self.fault == "wrong_address":
            self.pending = reply(3, function, value)
        elif self.fault == "wrong_function":
            self.pending = reply(address, 0xF1 if function != 0xF1 else 0x33, 1)
        elif self.fault == "extra":
            self.pending *= 2
        elif self.fault == "truncated":
            self.pending = self.pending[:-1]
        elif self.fault == "moving" and function == 0xF1:
            self.pending = reply(address, function, 4)
        elif self.fault == "io":
            raise OSError("injected disconnection")

    def read(self, deadline_ns):
        if self.pending:
            # Force fragmented reads so header and signed payload assembly matter.
            chunk, self.pending = self.pending[:2], self.pending[2:]
            self.now += 100
            return chunk
        self.now = deadline_ns
        return b""


def run_fake(fault=None, **kwargs):
    channel = FakeChannel(fault)
    owner = diagnostic.ReadOnlyDiagnostic(channel, diagnostic.DEFAULT_ADDRESSES, clock=lambda: channel.now)
    return channel, owner.run(**kwargs)


def test_all_three_roles_repeated_independent_raw_timed_signed_replies():
    channel, report = run_fake()
    assert report["passed"]
    assert len(channel.writes) == len(report["attempts"]) == 36
    assert all(result["valid_replies"] == dict(status=3, encoder=3, steps=3, stall=3) for result in report["results"].values())
    for attempt, wire in zip(report["attempts"], channel.writes):
        assert wire == diagnostic.read_frame(attempt["address"], attempt["function"])
        assert bytes.fromhex(attempt["request_hex"]) == wire
        assert attempt["tx_started_ns"] < attempt["tx_completed_ns"] < attempt["chunks"][0]["received_ns"] <= attempt["finished_ns"]
        assert attempt["value"] == (1 if attempt["function"] == 0xF1 else 0 if attempt["function"] == 0x3E else -10)
        assert attempt["rx_hex"] == "".join(v["hex"] for v in attempt["chunks"])
    assert "pitch_a address 2: PASS" in diagnostic.summary(report)
    assert json.loads(json.dumps(report))["passed"]


@pytest.mark.parametrize("fault", ["silent", "corrupt", "intermittent", "wrong_address", "wrong_function", "extra", "truncated", "moving", "io", "stale"])
def test_any_bad_reply_fails_required_address_without_dropping_it(fault):
    _, report = run_fake(fault)
    assert not report["passed"]
    assert not report["results"]["pitch_a"]["passed"]
    assert len(report["results"]) == 3
    assert report["results"]["pitch_a"]["errors"]
    if fault != "stale":
        assert report["results"]["yaw"]["passed"] and report["results"]["pitch_b"]["passed"]
    bad = [v for v in report["attempts"] if v["address"] == 2 and not v["valid"]]
    assert bad and all(v["error"] for v in bad)
    if fault == "intermittent":
        assert report["results"]["pitch_a"]["valid_replies"] == dict(status=1, encoder=1, steps=1, stall=1)


def test_every_non_read_function_rejected_at_dispatch_before_channel_access():
    channel = Mock()
    owner = diagnostic.ReadOnlyDiagnostic(channel, diagnostic.DEFAULT_ADDRESSES)
    for function in range(256):
        if function not in diagnostic.READS:
            with pytest.raises(ValueError, match="reads"):
                owner.dispatch(1, function, deadline_ns=10**30)
    for address, function, data in [(0, 0xF1, b""), (255, 0xF1, b""), (248, 0x31, b""),
                                   (4, 0xF1, b""), (True, 0x31, b""), (1, 0x1F1, b""),
                                   (1, 0xF1, b"\x01"), (1, 0xF1, []), (1, True, b"")]:
        with pytest.raises(ValueError):
            owner.dispatch(address, function, data=data, deadline_ns=10**30)
    assert channel.mock_calls == []


@pytest.mark.parametrize("addresses", [{}, {"yaw": 1, "pitch_a": 2}, {"yaw": 1, "pitch_a": 2, "pitch_b": 2},
                                      {"yaw": 0, "pitch_a": 2, "pitch_b": 3},
                                      {"yaw": True, "pitch_a": 2, "pitch_b": 3}])
def test_invalid_or_incomplete_inventory_is_refused(addresses):
    with pytest.raises(ValueError):
        diagnostic.ReadOnlyDiagnostic(Mock(), addresses)


def test_configurable_addresses_and_expired_budget_keep_all_results():
    channel = FakeChannel()
    owner = diagnostic.ReadOnlyDiagnostic(channel, dict(yaw=11, pitch_a=12, pitch_b=13), clock=lambda: channel.now)
    report = owner.run(duration=.01, timeout=.01)
    assert not report["passed"]
    assert {v["address"] for v in report["results"].values()} == {11, 12, 13}
    assert report["results"]["pitch_b"]["incomplete"]
    assert report["finished_ns"] <= report["started_ns"] + 10_000_000
    assert len(channel.writes) == 1


@pytest.mark.parametrize("limits", [dict(rounds=1), dict(rounds=101), dict(rounds=True), dict(timeout=float("nan")),
                                  dict(duration=float("inf")), dict(duration=61), dict(timeout=0)])
def test_limits_rejected_without_channel_access(limits):
    channel = Mock()
    with pytest.raises(ValueError):
        diagnostic.ReadOnlyDiagnostic(channel, diagnostic.DEFAULT_ADDRESSES).run(**limits)
    assert channel.mock_calls == []


def self_proc(tmp_path):
    root = tmp_path / "proc"
    root.mkdir()
    (root / str(os.getpid())).symlink_to(Path("/proc") / str(os.getpid()), target_is_directory=True)
    return root


@pytest.fixture
def pty_port(tmp_path):
    if os.name != "posix" or not Path("/proc/self/fd").exists():
        pytest.skip("Linux PTY boundary")
    import pty
    master, slave = pty.openpty()
    name = os.ttyname(slave)
    os.close(slave)
    root = self_proc(tmp_path)
    def probe(device, **kwargs):
        return diagnostic.port_holders(device, proc_root=root, **kwargs)
    try:
        yield master, name, probe
    finally:
        os.close(master)


def test_pty_actual_bytes_exclusive_lock_and_clean_close(pty_port):
    import termios
    master, name, probe = pty_port
    done = threading.Event()
    wires = []
    errors = []
    def serve():
        pending = b""
        try:
            while not done.is_set():
                if not select.select([master], [], [], .02)[0]:
                    continue
                pending += os.read(master, 4096)
                while len(pending) >= 4:
                    frame, pending = pending[:4], pending[4:]
                    wires.append(frame)
                    assert frame == diagnostic.read_frame(frame[1], frame[2])
                    os.write(master, reply(frame[1], frame[2], 1 if frame[2] == 0xF1 else 0 if frame[2] == 0x3E else -17))
        except BaseException as exc:
            errors.append(exc)
    with diagnostic.exclusive_port(name, probe=probe) as channel:
        with pytest.raises(OSError) as busy:
            os.open(name, os.O_RDWR | os.O_NOCTTY)
        assert busy.value.errno == errno.EBUSY
        responder = threading.Thread(target=serve)
        responder.start()
        try:
            report = diagnostic.ReadOnlyDiagnostic(channel, diagnostic.DEFAULT_ADDRESSES).run(rounds=2, timeout=.02, duration=2.)
            assert report["passed"], report
        finally:
            done.set()
            responder.join(1)
            assert not responder.is_alive()
    assert not errors
    assert len(wires) == 24
    # Restoration drops TIOCEXCL even while the master PTY remains open.
    reopened = os.open(name, os.O_RDWR | os.O_NOCTTY)
    os.close(reopened)
    with pytest.raises(OSError):
        os.fstat(channel.fd)


def test_existing_unlocked_legacy_owner_refused_before_open(pty_port, monkeypatch):
    _, name, probe = pty_port
    other = os.open(name, os.O_RDWR | os.O_NOCTTY)
    try:
        real_open = diagnostic.os.open
        spy = Mock(side_effect=real_open)
        monkeypatch.setattr(diagnostic.os, "open", spy)
        with pytest.raises(RuntimeError, match="already held"):
            with diagnostic.exclusive_port(name, probe=probe):
                pytest.fail("competing owner admitted")
        spy.assert_not_called()
    finally:
        os.close(other)


def test_flock_refusal_and_exception_cleanup(pty_port):
    import fcntl
    _, name, _ = pty_port
    fd = os.open(name, os.O_RDWR | os.O_NOCTTY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            with diagnostic.exclusive_port(name, probe=lambda *a, **k: []):
                pytest.fail("lock bypassed")
    finally:
        os.close(fd)
    with pytest.raises(RuntimeError, match="injected"):
        with diagnostic.exclusive_port(name, probe=lambda *a, **k: []) as channel:
            raise RuntimeError("injected")
    with pytest.raises(OSError):
        os.fstat(channel.fd)
    with diagnostic.exclusive_port(name, probe=lambda *a, **k: []):
        pass


def test_open_race_refused_and_closed(pty_port):
    _, name, _ = pty_port
    probe = Mock(side_effect=[[], [{"pid": 123, "fd": "4"}]])
    with pytest.raises(RuntimeError, match="during open"):
        with diagnostic.exclusive_port(name, probe=probe):
            pytest.fail("owner race admitted")
    fd = os.open(name, os.O_RDWR | os.O_NOCTTY)
    os.close(fd)


def test_uninspectable_proc_fails_closed(tmp_path):
    device = Mock(st_rdev=1)
    process = Mock(name="process")
    process.name = "123"
    process.__truediv__ = Mock(return_value=Mock(iterdir=Mock(side_effect=PermissionError("hidden fds"))))
    root = Mock(iterdir=Mock(return_value=[process]))
    with pytest.raises(PermissionError):
        diagnostic.port_holders(device, proc_root=root)


def test_cli_requires_both_user_attestations_before_any_open(tmp_path, monkeypatch):
    opener = Mock()
    monkeypatch.setattr(diagnostic, "exclusive_port", opener)
    for flags in ([], ["--wiring-repaired"], ["--read-only-authorized"]):
        with pytest.raises(SystemExit):
            diagnostic.main(["--port", "NEVER-OPEN", "--json", str(tmp_path / "evidence.json"), *flags])
    opener.assert_not_called()


def test_cli_json_summary_and_owner_failure_all_addresses(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(diagnostic, "exclusive_port", Mock(side_effect=RuntimeError("busy owner")))
    output = tmp_path / "evidence.json"
    flags = ["--port", "NEVER-OPEN", "--json", str(output), "--wiring-repaired", "--read-only-authorized"]
    assert diagnostic.main(flags) == 1
    report = json.loads(output.read_text())
    assert not report["passed"] and len(report["results"]) == 3
    assert "pitch_a address 2: FAIL" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        diagnostic.main(flags)


def test_pty_silent_bus_is_bounded_and_close_is_command_free(pty_port):
    master, name, probe = pty_port
    started = time.monotonic()
    with diagnostic.exclusive_port(name, probe=probe) as channel:
        report = diagnostic.ReadOnlyDiagnostic(channel, diagnostic.DEFAULT_ADDRESSES).run(rounds=2, timeout=.01, duration=.04)
        # Read the PTY while its slave is still open; no responder was started.
        raw = os.read(master, 4096)
    assert time.monotonic() - started < .5
    assert not report["passed"] and all(not v["passed"] for v in report["results"].values())
    assert raw and len(raw) % 4 == 0
    assert all(raw[i:i+4] == diagnostic.read_frame(raw[i+1], raw[i+2]) for i in range(0, len(raw), 4))
    assert all(v["error"] for v in report["attempts"])
