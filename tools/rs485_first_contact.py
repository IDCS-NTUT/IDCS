"""Standalone read-only first contact; no serial-service/controller startup.

Physical use requires separate bench authorization and repaired wiring. This
module grants no authority. Tests use injected byte channels and Linux PTYs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import select
import stat
import time
from types import MappingProxyType

READS = MappingProxyType({0xF1: ("status", 1), 0x31: ("encoder", 6), 0x33: ("steps", 4), 0x3E: ("stall", 1)})
DEFAULT_ADDRESSES = MappingProxyType({"yaw": 1, "pitch_a": 2, "pitch_b": 3})
MAX_BYTES = 4096


def inventory(addresses):
    if set(addresses) != set(DEFAULT_ADDRESSES):
        raise ValueError("all required roles yaw, pitch_a, pitch_b must be explicit")
    values = list(addresses.values())
    if any(type(value) is not int or not 1 <= value <= 247 for value in values):
        raise ValueError("only individual addresses 1..247 are allowed")
    if len(set(values)) != len(values):
        raise ValueError("required motor addresses must be distinct")
    return dict(addresses)


def read_frame(address, function, data=b""):
    """The sole wire encoder: exact allowlist, no coercion/masking or payload."""
    if type(address) is not int or not 1 <= address <= 247:
        raise ValueError("individual address required")
    if type(function) is not int or function not in READS or type(data) is not bytes or data:
        raise ValueError("only payload-free F1/31/33/3E reads are allowed")
    frame = bytes((0xFA, address, function))
    return frame + bytes((sum(frame) & 255,))


def port_holders(device_stat, *, proc_root=Path("/proc"), own_fd=None):
    """Find even non-cooperating owners and aliases; fail closed if uninspectable.

    Do not read process arguments (which may contain private information). Full
    /proc fd visibility is required for a physical diagnostic, usually root.
    """
    holders = []
    for process in proc_root.iterdir():
        if not process.name.isdigit():
            continue
        try:
            descriptors = list((process / "fd").iterdir())
            for descriptor in descriptors:
                if int(process.name) == os.getpid() and descriptor.name == str(own_fd):
                    continue
                try:
                    other = descriptor.stat()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if stat.S_ISCHR(other.st_mode) and other.st_rdev == device_stat.st_rdev:
                    holders.append({"pid": int(process.name), "fd": descriptor.name})
        except (FileNotFoundError, ProcessLookupError):
            continue
        # PermissionError intentionally propagates: incomplete visibility is unsafe.
    return holders


class PortChannel:
    """Nonblocking Linux byte I/O; never emits startup or shutdown commands."""
    def __init__(self, fd):
        self.fd = fd

    def drain(self):
        data = bytearray()
        while select.select([self.fd], [], [], 0)[0]:
            chunk = os.read(self.fd, MAX_BYTES)
            if not chunk:
                raise OSError("port closed")
            data.extend(chunk)
            if len(data) >= MAX_BYTES:
                raise OSError("unsolicited input exceeds bounded drain")
        return bytes(data)

    def write(self, frame, deadline_ns):
        remaining = max(0., (deadline_ns - time.monotonic_ns()) / 1e9)
        if not select.select([], [self.fd], [], remaining)[1]:
            raise TimeoutError("write deadline")
        if os.write(self.fd, frame) != len(frame):
            raise OSError("partial read-request write")

    def read(self, deadline_ns):
        remaining = max(0., (deadline_ns - time.monotonic_ns()) / 1e9)
        if not select.select([self.fd], [], [], remaining)[0]:
            return b""
        chunk = os.read(self.fd, MAX_BYTES)
        if not chunk:
            raise OSError("port disconnected")
        return chunk


# Non-standard rates (drivers at 256000 since 2026-11-24) go through Linux termios2/BOTHER, as pyserial does.
CUSTOM_BAUDS = (256000,)
_TCGETS2, _TCSETS2, _BOTHER = 0x802C542A, 0x402C542B, 0o010000


def _set_custom_baud(fd, baud):
    import array
    import fcntl
    import termios
    buf = array.array("i", [0] * 64)
    fcntl.ioctl(fd, _TCGETS2, buf)
    buf[2] &= ~termios.CBAUD
    buf[2] |= _BOTHER
    buf[9] = buf[10] = baud
    fcntl.ioctl(fd, _TCSETS2, buf)


@contextmanager
def exclusive_port(port, baud=256000, *, probe=port_holders):
    """Pre-open owner scan, device flock, TIOCEXCL, then close-race owner scan.

    No pyserial or RS485Bus startup. TIOCEXCL prevents later ordinary opens;
    /proc catches legacy owners that never took flock. No owner is stopped.
    """
    import fcntl
    import termios
    import tty

    baud_constant = getattr(termios, "B" + str(baud), None)
    if baud_constant is None and baud not in CUSTOM_BAUDS:
        raise ValueError("unsupported baud")
    device = Path(port).resolve(strict=True)
    before = device.stat()
    if not stat.S_ISCHR(before.st_mode):
        raise ValueError("character device required")
    if probe(before):
        raise RuntimeError("port already held by another owner")
    fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW)
    exclusive = False
    original = None
    try:
        actual = os.fstat(fd)
        if actual.st_rdev != before.st_rdev or not stat.S_ISCHR(actual.st_mode):
            raise RuntimeError("port changed during open")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.ioctl(fd, termios.TIOCEXCL)
        exclusive = True
        if probe(actual, own_fd=fd):
            raise RuntimeError("competing port owner detected during open")
        original = termios.tcgetattr(fd)
        tty.setraw(fd, termios.TCSANOW)
        settings = termios.tcgetattr(fd)
        settings[2] |= termios.CLOCAL | termios.CREAD
        settings[4] = settings[5] = baud_constant if baud_constant is not None else termios.B38400
        termios.tcsetattr(fd, termios.TCSANOW, settings)
        if baud_constant is None:
            _set_custom_baud(fd, baud)
        yield PortChannel(fd)
    finally:
        try:
            if original is not None:
                termios.tcsetattr(fd, termios.TCSANOW, original)
        finally:
            try:
                if exclusive:
                    fcntl.ioctl(fd, termios.TIOCNXCL)
            finally:
                os.close(fd)


def validate_limits(rounds, timeout, duration):
    if type(rounds) is not int or not 2 <= rounds <= 100:
        raise ValueError("2..100 independent rounds required")
    if not all(math.isfinite(v) for v in (timeout, duration)) or not .001 <= timeout <= 2 or not .01 <= duration <= 60:
        raise ValueError("finite bounded timeout .001..2s and duration .01..60s required")


class ReadOnlyDiagnostic:
    def __init__(self, channel, addresses, *, clock=time.monotonic_ns):
        self.addresses = inventory(addresses)
        self.channel = channel
        self.clock = clock

    def dispatch(self, address, function, *, data=b"", deadline_ns):
        # Reject BEFORE drain, write, or any other channel access.
        frame = read_frame(address, function, data)
        if address not in self.addresses.values():
            raise ValueError("address absent from required inventory")
        name, payload_len = READS[function]
        record = dict(address=address, function=function, read=name, request_hex=frame.hex(),
                      tx_started_ns=None, tx_completed_ns=None, rx_hex="", chunks=[],
                      discarded_hex="", valid=False, value=None, error=None)
        raw = bytearray()
        try:
            if self.clock() >= deadline_ns:
                raise TimeoutError("session deadline before request")
            stale = self.channel.drain()
            record["discarded_hex"] = stale.hex()
            record["tx_started_ns"] = self.clock()
            self.channel.write(frame, deadline_ns)
            record["tx_completed_ns"] = self.clock()
            # Observe the entire reply window, including unexpected extra bytes.
            # There are no retries and no reuse of a previous response.
            while self.clock() < deadline_ns:
                chunk = self.channel.read(deadline_ns)
                if not chunk:
                    break
                stamp = self.clock()
                raw.extend(chunk)
                record["chunks"].append(dict(received_ns=stamp, hex=chunk.hex()))
                if len(raw) >= MAX_BYTES:
                    raise ValueError("reply exceeds bounded evidence buffer")
            if not raw:
                raise TimeoutError("no independent reply")
            if raw[:3] != bytes((0xFB, address, function)):
                raise ValueError("wrong reply start/address/function")
            if len(raw) != payload_len + 4:
                raise ValueError("wrong reply length or duplicate/extra bytes")
            if sum(raw[:-1]) & 255 != raw[-1]:
                raise ValueError("corrupt reply checksum")
            if stale:
                raise ValueError("unsolicited/stale bytes before request")
            value = int.from_bytes(raw[3:-1], "big", signed=function not in (0xF1, 0x3E))
            record["value"] = value
            if function == 0xF1 and value != 1:
                raise ValueError("status is not stopped (1); bench inspection required")
            if function == 0x3E and value not in (0, 1):
                raise ValueError("stall flag is not 00/01")
            if function == 0x3E and value == 1:
                raise ValueError("motor stalled; bench recovery required")
            record["valid"] = True
        except (OSError, ValueError, TimeoutError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["rx_hex"] = raw.hex()
        record["finished_ns"] = self.clock()
        return record

    def run(self, *, rounds=3, timeout=.1, duration=10.):
        validate_limits(rounds, timeout, duration)
        started = self.clock()
        deadline = started + int(duration * 1e9)
        report = dict(schema="idcs.rs485-first-contact.v1", clock="host monotonic_ns",
                      utc_started=datetime.now(timezone.utc).isoformat(), started_ns=started,
                      addresses=self.addresses, rounds=rounds, timeout_s=timeout,
                      duration_limit_s=duration, attempts=[], results={}, passed=False,
                      scope="read-only communications; physical observation and user gate approval still required",
                      provenance=dict(host=platform.node(), python=platform.python_version(),
                          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          inventory_sha256=hashlib.sha256(json.dumps(self.addresses, sort_keys=True).encode()).hexdigest(),
                          model=None, plant=None, input="individually addressed F1/31/33/3E; no learned inputs",
                          tx_clock="host write start/completion, not measured wire completion",
                          rx_clock="host receipt of each byte chunk"))
        for round_index in range(rounds):
            for address in self.addresses.values():
                for function in READS:
                    if self.clock() >= deadline:
                        break
                    attempt = self.dispatch(address, function, deadline_ns=min(deadline, self.clock() + int(timeout * 1e9)))
                    attempt["round"] = round_index + 1
                    report["attempts"].append(attempt)
        for role, address in self.addresses.items():
            attempts = [v for v in report["attempts"] if v["address"] == address]
            counts = {name: sum(v["valid"] for v in attempts if v["function"] == function)
                      for function, (name, _) in READS.items()}
            passed = len(attempts) == rounds * len(READS) and all(v["valid"] for v in attempts)
            report["results"][role] = dict(address=address, passed=passed, valid_replies=counts,
                errors=[v["error"] for v in attempts if v["error"]],
                incomplete=len(attempts) != rounds * len(READS))
        report["finished_ns"] = self.clock()
        report["passed"] = all(v["passed"] for v in report["results"].values())
        return report


def summary(report):
    lines = [f"Read-only communications: {'PASS' if report['passed'] else 'FAIL'}"]
    for role, result in report["results"].items():
        lines.append(f"{role} address {result['address']}: {'PASS' if result['passed'] else 'FAIL'}; "
                     f"valid replies {result['valid_replies']}; errors={len(result['errors'])}; incomplete={result['incomplete']}")
    lines.append(report["scope"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--baud", type=int, default=256000)
    for role, address in DEFAULT_ADDRESSES.items():
        parser.add_argument("--" + role.replace("_", "-") + "-address", type=int, default=address)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=.1)
    parser.add_argument("--duration", type=float, default=10.)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--wiring-repaired", action="store_true")
    parser.add_argument("--read-only-authorized", action="store_true")
    args = parser.parse_args(argv)
    if not args.wiring_repaired or not args.read_only_authorized:
        parser.error("separate user confirmation of repaired wiring AND read-only authorization required")
    addresses = inventory({role: getattr(args, role + "_address") for role in DEFAULT_ADDRESSES})
    # Validate policy and reserve a new evidence file before opening any port.
    try:
        validate_limits(args.rounds, args.timeout, args.duration)
    except ValueError as exc:
        parser.error(str(exc))
    with args.json.open("x") as output:
        try:
            with exclusive_port(args.port, args.baud) as channel:
                report = ReadOnlyDiagnostic(channel, addresses).run(rounds=args.rounds, timeout=args.timeout, duration=args.duration)
        except (OSError, RuntimeError, ValueError) as exc:
            report = dict(schema="idcs.rs485-first-contact.v1", passed=False, addresses=addresses,
                          error=f"{type(exc).__name__}: {exc}", results={role: dict(address=address,
                          passed=False, valid_replies={}, errors=[str(exc)], incomplete=True)
                          for role, address in addresses.items()}, scope="No hardware gate accepted")
        json.dump(report, output, indent=2)
        output.write("\n")
    print(summary(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
