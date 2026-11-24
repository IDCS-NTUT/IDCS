"""Assemble a resident HIL bench grant from the live session (read-only) and the reviewed envelope.

Run on the Jetson at the bench. Reads only: the kernel boot id, the motion owner's status (bridge and
panel sessions, coordinator session from its token; owner REP 127.0.0.1:25560, phase "status"), the serial
service's status if it runs (serial session), and the controller profile digests computed from the
installed config. The user supplies the three bench attestations explicitly. The grant is validated
against common.resident_hil.HilGrant and printed. --out writes it to a file (exclusive create) for
review; placing it at /run/idcs/resident-hil-grant.json (root-owned, 0640) and the real-bus marker stays
a separate, explicit bench action (docs/resident_hil_mode.md). Nothing here moves or enables anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def owner_status(endpoint="tcp://127.0.0.1:25560", timeout_ms=3000):
    import zmq
    with zmq.Context() as ctx, ctx.socket(zmq.REQ) as s:
        s.setsockopt(zmq.LINGER, 0); s.setsockopt(zmq.RCVTIMEO, timeout_ms); s.connect(endpoint)
        s.send_string(json.dumps(dict(request_id=uuid.uuid4().hex, phase="status")))
        return json.loads(s.recv_string())


def operator_coordinator_session(endpoint="tcp://127.0.0.1:5590", timeout_ms=3000):
    """Read-only: the operator agent's `status` command (as the panel display polls) carries the
    coordinator session in its runtime state; used when the motion owner holds no token yet."""
    import zmq
    with zmq.Context() as ctx, ctx.socket(zmq.REQ) as s:
        s.setsockopt(zmq.LINGER, 0); s.setsockopt(zmq.RCVTIMEO, timeout_ms); s.connect(endpoint)
        s.send_string(json.dumps({"type": "OperatorCommand", "command": "status"}))
        reply = json.loads(s.recv_string())
    return ((reply.get("state") or {}).get("runtime") or {}).get("coordinator_session")


def serial_status():
    from common.resident_hil_rpc import HilSerialClient
    return HilSerialClient().status()


def profile_digests(config_dir: Path, sources):
    from common.config import resolve_config_paths
    from common.live_config import runtime_bundle
    from jetson.control.resident import ResidentControlProfile
    # The same source as the coordinator (jetson.resident_operator): files plus the host's live overlay. Files
    # alone missed a live controller change and every enable failed 'hardware profile outside bench grant'
    # (bench 2026-11-24, controller.max_travel_rad set live).
    data = runtime_bundle(resolve_config_paths(str(config_dir), "configs/bench/hil_session.yaml")).mutable_copy()
    clock = {"sim": "pc_monotonic", "camera": "jetson_monotonic"}
    return tuple(ResidentControlProfile.from_config(data, source_clock=clock[s]).digest for s in sources)


def assemble(*, boot_id, owner, serial, envelope_text, digests, sources, calibration, qualification,
             attest, minutes, now_ns, coordinator_session=None):
    from common.resident_hil import HilGrant
    missing = []
    if not owner.get("real_capable"):
        missing.append("motion owner is not HIL-capable (resident_hil.enabled false or owners not restarted)")
    token = owner.get("token") or {}
    sessions = dict(coordinator_session=token.get("coordinator_session") or coordinator_session,
                    bridge_session=owner.get("bridge_session"),
                    panel_session=owner.get("panel_session"),
                    serial_session=(serial or {}).get("serial_session"))
    for key, value in sessions.items():
        if not value:
            missing.append(key)
    if not all(attest.values()):
        missing.append("bench attestations (--attest-wiring-repaired --attest-every-motor-answers "
                       "--attest-loaded-stop-qualified)")
    if missing:
        return None, missing
    from common import hil_timing
    envelope = json.loads(envelope_text)
    # Single source for timing limits is the configuration (common/hil_timing.py); the envelope file's
    # feedback age must agree with it, and the limits are bound into the grant.
    limits = hil_timing.limits_dict()
    if int(limits["feedback_max_age_ms"] * 1_000_000) != envelope.get("feedback_max_age_ns"):
        return None, [f"envelope feedback_max_age_ns {envelope.get('feedback_max_age_ns')} differs from "
                      f"resident_hil.limits.feedback_max_age_ms {limits['feedback_max_age_ms']}"]
    envelope["timing_limits"] = limits
    grant = dict(version=1, grant_id="bench-" + uuid.uuid4().hex[:12], boot_id=boot_id, **sessions,
                 profile_digests=list(digests), calibration_digest=calibration, qualification_digest=qualification,
                 envelope=envelope, sources=list(sources), issued_ns=now_ns,
                 expires_ns=now_ns + int(minutes * 60e9), wiring_repaired=attest["wiring"],
                 every_motor_answers=attest["motors"], loaded_stop_qualified=attest["stop"])
    text = json.dumps(grant)
    HilGrant.model_validate_json(text)  # strict: raises on anything the reader would refuse
    return grant, []


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--envelope", type=Path, default=Path("deploy/hil/envelope-yaw-b-20261123.json"))
    p.add_argument("--sources", default="sim", help="comma list of sim,camera")
    p.add_argument("--config", type=Path, default=Path("configs/base"))
    p.add_argument("--calibration-evidence", type=Path, required=True,
                   help="file whose sha256 is the calibration digest (e.g. the levelling record)")
    p.add_argument("--qualification-evidence", type=Path, required=True,
                   help="file whose sha256 is the qualification digest (e.g. the gain sweep runs.jsonl)")
    p.add_argument("--minutes", type=float, default=50.0)
    p.add_argument("--attest-wiring-repaired", action="store_true")
    p.add_argument("--attest-every-motor-answers", action="store_true")
    p.add_argument("--attest-loaded-stop-qualified", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--bus-ms", type=float, default=3.0, help="measured RS485 read round trip for the budget check")
    a = p.parse_args(argv)
    assert 0 < a.minutes < 60, "a bench grant expires within one hour"
    from common import hil_timing
    from common.config import load_config_bundle, resolve_config_paths
    hil_timing.configure(load_config_bundle(resolve_config_paths(str(a.config))).mutable_copy())
    problems = hil_timing.budget_problems(bus_ms=a.bus_ms)
    if problems:
        print("TIMING BUDGET FAILS (tools/hil_timing.py check):"); [print("  -", m) for m in problems]
        return 3
    sources = tuple(x for x in a.sources.split(",") if x)
    owner = owner_status()
    coordinator = None
    if not (owner.get("token") or {}).get("coordinator_session"):
        try:
            coordinator = operator_coordinator_session()
        except Exception as exc:  # noqa: BLE001 - reported as missing
            print(f"operator status: {exc!r}")
    try:
        serial = serial_status()
    except Exception as exc:  # noqa: BLE001 - serial service not running is a reported gap
        serial = None; print(f"serial service: {exc!r}")
    grant, missing = assemble(
        boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(), owner=owner, serial=serial,
        envelope_text=a.envelope.read_text(), digests=profile_digests(a.config, sources), sources=sources,
        calibration=sha256_file(a.calibration_evidence), qualification=sha256_file(a.qualification_evidence),
        attest=dict(wiring=a.attest_wiring_repaired, motors=a.attest_every_motor_answers,
                    stop=a.attest_loaded_stop_qualified),
        minutes=a.minutes, now_ns=time.monotonic_ns(), coordinator_session=coordinator)  # the clock the HIL owner checks against
    if missing:
        print("NOT READY:"); [print("  -", m) for m in missing]
        return 2
    print(json.dumps(grant, indent=1))
    if a.out is not None:
        with open(a.out, "x") as fh:
            json.dump(grant, fh)
        print(f"written for review: {a.out} (not installed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
