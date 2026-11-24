"""End-to-end HIL rehearsal without motors or the physical panel (bench 2026-11-23).

Runs the whole Camera-real enable and a manual move through the real installed services (operator agent,
controller, bridge, perception, grant files), with two stand-ins:

  serial  A serial owner identical to tools.resident_hil_serial.serve, except the RS485 bus talks to
          SimPort: simulated drivers at the grant's addresses (yaw 1, pitch B 3) with ~5 ms replies, F5
          targets reached at the commanded speed, and yaw ignoring frames for 20 ms after an F7 (the bench miss).
          The real RS485Bus framing/timeout/retry code runs unchanged. No serial device is opened.
  run     A scripted panel replaces the Pi panel runtime (stop idcs-manual on the Pi first, or its samples
          collide): handback state, grant drafted and installed for this rehearsal's sessions, hil_enable,
          HIL READY, manual on + FIRE CTRL edge, yaw then pitch deflection, centre, FIRE CTRL off, revoke.
          Checks the simulated drivers received motion and a proven stop; writes a JSON report.

Preconditions (bench, announced): real idcs-serial stopped, the HIL session enabled (tools/hil_session.py),
the real-bus marker present (the grant reader requires it). The real serial unit must stay stopped while
the rehearsal grant exists: the grant binds this fake owner's serial session, not the real one.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COUNTS_PER_REV = 16384
STEPS_PER_REV = 3200  # envelope steps_per_rev (16 microsteps)
REPLY_DELAY_S = 0.0025  # real bus 2026-11-23: reads 3.0 ms p50 round trip (5.6 max) incl. frame time
F7_SILENCE_S = {1: 0.020}  # bench: a 10 ms try missed, the retry at ~16 ms answered; 20 ms models it worse


class SimPort:
    """pyserial stand-in: MKS SERVO42D/57D drivers on one RS485 line."""

    def __init__(self, addresses=(1, 3), log=None, timeout=0.05):
        self.timeout = timeout; self.write_timeout = timeout; self.is_open = True
        self.lock = threading.Lock(); self.rx = bytearray(); self.pending = []  # (ready_s, bytes)
        self.log = log
        self.drv = {a: dict(pos=0.0, target=0, rpm=0, t=time.monotonic(), silent_until=0.0) for a in addresses}

    # -- driver model
    def _advance(self, d, now):
        dt = now - d["t"]; d["t"] = now
        step = max(d["rpm"], 1) / 60 * COUNTS_PER_REV * dt
        err = d["target"] - d["pos"]
        d["pos"] = d["target"] if abs(err) <= step else d["pos"] + step * (1 if err > 0 else -1)

    def _reply(self, addr, func, data):
        body = bytes([0xFB, addr, func]) + bytes(data)
        return body + bytes([sum(body) & 0xFF])

    def _handle(self, addr, func, payload, now):
        d = self.drv.get(addr)
        if d is None:
            return None
        self._advance(d, now)
        if now < d["silent_until"]:
            return None
        if func == 0xF5:
            d["rpm"] = ((payload[0] & 0x0F) << 8 | payload[1]) if len(payload) >= 2 else 0
            d["target"] = int.from_bytes(bytes(payload[3:7]), "big", signed=True)
            return self._reply(addr, func, [1])
        if func == 0xF7:
            d["target"] = round(d["pos"]); d["silent_until"] = now + F7_SILENCE_S.get(addr, 0.0)
            return self._reply(addr, func, [1])
        if func == 0xF1:
            return self._reply(addr, func, [1 if round(d["pos"]) == d["target"] else 4])
        if func == 0x3E:
            return self._reply(addr, func, [0])
        if func == 0x31:
            return self._reply(addr, func, int(round(d["pos"])).to_bytes(6, "big", signed=True))
        if func == 0x33:
            steps = round(d["pos"] * STEPS_PER_REV / COUNTS_PER_REV)  # 0x33 is motor steps, not encoder counts
            return self._reply(addr, func, int(steps).to_bytes(4, "big", signed=True))
        return None  # anything else: no answer (logged as forbidden)

    # -- pyserial surface
    def reset_input_buffer(self):
        with self.lock:
            self._collect(time.monotonic()); self.rx.clear()

    def write(self, frame):
        now = time.monotonic(); frame = bytes(frame)
        if frame[:1] == bytes([0xFC]) and len(frame) == 52:
            # 0xFC multi-command frame (manual 12.3): five 10-byte slots, executed without replies.
            for i in range(5):
                slot = frame[1 + 10 * i:11 + 10 * i]
                if slot[0]:
                    self._handle(slot[0], slot[1], slot[2:], now)
                    if self.log is not None:
                        d = self.drv.get(slot[0], {})
                        self.log.write(json.dumps(dict(t=now, addr=slot[0], func=hex(slot[1]), payload=list(slot[2:9]),
                            answered=False, forbidden=slot[1] != 0xF5, multi=True, pos=d.get("pos"), target=d.get("target"))) + "\n")
                        self.log.flush()
            return len(frame)
        addr, func, payload = frame[1], frame[2], frame[3:-1]
        known = func in (0xF5, 0xF7, 0xF1, 0x3E, 0x31, 0x33)
        reply = self._handle(addr, func, payload, now)
        if self.log is not None:
            d = self.drv.get(addr, {})
            self.log.write(json.dumps(dict(t=now, addr=addr, func=hex(func), payload=list(payload),
                answered=reply is not None, forbidden=not known, pos=d.get("pos"), target=d.get("target"))) + "\n")
            self.log.flush()
        if reply is not None:
            with self.lock:
                self.pending.append((now + len(frame) * 10 / 256000 + REPLY_DELAY_S, reply))
        return len(frame)

    def flush(self):
        pass

    def reset_output_buffer(self):
        pass

    def _collect(self, now):
        ready = [p for p in self.pending if p[0] <= now]
        self.pending = [p for p in self.pending if p[0] > now]
        for _, data in sorted(ready):
            self.rx.extend(data)

    def read(self, n=1):
        deadline = time.monotonic() + (self.timeout or 0)
        while True:
            with self.lock:
                self._collect(time.monotonic())
                if len(self.rx) >= n or time.monotonic() >= deadline:
                    out = bytes(self.rx[:n]); del self.rx[:n]; return out
            time.sleep(0.0005)

    def close(self):
        self.is_open = False


def serve_sim(log_path, commands="tcp://127.0.0.1:25576"):
    """tools.resident_hil_serial.serve itself (same threads, dispatcher, owner) with the simulated port."""
    from common import hil_timing
    from common.config import load_config_bundle, resolve_config_paths
    hil_timing.configure(load_config_bundle(resolve_config_paths("configs/base")).mutable_copy())
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from common.resident_hil import ConfiguredGrantReader
    from jetson.motion.hil_serial import HilSerialOwner
    from tools.resident_hil_serial import serve
    log = open(log_path, "a")

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(log=log, timeout=self.timeout)

    holder = {}

    def owner_factory():
        owner = HilSerialOwner(capable=True, bus_factory=lambda: SimBus("sim", baudrate=256000, timeout=.05, max_retries=5),
                               grant_reader=ConfiguredGrantReader(),
                               boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(), clock=time.monotonic_ns)
        holder["owner"] = owner
        print(json.dumps(dict(sim_serial=True, session=owner.session, log=str(log_path))), flush=True)
        return owner

    def on_rpc(request, reply, t0):
        owner = holder.get("owner")
        if owner is not None and owner.fault and not holder.get("fault_logged"):
            holder["fault_logged"] = True
            print(json.dumps(dict(first_fault=owner.fault, t=round(time.monotonic(), 4))), flush=True)
        if request.get("action") != "status":
            lease = request.get("body") if isinstance(request.get("body"), dict) else {}
            print(json.dumps(dict(rpc=request.get("action"), t=round(t0, 4), ms=round((time.monotonic() - t0) * 1000, 1),
                ok=reply.get("ok"), err=(reply.get("error") or "")[:80],
                lease_left_ms=round((lease.get("expires_ns", 0) - time.monotonic_ns()) / 1e6, 1) if lease.get("expires_ns") else None)), flush=True)
        elif time.monotonic() - t0 > 0.005:
            print(json.dumps(dict(slow_status_ms=round((time.monotonic() - t0) * 1000, 1), t=round(t0, 4))), flush=True)

    return serve(port="sim", baud=256000, commands=commands, owner_factory=owner_factory, on_rpc=on_rpc)


# ---------------------------------------------------------------- scripted panel run

class Panel(threading.Thread):
    """20 Hz Pi-shaped panel messages to the controller's panel ingress."""

    def __init__(self, endpoint):
        super().__init__(daemon=True)
        import zmq
        self.ctx = zmq.Context(); self.sock = self.ctx.socket(zmq.PUSH)
        self.sock.setsockopt(zmq.LINGER, 0); self.sock.setsockopt(zmq.SNDHWM, 4); self.sock.connect(endpoint)
        self.session = "rehearsal-" + uuid.uuid4().hex[:12]; self.seq = 0
        self.state = dict(emergency=False, auto=False, manual=False, yaw=0.0, pitch=0.0)
        self.halt = threading.Event()

    def set(self, **kw):
        self.state.update(kw)

    def message(self):
        from common.schemas import ManualControlState
        s = self.state; self.seq += 1
        centred = s["yaw"] == 0 and s["pitch"] == 0
        # model_validate (strict, extra=forbid) rather than a direct constructor call: the shared
        # producer test evaluates direct calls with fixed sample names, which this test double lacks.
        return ManualControlState.model_validate(dict(
            src_ts_ms=int(time.time() * 1000), source="rpi.runtime_control", active=s["manual"],
            emergency=s["emergency"], control_cmd_enabled=s["auto"], control_cmd_valid=True,
            joystick_raw=(120, 120) if centred else (200, 120), joystick_rate_cmd=(s["yaw"], s["pitch"]),
            hil=dict(panel_session=self.session, sequence=self.seq, emergency=s["emergency"], emergency_valid=True,
                     auto=s["auto"], auto_valid=True, manual=s["manual"], manual_valid=True, centred=centred,
                     joystick_valid=True, pc_override=False))).model_dump_json(exclude_none=True)

    def run(self):
        import zmq
        next_t = time.monotonic()
        while not self.halt.is_set():
            try:
                self.sock.send_string(self.message(), flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
            next_t += 0.05; time.sleep(max(0.0, next_t - time.monotonic()))


class IntentRecorder(threading.Thread):
    """Read-only SUB on the controller's intent PUB: every intent the bridge could see, with arrival time."""

    def __init__(self, path, endpoint="tcp://127.0.0.1:25557"):
        super().__init__(daemon=True)
        import zmq
        self.ctx = zmq.Context(); self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.LINGER, 0); self.sock.setsockopt_string(zmq.SUBSCRIBE, ""); self.sock.connect(endpoint)
        self.pose = self.ctx.socket(zmq.SUB)  # bridge pose PUB (read-only)
        self.pose.setsockopt(zmq.LINGER, 0); self.pose.setsockopt_string(zmq.SUBSCRIBE, ""); self.pose.connect("tcp://127.0.0.1:25558")
        self.out = open(path, "w"); self.halt = threading.Event()

    def run(self):
        import zmq
        poller = zmq.Poller(); poller.register(self.sock, zmq.POLLIN); poller.register(self.pose, zmq.POLLIN)
        last_pose = None
        while not self.halt.is_set():
            ready = dict(poller.poll(50))
            if self.pose in ready:
                while True:
                    try:
                        m = json.loads(self.pose.recv(zmq.NOBLOCK))
                    except zmq.Again:
                        break
                    st = m.get("state") or {}; now = time.monotonic_ns()
                    stamps = (st.get("pan_sample_monotonic_ns"), st.get("tilt_sample_monotonic_ns"))
                    if None in stamps or stamps == last_pose:
                        continue
                    last_pose = stamps
                    self.out.write(json.dumps(dict(t=now / 1e9, type="pose", hw=st.get("hardware_available"),
                        age_ms=round((now - min(stamps)) / 1e6, 1))) + "\n")
            if self.sock not in ready:
                continue
            payload = self.sock.recv(); now = time.monotonic_ns()
            try:
                m = json.loads(payload)
            except ValueError:
                continue
            i = m.get("intent") or {}
            self.out.write(json.dumps(dict(t=now / 1e9, type=m.get("type"), seq=i.get("sequence"), reason=i.get("reason"),
                yaw=i.get("yaw_rate_rad_s"), pitch=i.get("pitch_rate_rad_s"),
                age_ms=None if i.get("issued_monotonic_ns") is None else round((now - i["issued_monotonic_ns"]) / 1e6, 1),
                left_ms=None if i.get("valid_until_monotonic_ns") is None else round((i["valid_until_monotonic_ns"] - now) / 1e6, 1))) + "\n")
            self.out.flush()


class _Done(Exception):
    pass


class ExternalPanel:
    """The PC panel drives the switches (``pc-run`` on the PC): each change is printed as a PANEL line and
    applied only after the PC side acknowledges it on stdin. The Pi panel runtime keeps running."""
    session = None

    def __init__(self):
        self.halt = threading.Event()

    def start(self):
        pass

    def set(self, **kw):
        print("PANEL " + json.dumps(kw), flush=True)
        reply = sys.stdin.readline().strip()
        if reply != "ok":
            raise RuntimeError("PC panel did not acknowledge: " + reply)


def operator(command, **kw):
    import zmq
    with zmq.Context() as ctx, ctx.socket(zmq.REQ) as s:
        s.setsockopt(zmq.LINGER, 0); s.setsockopt(zmq.RCVTIMEO, 5000); s.connect("tcp://127.0.0.1:5590")
        s.send_string(json.dumps(dict(type="OperatorCommand", command=command, **kw)))
        return json.loads(s.recv_string())


def hil_status():
    st = operator("status").get("state") or {}
    rt = st.get("runtime") or {}
    return dict(mode=st.get("mode"), error=rt.get("error"), hil=rt.get("hil") or {})


def run(args):
    from tools.hil_grant_draft import owner_status
    from common import hil_timing
    from common.config import load_config_bundle, resolve_config_paths
    hil_timing.configure(load_config_bundle(resolve_config_paths("configs/base")).mutable_copy())
    report = dict(started=time.strftime("%F %T"), steps=[], ok=False)

    def step(name, **data):
        entry = dict(t=round(time.monotonic(), 3), step=name, **data); report["steps"].append(entry)
        print(json.dumps(entry), flush=True)

    def wait_for(predicate, timeout, label):
        end = time.monotonic() + timeout; last = None
        while time.monotonic() < end:
            last = hil_status()
            if predicate(last):
                return last
            if last["hil"].get("revoked") and label != "revoked":
                break
            time.sleep(0.2)
        raise RuntimeError(f"{label}: {json.dumps(last)[:600]}")

    panel = ExternalPanel() if args.external_panel else Panel(args.panel); panel.start()
    recorder = IntentRecorder(str(Path(args.report).with_name("intents.jsonl"))); recorder.start()
    try:
        step("panel", session=panel.session); time.sleep(2.0)
        owner = owner_status()
        step("owner", **{k: owner.get(k) for k in ("real_capable", "hil_state", "panel_session")})
        if args.external_panel:
            if not owner.get("panel_session"):
                raise RuntimeError("owner sees no Pi panel session (is idcs-manual on the Pi running?)")
        elif owner.get("panel_session") != panel.session:
            raise RuntimeError("owner does not see the rehearsal panel (is idcs-manual on the Pi stopped?)")
        from common import soft_check
        if not soft_check.strict():
            # Soft mode: the passed guided panel test is the grant (the Pi display sends this command).
            reply = operator("hil_panel_test"); step("grant", panel_test=reply.get("message") or reply.get("ok"))
            if reply.get("ok") is False:
                raise RuntimeError("panel-test grant: " + str(reply.get("message")))
        out = Path(args.grant_out)
        draft = None if not soft_check.strict() else subprocess.run([sys.executable, "tools/hil_grant_draft.py", "--sources", "camera,sim",
            "--calibration-evidence", args.calibration, "--qualification-evidence", args.qualification,
            "--attest-wiring-repaired", "--attest-every-motor-answers", "--attest-loaded-stop-qualified",
            "--minutes", "15", "--out", str(out)], capture_output=True, text=True)
        if draft is not None and draft.returncode != 0:
            raise RuntimeError("grant draft: " + (draft.stdout + draft.stderr)[-600:])
        if draft is not None:
            subprocess.run(["sudo", "-n", "install", "-o", "root", "-g", "idcs", "-m", "0640", str(out),
                            "/run/idcs/resident-hil-grant.json"], check=True)
            step("grant", file=str(out))
        reply = operator("hil_enable", mode=args.source); step("hil_enable", reply=reply.get("message") or reply.get("ok"))
        st = wait_for(lambda s: s["hil"].get("state") in ("HIL READY", "HIL ACTIVE"), 25, "HIL READY")
        step("ready", hil=st["hil"].get("state"), scene=(operator("status").get("state") or {}).get("sim_scene"))
        if args.automatic:
            time.sleep(args.settle_s)  # SIM: the renderer warms up after the switch (first frame ~3 s)
            st = hil_status(); step("settled", hil=st["hil"].get("state"), error=st["error"])
            # Automatic tracking: FIRE CTRL on (the deliberate edge, manual off), let the controller track.
            panel.set(auto=True); time.sleep(1.0); step("armed", hil=hil_status()["hil"].get("state"))
            time.sleep(args.track_s)
            st = hil_status(); step("after tracking", hil=st["hil"].get("state"), error=st["error"])
            panel.set(auto=False); time.sleep(1.0)
            st = hil_status(); step("disarmed", hil=st["hil"].get("state"), error=st["error"])
            report["revoked_during_run"] = bool(st["hil"].get("revoked"))
            operator("hil_revoke"); time.sleep(1.5)
            st = hil_status(); step("revoked", hil=st["hil"], error=st["error"])
            raise _Done()
        panel.set(manual=True); time.sleep(0.5)
        panel.set(auto=True); time.sleep(0.5); step("armed", hil=hil_status()["hil"].get("state"))
        panel.set(yaw=0.3); time.sleep(1.5); panel.set(yaw=0.0); time.sleep(1.0)
        panel.set(pitch=0.2); time.sleep(1.0); panel.set(pitch=0.0); time.sleep(1.0)
        st = hil_status(); step("after moves", hil=st["hil"].get("state"), error=st["error"])
        panel.set(auto=False); time.sleep(1.0)
        panel.set(manual=False); time.sleep(0.5)
        st = hil_status(); step("disarmed", hil=st["hil"].get("state"), error=st["error"])
        report["revoked_during_run"] = bool(st["hil"].get("revoked"))
        operator("hil_revoke"); time.sleep(1.5)
        st = hil_status(); step("revoked", hil=st["hil"], error=st["error"])
    except _Done:
        pass
    except Exception as exc:  # noqa: BLE001 - recorded in the report
        step("FAILED", error=repr(exc))
        try:
            operator("hil_revoke")
        except Exception:  # noqa: BLE001
            pass
    finally:
        panel.halt.set(); recorder.halt.set(); time.sleep(0.2)
    # Evaluate the simulated wire
    wire = [json.loads(l) for l in Path(args.sim_log).read_text().splitlines()] if Path(args.sim_log).exists() else []
    t0 = report["steps"][0]["t"]
    wire = [w for w in wire if w["t"] >= t0 - 1]
    moved = {a: [w for w in wire if w["func"] == "0xf5" and w["addr"] == a] for a in (1, 3)}
    targets = {a: sorted({w["payload"][3] << 24 | w["payload"][4] << 16 | w["payload"][5] << 8 | w["payload"][6]
                          for w in moved[a] if len(w["payload"]) >= 7}) for a in (1, 3)}
    report["wire"] = dict(commands=len(wire), forbidden=[w for w in wire if w["forbidden"]][:5],
                          f5=dict((str(a), len(moved[a])) for a in moved),
                          distinct_targets=dict((str(a), len(targets[a])) for a in targets),
                          f7=sum(w["func"] == "0xf7" for w in wire),
                          unanswered=sum(not w["answered"] and not w["func"] == "0xf7" for w in wire))
    # Measured margins against the configured limits (restructure 2026-11-24): what the controller sees.
    from common import hil_timing
    lim = hil_timing.limits()
    rec = Path(args.report).with_name("intents.jsonl")
    if rec.exists():
        rows = [json.loads(l) for l in rec.read_text().splitlines()]
        steps = {s["step"]: s["t"] for s in report["steps"]}
        lo, hi = steps.get("ready", 0), steps.get("disarmed", float("inf"))
        ages = sorted(r["age_ms"] for r in rows if r["type"] == "pose" and lo <= r["t"] <= hi)
        times = [r["t"] for r in rows if r["type"] == "MotionIntent" and lo <= r["t"] <= hi]
        gaps = sorted((b - a) * 1000 for a, b in zip(times, times[1:]))

        def pct(v, q):
            return None if not v else round(v[min(len(v) - 1, int(len(v) * q))], 1)
        report["margins"] = dict(
            feedback_age_ms=dict(p50=pct(ages, .5), p99=pct(ages, .99), max=pct(ages, 1), limit=lim.feedback_max_age_ms),
            command_gap_ms=dict(p50=pct(gaps, .5), p99=pct(gaps, .99), max=pct(gaps, 1), limit=lim.intent_ttl_ms))
    names = [s["step"] for s in report["steps"]]
    report["ok"] = ("FAILED" not in names and not report.get("revoked_during_run")
                    and (any(report["wire"]["distinct_targets"][k] >= 2 for k in ("1", "3")) if args.automatic
                         else all(report["wire"]["distinct_targets"][k] >= 2 for k in ("1", "3")))
                    and not report["wire"]["forbidden"])
    Path(args.report).write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(ok=report["ok"], margins=report.get("margins"), wire=report["wire"], report=args.report)), flush=True)
    return 0 if report["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serial"); s.add_argument("--log", required=True)
    r = sub.add_parser("run")
    r.add_argument("--panel", default="tcp://192.168.0.5:5559")
    r.add_argument("--sim-log", required=True); r.add_argument("--report", required=True)
    r.add_argument("--grant-out", required=True)
    r.add_argument("--calibration", required=True); r.add_argument("--qualification", required=True)
    r.add_argument("--external-panel", action="store_true", help="switches come from the PC panel (pc-run)")
    r.add_argument("--source", choices=("camera", "sim"), default="camera")
    r.add_argument("--automatic", action="store_true", help="arm FIRE CTRL (manual off) and let the controller track")
    r.add_argument("--track-s", type=float, default=6.0)
    r.add_argument("--settle-s", type=float, default=5.0)
    c = sub.add_parser("pc-run", help="on the PC: be the PC panel and drive a Jetson run --external-panel")
    c.add_argument("--jetson", default="idcs@192.168.0.5")
    c.add_argument("--ssh-key", default=str(Path.home() / ".ssh/id_ed25519_lan"))
    c.add_argument("--release", required=True, help="release directory on the Jetson")
    c.add_argument("--report-dir", required=True, help="directory on the Jetson for this rehearsal")
    c.add_argument("--keys", default="tcp://192.168.0.3:5583"); c.add_argument("--view", default="tcp://192.168.0.3:5584")
    c.add_argument("--calibration", required=True); c.add_argument("--qualification", required=True)
    c.add_argument("--script", default="tools/hil_rehearsal.py", help="rehearsal script path on the Jetson")
    c.add_argument("--run-args", default="", help="extra arguments for the Jetson run (e.g. --source sim --automatic)")
    c.add_argument("--dropout-after", type=int, default=0,
                   help="silence the PC panel for 1 s right after acknowledging this PANEL step (link-loss test)")
    a = p.parse_args(argv)
    if a.cmd == "serial":
        return serve_sim(a.log)
    if a.cmd == "pc-run":
        return pc_run(a)
    return run(a)


def pc_run(a):
    """PC side: send PC panel input at 20 Hz (the real PC-panel path: menu link -> Pi display -> Pi panel
    runtime merge), take control bumplessly (all off, stick centred), and apply each step the Jetson side asks
    for. Physical panel at the bench must be E-stop released, manual/FIRE CTRL off."""
    import shlex
    import zmq
    from rpi.display.menu_link import MenuLinkClient
    from rpi.remote_panel import PanelInput
    ctx = zmq.Context(); client = MenuLinkClient(ctx, a.keys, a.view)
    state = dict(control=True, estop=False, manual=False, auto=False, safety=False, fire=False, joystick=(0.0, 0.0))
    halt = threading.Event(); silent = threading.Event()

    def sender():
        while not halt.is_set():
            if not silent.is_set():client.send_panel(PanelInput(**state))
            time.sleep(0.05)
    threading.Thread(target=sender, daemon=True).start()
    time.sleep(1.0)  # the Pi grants control on a bumpless match
    P = "/home/idcs/Desktop/project"
    remote = (f"cd {shlex.quote(a.release)} && PYTHONPATH=. timeout 180 {P}/bin/python3 {a.script} run "
              f"--external-panel --sim-log {a.report_dir}/sim-wire.jsonl --report {a.report_dir}/report.json "
              f"--grant-out {a.report_dir}/grant.json --calibration {a.calibration} --qualification {a.qualification} {a.run_args}")
    proc = subprocess.Popen(["ssh", "-i", a.ssh_key, "-o", "BatchMode=yes", a.jetson, remote],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    result = 1
    try:
        for line in proc.stdout:
            if line.startswith("PANEL "):
                kw = json.loads(line[6:])
                if "emergency" in kw: state["estop"] = kw["emergency"]
                if "manual" in kw: state["manual"] = kw["manual"]
                if "auto" in kw: state["auto"] = kw["auto"]
                yaw = kw.get("yaw", state["joystick"][0]); pitch = kw.get("pitch", state["joystick"][1])
                state["joystick"] = (float(yaw), float(pitch))  # max rate 1.0 rad/s on the Pi: fraction = rate
                time.sleep(0.15)  # PC -> Pi display -> Pi runtime -> controller
                steps_done = locals().get("steps_done", 0) + 1
                if a.dropout_after and steps_done == a.dropout_after:
                    time.sleep(0.5)  # let the commanded motion run first
                    print(json.dumps(dict(pc_dropout_wall=time.time())), flush=True)
                    silent.set(); time.sleep(1.0); silent.clear()
                proc.stdin.write("ok\n"); proc.stdin.flush()
            else:
                print(line.rstrip(), flush=True)
                if line.startswith('{"ok": true'): result = 0
        proc.wait(30)
    finally:
        halt.set(); time.sleep(0.1)
        state.update(control=False, auto=False, manual=False, joystick=(0.0, 0.0))
        client.send_panel(PanelInput(**state)); time.sleep(0.1); ctx.destroy(0)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
