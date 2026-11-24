import time

import pytest

from common.gimbal.mks_servo42_rs485 import RS485Bus
from tools.hil_rehearsal import SimPort


def bus(timeout, retries):
    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(timeout=self.timeout)
    return SimBus("sim", baudrate=256000, timeout=timeout, max_retries=retries)


def test_sim_reproduces_the_bench_yaw_miss_and_the_fix():
    old = bus(.01, 0)
    old.send_command(1, 0xF7, [], response_expected=False)
    with pytest.raises(TimeoutError):
        old.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1)
    new = bus(.05, 1)
    new.send_command(1, 0xF7, [], response_expected=False)
    assert new.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x01"
    # pitch B has no post-F7 silence
    new.send_command(3, 0xF7, [], response_expected=False)
    assert new.send_command(3, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x01"


def test_sim_f5_moves_toward_target_and_reports_moving_then_stopped():
    b = bus(.05, 1)
    target = 2000
    b.send_command(1, 0xF5, [0x00, 60, 50] + list(target.to_bytes(4, "big", signed=True)),
                   response_expected=True, expected_response_len=1)
    assert b.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x04"
    time.sleep(0.25)
    assert b.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x01"
    assert int.from_bytes(b.send_command(1, 0x31, [], response_expected=True, expected_response_len=6),
                          "big", signed=True) == target


def test_sim_step_count_agrees_with_encoder_in_envelope_units():
    b = bus(.05, 1)
    target = 16384
    b.send_command(3, 0xF5, [0x00, 200, 50] + list(target.to_bytes(4, "big", signed=True)),
                   response_expected=True, expected_response_len=1)
    time.sleep(0.4)
    enc = int.from_bytes(b.send_command(3, 0x31, [], response_expected=True, expected_response_len=6), "big", signed=True)
    steps = int.from_bytes(b.send_command(3, 0x33, [], response_expected=True, expected_response_len=4), "big", signed=True)
    assert enc == 16384 and steps == 3200


def test_real_time_stop_is_reproven_while_feedback_rounds_keep_the_queue_busy():
    """Rehearsal 2026-11-23: the first permit's stop re-check never ran ('activation stop unconfirmed')."""
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from jetson.control.resident import ResidentControlProfile
    from jetson.motion.hil_serial import HilSerialOwner
    from tests.test_resident_hil import envelope, grant
    from tools.resident_hil_serial import dispatch

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(addresses=tuple(envelope().addresses), timeout=self.timeout)
    g = grant(ResidentControlProfile(acceleration_limit=20.), now=time.monotonic_ns())
    owner = HilSerialOwner(capable=True, bus_factory=lambda: SimBus("sim", timeout=.05, max_retries=5),
                           grant_reader=lambda: g, boot_id="boot", clock=time.monotonic_ns, session="serial")

    def call(action, body=None):
        return dispatch(owner, dict(action=action, body=body))
    call("authorize", g.grant_id)
    assert call("stop")["stopped"]
    end = time.monotonic() + 0.35          # let the 200 ms proof expire while feedback rounds run
    while time.monotonic() < end:
        owner.tick()
    assert owner.status()["stopped"]        # kept fresh by the owner while stopped and not activated
    owner.runtime.stopped_samples.clear()   # and if it lapses anyway, stop() re-proves behind busy reads
    assert call("stop")["stopped"]
    t0 = time.monotonic(); assert call("stop")["stopped"]; assert time.monotonic() - t0 < 0.02


def test_stop_while_proven_stopped_sends_no_f7_but_after_motion_does():
    import io, json
    from unittest.mock import Mock
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from jetson.motion import serial_runtime
    log = io.StringIO()

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(timeout=self.timeout, log=log)
    q = serial_runtime.ResidentSerialQueue(SimBus("sim", timeout=.05, max_retries=5), Mock(), addresses=(1, 3),
                                           max_firmware_runtime_ns=100_000_000)
    q.query_stopped()
    while q.tick():
        pass
    assert q.standing_proof_ns() is not None
    mark = len(log.getvalue().splitlines())
    assert q.request_stop()["stopped"] is True
    while q.tick():
        pass
    assert not any(json.loads(l)["func"] == "0xf7" for l in log.getvalue().splitlines()[mark:])
    q.fence.wire_completed[1] = time.monotonic_ns()      # a motion write after the proof
    assert q.standing_proof_ns() is None
    assert q.request_stop()["stopped"] is False
    while True:
        try:
            if not q.tick(): break
        except Exception: break
    assert any(json.loads(l)["func"] == "0xf7" for l in log.getvalue().splitlines()[mark:])


def test_threaded_serial_owner_answers_status_while_the_bus_is_busy():
    """Structural fix 2026-11-23: status is served from a snapshot while the bus thread works through a stop
    proof (yaw silent after F7); before, a status call waited up to 73 ms for the current bus transaction."""
    import socket as pysocket, threading, zmq
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from jetson.control.resident import ResidentControlProfile
    from jetson.motion.hil_serial import HilSerialOwner
    from tests.test_resident_hil import envelope, grant
    from tools.resident_hil_serial import serve
    with pysocket.socket() as probe:
        probe.bind(("127.0.0.1", 0)); endpoint = f"tcp://127.0.0.1:{probe.getsockname()[1]}"

    gate = dict(armed=False, entered=threading.Event(), release=threading.Event())

    class SlowPort(SimPort):
        def write(self, frame):  # every transaction costs ~8 ms of bus time
            if gate["armed"] and not gate["entered"].is_set():
                # Hold the bus thread INSIDE a transaction until the test has polled status: proves status never
                # waits for the bus, independent of machine load (a 10 ms latency bound flaked under load).
                gate["entered"].set(); gate["release"].wait(5)
            time.sleep(0.008); return super().write(frame)

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SlowPort(addresses=tuple(envelope().addresses), timeout=self.timeout)
    g = grant(ResidentControlProfile(acceleration_limit=20.), now=time.monotonic_ns())
    owner_box = {}

    def factory():
        owner_box["o"] = HilSerialOwner(capable=True, bus_factory=lambda: SimBus("sim", timeout=.05, max_retries=5),
                                        grant_reader=lambda: g, boot_id="boot", clock=time.monotonic_ns, session="serial")
        return owner_box["o"]
    stop = threading.Event()
    server = threading.Thread(target=serve, kwargs=dict(port="sim", baud=256000, commands=endpoint,
                              owner_factory=factory, stop_event=stop), daemon=True)
    server.start()
    ctx = zmq.Context()

    def call(action, body=None, timeout=3000):
        s = ctx.socket(zmq.REQ); s.setsockopt(zmq.LINGER, 0); s.connect(endpoint)
        s.send_json(dict(action=action, body=body)); assert s.poll(timeout); r = s.recv_json(); s.close(); return r
    try:
        time.sleep(0.2)
        assert call("authorize", g.grant_id)["ok"]
        time.sleep(0.1)
        q = owner_box["o"].runtime
        q.fence.wire_completed.update({a: time.monotonic_ns() for a in q.fence.addresses})  # "moved": no standing proof
        poller = ctx.socket(zmq.REQ); poller.setsockopt(zmq.LINGER, 0); poller.connect(endpoint)
        poller.send_json(dict(action="status", body=None)); assert poller.poll(3000); poller.recv_json()  # connected
        result = {}
        gate["armed"] = True
        stopper = threading.Thread(target=lambda: result.update(stop=call("stop")), daemon=True)
        stopper.start()
        assert gate["entered"].wait(3)          # the bus thread is now blocked inside a stop-proof transaction
        for _ in range(5):                      # status keeps answering while the bus is held
            poller.send_json(dict(action="status", body=None))
            assert poller.poll(2000), "status waited for the busy bus"
            assert poller.recv_json()["ok"]
        assert not gate["release"].is_set() and stopper.is_alive()
        gate["release"].set()
        stopper.join(5); poller.close()
        assert result["stop"]["state"]["stopped"]
    finally:
        stop.set(); server.join(2); ctx.term()


def test_status_poller_keeps_a_fresh_snapshot_without_blocking_the_caller():
    import socket as pysocket, threading
    from common.resident_hil_rpc import StatusPoller
    from jetson.motion.hil_serial import HilSerialOwner
    from tools.resident_hil_serial import serve
    with pysocket.socket() as probe:
        probe.bind(("127.0.0.1", 0)); endpoint = f"tcp://127.0.0.1:{probe.getsockname()[1]}"
    stop = threading.Event()
    factory = lambda: HilSerialOwner(capable=True, bus_factory=lambda: None, grant_reader=lambda: None,
                                     boot_id="boot", clock=time.monotonic_ns, session="serial-x")
    server = threading.Thread(target=serve, kwargs=dict(port="sim", baud=256000, commands=endpoint,
                              owner_factory=factory, stop_event=stop), daemon=True)
    server.start()
    poller = StatusPoller(endpoint).start()
    try:
        deadline = time.monotonic() + 2
        while poller.latest(30_000_000) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        t = time.monotonic(); value = poller.latest(30_000_000); took = time.monotonic() - t
        assert value is not None and value["serial_session"] == "serial-x" and took < 0.001
        assert poller.latest(0, now_ns=time.monotonic_ns() + 10**9) is None   # older than allowed: no value
    finally:
        poller.close(); stop.set(); server.join(2)


def test_async_motion_reply_refusal_raises_on_collect():
    import socket as pysocket, threading, zmq
    from common.resident_hil_rpc import HilSerialClient
    with pysocket.socket() as probe:
        probe.bind(("127.0.0.1", 0)); endpoint = f"tcp://127.0.0.1:{probe.getsockname()[1]}"
    ctx = zmq.Context(); router = ctx.socket(zmq.ROUTER); router.bind(endpoint)

    def answer():
        frames = router.recv_multipart()
        router.send_multipart(frames[:-1] + [b'{"ok": false, "error": "lease expired"}'])
    t = threading.Thread(target=answer, daemon=True); t.start()
    client = HilSerialClient(endpoint)

    class Batch:
        def model_dump_json(self): return "{}"
    start = time.monotonic(); client.motion_async(Batch()); assert time.monotonic() - start < 0.005  # no wait
    t.join(2); time.sleep(0.05)
    with pytest.raises(RuntimeError, match="refused motion"):
        client.collect_async()
    router.close(0); client._dealer.close(0); ctx.term()


def test_soft_mode_motion_batch_leaves_as_one_multi_command_frame(monkeypatch):
    """Bench 2026-11-24: three F5 writes per tick saturated the bus; one 0xFC frame carries them all."""
    from dataclasses import replace
    from common import hil_timing
    from jetson.motion.serial_runtime import _FrameBus
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    sent = []
    class Bus:
        _serial = type('S', (), {'timeout': .05})()
        def send_multi_command_frame(self, commands): sent.append(list(commands))
    proxy = _FrameBus(Bus())
    for addr in (1, 2, 3):
        assert proxy.send_command(addr, 0xF5, (0, 3, 50, 0, 0, 1, 0), response_expected=False) == b''
    assert not sent
    proxy.flush()
    assert sent == [[(1, 0xF5, (0, 3, 50, 0, 0, 1, 0)), (2, 0xF5, (0, 3, 50, 0, 0, 1, 0)), (3, 0xF5, (0, 3, 50, 0, 0, 1, 0))]]
    import pytest
    with pytest.raises(ValueError, match='no replies'):
        proxy.send_command(1, 0xF5, (), response_expected=True)
