from __future__ import annotations

from jetson.control.clock_poller import ClockPoller, ClockExchangeClient
from jetson.control.clock_watchdog import ClockWatchdogConfig
from jetson.control.timing import ClockBounds


def _sample(at_ns: int, *, width_ns: int = 2_000_000, offset_ns: int = 100_000_000) -> ClockBounds:
    return ClockBounds(offset_ns, offset_ns + width_ns, at_ns)


def test_overwide_exchange_holds_then_requalifies_from_two_fresh_samples() -> None:
    poller = ClockPoller("tcp://127.0.0.1:1", ClockWatchdogConfig(
        max_exchange_age_ns=150_000_000,
        configured_max_drift_ppm=1000,
        max_interval_width_ns=15_000_000,
        required_samples=2,
    ))
    poller._observe_sample(_sample(1_000_000_000))
    poller._observe_sample(_sample(1_050_000_000))
    assert poller.bounds(now_ns=1_050_000_000)[1] == "verified_under_configured_policy"
    poller._observe_sample(_sample(1_100_000_000, width_ns=18_000_000))
    assert poller.bounds(now_ns=1_100_000_000)[1] == "clock_warmup"
    poller._observe_sample(_sample(1_150_000_000))
    assert poller.bounds(now_ns=1_150_000_000)[1] == "clock_warmup"
    poller._observe_sample(_sample(1_200_000_000))
    assert poller.bounds(now_ns=1_200_000_000)[1] == "verified_under_configured_policy"
    assert poller.stats()["clock_exchange_uncertainty_exceeded"] == 1
    assert poller.stats()["clock_requalifications"] == 1
    assert poller.stats()["max_exchange_width_ns"] == 18_000_000


def test_clock_drift_contradiction_remains_latched() -> None:
    poller = ClockPoller("tcp://127.0.0.1:1", ClockWatchdogConfig(
        max_exchange_age_ns=150_000_000,
        configured_max_drift_ppm=1000,
        max_interval_width_ns=15_000_000,
        required_samples=2,
    ))
    poller._observe_sample(_sample(1_000_000_000, width_ns=100))
    poller._observe_sample(_sample(1_050_000_000, width_ns=100))
    poller._observe_sample(_sample(1_100_000_000, width_ns=100, offset_ns=102_000_000))
    assert poller.bounds(now_ns=1_100_000_000)[1] == "clock_drift_policy_violated"
    poller._observe_sample(_sample(1_150_000_000))
    assert poller.bounds(now_ns=1_150_000_000)[1] == "clock_drift_policy_violated"
    assert poller.stats().get("clock_requalifications", 0) == 0


def test_exchange_reuses_healthy_connection_and_retires_timeout_or_stale_reply(monkeypatch):
    import json
    import zmq
    from unittest.mock import Mock
    from types import SimpleNamespace as NS
    ticks=iter(range(100,1000,10))
    monkeypatch.setattr('jetson.control.clock_poller.time.monotonic_ns',lambda:next(ticks))
    sockets=[]
    def create(_kind):
        sock=NS(setsockopt=Mock(),connect=Mock(),close=Mock(),fail=False,stale=False)
        def send(value):sock.request=value
        def receive():
            if sock.fail:raise zmq.Again()
            return json.dumps(dict(version=1,jetson_send_ns=0 if sock.stale else sock.request['jetson_send_ns'],
                pc_receive_ns=1000,pc_send_ns=1001)).encode()
        sock.send_json=send;sock.recv=receive;sockets.append(sock);return sock
    client=ClockExchangeClient(NS(socket=create),'tcp://127.0.0.1:1')
    a,b=client.sample(),client.sample()
    assert a.observed_jetson_ns==110 and b.observed_jetson_ns==130
    assert len(sockets)==1 and a.offset_min_ns==891 and a.offset_max_ns==900
    sockets[0].fail=True
    assert client.sample() is None and client.socket is None
    sockets[0].close.assert_called_once_with(0)
    assert client.sample() is not None and len(sockets)==2
    sockets[1].stale=True
    assert client.sample() is None and client.socket is None
    sockets[1].close.assert_called_once_with(0)
    assert client.sample() is not None and len(sockets)==3
    client.close();client.close()
    sockets[2].close.assert_called_once_with(0)
