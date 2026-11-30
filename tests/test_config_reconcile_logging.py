"""The PC logs why config reconciliation is not ready (2026-11-30: 17 h of a silent 'live config writer busy')."""
import logging
import threading

from common.shared_config import ConfigLink


class FakeAgent:
    def __init__(self, results):
        self.results, self.calls = list(results), 0

    def reconcile(self):
        self.calls += 1
        return self.results.pop(0) if self.results else dict(state="ready")


def run_loop(agent, rounds):
    link = ConfigLink.__new__(ConfigLink)
    link.agent, link.stop = agent, threading.Event()
    link.online = lambda: True
    waits = iter(range(rounds))
    link.stop.wait = lambda _t: next(waits, None) is None
    link._reconcile()


def test_pending_error_is_logged_once_then_recovery(caplog):
    busy = dict(state="pending", error="live config writer busy: /x/live.lock")
    agent = FakeAgent([busy, busy, busy, dict(state="ready")])
    with caplog.at_level(logging.INFO, logger="common.shared_config"):
        run_loop(agent, 4)
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("writer busy" in m for m in msgs) == 1
    assert any("ready again" in m for m in msgs)
