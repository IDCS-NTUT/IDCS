"""Stall diagnostics: stack dumps for stalled loops, named slow health rounds, lapsed permits."""
import subprocess
import sys
import textwrap

from common.stall_watch import StallWatch
from tests.test_runtime_transaction import fixture, start


class Timer:
    def __init__(self):
        self.armed, self.cancelled = [], 0

    def dump_later(self, timeout, repeat=False, file=None):
        self.armed.append(timeout)

    def cancel(self):
        self.cancelled += 1


def watch_at(clock, logs, timer, **kwargs):
    return StallWatch("test", clock=lambda: clock[0], log=logs.append, dump_later=timer.dump_later,
                      cancel=timer.cancel, **kwargs)


def test_a_stall_is_logged_with_its_phase_and_the_timer_rearms_sparingly():
    clock, logs, timer = [0.0], [], Timer()
    watch = watch_at(clock, logs, timer)
    for _ in range(10):  # a healthy 20 ms loop
        watch.tick("poll")
        clock[0] += .02
    assert logs == [] and len(timer.armed) == 4  # every 50 ms, not every turn
    watch.phase = "handle status"
    clock[0] += .4
    assert watch.tick() > .4
    assert logs == ["[test] loop stalled 420 ms during handle status; thread stacks above"]


def test_dumps_stop_after_the_budget_and_suspend_skips_long_work():
    clock, logs, timer = [0.0], [], Timer()
    watch = watch_at(clock, logs, timer, max_dumps=2)
    watch.tick()
    for _ in range(3):
        clock[0] += 1
        watch.tick()
    assert "[test] 2 stalls: no more stack dumps" in logs and timer.cancelled == 1
    assert len(timer.armed) == 2  # no rearming once the budget is spent
    clock2, logs2, timer2 = [0.0], [], Timer()
    watch = watch_at(clock2, logs2, timer2)
    watch.tick()
    watch.suspend()  # a mode transition
    clock2[0] += 3
    assert watch.tick() is None and logs2 == []


def test_faulthandler_writes_every_threads_stack_when_the_loop_stops():
    script = textwrap.dedent("""
        import threading, time
        from common.stall_watch import StallWatch
        def busy():
            time.sleep(2)
        threading.Thread(target=busy, name="worker", daemon=True).start()
        watch = StallWatch("probe", threshold_s=.2, rearm_s=.05)
        watch.tick("poll")
        time.sleep(.5)  # the loop does not come round
        watch.tick()
        watch.close()
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "Timeout (0:00:00.200000)!" in result.stderr
    assert result.stderr.count("Thread 0x") >= 2 and "in busy" in result.stderr
    assert "[probe] loop stalled" in result.stderr and "thread stacks above" in result.stderr


def test_bridge_says_its_permit_lapsed_instead_of_not_allowed(capsys):
    from common.runtime_ipc import permit_lease_ns
    transaction, owners, now, calls = fixture()
    start(transaction)
    now[0] += permit_lease_ns(transaction.coordinator.token.backend) + 50_000_000
    owners["bridge"].poll(now[0])
    transaction.maintain()
    assert "previous permit lapsed 50 ms before this renewal" in transaction.error
    out = capsys.readouterr().out
    assert "[motion] permit lapsed: no renewal 350 ms after the last one" in out
    assert "[runtime] stopped: " in out


def test_slow_health_round_names_the_owner(capsys):
    transaction, owners, now, calls = fixture()
    start(transaction)
    original = transaction.call

    def slow(name, command):
        if name == "perception" and command.phase == "status":
            now[0] += 200_000_000
        return original(name, command)
    transaction.call = slow
    transaction.maintain()
    out = capsys.readouterr().out
    assert "[runtime] health round 200 ms:" in out and "perception=200ms" in out
    transaction.call = original
    transaction._round_log_s = 0.0
    transaction.maintain()
    assert "[runtime] health round" not in capsys.readouterr().out  # a fast round is not logged
