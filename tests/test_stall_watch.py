"""Stall diagnostics: stack dumps for stalled loops, named slow health rounds, lapsed permits."""
import subprocess
import sys
import textwrap
import threading

from common.stall_watch import TICKS_PER_S, StallWatch, cpu_report, thread_cpu
from tests.test_runtime_transaction import fixture, start


def test_healthy_loop_rearms_sparingly_and_stall_preserves_phase():
    clock, logs, dumps = [0.0], [], []
    watch = StallWatch("test", clock=lambda: clock[0], log=logs.append, cpu=None,
                       start_thread=False, dump=lambda: dumps.append(1) or "stacks")
    for _ in range(10):
        watch.tick("poll")
        clock[0] += .02
        watch._check()
    assert logs == [] and dumps == []
    watch.phase = "handle status"
    clock[0] += .4
    watch._check()
    assert dumps == [1]
    assert watch.tick() > .4
    assert logs[-1] == "[test] loop stalled 420 ms during handle status; thread stacks above"
    watch.close()


def test_dump_budget_and_suspend():
    clock, logs, dumps = [0.0], [], []
    watch = StallWatch("test", clock=lambda: clock[0], log=logs.append, cpu=None,
                       start_thread=False, max_dumps=2, dump=lambda: dumps.append(1) or "stacks")
    watch.tick()
    for _ in range(3):
        clock[0] += 1
        watch._check()
        watch.tick()
    assert len(dumps) == 2 and "[test] 2 stalls: no more stack dumps" in logs
    watch.suspend()
    clock[0] += 3
    assert watch.tick() is None
    watch.close()
    clock[0] += 3
    watch._check()
    assert len(dumps) == 2


def test_python_watchdog_dumps_stalled_loop_without_faulthandler_timer():
    script = textwrap.dedent("""
        import faulthandler, threading, time
        def forbidden(*args, **kwargs):
            raise AssertionError('unsafe timer armed')
        faulthandler.dump_traceback_later = forbidden
        faulthandler.cancel_dump_traceback_later = forbidden
        from common.stall_watch import StallWatch
        def busy():
            time.sleep(2)
        threading.Thread(target=busy, name="worker", daemon=True).start()
        watch = StallWatch("probe", threshold_s=.1, rearm_s=.02)
        watch.tick("poll")
        time.sleep(.3)
        watch.tick()
        watch.close()
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "GIL-safe Python watchdog" in result.stderr
    assert result.stderr.count("Thread 0x") >= 2 and "in busy" in result.stderr
    assert "[probe] loop stalled" in result.stderr and "thread stacks above" in result.stderr


def test_safe_dump_stress_with_python_thread_churn():
    script = textwrap.dedent("""
        import threading, time
        from common.stall_watch import StallWatch
        stop = threading.Event()
        def churn():
            while not stop.is_set():
                t = threading.Thread(target=lambda: sum(i*i for i in range(200)))
                t.start(); t.join()
        workers = [threading.Thread(target=churn) for _ in range(3)]
        for worker in workers: worker.start()
        dumps = []
        watch = StallWatch('stress', threshold_s=.02, rearm_s=.005,
                           max_dumps=100, cpu=None, log=dumps.append)
        try:
            for _ in range(30):
                watch.tick('stress')
                time.sleep(.04)
            assert any('Thread 0x' in line for line in dumps), dumps
        finally:
            watch.close(); stop.set()
            for worker in workers: worker.join(2)
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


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


def test_cpu_report_names_the_threads_that_ran_during_the_stall():
    tick = 1000 / TICKS_PER_S
    before = {1: ("python3", "S", 100), 2: ("nvv4l2decoder0", "S", 50)}
    after = {1: ("python3", "S", 100), 2: ("nvv4l2decoder0", "R", 50 + round(1200 / tick)), 3: ("new", "R", 2)}
    report = cpu_report(before, after, 1.254)
    assert report.startswith("cpu ") and "over 1254 ms" in report
    assert report.index("nvv4l2decoder0[2] 1200 ms R") < report.index("new[3]")
    assert "python3[1]" not in report  # used nothing
    assert cpu_report(before, before, .3).endswith(": none")
    mine = thread_cpu()
    assert threading.get_native_id() in mine and mine[threading.get_native_id()][2] >= 0


def test_a_stall_report_says_which_thread_was_busy():
    script = textwrap.dedent("""
        import threading, time
        from common.stall_watch import StallWatch
        stop = threading.Event()
        def spin():
            while not stop.is_set():
                sum(range(1000))
        worker = threading.Thread(target=spin, name="spinner", daemon=True)
        watch = StallWatch("probe", threshold_s=.2, rearm_s=.05, cpu_every_s=.01)
        # Sampling is asynchronous: establish its baseline before the timed
        # stall. Otherwise a slow first /proc scan plus stack formatting can
        # leave only one sample by tick(), which cannot describe a CPU delta.
        deadline = time.monotonic() + 5
        while watch._cpu_latest is None and time.monotonic() < deadline:
            time.sleep(.005)
        assert watch._cpu_latest is not None, 'diagnostic baseline missing'
        watch.tick("poll")
        worker.start()
        time.sleep(.6)  # the loop does not come round while another thread runs
        watch.tick()
        stop.set()
        watch.close()
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    line = next(line for line in result.stderr.splitlines() if "[probe] loop stalled" in line)
    assert "cpu " in line and ": spinner[" in line  # the busiest thread comes first


def test_cpu_sampling_never_blocks_the_service_owner_tick():
    owner=threading.get_ident()
    entered,release=threading.Event(),threading.Event()
    samples=[]
    def sample():
        assert threading.get_ident()!=owner,'/proc sampling ran on service owner'
        entered.set()
        assert release.wait(2),'CPU fixture did not release sampler'
        samples.append(1)
        return {1:('worker','S',len(samples))}
    watch=StallWatch('nonblocking-cpu',threshold_s=.1,rearm_s=.01,
        cpu=sample,cpu_every_s=.01,log=lambda _:None)
    try:
        watch.tick('poll')
        assert entered.wait(1)
        # The CPU collector remains deliberately blocked; RPC/permit work
        # must be able to turn over without waiting for it.
        for _ in range(20):watch.tick('status')
        assert samples==[]
    finally:
        release.set();watch.close()
