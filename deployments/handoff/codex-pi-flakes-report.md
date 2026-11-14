# Pi stage flakes: clock and retirement contracts

2026-11-14; branch `codex/pi-flakes`; base `9725f0e4`
(`resident-20261026-90`). The worktree was clean before these changes.

Both changes are confined to tests. Production behaviour is unchanged.

## Controller tick

The old assertion bounded the maximum of 20 `perf_counter_ns` samples at
0.5 ms. That clock includes preemption and time another thread holds the GIL;
it cannot isolate work performed by the controller owner. Release 94's archived
Pi log records a 0.698879 ms maximum among otherwise roughly 0.08 ms samples.
That log alone cannot identify what caused the outlier.

The test now bounds **the owner's thread CPU time** at the same 0.5 ms. It
retains every I/O, validation and configuration-construction guard, all ready
swaps and held-cap cases, and the wall-clock median/maximum print. It also prints
CPU statistics. This qualifies the tick's work budget; it does not promise an
operating-system scheduling deadline.

Two negative controls run through the same measured tick on every invocation:
an injected validation call must trip the owner-path guard, and an injected
2 ms CPU loop must fail the CPU-budget assertion. Their expected failures are
asserted with `pytest.raises`; they are not included in normal timing samples.

## ROI retirement

`RoiRuntime.service` dispatches to the single native executor. It calls
`begin_frame`, which consumes release/cancel, withdraws selection authority in
`_cancel`, and closes resources in `_close_lock`. That closes the fake/native
backend, evicts cached pixels, closes buffered JSONL evidence, and writes
`report.json`. `expire_cache` can perform an additional empty cleanup.

There are no sleeps, joins, retries or backoffs in that cleanup path. Its
possible waits are executor dispatch, queue/sequence locks, scheduling/GIL/GC,
backend destruction, and synchronous filesystem operations. Executor shutdown
and the Gst queue stop occur later, in graph deactivation, after retirement is
acknowledged. The tests use a fake backend, so they do not measure VPI teardown.

The failing test forced `service()` through an extra fake streaming executor
and required the resulting future to complete in two wall-clock seconds. The
production timer instead schedules service asynchronously; `lifecycle()` waits
for its future, drains/isolates the graph, waits for the native retirement
event, and only then detaches and stops the owner. A two-second synchronous
service deadline is not that lifecycle's contract.

The repeated-window test now drives `wire.poll()` until that real asynchronous
lifecycle finishes. A 10 s whole-workflow watchdog catches lack of progress;
there is no per-service performance assertion. All five windows, 40 updates
per window, four logical gaps, seeded/unseeded variants, single native-thread
checks, generation checks and activation/deactivation counts remain. Additional
assertions require backend closure, empty logs/cache, stopped native executor,
and one completed evidence report per seeded window. A new Event-controlled
regression holds backend close unfinished and verifies that polling returns
while the graph and generation remain intact, then verifies complete retirement
after cleanup is released.

## Evidence

Pi tests ran only from `/tmp/flakes/{before,after}`, using
`/home/idcs/Desktop/project/bin/python3` (Python 3.13.5) and the handoff's
release-74 `test-deps` on `PYTHONPATH`. Host: `idcs-pi`, aarch64,
Linux `6.12.75+rpt-rpi-v8`. Normal observed load averages were approximately
2–3 on four cores, with the existing panel/display owners left running.
The PC used `/home/idcs/Desktop/project/venv/bin/python3`, Python 3.14.4,
pytest 9.1.1.

The runner checked `pgrep -f '[p]ytest'` before each invocation. Initial attempts
stopped without launching tests while the other job's release-95 Pi stage
was running. Runs were serial and individually bounded at 120 s. Controlled
load used two owned busy-loop processes, each self-bounded at 120 s and
terminated/joined after its own invocation. No unrelated process was stopped.

| Experiment | Before | After |
| --- | --- | --- |
| Pi full ROI module + tick, normal load, 5 invocations | 760 passes; ROI repeated-window cases 40/40; tick 5/5 | See 50-run qualification below |
| Pi stage-prefix modules through ROI + tick, two CPU helpers, 2 invocations | 796 passes; ROI cases 16/16; tick 2/2 | 798 passes (399 each); ROI cases 16/16, tick 2/2, new cleanup regressions 2/2 |
| Pi seeded first-gap case, two CPU helpers, first evidence close held 2.2 s, 3 invocations | 3/3 fail at the original retirement `result(timeout=2.)` | 3/3 pass, all five windows completed |
| PC focused modules after the fix | Original ROI module: 151 passed | 314 passed, 1 skipped |
| Pi normal-load tick, with all ROI variants and the new acknowledgement regression every fifth invocation | Archived release 94: one wall-clock failure | 50/50 tick invocations; 80/80 repeated-window cases; 10/10 cleanup-acknowledgement regressions (140 passes total) |

In the controlled before failure, `_close_lock` took 2.2007–2.2024 s wall time
but only 0.00068–0.00072 s thread CPU. After, the identical delay took about
2.201 s and the complete lifecycle passed. This reproduces a valid delayed
cleanup being mistaken for a failure, without changing production code.

Natural baseline repeats had **zero new ROI timeout reproductions in 56 cases**
(280 windows). A GC observer measured generation-2 pauses up to 0.216 s;
one 0.113 s service call spent 0.112 s in GC. Neither is evidence of the exact
historical two-second delay. Existing failure logs contain no worker stack or
I/O timings, so its particular scheduler/GC/storage cause cannot be recovered.
The demonstrated cause of the false failure is the unsupported wall-clock
deadline around synchronous cleanup; no production retirement defect was
demonstrated.

The 50-run normal-load qualification measured **1,000 ready swaps**. Maximum
thread CPU was **0.404241 ms**, below 0.5 ms; maximum diagnostic wall time was
0.438975 ms. Both injected forbidden-validation and excessive-CPU negative
controls were rejected on every invocation. The 80 ROI cases covered 400
complete windows and checked 200 seeded evidence reports.

Archived Pi failures for releases 71, 74, 75, 80 and 88 all name this same ROI
test (75 used `[True-1.5]`; the others `[True-0.1]`). PC directories labelled
`.failed-flaky-1` for releases 65/71/74/75/80 contain respectively
672/713/731/733/760 passes. Those PC directory labels do not establish PC flakes.

PC verification command:

```sh
PYTHONPATH=tests /home/idcs/Desktop/project/venv/bin/python3 -m pytest -q \
  tests/test_live_config.py tests/test_seamless_roi.py \
  tests/test_managed_visual_lock.py tests/test_visual_lock_retention.py
```

The first broad invocation lacked `PYTHONPATH=tests` and stopped at collection:
the unchanged retention module imports `test_visual_lock` as a top-level name.
The command above supplies that existing test dependency; no install or source
change was needed. The single skip is the existing Windows-only reader-sharing
test on Linux. The warning is GLib's existing deprecated signal API.

Inputs are the committed configuration plus each test's isolated temporary
overlay; no learned model or physical plant participates. ROI inputs are fake
pixels/backends and exact synthetic source identities, a logical clock starting
at 100 s, 0.1 s renewals and gaps 0.1/0.5/1.5/3 s. UUIDs are opaque identities,
not randomized behaviour. CPU measurements use the calling thread's CPU clock;
diagnostic latency uses `perf_counter_ns`; watchdogs use `monotonic`.

Test source fingerprints (SHA-256) used in the after scratch copy:

```text
f3018156340824b0fd11c257cac533ecbcc41e6600595ce67f46517050cba604  tests/test_live_config.py
d6f3f66798f52bec478baff15fd4fca9ae4ee4731bc4fb6fbfc6c5c2576fa748  tests/test_seamless_roi.py
```

Raw logs, probe/runner scripts, progress logs, the archived release-88 failure,
and the final test patch are retained under
`/home/idcs/Desktop/project/deployments/handoff/codex-pi-flakes-evidence-20261114/`.
The scratch sources and original per-invocation logs also remain in
`idcs-pi:/tmp/flakes/` (temporary storage). A copy of this report is provided in
the shared handoff directory as requested.

## Summary

The tick test measures owner CPU work while retaining its forbidden-work
guards. ROI testing follows the real asynchronous cleanup acknowledgement
instead of imposing a two-second synchronous service deadline. Production code,
services, units, releases and managed manifests are unchanged. No hardware,
serial, motor/HIL, SIM window, install, push or merge was performed.
