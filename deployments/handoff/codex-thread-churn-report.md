# Native thread churn measurement — 2026-11-13

Status: measurement only; no service, release, configuration, model, serial,
bridge, motor, or HIL state was changed.  The installed release remains 85;
`idcs-perception` was active with `NRestarts=1` before and after every bench,
and `/var/crash` remained empty.

## Result

The persistent ~75 TIDs/s is **not reproduced by decode, inference, NvDCF,
OSD, or the return encoder** in isolated offline replays.  The largest
scratch-only increase is when the resident RTP receiver/selector/live-mux path
is added.  That path is a useful reproducer for transient creation, but its
per-100-ms median is zero and it does not establish the live persistent rate.

| Offline configuration (15 s, one process at a time) | TID-growth average /s | Peak live threads | 100 ms median /s |
|---|---:|---:|---:|
| File decode only | 1.07 | 19 | 0 |
| + nvinfer | 3.94 | 26 | 0 |
| + NvDCF | 7.41 | 36 | 0 |
| + RGBA/nvdsosd | 7.15 | 37 | 0 |
| + return H.264 encoder | 7.61 | 41 | 0 |
| + loopback RTP receive, selector, live-source mux, NvDCF, OSD, encoder | 45.89 | 45 | 0 |

The RTP case is variable across clean repeats (10.32 and 32.86 TIDs/s;
preload-instrumented run 2.95 TIDs/s).  Thus the full-window average is mostly
startup/bursty creation, not evidence of a stable 68--77/s creator.  The
bench uses only a recorded MP4 sender to `127.0.0.1:29100` and never contacts
the resident endpoints.

## Creator evidence and live comparison

An uninstalled `/tmp/roi-bench/churn/libpthread_create_trace.so` was built and
preloaded only into the bench.  Its 26 `pthread_create` records name normal
initialization callers: OpenBLAS `blas_thread_init` (5), `libcuda.so.1`,
`libnvbufsurftransform.so`, `libnvdsgst_tracker.so`, `libnvdsgst_infer.so`,
`libnvmmlite_video.so`, and GLib `g_thread_new`.  It did **not** observe a
matching sustained stream of `pthread_create` calls.  The rapidly changing
TIDs therefore bypass that interposable API (or the tracer materially alters
the timing); it cannot supply a defensible symbol-level call site.

Read-only `/proc/1648050/task` sampling of the live process in confirmed
Standby found 71 live threads and newest TID growth 389 in 5.065 s
(76.8/s; the earlier six-sample set was 72.8/s).  The changing threads have
the inherited `python3` comm and are futex waiters.  The live process maps
`libgstnvarguscamerasrc.so`, `libnvargus_socketclient.so`, and camera libraries;
its surviving task names include `camera:src`, `camera_queue:sr`,
`argus_thread` (three), and `EglStrmComm*`.  This is live-only evidence that
the inactive Argus/camera branch is the remaining likely component, rather
than NvDCF/OSD/return encoding.

## Boundary reached

An Argus-source offline variant was not run: the installed perception process
owns Argus, and the task forbids contending with that live camera owner.  The
rules also forbid ptrace/py-spy/gdb attachment to the live process.  Therefore
the component is narrowed to the live-only Argus/native camera-session branch,
but a native library-and-symbol call site is **not proven**.  A precise call
site requires a future approved offline camera-free Argus reproduction or
approved live tracing; no fix is implied by this report.
