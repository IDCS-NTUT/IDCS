# Follow-up 2 measurement report — 2026-11-12

Status: no fix made.  The live-only 25 ms hold was **not reproduced** by the
single-source resident graph.  The measurements rule out the tested graph
properties; the remaining difference is the running resident's dual live
input/session path and must be instrumented in that process before assigning a
cause.

## Exact graph comparison

The normal replay is:

```
filesrc -> qtdemux -> queue(2) -> h264parse -> nvv4l2decoder -> identity(sync)
-> queue(2) -> nvstreammux(batch=1,live-source=false,timeout=16666)
-> nvinfer -> nvtracker(960x544) -> fakesink
```

The active resident SIM path is:

```
udpsrc -> rtpjitterbuffer(latency=50,drop-on-latency) -> rtp_packets queue
-> depay -> h264parse -> decoder(num-extra-surfaces=4) -> sim_queue(4,downstream)
-> input-selector(sync-streams,clock) -> nvvideoconvert(disable-passthrough)
-> nvstreammux(batch=1,live-source=true,timeout=16666) -> nvinfer -> nvtracker
```

Both instantiated muxes reported `batch-size=1`, `batched-push-timeout=16666`,
`sync-inputs=0`, `attach-sys-ts=1`, and `nvbuf-memory-type=4`.  Both tracker
instances reported 960x544, `tracking-id-reset-mode=1`, empty `sub-batches`,
`compute-hw=0`, and `user-meta-pool-size=32`.  Thus those tracker properties
are not a replay/resident difference in this release.

## Jetson measurements

All runs used the release-83 engine/tracker files, the recorded
`/tmp/roi-bench/nvdcf/swarm-bench-01/clip.mp4`, the Jetson project interpreter,
and monotonic nvinfer-src -> nvtracker-src probes.  First 30 frames were
discarded as warm-up.

| Configuration | n | p50 / p95 ms |
|---|---:|---:|
| File replay (baseline) | 870 | 5.41 / 7.36 |
| Only `live-source=true` | 870 | 5.19 / 7.15 |
| Resident selector/normalize/4-buffer SIM queue (paced file) | 870 | 4.86 / 6.51 |
| Same, plus production 30 ms SIM playout pacer | 870 | 5.17 / 7.20 |
| Exact loopback RTP receive head + resident SIM path + pacer | 870 | 4.66 / 6.59 |
| Same RTP path plus production nvinfer source callback | 347 | 6.24 / 7.81 |

The last run directly measured `pipeline._detector_probe`, including PyDS
object-to-V2 conversion and detection-cache writes: p50/p95 **0.38/0.50 ms**.
It cannot account for the live 25 ms gap.

The loopback RTP run needed `h264parse config-interval=-1` in its scratch-only
sender; without it the receiver saw no decodable frames.  That failed attempt
is not included in the table.

## What this establishes, and what it does not

The release-83 live trace has 4,081 frames with nvinfer-src -> nvtracker-src
p50/p95 **32.74/60.59 ms**.  Its nvinfer input cadence is 18.25 ms median and
tracker-output cadence 18.21 ms.  For adjacent traced frames, the prior
metadata callback exits 9.82 ms median before the next tracker output; the
next nvinfer source probe is 22.91 ms median *before* that prior exit.  This
does not support simple synchronous downstream metadata/OSD blockage as the
source of the fixed hold.

The tested properties and callbacks do not reproduce the hold.  The untested
live-only state is the resident's concurrent inactive camera branch and its
native source/session ownership (the isolated RTP graph has only the selected
SIM branch).  The next decisive measurement is to add frame-identity trace
marks around `input-selector` handoff and mux output in the installed resident
process, while recording which selector pad is active; then compare a bounded
SIM run with the inactive camera branch present versus absent.  No conclusion
about a fix is justified yet.

## Safety receipt

Before every replay, the PC operator-agent query returned `('standby', None)`
and Jetson `MemAvailable` was at least 1 GiB (3.4 GiB before setup).  Each
replay was bounded (45 s internal limit, one at a time) in the scratch release
under `/tmp/roi-bench/latency/release83`; no release, manifest, model store,
unit, service, serial, bridge, or motor state was changed.  After every run,
`idcs-perception` remained `ActiveState=active`, `NRestarts=0`; its journal had
no new entries and no CUDA/illegal-memory error was found.

## Code and verification

Added `tools/nvdcf_resident_latency_bench.py`, a scratch-only offline harness.
It prints the constructed descriptions/properties in its JSON evidence,
replays one variant at a time, uses bounded timeouts, and measures the same
pad boundary as the live trace.  Local verification: `py_compile` passed.

