# Source-to-inference-input age proposal (Addendum H)

Addendum I authorizes a provisional installed trial of the paired knobs after
the scoped native teardown diagnostic. Release120 remains its rollback target;
this candidate is not a baseline until the required stability gates pass. The new settings default to the existing4-buffer raw queue
and30ms pacing, and are restart-only. RTP jitter remains50ms; packet queue limits,
socket reserve, headers, model, source FPS and resolution remain unchanged.

## Measurements and scope

A CPU GStreamer1.28.2 jitter fixture with ordered60Hz RTP measured~.18ms steady
hold at latency50ms, not50ms. Latency20ms offered no steady improvement and dropped
one packet reordered40ms;50ms retained it. This is component behavior, not a new
measurement of the Jetson runtime. Do not reduce the jitter setting blindly.

Historical instrumented117 Swarm native pre-mux joins measured median25.4ms last
jitter-output packet->parsed AU,18.1ms parse->decoder output,43.0ms decoded queue,
6.4ms queue-source->selector and8.4ms selector->normalizer. These are same-source
pre-mux PTS joins; rewritten mux PTS is never repaired by FIFO. They locate
buffering/backpressure but do not isolate pure decoder or GPU-kernel execution.

A CPU60Hz tagged-buffer source with a20ms consumer and the production pacer:

|Raw queue|Pacer|Median source-to-output|Output Hz|
|---|---|---|---|
|4|30ms|79.1ms|47.4|
|1|30ms|50.6ms|20.0|
|4|0ms|78.7ms|49.2|
|1|0ms|28.6ms|49.0|

Every retained buffer kept exact identity/PTS and order. Queue1 alone is a bad
proposal: it exposes pacing sleeps and sacrifices throughput. The paired1/0 trial
is the experimental overlay, never a default or an automatic deployment choice.
No model/FPS/resolution change is used to obtain the component improvement.

With transport held identical, raising synthetic consumer work10->20ms changes
median component age40.5->79.2ms and throughput59.3->47.3Hz. This demonstrates
backpressure amplification. It does not assign38.7ms of the real r80->r120 change
to the detector: matched old/new detector+NvDCF replay is still required.

## Candidate and future gates

The experimental config configs/experiments/resident_sim_age_trial.yaml selects
queue1 and pacing0. The user-approved Addendum I candidate now selects the same
pair in configs/resident/perception.yaml for its provisional installation. The constructor/runtime/CLI keep defaults4/30, validate bounds, and
refuse nonresident overrides. The raw queue remains leaky downstream, packet
queues remain ordered nonleaky, and no identity/PTS is rewritten. The existing
GPU/ROI guards, source barriers and publication ownership are unchanged.

Before any later approved installation, qualify20first starts,30mixed source
cycles, exact frame/session identity, NvDCF/ROI behavior, return cadence and gaps
on PC/Pi, and the clean30min soak. In particular, the old pacer was introduced to
prevent return-frame gaps: the CPU fixture cannot prove that removing it preserves
return quality. If it fails those gates, retain4/30 and move presentation pacing
behind control publication with an explicit source-PTS rate-gating design; do not
rewrite media PTS or relax freshness/rate limits.

## Reproduce offline

Use an isolated CPU process, not another live GPU/video owner:

    python3 tools/bench_rtp_jitter_hold.py --output /tmp/jitter.json
    python3 tools/bench_sim_input_queue.py --output /tmp/queue.json
    python3 tools/bench_sim_input_queue.py --compare-workload --output /tmp/work.json
    python3 tools/source_infer_trace_analyze.py --handoff-root HANDOFF --release 117 --scene swarm --output /tmp/upstream.json

Outputs reject existing paths to preserve evidence. Local CPU results do not establish wire
latency, actual NVENC/NVDEC latency or an exact live detector-work contribution.

## Local validation

104 focused tests passed (runtime/config/ingest, target selection, native source
switch, RTP and frame/split trace contracts). Both CPU fixtures were rerun, and
the historical native analyzer was rerun on117 Swarm/Fast and118 Swarm. This is
proposal validation, not a clean release gate or live acceptance. Installed120
was not changed; fresh live windows and matched detector replay remain blocked
by session host-access restrictions.
