# Resident runtime implementation status

Current checkpoint (2026-10-23): candidate21/a000259 has been rolled back to
deploy-111 on all3 hosts with fresh, explicitly restored-unverified manifests.
Its eight source/processing transitions pass without restarts, but the full
mixed-source return window FAILS (PC29.90fps/max250ms; Pi29.01fps/max198ms).
Candidate19 had a cold Camera-to-SIM failure and a later software lease refusal;
neither recurs in this run, which is not endurance acceptance. Serial/real
permission remain inactive. Candidate20 moves native receiver task separation
ahead of packet callbacks, uses native PTS rate selection anchored at the first
image, and reconciles a renderer after partially applied failed transitions.
CPU experiments reproduce both packet-task backpressure and incorrect rate
selection on nonzero initial PTS. Native return selection now measures~30fps
in each phase, but residual receiver latency drops remain. Candidate21's
passive traces separate compressed input, decoder output and UI delivery.
Candidate22 now tests a measured lower-delay PC reference-display decoder
and records RTP drop-event details; installed qualification is still pending.
Candidates15/16 had previously been restored to deploy-111 with
fresh, explicitly restored-unverified owner receipts. Candidate15 had
all13 resident roles on one source,12 software processes, and passed bounded
Camera/SIM, Single/Swarm and YOLO/ROI transitions. Its complete post-trial owner
audit confirmed all12 identities unchanged with NRestarts0 and no drop-ins.
SIM observation-subscriber receipt54-57Hz versus Camera60Hz is not an inference
throughput measurement. Raw return acceptance FAILS: PC28.77fps/max256ms and
Pi27.84fps/max462ms over70s, without decoder rebuild or PTS regression in that
window. Candidate16's single-policy experiment also failed PC28.34fps/max267ms,
Pi27.14fps/max705ms; the policy change is reverted, not promoted as a fix.
Return pacing, sustained performance and endurance remain unqualified.
Source17's local pad traces locate upstream SIM gaps before inference; retained
renderer records also show missing/stale clock mappings withholding images.
Candidate18 measurably narrowed real-LAN clock exchange intervals, but did not
pass installed return-video gates. No timing/permission limit is relaxed. See
the latest dated journal entries for the separate measurements and limitations.
This is NOT physical/hardware acceptance or full migration completion.
Always query current manifests during subsequent maintenance/rollback; this
dated checkpoint is not a live status service. Checkpoint evidence is in the
journal; the complete
ownership/migration specification remains
[the migration plan](resident_runtime_migration_plan.md).

## Implemented and software-verified

The outbound-PC runtime protocol/channel/worker has passed bounded tests
(peer/process fences, cancellation, retries and actual clock timestamps).
Explicit resident Jetson/PC-agent entry points now compose these components;
installed resident units now use these entry points. Historical component
receipts below do not independently establish full feature parity.

The embedded transport subsequently passed real PC->Jetson LAN tests: five
software/shadow owner transactions in26-31ms with stable PIDs,20 actual clock
exchanges with4.81ms median interval width. No PC address/inbound PC listener
was needed. The private clock proxy preserves all actual timestamps and the
existing50ms exchange policy. This does not qualify clock drift, installed
console integration or the complete13-role topology.

- `common.runtime_state`: explicit desired selection and coordinator/source/
  processing/backend/profile fencing; unchanged V2 perception and CamState
  payloads inside strict envelopes. Simulated feedback cannot claim physical
  availability or gimbal-applied activity.
- `jetson.control.resident`: existing observation assembler, PID, separate
  estimator/feedforward, manual control, coasting and idle return, composed as
  a source-scoped session. Camera timing is sensor-local; PC source time needs
  a qualified clock mapping. Pose sample age is never replaced by receipt age.
- `jetson.motion`: shared legacy intent gate, stable first-order substitute,
  disabled backend and resident fake owner. Fake imports do not load serial or
  SMBus. There is no F6 speed floor or hardware plant/gain dependency.
- `jetson.runtime_coordinator` / `runtime_transaction`: bounded prepare,
  confirmed quiesce, exact commit receipts and failure inhibition. Bridge
  commit alone cannot execute: a <=100 ms coordinator lease is granted only
  after all required commits. Outgoing source owners participate in departure
  and standby. Old async perception work retains its admission epoch.
- `pc.resident_sim` / `sim_runtime`: one SimCamera/context and encoder across
  single/swarm/source/processing changes, no local plant or controller, exact
  runtime-token pose acceptance with bounded cross-clock sample age. Wire frame
  IDs continue independently of reset scene-local animation time. Missing pose
  holds output; no extrapolation or physical-to-fake fallback.
- `pc.video_writer`: extracted shared writer, preserving legacy imports via
  `pc.streamer`. Opt-in resident timestamps use pipeline running time, including
  inactive-source intervals; legacy frame-count timestamps remain unchanged.
- `tools.resident_recorder`: acknowledged, revisioned recording sessions while
  the subscriber/process stays resident, reusing the existing segment format.

New owner command/intent endpoints remain **private loopback interfaces**.
Read-only pose PUB export and PC media/header transport can explicitly use LAN
addresses; this never exposes a bridge command endpoint. No real backend is
selectable through these CLIs. Installed fake-only roles do not add real authority. `--check`
validates without starting hardware or GPU work.

## Evidence and limits

Earlier Windows regression: 208 tests plus three subtests passed, including
departure/identity/native-fence tests. Linux PC writer/legacy
streamer/identity/renderer tests: 53 passed (one GLib deprecation warning).
Private real-process controller/bridge tests preserve PIDs across profile/FF
changes and stop on missing permission. Deterministic camera-local replay:
600 ticks each for PID and FF, no injected-safety violations. Stable-model p95
raw error was 12.234 versus 7.007 mrad; configured camera profile also passed,
at 9.298 mrad. These are not physical tuning or detector-effectiveness claims.

PC native canary `resident-renderer-native-03.json`: GTX 1080 Ti OpenGL and
`nvh264enc`, 60/60 encoded frame identities, zero missing metadata, one encoder
and RTP session, deliberate idle interval retained, 45 distinct image hashes.
The initial OpenGL resource-loading interval is startup latency, not a source
idle interval and not evidence of warm switching latency.

Local evidence root: `C:/Users/Lab412/idcs-dev/seamless-roi-evidence-20261021`.
Remote PC/Jetson evidence: `~/Desktop/project/deployments/resident-*`.
Full dirty snapshot 03 SHA256:
`dbec9a5338fcceb09600b1d102b0d69e4a0bea140b44a450b7d9a2714f3b5cc4`.
Native trial directories are evidence only, never service source folders.

## Earlier native qualification history (see integrated canaries below)

`jetson.deepstream.source_switch` and `tools.verify_resident_ingest` are an
isolated camera/synthetic-NVMM tracker/encoder handover experiment. They are
initially **not wired into the production pipeline**. Synthetic object metadata removes
YOLO recognition as a confounder; this does not qualify PC RTP input identity.
The helper requires source progression, a streaming barrier, native stream
reset and exact admission-time epoch rejection. GPU resource completion must
also be proven before this can become operational.

User authorized bounded camera-only maintenance. The scoped guard preserves
the previously active software-unit list and restores it after every child.
Physical controller/bridge/serial/HIL units are read-only preflight checks and
remain inactive. Initial native experiments failed: a timeout, then a video
memory fault (SMMU/NVENC errors and Argus daemon recovery). Subsequent versions
normalize a common NVMM surface pool and fail closed if exact GPU completion
cannot be demonstrated. Failed evidence is retained, not relabelled as pass.

Native trial 05 (snapshot 03 plus delta 07) proved the exact mux-to-encoder
completion mapping and completed camera -> synthetic commits, but again lost
the Argus session and ended in a native SIGSEGV. Thus normalizing buffers and
draining outstanding images are **not sufficient**. This is the blocking
qualification gate for operational ingest consolidation, not a controller or
YOLO-recall failure. The user requested continued diagnosis/fixing on 2026-10-22;
isolate the branch/sticky-event/allocation-lifetime interaction in a minimal
fixture and continue bounded camera-only tests. In particular,
do not treat a successful reset API return as proof of source-switch safety.

All five guarded tests restored the previously active units. Final read-only
check: camera PID 250777, ~59.66 pipeline fps / ~29.79 return fps, ROI worker
error null; physical controller/bridge/serial/HIL inactive. Argus restarted
twice during the failed native tests; that operational disturbance is recorded,
not hidden by the later healthy camera state. No canary owner remains running.

### 2026-10-22 diagnosis and repaired component boundary

Checkpoint `156402d` preserves the above failed attempts. Sequential isolation
then reproduced Argus loss with **no tracker, reset or injected metadata**.
GStreamer's input-selector sends upstream RECONFIGURE to both pads on active
input changes ([installed-version source](https://raw.githubusercontent.com/GStreamer/gstreamer/1.24.2/subprojects/gstreamer/plugins/elements/gstinputselector.c)).
For explicitly fixed capture sources, the handover now permits initial
negotiation but suppresses subsequent RECONFIGURE after their first buffer;
other events, including flush, are unchanged. This prevents selector changes
from recreating the already-running Argus capture session.

The NvDCF fixture also needed complete detector bbox metadata and bInferDone.
The tracker can retain its last asynchronous output until reset/new input;
an empty encoder queue is not a valid reset prerequisite. Handover instead
waits for admitted inputs to reach the mux, uses the serialized native tracker
reset acknowledgement, and preserves old admission tokens on downstream
buffers. Exact completion accounting remains checked; a reset receipt alone
is still insufficient. Native dispatch and session application do not hold
the Python GIL/session lock while waiting for old output callbacks.

All five isolated cases passed (synthetic transport, tracker-only images,
full synthetic, Argus transport, full Argus); four selections each. A follow-up
20-selection Argus/NvDCF/encoder run passed with 494 encoded frames, zero
unmatched completion keys, no old class crossing a reset, and 19 suppressed
post-start capture renegotiations. Transition acknowledgement took 0.44-8.98 ms;
this is not end-to-end video latency or operational menu-switch latency.
Artifacts: `resident-isolation-20261022-04/`,
`resident-soak-20261022-01.json` and corresponding guard receipts under the
Jetson deployments root. Argus NRestarts stayed at 3 across this soak. The
previous software services were restored, physical units stayed inactive.

This fixes the isolated native camera/synthetic failure. It does not qualify
PC RTP source identity, production YOLO/ROI reset, or the full resident topology.

## Remaining acceptance and migration work

1. Fix and remeasure the installed steady-SIM decoded-return gap/rate failure.
   Extend bounded source/processing checks to sustained performance, actual
   panel/display/recording parity and controlled native acquisition acceptance.
2. Qualify regular resident 13-to-13 updates and scoped native-test guards. The
   sealed 26-to-13 transaction and deploy-111 restoration have been exercised
   repeatedly. In-place 13-to-13 update/rollback is implemented (2026-10-25,
   tests/test_resident_update_in_place.py); its first live use is pending.
3. Reconcile remaining operational documentation against actual resident units.
   Historical evidence below records earlier opt-in/uninstalled stages and must
   not override current manifests or the current launch guide.
4. Real backend composition/coordinate alignment and physical validation remain
   deferred and unauthorized. Installed fake-only owners do not qualify them.

Legacy sources/templates and deploy-111 rollback evidence are preserved. Current
resident software has been installed and restored, but video acceptance is incomplete. Read-only
manifest/actual-owner checks decide current state during maintenance. No GitHub
push or physical acceptance is implied by any checkpoint below.

### Resident production-graph canaries (2026-10-22)

The opt-in `--resident-sources` path now builds camera + decoded PC RTP inputs
ahead of the existing inference/tracker/ROI/OSD/return graph. Private owner RPC
uses prepared/committed runtime tokens; a separate private publication carries
RuntimePerception envelopes. The original V2 payload and actual sensor/PC time
are preserved. Public operator/service behavior is unchanged unless explicitly
launched with the new flags.

ROI source retirement now runs on the existing worker: queued images, native
lock/cache, old commands, completed outputs and return identity maps retire;
borrower/context and video graph remain resident. The asynchronous selector
keeps its loaded model but clears source histories and old job epochs; operator
source is no longer hardcoded to Camera. Profile-only changes fence publication
without resetting target history. Permanent resident probes no longer inherit
temporary-window generation expiry. Mux accounting runs before the ROI bypass
probe can consume its buffer. Renderer commit precedes incoming-source checks;
all owner commits still precede a motion permission lease.

Camera canary05 passed YOLO/ROI/YOLO/ROI/YOLO in one PID: 648 sensor-identified V2
publications, 323 encoded return frames, 41-44 received frames per short phase.
Warm acknowledgements were 1.39-2.96 ms; first matching publication followed in
18.8-55.3 ms. Initial model/graph startup had 533 ms to first publication and
up to 560 ms source age; it is not warm-switch latency and the controller's
separate observation-age gate must reject such stale startup frames.

Cross-host canary07 passed Camera/YOLO -> PC RTP/YOLO -> PC RTP/ROI -> Camera/ROI
-> Camera/YOLO with the same perception PID. Warm acknowledgements:1.37-7.21ms;
first matching publications:32.3-56.4ms, 41-45 received frames per phase.
Measured short post-first-frame receive rates were60.2-66.9Hz (startup catch-up
can exceed nominal60; not a sustained performance qualification). PC encoded
deterministic texture with its installed nvh264enc and original PC monotonic
timestamps; no cross-host source-age calculation was made without calibration.
This proves exact RTP identity/source handover, not OpenGL scene fidelity,
actual ROI lock effectiveness or closed-loop motion. Return output was30fps.

Artifacts are `resident-production-canary-20261022-{05,07}/` and corresponding
guard directories on Jetson, `resident-uplink-20261022-02.json`/guard on PC.
Earlier failures are retained: camera startup raced the first request (01),
temporary-window probe expiry (02), mux/bypass probe ordering (03), cold startup
included in warm sampling (04), and absent CPU x264 fixture dependency (06).
The latter was replaced with the already-installed normal PC encoder; no
package, driver or operational config was changed. Guards restored prior
software units after every run. Argus restart count remained3; physical units
were never started. Windows regression366 passed/1 skipped; Linux normal
writer/legacy streamer checks25 passed (GLib deprecation warning).

Actual textured native ROI qualification then exposed a seed-admission race:
the return encoder could identify an image while the worker still held earlier
queued images. The worker now waits for that exact frame before consuming the
seed, with the existing0.5s expiry; no fuzzy lookup/reseed is used. Test09 passed
41 selected observations but showed275ms median worker backlog. Steady tracking
now samples known queued images within half the unchanged native gap budget;
exact seed/cache admission remains unthinned, and real gaps/identity faults
remain visible. Test10 passed all five source/processing phases and41 textured
observations with worker lag26.7ms median/34.7ms p95 (cold maximum113ms), versus
274.8/285.0ms before. Three NVMM clone/EGL pixel comparisons had zero difference.
These short controlled runs do not qualify arbitrary target appearance,
occlusion, sustained operation or closed-loop motion. See journal snapshots and
`resident-production-canary-20261022-{08,09,10}` for retained results/failures.

### Outbound transport and console adapter checkpoint

PC-initiated runtime polling now carries bounded renderer-owner commands and
actual four-timestamp clock probes without configuring the PC address on
Jetson. A separate private proxy prevents clock polling from blocking its own
transport responder. Actual LAN tests passed five transitions (26-31ms) and
20 clock probes (median interval width4.81ms); no drift bound is inferred.

The opt-in resident operator adapter reuses existing console target-selection
logic and Jetson V2 catalogs. A dedicated transition actor exposes requested
versus applied state without systemctl, keeps simulator gains independent of
camera tuning, and maintains the coordinator lease between transitions.
Windows regression488 passed/1 skipped; Linux CPU-only adapter/ROI/transport
regression71 passed at that checkpoint. Full display/config parity and managed
migration remain incomplete; processing/startup/ancillary integration is below.
Deployed behavior is unchanged; these modules are not a qualified13-role stack.

Resident console processing requests now use an embedded private relay and
the same coordinator transaction as source changes. Native mode revision CAS
is separate from runtime tracking revision. The resident graph refuses direct
local mode switching when no coordinator is connected; no second authority is
created. Actual native camera console canary02 passed five YOLO/ROI phases in
one PID, with12.1-22.9ms warm console completion and23-25 qualified frames per
phase. This qualifies idle processing handover, not ROI lock/motion or full
console parity. Startup requires actual return-video progression; canary01's
earlier input-only readiness/idle-barrier failure is retained in the journal.

### Explicit startup candidate

`python -m jetson.resident_operator` starts the coordinator and embedded
PC/mode/clock relays, inhibited in Standby. `python -m pc.mode_agent --resident`
retains shared-config participation while replacing old unit-mode actions with
outbound runtime polling. Managed config restarts are explicitly refused until
the versioned unit migration exists; they cannot restart legacy source owners.
Camera/SIM selection remains a console request, not startup motor authority.

`deepstream.input_mode: resident` opts the existing native launcher into both
camera/RTP inputs. It requires `deepstream.resident.{owner_bind,snapshot_bind,
mode_connect}` private distinct endpoints, NvDCF, seamless ROI and verified
headers. Portable nvinfer asset resolution is unchanged. No base/deployed
configuration was switched to this mode.

Controller/bridge owner IPC remains loopback-only. Explicit bridge `--pose-export`
is read-only PUB telemetry, and PC `sim_runtime --pose/--headers/--host` may use
LAN destinations. Qualified actual pose sample times/mapping are still required;
the renderer never advances another plant on link loss. Current-token bridge
activity supplies SIM lamp evidence, never physical availability.

Windows regression502 passed/1 skipped, plus197 config/startup checks. Linux
four-process canary passed actual config/outbound handshake, disabled/shadow
Standby commit and clean retirement of all children, using fresh private ports
and isolated config state. This does not qualify video, motion, display feature
parity or an installed13-role service topology.

### Recording and score integration

Recovery amendment (2026-10-22): recorder query/command acknowledgement is now
separate from writer health. A retained disk fault remains visible as
`healthy=false`/`error`, but cannot hide the actual revision and stopped state
or prevent an explicit new session after storage recovery. Console host receipts
retain that fault even for a confirmed stop; partial/missing receipts still
remain unknown. Failed session creation preserves the error without advancing
the revision. Twelve deterministic recorder/auxiliary tests passed; no storage
fault was injected into a deployed recorder or recording artifact.

Resident console recording queries/toggles both persistent recorder owners;
partial or missing receipts stay explicit rather than claiming atomic success.
Swarm reset requires the current software scene/session and uses the renderer's
idempotent frame-thread score API. Exact target catalogs remain available while
these commands are pending. An independent outbound connection/executor inside
the same PC/operator-agent roles prevents ancillary disk/owner work from blocking
renderer, clock probes or the coordinator's100ms permission lease. Mixed lanes
are rejected by both server and worker contracts.

Expanded Windows checks508 passed/1 skipped; Linux targeted checks20 passed.
Six-process isolated startup canary03 confirmed real console recording on/off
through both recorder processes without changing the Standby epoch, then cleanly
retired every child. This does not qualify video recording/retention throughput,
physical control or managed deployment. Pi partial recording now offers explicit
Start/Stop/status instead of guessing off; unconfirmed replies hold the last
return-tap state. Console/workflow checks201 passed/1 skipped; focused checks7
passed. This candidate UI change has not been deployed to Pi.

Resident Swarm scoring now consumes exact current-token RuntimePerception via
an optional read-only publication export (`deepstream.resident.snapshot_export`
and PC `sim_runtime --feedback`). Frozen render-time projections/aim geometry
prevent assessing an old visual box at a newer camera pose. Scoring requires
fresh clock-qualified applied activity; no target, stale activity, duplicate/
unknown/retired frames or large feedback gaps cannot accumulate dwell. Score
reset retires old scoring samples. Truth stays inside scoring, never control.
Windows expanded checks512 passed/1 skipped; Linux scoring/camera/transport
checks57 passed plus3 subtests. Live Swarm effectiveness and the full distributed
video/pose loop still need acceptance; these tests do not qualify either.

### Originating PC frame epoch

Capture-time runtime tags now survive asynchronous encoding and join the exact
RTP key/decoded PTS. A resident SIM image with an old/missing token is dropped
before mux/inference/tracker/ROI, not merely withheld from final publication.
The resident header socket runs on a dedicated bounded I/O owner; metadata
reuses the already-admitted header. Legacy nonresident paths are unchanged.

Guarded cross-host tagged canary01 passed all five source/processing phases in
one perception PID,41-43 qualified frames/phase and37 textured ROI observations
(max x-error0.491px on the controlled patch), steady native59.722fps. First
matching publication followed commit in17.1-58.3ms. Windows checks516 passed/
1 skipped. This closes a content-epoch admission gap that earlier timestamp-only
canaries did not exercise; it is not distributed pose-loop or endurance proof.

### Clock lane and PC identity

Resident agents now use separate renderer, clock and ancillary connections
inside their existing processes. All three share a PC process-session nonce;
clock/ancillary requests are refused if that namespace differs from the renderer.
Participant health retains the remote process namespace as well as numeric PID.
The committed source cannot silently borrow a restarted/different PC's clock.
No renderer or recorder task can occupy the clock exchange's single-flight slot.

Windows checks518 passed/1 skipped, including held-renderer clock exchanges and
foreign-session refusal. Linux six-process startup/recording canary04 and real
LAN canary03 passed;20 actual clock probes had5.21ms median interval width.
This is not drift qualification or an asserted improvement over the earlier
4.81ms short sample. Full distributed video/pose and sustained budgets remain.

### Distributed software video/pose loop (2026-10-22 continuation)

The bounded texture -> native ROI -> resident Jetson controller -> simulated
bridge -> clock-qualified LAN pose -> PC resident renderer loop has now passed.
There is one Jetson plant, no PC PID/integrator, one exact-frame initial seed,
and no truth detection/range/estimator input. Synthetic panel state is confined
to the isolated software-only loopback endpoint and both owners prove
`real_capable=false`. This does not qualify a real panel, OpenGL perception
fidelity, physical tracking or the complete resident deployment.

The test exposed/fixed a real receiver timing gap: a fresh pose was rejected
when the offset interval straddled its PC receipt time. The receiver now
intersects the event's upper bound with its **original actual message receipt**.
Its oldest endpoint, drift expansion and100/150ms pose/mapping age limits are
unchanged. Duplicate packets cannot refresh the causal bound, definitely future
samples remain rejected, and display-time calls age the stored sample normally.
No midpoint offset, extrapolation, added wait or receipt-time retimestamping.

Canary05 passed under GDB (253 tracking ticks,11.505mrad steady p95 image error).
After moving the fixture's CPU peer creation before GPU initialization,
ordinary runs06/07 passed (247/242 tracking ticks,11.504/11.507mrad p95).
Run07 confirms29 zero intents after its private automatic gate turned OFF and
30.021fps from the warm encoded-return counter. This is **not decoded display
cadence** or optical latency. The complete controller/bridge/renderer/perception
PID set survives return to Camera/shadow. Run05 PC pose age upper bound p95 was
7.255ms/max10.736ms; no network-delay midpoint or zero-offset assumption.

Retained failures:01 startup timeout/forced retirement;02/03 fixture seed wire/
frame-origin errors and original pose rejection;04 native SIGSEGV. Debugger05
did not reproduce the crash. CPU peer fork/exec was then removed from the live
CUDA/GStreamer process;06/07 are short successful repeats, **not proof of that
crash's root cause or endurance acceptance**. Do not discard this open native
lifetime qualification concern when authoring deployment or acceptance claims.

Windows expanded checks529 passed/1 skipped in49.43s before the final fixture
startup-order/panel-window test additions; final focused geometry/pose/scoring
checks20 passed in1.56s. All guards restored only previously active software;
Argus restart count remained3 and physical units stayed inactive. Evidence:
PC/Jetson deployments `resident-pose-{pc,jetson}-20261022-01` through07,
including guards, raw failures, native reports and per-tick traces. Local evidence
archives are `resident-pose-{pc,jetson}-evidence-20261022-01.tar.gz`.
Snapshot32 SHA256 `9ded9d115fab0538b0964fa61b63cf7fd666a3e9ce0c505c85b0f38fa3a7fa07`.
No source/recording/rollback deletion, installed unit/config change, deployment
or GitHub push. Full13-role consolidation and decoded-video/endurance gates
remain pending; neither is implied by this software control-loop proof.

### Resident control telemetry and panel ingress

`RuntimeControlTelemetry` is a strict read-only envelope with the applied token,
unchanged atomic observation/intent, separate PID/FF diagnostics, clock reason
and optional recorded engagement/refusal. Cross-tick/rate-mixed records are
rejected. Per-source sessions reset the engagement monitor; a held fire button
does not emit repeated events. There is still no effector. The configuration
digest describes the actual bundle, separately from the token's control profile.

Optional `--telemetry-bind` and `--record-bind` publish nonblocking read-only
copies. Command/intent endpoints remain private. `--panel` can explicitly bind
the trusted LAN for the real Pi PUSH source; default/test ingress stays private,
and neither path manufactures panel permission. No live Pi endpoint is moved
or qualified by adding the CLI. Existing PC/Pi parsers still need the resident
display adapter; new wire support is not a claim of complete UI integration.

An explicitly configured source-clock poller's fault/unavailability now forbids
falling through to a cached bridge pose mapping. A deliberate configuration
without that poller may still consume the bridge's qualified mapping; neither
case invents an offset. Camera timing remains sensor-local.

Windows expanded regression540 passed/1 skipped in44.45s; focused21 passed in
14.70s includes real private controller/bridge processes and both publications
across a profile change, without replacing PIDs. Linux checks32 passed in15.92s;
six-process startup/recording canary05 passed, then retired all children.
Evidence PC deployments/resident-startup-canary-20261022-05, scratch
`/tmp/idcs-startup-5tjtwgl_`; source33 overlay SHA256
`bf40ebdb8d4bb4618bc76bc52ac256c2c23b5712a27aac22f19d15a850a3befa`.
No GPU/native repeat, physical I/O, deployed service/config mutation or push.

### Explicit software recovery and optional PC departure

Monitor-detected owner replacement remains fail-closed. A deliberate new
transition can rebind replacement software peers only after querying both
local owners, proving `real_capable=false`, and matching confirmed stop
receipts to the queried identities/tokens. It then allocates a fresh epoch
and repeats all prepare/commit receipts. Unknown real capability gets reads
only; it cannot infer stop/abort authority to an unqualified replacement.

Camera no longer monitors a confirmed-departed PC renderer as a required
participant. If an outgoing software SIM PC is unavailable, disabled/shadow
Camera or Standby may explicitly quarantine it after local fake stop proof.
The missing PC ACK is not fabricated: status retains the unconfirmed request
and reason; incoming SIM still requires its renderer and clears only that
specific late preparation before a fresh full transaction. Real/active
handover cannot use the quarantine exception.

Windows focused integration46 passed in15.36s (before the final seven guard
cases); Linux transition/menu/coordinator checks36 passed in4.00s including
those cases. Actual controller/bridge process replacement canaries passed on
Windows and Linux, two deliberate restarts each, with monitor inhibition,
confirmed fake stops and explicit fresh-epoch recovery. They use empty
perception and no panel publisher/video/GPU/device/service changes; not
native video or hardware recovery qualification. Linux evidence:
`deployments/resident-recovery-20261022-02`; source34 SHA256
`d7e0bb62db3ff46d6ffdb7740dc836b7897b536246498a8a9660ac1ca8ffaece`.

### Resident display adapters and scene counters

PC UI and Pi display now have explicit `--resident` candidates. The common
read-only adapter adopts only coordinator **applied** selection/token/revision,
not arbitrary telemetry or requested state. Every pose, atomic diagnostic and
perception input must match the complete token. Epoch changes clear all cached
values; Pi target/error/engagement rows retire without resetting physical panel
state. Older status and retired coordinator sessions cannot restore old data.
Duplicates or frozen producer times cannot renew freshness. Ages include
producer-local sample lag plus receiver residence, never subtraction between
PC/Jetson/Pi clocks; transit remains unknown and this is not an exact frame join.

PC uses a bounded nonblocking **status-only** reader (`--resident-agent`);
Pi reuses its existing command/status client. Resident subscriptions accept only
the strict envelopes, with no legacy fallback. PC `--camstate-sub`,
`--diagnostics-sub`, `--perception-sub`; Pi `--resident-{pose,diagnostics,perception}-sub`
select candidate read-only endpoints without changing installed configuration.
Both renderers use the applied YOLO/ROI indication even before a new box exists.
Simulated pose may draw tapes without claiming physical availability. Jetson
continues to own boxes, ranks and target facts; receivers add no second box.

`RuntimeSceneTelemetry` contains only actual rendered-frame identity, token,
scene and optional Swarm counters, not truth targets/pose/control. Renderer
`--scene-bind`, PC UI `--resident-scene-sub` and HUD relay `--resident-scene`
provide a read-only score path; relay remains outbound to the Pi. It accumulates
actual same-PC age without comparing Pi clocks. Frozen relay messages cannot
refresh a score, and epoch changes reject old counters. Single error still
comes from actual controller diagnostics, not scene truth.

Windows expanded576 passed/4 skipped in47.42s. Linux display/menu/telemetry
checks112 passed/5 skipped in5.04s; skips cover unavailable optional hardware/
video dependencies, not passing hardware tests. Initial PC run failed on the
missing GstVideo typelib while merely importing Pi menus; video import is now
deferred to real display startup, which still requires its native dependencies.
Headless PC OpenCV and Pi Cairo HUD inventories match, and saved images were
visually inspected. PC component p95 costs over120 one-target samples:
adapter+view1.059ms, OpenCV4.004ms, Cairo1.442ms (not Pi-device, decoded/video,
dense-scene or transport acceptance). Evidence deployments/
`resident-display-cost-20261022-02`, source35/36/38 overlays; failed cost01
retained (fixture selection/frame IDs corrected before successful02).
Installed deploy-111 remains unchanged; no real panel/video canary or physical
activation is implied. Managed topology/config and remaining parity work continue.

### Versioned13-role candidate and configuration ownership

Added separate `deploy/resident-systemd` candidates: Jetson6, PC5, Pi2, with
software-only host targets. Serial is excluded from target dependencies and
requires a separate authorization-file condition, which this work never creates.
The fake controller/bridge candidates cannot select real hardware. They retain
physical-named units and must not be activated without explicit permission.
Legacy26 templates and installed manifests remain unchanged. The offline
`tools.resident_topology` covers all26 mappings (old PC controllers/panel move
to Jetson controller, not renderer), rejects unknown installed fragments,
retains full rollback inventory and emits fresh plan/render artifacts. It has
no installation, service action, data deletion or activation path.

Configuration registry selection is explicit; resident agents identify their
actual consumers, not old `jetson.operator_agent` stacks. Single/Swarm branches
are independently validated/fingerprinted. Shared-key ownership follows that
topology; mixed peers and silent reuse of legacy shared-state files are refused.
Reviewed backup/reconciliation remains a real cutover requirement. Existing
durable overlay polling also supports Windows tests without Unix-domain ZMQ.
Resident software owners now read startup overlays and emit actual receipts;
unsupported live changes stay restart-pending. Full cold-config/runtime profile
reconstruction/restart coordination is not yet qualified.

Console perception now consumes the strict current `RuntimePerception` envelope
and rejects old tracking/backend epochs even with an unchanged source session.
The candidate reuses normal panel ingress; no synthetic permission is published.

Windows expanded808 passed/4 skipped in231.69s before the final shared-topology
guard; final topology/startup/shared checks87 passed in115.75s. Linux PC final
87 passed in86.84s, Jetson37 passed in7.21s. Six-process isolated startup06/07
passed;07 exercises the new resident shared-key handshake, Standby and recording
on/off with private ports. All children retired. Offline PC/Jetson systemd unit
verification passed; warnings were pre-existing host units, not candidate units.
Pi device/Wayland/GPIO, decoded video/endurance, real adapter/serial fences,
dynamic return registration, full cold-config and managed install/retirement/
rollback acceptance remain open. Do not use the old installer to infer them.
Evidence: deployments/resident-startup-canary-20261022-07 (scratch
`/tmp/idcs-startup-9tr0uneu`), resident-{pc,jetson}-plan-20261022-01.json and
resident-{pc,jetson}-units-20261022-01. Source40 SHA256
`037e6ec0a90b059b8a4a32c3f9f12bea32213ced5a21269cb56e8b6ca0e192ce`.
No installed unit/config change, physical activation, deployment or push.

### PC return registration without fixed PC identity

Resident PC agent `--return-register` advertises its OS-selected outbound LAN
address and configured RTP/SR ports. It refreshes route selection on reconnect,
not from `net.pc_bind_ip`. The Jetson validates the address against actual ZMQ
TCP peer metadata; arbitrary recipients, multicast/unspecified addresses,
foreign lanes and retired PC sessions are refused. The PC viewer's resident
receiver listens on current interfaces rather than an obsolete fixed bind IP.

An embedded operator actor renews a500ms, same-Jetson-clock data-only lease on
the private perception RPC. Dynamic return configuration no longer requires or
uses `net.return_ip`; static mirrors remain independent. Native multiudpsink
add/remove signals update RTP and sender-report destinations without clearing
sinks or replacing any encoder/decoder/source. Duplicate revisions cannot
renew old leases. Peer/coordinator loss removes only the dynamic route; route
faults are observable and cannot start a video/control recovery action. This
remains a trusted-LAN display capability, not authentication or motion authority.

Fixed a candidate wiring mismatch discovered while composing the units: PC
agent recorder-owner default25571 differed from the resident recorder's25570;
they now agree. Installed legacy configuration/units were not changed.

Windows expanded767 passed/4 skipped in105.56s before final builder assertions;
final focused44 passed. PC/Jetson focused44 passed in4.36/7.17s on source41.
Native multiudpsink loopback canaries passed on installed GStreamer1.28.2 (PC)
and1.24.2 (Jetson): all20 labelled UDP datagrams reached the protected mirror
in every phase; PC1 then PC2 received only their respective phases, and expiry
withdrew both dynamic recipients while preserving the mirror. These are arbitrary
UDP payloads, **not H264/RTCP/decoded-video or actual Pi-device qualification**.

Actual LAN registration canary passed five shadow/software transactions and20
four-timestamp exchanges (median width4.825ms); verified recipient192.168.0.1
was derived/checked from the live connection, not a configured PC command host.
No video delivery or physical permission was attempted in that canary. Evidence
both hosts deployments/resident-return-routes-20261022-01/result.json; PC/Jetson
resident-return-registration-*-20261022-01.json and server log. Source41 SHA256
`535a9709a537c0f0b537aaca4a206ae7a9c79a57a7814a0205d05850f8ea6339`;
tool/test43 `657f017cc995f2bef26c57d6a9f935bf516481955d3ceb34dd1d3f1091d8078f`.
Full native encoded-route continuity, cold acquisition/PLI and endurance gates
remain open; no seamless-decoder claim follows from a sink/registration pass.

### Injected serial queue/dispatch fence

The serial software candidate now has strict real-scope leases, timed F6 batches,
independent per-motor F1 stop evidence, admission tickets and a second check
immediately before the existing sole bus write. In-flight/unknown writes prevent
epoch handover; stopped replies must postdate actual prior motion writes. Expired
permission cannot be renewed. Enqueue/F6 ACK is not stop or wire-completion proof.
Fake queue tests cover latest-wins, stop priority, partial motor evidence,
revocation, stale/foreign/tampered packets and exactly one attempt per scoped write.

`ResidentSerialQueue` takes an injected bus; no main/public RPC/unit constructs
it. Installed serial IPC remains legacy and the real MKS/backend composition is
still pending. No new physical permission or automatic enable/calibration/homing
path exists. Timer ceiling and sample-age policy are explicit software admission
limits, not claimed firmware/mechanical acceptance.

Scoped writes without a fence are refused. Unknown completion time is explicit
`wire_uncertain`, never the legacy publication-time fallback. Read-only typed
outcomes retain full runtime/serial/bridge scope without changing old V1 wire;
batch-digest command IDs prevent equal-counter collisions after coordinator restart.
Pure fence import does not load physical driver/serial/SMBus modules. The injected
queue intentionally resides on the real-only side and never opens its own bus.

Windows106 passed in2.73s; Linux PC106 in1.41s, Jetson106 in1.78s. Every bus was
a test double; no service/port/device activation. Source45 SHA256
`8c7ed552e49abfee67f9ed3908f64db8b2f2ffabe566e25cedabe9e416f5c800`;
fresh isolated resident-serial-20261022-45 trials on PC/Jetson. No deployment or push.

### Decoded CPU return-route continuity

`tools.verify_return_route_video` exercises the real route owner and native
RTP/RTCP sender/receiver with one persistent OpenH264 encoder and three persistent
CPU decoders. A protected loopback mirror remains present while PC1 is replaced
by PC2 and its lease expires. Acceptance uses actual decoded-buffer receipts,
not encoded frame or packet counts; source/module digests and local timestamps
are retained. The pure acceptance tests reject a high average rate hiding a gap,
late delivery after withdrawal, duplicate receipts and an unexpired route.

Windows transport/acceptance regression27 passed in1.93s. PC run03 decoded all
210 mirror frames: warm29.999fps, maximum gap36.67ms, PC2 cold acquisition80.72ms.
Jetson run03 decoded all210: warm29.999fps, maximum gap37.38ms, cold100.89ms.
Both withdrew only the dynamic route and retained encoder/receiver objects.
PC uses avdec_h264; Jetson uses its installed openh264dec. No packages installed.
Run01 lacked PC x264enc; Jetson run02 lacked avdec_h264. Failed receipts retained;
the explicit installed CPU codec selection fixes test portability. Jetson's
OpenH264 printed EncodeFrame/cmInitParaError at end-of-stream despite all210
frames decoded and no Gst ERROR; this warning is retained, not declared resolved.

Evidence on each host: deployments/resident-return-route-video-20261022-03/
result.json, source48 SHA256 recorded in the corresponding archive. No services,
GPU, camera, GPIO or physical commands were exercised. These loopback CPU results
do not qualify native NV/DeepStream load, source switches, real Pi decoders,
optical latency, production network loss or endurance.

### Input fault isolation and camera-absent native startup

Resident capture/RTP branches are named locked-state bins, started independently
after the shared parent. A missing input cannot synchronously fail its parent's
startup. Errors from known input descendants quarantine only that input; shared
inference/encoder errors remain fatal. Per-input EOS is intercepted at explicit
selector sink pads before it can retire the shared mux. This matters on the
installed Argus plugin: an unavailable sensor emits EOS without a Gst ERROR.
Readiness, admission and late publication remain latched off for failed inputs.
RPC/final reports expose the quarantined branch; no automatic recovery or
physical authority is introduced. Native camera recovery after a driver stall
or unplug remains a separate, unqualified maintenance boundary.

The first fault canary deadlocked when individually setting an errored bin NULL
while linked to the live selector. Retained stacks identify the state call.
Quarantine now changes no live bin state; failed resources remain owned until
whole-parent teardown stops the selector, then locked bins are closed. No
force-exit hides teardown. Normal source/processing switches retain warm bins.

With an absent default camera, an inactive NV decoder also needed downstream
negotiation before first-frame readiness. Cold commit may prime the selected
pad only while no logical source is bound; publication/token permission remains
absent until ordinary ready/barrier/reset/commit. It cannot bypass handover for
an established token. Sensor index validation now rejects values outside0..255
instead of letting GStreamer warn and silently fall back to camera0.

Windows resident/native regressions217 passed/3 skipped in25.51s. PC/Jetson
focused52 passed in3.60/5.23s. An attempted whole-directory Windows collection
also encountered existing absent GI/Pillow and test import-path dependencies;
it was not a passing full-suite run. The corrected explicit resident file set
is the217-test result. CPU fault run04 on both Linux hosts passed missing-file,
mid-stream ERROR and per-input EOS cases: each continuing SIM stream produced91
frames at about30fps, max gap<=36.51ms. No actual capture/GPU in that CPU proof.

Native camera-only run01 passed five console YOLO/ROI phases with one PID,
627 qualified frames and normal Argus teardown. Native camera-absent runs01/02/03
failed respectively due out-of-range fallback, unhandled input EOS, and cold
decoder bootstrap. All failures and restoration receipts are retained. Run04
with valid but unavailable sensor255 passed five SIM YOLO/ROI phases with one
PID,40-45 qualified frames each; warm commit-to-first-result16.17-42.70ms,
cold564.72ms. This is metadata/mode proof, not decoded-return gap/latency proof.
No real disconnect, detector effectiveness, hardware control, Pi or endurance
acceptance follows from it.

Evidence: both hosts deployments/resident-source-fault-20261022-04/result.json;
Jetson resident-source-native-20261022-01 and resident-absent-native-20261022-01..04,
matching native guard folders; PC resident-absent-pc-20261022-01..04.json and
matching guards. Fresh trial56 composes source50,51,52,54,56 over the retained
trial48 baseline. Source56 SHA256
`3db28540c0397405efe40ee1a97f65825355fb4f50ff77c6c7513eb2b88d5dd8`.
Both guards restored only previously active software units. Physical controller,
bridge, serial and HIL remained inactive; deploy-111 is unchanged.

### Loaded native decoded return, cold acquisition separated

The native verifier now optionally owns one persistent loopback OpenH264 return
decoder (`--decode-return`). It records RTP marker keys, depayloaded/parsed PTS,
actual decoded receipts and event-post-time jitter drops. Frame-window endpoints
are included in gap acceptance; short central bursts cannot hide edge stalls.
This observer is never a control or physical input and does not replace a Pi
or PC device/network acceptance test.

Native decode runs01..03 had acceptable cadence/gaps but failed strict PTS.
RTP frame timestamps progressed; parser PTS became temporarily unset and the
CPU decoder reconstructed/repeated timestamps during acquisition. No source or
receiver timestamps were rewritten to conceal this. The warm test now waits
for30 actual consecutive valid progressing marker/parser/decode timestamps,
with<=100ms gaps, before issuing ordinary warm switches. Cold acquisition is
separately recorded and may fail its6s readiness deadline; thresholds unchanged.
This does not claim the upstream parser's cold behavior has been fixed.

Native camera console run04 passed five YOLO/ROI transitions: warm decoded
29.473fps,max62.49ms gap,one decoder,no receiver ERROR. Startup-to-stable decode
was3.931s including graph/model acquisition. Whole-run jitter drops18 remain
reported; this is a short accepted warm window, not a clean endurance run.

Full native run01 then passed Camera/YOLO -> SIM/YOLO -> SIM/ROI -> Camera/ROI
-> Camera/YOLO, one perception PID and decoder. Warm126 decoded frames across
4.276s:29.466fps,max92.32ms gap,strictly progressing PTS,no warm jitter-drop
messages. Whole-run one jitter drop and7 keyframe requests are retained; cold
startup-to-stability4.049s. All phases had41-42 qualified metadata frames; a
single exact initial ROI seed on moving texture yielded35 visual observations,
maximum horizontal error0.4375px. Truth was used only for evaluation after seed,
not continuous tracking input. This is not learned detector or hardware proof.

Windows resident221 passed/3 skipped in26.27s before final drop observability;
final focused PC56 passed in3.51s,Jetson56 in5.11s. Source61 SHA256
`e0810c0395e1bc8737b2847e46511e3061b861b4ce116241376b7595b3746a98`.
Artifacts: Jetson deployments/resident-decode-native-20261022-01..04 and matching
guards; resident-decode-full-native-20261022-01/result.json. PC matching
resident-decode-full-pc-* recording/guard receipts. All restored previously
active software only, no physical activation or deployment. Repeat/endurance,
actual display devices, loaded routed return and remaining13-role acceptance
remain open; do not infer completion from this four-second window.

### Asynchronous serial application evidence (injected real side only)

The bridge now distinguishes accepted/queued from applied. Stable software
substitutes remain synchronous; a real-kind injected backend must supply a
scoped pending submission, never legacy `None` or a queue ACK as application.
Tracking/manual activity stays clear until actual completion for the matching
full token and intent. Stop, new submission, source/epoch change or expired
intent/permission prevents late completion from reactivating activity. A
matching failure can explicitly inhibit/fault the bridge. Completion does not
renew the command or coordinator watchdog.

`SerialMotionApplication` aggregates typed current-service wire outcomes for
every explicitly configured motor, with exact batch/bridge/token/CID scope.
Partial, superseded, uncertain, mismatched or contradictory terminal evidence
cannot create a full application receipt. The pure CID function is shared by
the serial factory and aggregator. Firmware ACK is separate from wire completion;
wire completion is not physical stop or measured mechanical-rate proof.

No main/public RPC or service composes this into a real adapter. Real MKS
initialization, feedback anchoring, independent per-axis sample provenance and
production admission remain pending; all current entry points stay fake-only.
Windows102 passed in6.59s,PC102 in3.66s,Jetson102 in4.88s with protocol fakes
only. Source62 SHA256
`c5c36b3494f2bc1cf40b48c3828e0476a93b14b16787d1223a1a580c7ae817a3`.
No physical/serial/GPIO/service activation, deployment or push.

### Read-only cutover packages and filesystem rehearsal

`tools.resident_migration` captures exact unit/drop-in bytes and file modes,
dependency-link targets (including dangling links), the installed inventory,
and explicit live-overlay/shared-marker backups. Unknown fragments, masks/
aliases, unreviewed drop-ins and unsafe archive paths refuse implicit migration.
Candidate source paths are explicit future immutable-release paths; no old boot
enablement is silently carried into the new topology. Both config peers must
still reconcile fresh resident state; an archived legacy ready marker is not a
resident readiness receipt.

Its only mutation mode creates a fresh isolated POSIX sandbox, archives old
objects, applies the candidate tree and restores the exact captured baseline.
Tests inject failure after every completed file action. Package/candidate/failed
artifacts are retained. No install/start/stop/enable/systemctl path exists.
This is not crash-durable managed activation, ACL/ownership restoration or an
OS boot-policy/rollback acceptance claim. Windows can prepare packages but
cannot qualify Unix mode/link rehearsal and now refuses before partial writes.

Read-only actual inventories were captured on PC/Jetson and successfully
rehearsed:20/14 installed objects,23/16 changes. Packages:
deployments/resident-{pc,jetson}-migration-package-20261022-01.json;
matching migration-rehearsal folders and managed/resident-capture-20261022-01/
inventories. Activation remains false; installed state/config did not change.
Pi capture awaits permission for isolated changed-source transfer/tests.

The Linux test path exposed a config-worker defect: long state directories
overflowed Unix socket paths and an uncaught ZMQError killed the notification
thread. Long namespaces now derive stable short sockets in a current-user-owned
0700 directory; normal short endpoints are unchanged. Notification setup/receive
faults close owned sockets, report `config_notification_error` and continue
existing durable overlay polling without false apply receipts. A new TCP
listener or hidden filesystem permission change is not used as a workaround.

Final Windows167 passed/7 POSIX skips in37.92s; Linux PC172 passed/2 historical
baseline skips in18.29s,Jetson172/2 in25.48s, with unhandled-thread warnings
treated as errors. Initial tests exposed a fixture observing asynchronous
socket cleanup too early; it now waits for completed cleanup before checking
polling/application. Six-process startup08 passed on both hosts after the fix
(private Standby/REC/config/clock only; no video or panel qualification).
Source65 SHA256
`8c09c0fd5340681e400c9d73199a062b7193e886e727e8b5f3f74c8173c1eb51`.
Managed installation/retirement/config reconciliation and Pi/device/endurance
acceptance still require implementation/qualification and explicit activation
authority. No deployment, push, physical activation or source/evidence deletion.

### Actual process composition on normal Camera/shadow

`--resident-services` launches the actual controller, fake bridge, coordinator,
PC-agent and two recorder entry points from a CPU-only helper created before
GPU initialization. All channels/config state are private; the two logical
hosts run on the same Jetson for this composition test. It is not cross-host
PC/Pi or installed systemd qualification. No panel publisher, hardware endpoint
or physical-named unit is created. Both software owners prove capability/PID
before Camera is selected; every observed intent must be shadow and zero.

The actual console/coordinator/native RPC path completes Standby -> Camera
and five YOLO/ROI phases, retaining every owner. Candidate camera settings
come from the resident YAML: sensor0/mode4,1280x720@60,flip2,WB3; digest
`92c1b1b9db85fe7534dc42b11d04ce21d181fa6a63d703d98cf1841f91ffce4e`.
REC on/off must preserve runtime revision. The second trial additionally waits
for healthy writer counts, then decompresses both closed gzip segments and
checks progressing sequence/receipt time, current token and zero shadow output.

Native run01 passed115 controller frames/180 ticks; run02 passed119/140 with no
panel messages and safety_hold. Both completed five native phases with one
perception/decoder and all six child exits0. Run02 stored6 validated records in
each logical recorder. Warm decoded61 frames at30.237fps,max55.12ms gap,strict
PTS and zero warm drop events; cold startup-to-stability4.146s. Whole-run33
jitter drops/17 keyframe requests remain recorded, outside the accepted short
window; not a clean endurance or all-time latency claim. No tracking-quality
conclusion follows from a target-independent shadow/absence-of-panel test.

Windows resident233 passed/9 optional/POSIX skips in25.26s before the stricter
recording check; final local focused21 passed. PC/Jetson focused58 passed in
5.62/7.88s. PC ordinary six-process startup09 also passed after the tool changes.
Artifacts: Jetson deployments/resident-services-native-20261022-01..02 with
services/result.json/logs/recordings and matching guard folders. Source68 SHA256
`3cfdbf8cc8ac66dd2894f57f42d8351f65511875778fa8a60cd672f674892ed4`.
Guard restoration completed; explicit final process inventory found no fixture
owners. Physical controller/bridge/serial/HIL inactive, original camera active.
Managed cohort activation, actual PC/Pi console/display, real backend, long
endurance and remaining parity are not qualified by this composition canary.

### Resident config presence and applied-snapshot provenance

Resident config consumers no longer inherit the empty legacy active-unit set.
Fresh receipts are bound read-only to actual Linux boot/PID birth, module argv,
source cwd and local monotonic age. Missing/malformed/mismatched receipts are
unknown, not inactive or applied. Custom stacks retain local module contracts
without impersonating installed unit identities. No liveness signals are used.

Structural geometry/controller settings remain restart-required, never partial
perception-only hot changes or legacy try-restart actions. Unrelated overlay
changes acknowledge observation without changing a consumer's actual snapshot,
digest or callback. Hazardous Rules/Calibration edits require the current
software controller PID/token and original fresh readable-OFF panel receipt;
status queries cannot rejuvenate it. Busy/changed epochs, missing/unreadable/
stale panel proof and real-capable owners refuse publication. This is config
safety reporting, not new motor authority or a production real-adapter gate.

Windows focused48 passed/2 platform skips in5.32s, legacy/config regression120
passed in53.75s. Final PC168 passed/2 historical skips in32.32s,Jetson168/2 in
40.46s with unhandled-thread warnings treated as errors. Actual six-process
startup12 passed on both hosts: harmless hot operator ACK, honest custom-stack
unknown identity, active controller restart-required, unchanged applied digest,
and calibration refusal without panel input. All six exits0; final owners empty.
Initial startup10 used an invalid fixture cap below idle-return rate; startup11
exposed the unrelated-overlay digest defect fixed above. Both retained.

Artifacts: deployments/resident-config-startup-20261022-10..12-{pc,jetson},
resident-config-{tests,startup}-20261022-71-{pc,jetson}.log; source71 SHA256
`b3cc4f028dad0ac7aa7600899146bc02495426dd42829c3885a63e28c32a31f5`.
Isolated trial folders only; installed deploy-111 unchanged. No services,
GPIO, GPU or physical devices activated; no push or evidence deletion.

### Pi headless qualification and read-only migration capture

With explicit isolated-Pi permission, changed source/tests were staged over the
clean deploy-111 tracked baseline. No live GPIO/runtime FIFO was copied or
opened. The initial whole-tree copy refused its active `.lgd-*` named pipe;
that partial trial is retained, and the final source copy uses tracked files.
Pytest and its pure dependencies were supplied in a separate artifact directory
(initial incomplete dependency archives retained); no runtime package install,
service restart, GPIO/device access or deployment occurred.

Pi headless213 passed in34.85s: resident cohorts/age, menus, panel-ROI workflow,
HUD layout/rendering, topology and filesystem migration contracts. A120-frame
1280x720 resident study on the actual Pi measured adapter p95 3.185ms and Cairo
HUD drawing p95 5.241ms (max12.265ms). OpenCV/PC-renderer code on that Pi was
p95 13.889ms/max39.178ms; this is not a PC performance claim. Both PNGs were
visually inspected: matching sparse tapes/reticle/error/status/FF, no second
target decorations. It is HUD-only CPU proof, not decoded output, Gst blending,
network/transit latency, operational mandatory-strip or physical-panel proof.

Read-only actual Pi capture:4 fragment/boot-link objects,5 candidate changes;
sandbox application/rollback passed with exact baseline restoration. Package
SHA256 `19d11b7512b9790b7fa024c48770fcbf00099be52df0a2c9bd4e61f9d90de1f5`.
The two deployed PIDs126878/127141 stayed active from deploy-111 with zero
automatic restarts and no overrides. Actual installed fragments/config unchanged.

Artifacts on Pi: deployments/resident-pi-headless-20261022-74/pytest.log,
resident-pi-hud-20261022-75/{result.json,pi-hud.png,pc-hud.png},
resident-pi-migration-20261022-75/{package.json,audit.json,rehearsal/},
managed/resident-capture-20261022-75/pi/inventory.json.
Changed-source72 SHA256
`723f8de34b68dcc27e9fbfabb07b47c4f3036784d63622c430106ed8ee97db94`.
No installed resident cutover, boot or physical acceptance is inferred.

### Crash-resumable file placement and cohort barriers

`tools.resident_file_transaction` adds the filesystem component of managed
cutover: sealed before/after bytes, modes, UID/GID and link targets, fsynced
write-ahead state, same-filesystem staged rename, read-back CAS, serialized
writers and recovery from actual file state rather than an assumed completed
cursor. Forward and rollback interruption boundaries are exhaustively replayed;
an actual owned CPU writer is SIGKILLed after rename/before its receipt and a
new process restores it. Temporary evidence stays outside the unit directory.
Unexpected changes/special files/linked parents/foreign state and unreviewed
extended attributes refuse rather than overwrite or lose data. The explicit
IDCS namespace excludes unrelated systemd units and refuses new unreviewed IDCS
objects. This is not a hostile multi-writer protocol; the host maintenance lock
is still required. A killed-process proof is not power-loss/filesystem proof.

Its CLI only operates on fresh sandbox copies. PC/Jetson/Pi captured migration
packages all passed durable placement plus exact rollback; no installed units
were written. Final file/topology tests: Windows21 passed/19 POSIX skips2.72s;
PC40 passed20.58s,Jetson40 passed29.74s,Pi40 passed47.51s. The initial killed-
writer harness used a process-shared Event; killing its waiter stranded harness
cleanup until the180s outer bound. Replaced that shared lock with an owned
child-only wait; all final kill/recovery/cleanup gates passed. Failures retained.

`tools.resident_cohort` defines the next whole-cohort protocol with injected
host adapters: baseline review -> quiesce all old owners -> verify all absent ->
place all -> reload/verify all -> start fake-only new owners -> verify all ->
publish manifests. Restore fences every host, restores/verifies all files/config/
boot links, then starts only previous software. Foreign/partial/unconfirmed
receipts cannot advance a barrier. Coordinator interruption forbids blind forward
replay and requires explicit whole-cohort restore. Every call is scoped to the
exact three-host package hashes and explicit software-only maintenance/fake-unit
approval reference; this is not permission to execute it. Real authority must
remain absent in every receipt. These are adapter contracts, not live OS proof.

Cohort46 pure failure/order tests passed on Windows and each Linux host
(PC0.57s,Jetson1.13s,Pi2.93s). Source78 SHA256
`d7cfaff09623004462e41ce48fa283f8d4d993b228ef02d9a454cc7f4908b233`;
source79 `d7cb8a4c6c683f3bbe2a61ef4a8a1bb1d93a7f838a0865531023a451f4f02ec5`.
Artifacts: deployments/resident-files-tests-20261022-76..78-{pc,jetson,pi},
resident-durable-rehearsal-20261022-77..78-{pc,jetson,pi},
resident-cohort-tests-20261022-79-{pc,jetson,pi}.

Concrete host service/config/boot adapters, reviewed immutable stage, installed
cohort activation and acceptance remain pending. The old `scripts/deploy.sh`
cannot be used as if it supports this migration. No SSH/systemctl adapter is
hidden in the new modules; no physical-named unit activation, deployment, push,
source/evidence deletion or production config change occurred.

### Concrete host unit/config file adapter

`tools.resident_host_files.HostFiles` now composes exact IDCS-unit and explicit
overlay/shared-marker transactions. It requires explicit unit ownership, overlay
content and boot links (including an explicitly empty boot policy). Only the
host's reviewed runtime.target link is accepted; serial autostart is refused.
IDCS unit bytes/modes/links and durable overlay must match the reviewed package.
The original package remains archived. A final quiesced legacy marker may have
progressed transient status/ready fields, but its shared values/topology must
match and unresolved decisions/preparations/conflicts refuse cutover. Its actual
last bytes, not a stale package's status, are the rollback backup. Resident peers
start without that marker and must reconcile afresh.

Explicit-file selection avoids touching agent sockets or unrelated config state.
After candidate operation, a new resident marker needs an exact final record-hash
review under caller-established quiescence before retirement; its bytes are
archived transactionally. Interrupted retirement/old-marker restoration resumes
correctly. Runtime overlay edits refuse rollback overwrite rather than discard
operator progress. This component still has no process/service/network API and
does not establish quiescence or qualify a new config against native/video code.

Final Windows67 passed/31 POSIX skips3.80s; PC98 passed27.52s,Jetson98 passed
38.46s,Pi98 passed59.16s (includes cohort/file/topology regressions). All three
captured host packages passed sandbox-rebased unit+config placement/restoration;
original and rebased package hashes are separately retained. No installed paths
were substituted as test destinations, and no new boot enablement was inferred.
Artifacts deployments/resident-host-files-tests-20261022-80-{pc,jetson,pi}
and resident-host-files-rehearsal-20261022-80-{pc,jetson,pi}/result.json.
Source80 SHA256
`056c26d922197c09362fa5d6b96b9d73806dfd0ba0755332fd6d4e8d35e7564c`.
Concrete service lifecycle/provenance/manifest adapters and actual cohort
activation remain pending, with separate maintenance/fake-unit approval required.

### Concrete lifecycle and immutable-source components

`tools.resident_service_lifecycle` now implements explicit scoped systemd
stop/start/reload operations around package, source and file checks. No CLI/SSH
deployment path invokes it. A package can be checked/quiesced before binding the
final quiesced file snapshot. Stop refuses replaced/foreign processes or unit
drift, fake controller/bridge need current local RPC PID/capability proof, real
permission and unmanaged serial/physical bridge owners refuse maintenance.
Standalone video fixtures are included in exclusivity checks, not only services.
New startup uses the reviewed software runtime.target (serial excluded); rollback
starts only the previously active software set. Duplicate startup cannot restart
already verified owners. Actual PID/cwd/module/restart/duplicate-owner checks
are separate from ACK; health, Standby, config peer and video readiness still
need their own integration gate and stable observation window.

`tools.resident_source_proof` rechecks the full clean immutable commit, actual
rendered unit bytes, explicit reviewed external asset roles, resolved targets
and streaming hashes. Jetson requires engine/parser/ROI/tracker integrity
records. It refuses changed targets even with identical bytes, dirty source,
wrong commit, changed units and missing roles. It does not qualify ABI, model
effectiveness or performance. POSIX metadata stability remains strict. Windows
tests exposed differing fstat/path legacy ctime meanings on Python3.14; Windows
compares ctime on the same open descriptor and the remaining identity/write
metadata across fd/path, without weakening the Linux gate.

Final Windows95 passed/32 platform skips5.25s; PC127 passed27.75s,Jetson127
39.77s,Pi127 73.14s. Service operations used injected OS responses exclusively;
no installed lifecycle write was exercised. Actual read-only PID/source queries
passed on all three hosts. The first Jetson diagnostic found real targets omit
MainPID (the fake originally supplied it); parser/mocks corrected to explicit
target-with-no-process semantics. Missing service PID remains a refusal.
All observed active services still use deploy-111 with zero automatic restarts;
Pi PIDs126878/127141 unchanged. Jetson physical controller/bridge/serial/HIL
inactive. This is not installed resident acceptance or immutable-stage approval.

Artifacts deployments/resident-lifecycle-tests-20261022-81..83-{pc,jetson,pi},
resident-lifecycle-readonly-20261022-83-{pc,jetson,pi}.json; source83 SHA256
`98fbc399dcef7dd92a1723f1250135a8103f0d21515376bf7239851214df9d40`.
Remaining: concrete config/Standby/media readiness, durable manifest publication,
host/cohort dispatch, reviewed immutable staging and installed/endurance gates.
Software-only installed cutover approval was requested separately; none inferred
from isolated transfer/test permission. No deployment, physical activation,
GPIO access, deletion or push occurred.

### Durable manifest and current Standby gates

`tools.resident_manifest` archives the original manifest and uses sealed exact
file transactions for publication/recovery. Software-verified requires the full
current owner cohort, same source/commit/package, fresh local proof and explicit
Standby/config/stability gates. Restore publishes fresh restored-unverified
owners, never reuses accepted old PID claims or overwrites an external edit.
`tools.resident_readiness` checks coordinator PID/birth/boot/source, applied
tokens, fake-only stopped bridge and before/after current OS permission/serial
proof through status-only private RPC. It deliberately does not infer config,
stability or video qualification. The actual six-process startup14 test passes
this check on PC and Jetson, all children exit0. Source86 focused162 tests pass
on PC31.17s,Jetson44.29s,Pi71.64s; artifacts deployments/resident-readiness-tests-
20261022-86-{pc,jetson,pi} and resident-startup14-20261022-{pc,jetson}.

Whole-cohort baseline now refuses mixed full commits before mutations; a failed
read-only baseline does not authorize stopping the previous deployment. Candidate
owner verification also excludes surviving legacy module owners. Initial file-
transaction cursor recovery requires an unchanged before snapshot.

User has now explicitly approved the software-only installed cutover AFTER the
remaining gates, including fake-only controller/bridge activation with serial
and real permission inactive, and rollback to deploy-111 on failure. Installed
cutover has not happened. Config proof, concrete host/cohort composition, reviewed
immutable staging and installed/endurance gates remain; physical P7 is deferred.

### Applied config and concrete whole-host composition

ConfigProbe now requires every active local software consumer's actual startup
digest, observed overlay revision, current PID/birth/boot/source and fresh owning
safe-point tick, with no pending/restart/error state. The config receipt writer
cannot renew that tick. Shared PC/Jetson markers carry local publisher identity/
monotonic receipt and must be freshly reconciled. Pi panel now participates with
its original startup bundle; GPIO/inversion remains cold, no hot wiring changes.

`tools.resident_host` composes file/lifecycle/health/manifest operations behind
whole-cohort barriers and a whole-session flock. It checks fresh health again at
publication instead of reusing pre-barrier timestamps. Candidate integrity failure
does not prohibit scoped stop/restoration of the previous software; new startup
still requires integrity. `tools.resident_health` composes local config/OS/private
protocol and bounded stable-owner checks. PC/Pi remote coordinator protocol is
explicitly NOT remote OS/timing proof: Jetson's separate cohort gate supplies that
qualification. Only Jetson can initialize explicit software Standby; serial/real
and auto-rearm remain absent. Transport/CLI and installed activation remain pending.

Source88 PC341/2skip120.70s,Jetson341/2skip159.99s,Pi340/2skip/1deselected422.80s.
The deselected Pi two-config-agent timing benchmark is retained as a failure in
source87 (1.100s max vs0.800s); Pi runs neither agent. PC/Jetson actual startup16
and current loop receipts pass/all exits0. Windows concrete health/recorder/
renderer suite86/1skip2.91s. Actual native-entrypoint canary is implemented and
configuration-tested but not yet GPU-qualified at this checkpoint. Installed
deploy-111 remains unchanged; no physical authority or GitHub push.

### Concrete sealed runner and actual native module gate

`tools.resident_host_server` and `tools.resident_cutover` provide explicit sealed
host/cohort plans and check/activate/rollback actions. Only the existing three
project hosts and canonical installed paths are accepted. Source/asset/profile
preflight precedes quiescence; stdio receipts are bounded and must be complete;
host locks span every barrier. Failure attempts whole-cohort restore. Unknown
delivery cannot reuse a stale reply or bypass the same host lock on reconnect.
Restore archives quiesced old-peer metadata progress, refuses durable edits or
uncertain prepares and publishes fresh restored-unverified owner identities.
No real/serial path or implicit activation; installed invocation still pending.

Source92 runner/recovery143 tests pass on PC40.31s,Jetson55.17s,Pi87.82s. Actual
native runtime-module canary04 passes on immutable candidate02/f91267e: five
Camera YOLO/ROI phases, six CPU owners/recording/config receipts, all exits0;
warm loopback CPU return decode29.360fps/max73.805ms,61 frames, strict PTS.
Earlier cleanup -15 was a helper completion race fixed with bounded natural-exit
join; failed attempts retained. Camera/shadow only, not installed/Pi/physical or
endurance qualification. Guard restored deploy-111 software. Next: fresh reviewed
packages, installed cohort/video gates and sustained software transitions.

Actual distributed preflight now passes all3 on candidate05. First activation
connection setup refused before any service operation: composed manifest archive
was nested under current-manifest root. Publisher isolation was preserved; host
archives now live at deployments/resident-manifest-archives/<cohort>/<host>,
outside managed current files. Actual Linux durable-publisher construction tests
pass on all3 (49 focused tests each). Rejected setup evidence retained under
managed/resident-20261022-05. Deploy-111 remains installed; topology activation,
installed video and endurance gates still pending.


### Resident YOLO publication before display (2026-11-14)

Resident YOLO builds, selects and publishes V2 control snapshots on an ordered
one-buffer native control_owner immediately downstream of tracker.src, upstream
of roi_owner and RGBA conversion. This overlaps native tracking and Python
publication without dropping/reordering control frames. The display queue alone
can supersede outputs; it never blocks ordinary YOLO control work. Display-only
work at osd.sink uses a bounded immutable cache joined by exact mux PTS and mux frame number, cleared on
source rebind. Dropped display buffers never drop or repeat control publication.
No borrowed pyds/pixel references enter that cache. ROI still uses the ordered
RGBA path and its single native worker, with completed ROI frames retaining their
original capture identity and actual completion observation time.

For YOLO, observed_time_ns still denotes entry into metadata observation on the
Jetson monotonic clock. Its location moves from osd.sink to control_owner.src, so it
excludes the display queue/conversion delay; source_time_ns and RTP/PTS joins do
not change. Control-snapshot age is measured against this earlier observation;
capture age continues to require the existing cross-host clock mapping. The
metadata RLock serializes both publication sites and source resets: no sockets,
selector or completion ledger are used concurrently across YOLO/ROI callbacks.
Native reset runs outside that lock and old applying/faulted frames are rejected.
Measurement-only control_publish records join exact mux PTS to native pad marks;
all trace I/O remains on background workers and packet tasks gain no callbacks.

In the current adapter, received_time_ns is the inference-input observation
from StageClock, after RTP jitter buffering, decoding and normalization. It is
not a socket-arrival timestamp. Source-to-received timing therefore includes
those Jetson stages and cannot isolate PC encoding or network transit. The
controller's diagnostics.timing.source_frame_age_ms is the conservative latest
capture-age bound at its actual decision, rather than at a snapshot subscriber's
receipt. A control_publish trace mark is recorded after both publication sends
and cache bookkeeping, so it bounds the first private send from above; it is
neither an exact send timestamp nor a controller-receipt timestamp.

The opt-in split trace can also record entry/exit timestamps inside the existing
detector-metadata, camera-metadata and primary/tracker GPU-entry callbacks. These
records use the same bounded ring and background writer; no new pad callback or
packet work is installed. Native push to Python entry includes GIL admission and
the intervening link; GPU-entry exit to native tracker output still includes
closed-library CPU scheduling and GPU work, rather than isolating a GPU kernel.
The clean profile creates none of these records.

### Newest decoded-frame hand-offs (Addenda M/M2 candidate)

`deepstream.resident.newest_frame` is restart-only. The resident overlay enables
it with decoded slot1/playout0 and retains the60fps SIM profile, model, geometry
and deadlines. Compressed RTP queues remain ordered/non-leaky. Source queues
become identities; normalization and mux have bounded eight-surface allocation
pools, and YOLO has one downstream-leaky decoded-batch hand-off immediately
before nvinfer. Pool capacity is ownership/allocation capacity, not a FIFO delay.

Control publication is synchronous at the old `control_owner` location, now an
identity. Thus no tracked frame waits behind another publication. The separate
ROI/display hand-off is depth1/leaky in both processing modes. Resident ROI's
existing mux-output bypass still routes around both nvinfer and NvDCF; it is not
a tracker-interval approximation. The VPI owner has one pending newest image.
The bounded exact-image acquisition cache is retained for operator seeds; it is
not replayed as a processing backlog. Real frame gaps over150ms and nonmonotonic
identities still terminate the lock; no interpolation, retimestamp or reseed.

The new pre-inference hand-off can survive a source-reset barrier. Both existing
GPU-entry guards check the exact original source PTS/token before allowing a
queued batch into either GPU element. Retired batches cannot contaminate the
new tracker epoch. Source stamps and observed/received timestamp meanings stay
unchanged. Explicit `ReturnQueueDiagnostics` reads native levels and counters
without packet/stream measurement callbacks. Live age, queue residence, ROI and
stability acceptance must be recorded before this candidate becomes a baseline.

### 2026-11-15 — cold ROI preparation with the newest-frame worker

Release132's clean nine-window controller age passes (96.480ms p50,
141.438ms p95,1.248% >175ms), but the first ROI seed loses after cold
acquisition. Device evidence shows496.468ms frame work (188.678ms across
four VPI seed/catch-up steps), followed by a483.469ms source-frame jump.
The one-slot worker retired21 pending images; it correctly refused the real
>150ms gap. Matching release120 ROI acquires and holds the same SIM scene.

The resident newest-frame path now prepares the evidence directory/logs and
one **unseeded** VPI backend on its existing ROI worker when the operator opens
Select box. It retires the image that predates preparation, then caches fresh
verified images. Only the subsequent explicit exact-frame seed initializes
features, reference and tracking. The prepared backend is consumed once and
closed on cancellation/source retirement/loss by the same owner. This keeps
roi_owner and the worker pending slot at one, without replaying a processing
backlog, adding an owner, inventing an image, weakening the150ms gate or
reseeding after loss. Legacy/non-newest adapters retain their lazy setup.
Native libraries, YOLO/NvDCF bypass, model, geometry,60fps uplink and clocks
are unchanged. Live acceptance of this follow-up is pending.
