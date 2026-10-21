# Resident runtime implementation status

This is an **opt-in software checkpoint**, based on `3aed196` on
`work/resident-normal-camera`. It is not the deployed topology. The complete
ownership/migration specification remains
[the migration plan](resident_runtime_migration_plan.md).

## Implemented and software-verified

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

The new owner CLIs are **private loopback test interfaces**, not installed
services or LAN authority endpoints. No real backend is selectable through
them. `--check` validates without starting hardware or GPU work.

## Evidence and limits

Final Windows regression: 208 tests plus three subtests passed, including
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

## Native qualification in progress

`jetson.deepstream.source_switch` and `tools.verify_resident_ingest` are an
isolated camera/synthetic-NVMM tracker/encoder handover experiment. They are
**not wired into the production pipeline**. Synthetic object metadata removes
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

## Not yet complete / not deployed

1. Qualified shared native camera/RTP ingest, tracker/ROI/selection/cache
   retirement and warm destination preparation with exact source identities.
2. Operator-agent/PC outbound coordination integration, dynamic viewer/HUD
   source/backend state and menu/recording/score commands without systemctl.
3. Real MKS backend extraction, coordinate alignment, source permit and serial
   admission/wire-dispatch fencing. Physical validation remains excluded.
4. Versioned managed migration from 26 units to the planned 13 roles, including
   backups, explicit unit-removal policy, restoration and rollback verification.

No old service/template is removed before its feature has a validated resident
replacement. The deployed release remains deploy-111. The user requested this
checkpoint be committed on 2026-10-22; this does not deploy it or push to GitHub.
