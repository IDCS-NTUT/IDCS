# Development Journal

Chronological evidence, decisions and test results for IDCS, newest entries at
the end. Each entry is dated and says what was run, on which host, with which
commit or release, and where its artifacts are kept. Old paths and results can
be superseded; do not execute historical commands as current procedures.

This journal continues the
[DeepStream and low-latency control migration journal](deepstream_migration_journal.md),
which covers 2026-08 to 2026-10-19 (DeepStream migration, controller V3,
deployments up to deploy-99, camera ROI visual lock, and the 2026-10-19
performance work). That file is closed; link to its entries by date.

State at the hand-over (2026-10-20):

- `deploy-99` (`11cf19e`) is running on PC, Jetson and Pi; source mode Camera;
  physical bridge/serial/controller/HIL units inactive (hardware hold).
- Visual lock: registered CUDA input is the default; live camera processing
  p50 12.9 ms (48 fps) with a static seed. It is not run by any deployed unit.
- Open performance work: the single GStreamer streaming thread runs tracker,
  overlay and conversions serially (~6.8 ms beyond the tracker per frame);
  VPI LK round trips cost ~7.9 ms per frame.

## 2026-10-20 - overlay queue A/B on SIM (CONTROL OFF, no motors)

- `live_trial --overlay-queue` (`b0b8084`, default off) puts a leaky
  two-buffer queue after the `visual_input` tracker probe, so overlay, NV12
  conversion and encode run on their own thread; the RGBA converter gets 8
  output buffers.
- SIM source per `docs/visual_lock.md`: PC `pc.streamer` with
  `v2_scene.yaml,visual_lock_trial.yaml`, Jetson receiver seed
  `547 255 74 46`, 60 s each, alternating, both hosts under the trial guard.
  Driver: `IDCS-build/sim-overlay-queue-20261020.sh`; Jetson outputs
  `deployments/idcs-sim-overlay-queue-20261020-*`.

  | run | processed / decoded | rate | consecutive | processing p50 / p95 |
  |---|---|---|---|---|
  | plain-1 | 3211 / 3221 | 53.5 fps | 91% | 10.78 / 13.04 ms |
  | queue-1 | 3449 / 3458 | 57.5 fps | 97% | 11.19 / 13.61 ms |
  | plain-2 | 3195 / 3204 | 53.3 fps | 90% | 10.90 / 12.97 ms |
  | queue-2 | 3468 / 3477 | 57.8 fps | 98% | 11.27 / 13.52 ms |

  Tracking held on every run (all but the 3 acquiring frames). Processing rises
  ~0.4 ms because overlay/encode now run concurrently with the tracker.
  Source-to-result lag is not comparable on SIM (source time is PC clock).
- GStreamer latency tracer (`GST_TRACERS=latency(flags=element)`) is unusable
  on this pipeline: with it loaded, nothing downstream of `nvv4l2decoder` got
  a buffer (elements up to `input_parse` logged 3126 frames), so no frame was
  verified and the run ended on "source startup timeout". Not pursued.
- RustDesk's hourly cycle restarted at 22:00 with the service restart; it now
  falls at ~:00 (00:00:23). Restarted processes stay IDL on core 5.

## 2026-10-20 - replenishment cadence evaluated and dropped

- Trial switch replenishing Harris features every N accepted frames (floor:
  replenish at once below 16 retained points), offline review set on the
  Jetson (`IDCS-trials/sim-overlay-queue-20261020/review-replenish-{1,2,3}`).
  N=1 reproduces the earlier review table exactly.
- Harris per frame on the review set: 0.40 ms (N=1), 0.28 (N=2), 0.24 (N=3).
- N=2: clutter-seg1159 coverage 0.075 -> 0.037, first loss frame 50 -> 27.
  N=3: clutter-seg1920 keeps "tracking" with error p50 92 px / p95 516 px
  (drift onto the wrong content). Saving 0.12-0.16 ms per frame does not justify
  either; the switch was removed, behaviour unchanged.
- Reference-check cadence was not implemented: fusion keeps its anchors only
  through the reference path, so skipping reference frames would make adjacent
  flow act as absolute geometry. It needs a fusion redesign, not a parameter.

## 2026-10-20 - RustDesk containment verified on SIM

- 120 s SIM run with `--overlay-queue` across the 01:00:27 RustDesk restart
  (`deployments/idcs-sim-overlay-queue-20261020-rustdesk`): 6969 processed,
  6966 tracking, 3 acquiring, no loss; 58 fps, 98% consecutive.
- Around the restart: one frame 35.6 ms and one 19.5 ms (otherwise 10-14 ms),
  largest frame gap 3 frames. Before the drop-in, the 18:42 restart gave ~20
  frames at 20-28 ms, a 150 ms source gap and a lost lock (camera run, no
  overlay queue, so not a like-for-like comparison).

## 2026-10-20 - overlay queue made the live-trial default

- `live_trial` now defaults to `--overlay-queue`; `--no-overlay-queue` restores
  the single streaming thread. Basis: the SIM A/B above. Pending: one camera
  A/B with the room lit (the camera input path differs from SIM). No deployed
  unit runs `live_trial`.

## 2026-10-20 - visual lock as a console feature: decisions, delegated to Codex

- Project-lead decisions: visual lock becomes source modes "Camera / Visual
  lock" and "Simulator / Visual lock" (SIM uses the Swarm software mount;
  primary demo path). In those modes the receiver publishes V2 on the normal
  perception port 5564, so the shadow controller / SIM mount follow it like a
  detection (aiming needs no class; no range follows camera centre). Release
  and loss return the box for the next selection; YOLO via the Source menu.
  Box size is a Pi menu setting: Small 64x48, Medium 96x72 (default), Large
  160x120, X-large 240x180 (small boxes rarely hold the 8 seed features; a
  larger box than the target adds background). SIM may keep using bench gains
  (R6 dropped); real hardware must never load `configs/sim/*`, which holds
  today and gets a guard test.
- Delegated to Codex: task `codex-bridge/tasks/visual-lock-console.md`, base
  `lab/visual-lock-console` (`3327594`). Review, builds and lab validation
  follow on return.

## 2026-10-20 - queued: visual-lock reference refresh (after the console milestone)

- Finding (code reading): the reference image and points are set once at
  seed (`vl_process` seed path) and never refreshed. When rotation, lighting or
  large scale change breaks the reference fit, frames are still accepted as
  "position agrees; scale held", but `update_template` requires confident
  geometry, so DCF learning and box size freeze while the reference disagrees.
  A lasting appearance change can therefore end in "weak DCF response" loss.
- Decision (project lead): try refreshing the reference (keyframing under
  strict agreement: DCF, adjacent flow with small FB error, confident fit)
  after the visual-lock console milestone is reviewed. Measure first on the
  review clips and a SIM run with a rotating/changing target: duration of
  untrusted reference, frozen learning before each loss.

## 2026-10-20 - managed visual-lock console candidate (offline Windows)

- Base `3327594`, branch `codex/visual-lock-console`; local Windows/Python3.14
  checkout only. No lab host, camera/GPU device, GPIO, serial, bridge, HIL or
  motor was contacted or activated. Nothing deployed, pushed, tagged or sent
  to another service. Existing recordings, model bytes and rollback sources
  are retained. This entry is candidate software evidence, not live acceptance.
- Added exclusive `camera_visual_lock` / `sim_visual_lock` source transactions,
  per-mode session/clock/video readiness, normal-source stop lists and exact
  previous-mode rollback. Camera retains the existing shadow controller; SIM
  uses the PC Swarm software session. Detector lock/expiry/catalog/class/score
  actions cannot alter visual selection, including a mixed/offline PC state.
- Only an explicit matching `--managed-mode` permits V2 port5564; all plain
  trials now default to5597 and refuse5564. Fixed seeds/NvDCF handoff remain
  isolated. Exact cache and return-frame identity, ABI4, Harris0.5, CUDA input,
  overlay queue and gates are unchanged. Loss/refusal releases request state,
  clears cached pixels and prepares resources without reseeding. Repeated
  request-scoped terminal status returns Pi to explicit box selection after a
  readable GPIO12 OFF; receiver shutdown publishes an empty selection.
- Normal Pi display/menu now supplies Select box / Release / Box size without
  a trial flag or replacement display. Pi-local JSON persists Small64x48,
  Medium96x72 (default), Large160x120 and X-large240x180; opening centres and
  clamps the preset, retaining optional fine resizing. Panel/source/video/
  session/E-stop fail-closed rules remain. Physical Pi output keeps its ROI
  auto block; only the PC loopback SIM panel bridge accepts a fresh matching
  managed lease plus receiver acceptance and physical-panel freshness. It
  never consumes a trial lease as managed authority. No controller code or
  physical-unit list changed. The aiming test uses real schema-valid V2
  `visual` tracks without a detector class/range and verifies camera-centre
  aiming with no parallax.
- New Jetson unit templates are not enabled at boot, conflict with both
  detector owners and use release-local native libraries. Runtime preparation
  builds the ABI4 tracker/live-surface adapter; deployment validation checks
  presence/digests without loading GPU libraries. Inventory accepts exactly
  the two named additions and rollback restores their prior absence even if
  installation failed early. Hardware/shadow templates have a SIM-overlay
  regression guard. Managed config fields are explicitly restart-tier.
- Managed evidence retains eight bounded session slots per source under
  `/var/lib/idcs/visual-lock/{camera,sim}`: frame/acquisition logs32/8MB,
  first64 seed diagnostics, input capture<=256MB/1805s, existing ~20MB return
  cap, bounded summaries/health/report. Full files stop collecting, not
  tracking; full session slots refuse startup until reviewed archival. No
  automatic pruning. Camera input capture stays unsupported/empty.
- Verification on this machine (logs under ignored
  `artifacts/visual-lock-console/`; pristine base retained under ignored
  `.task-tmp/visual-lock-console-baseline`, with its source tar also retained):
  - `python -m compileall -q common/return_frame_identity.py jetson/operator_agent.py jetson/visual_lock rpi/operator_display.py rpi/display tools/deployment.py tools/sim_panel.py`: passed.
  - `python -m pytest -q tests/test_managed_visual_lock.py tests/test_operator_agent.py tests/test_deployment.py tests/test_visual_lock_live_trial.py tests/test_roi_editor.py tests/test_roi_panel_workflow.py tests/test_camera_roi.py tests/test_sim_panel.py tests/test_operator_display.py tests/test_range_guard.py tests/test_return_frame_identity.py tests/test_visual_lock_acquisition.py tests/test_visual_roi_seed.py`: 219 passed,9 skipped.
  - `python -m pytest -q tests/test_live_config.py tests/test_deepstream_target_selection.py tests/test_panel_config_menu.py`:183 passed. Historical baseline comparison now permits exactly the two new source modes/stop-list additions and retains all other effective-value checks.
  - `python -m pytest -q tests/test_managed_visual_lock.py tests/test_deepstream_target_selection.py tests/test_shared_config.py tests/test_panel_config_menu.py`:188 passed at the config-integration checkpoint.
  - Full untouched-base suite with `python -m pytest -q --continue-on-collection-errors`:1322 passed,55 skipped,10 failed,8 collection errors,20 subtests passed. Eight collection errors are missing GI/Pillow. Failures include missing Pillow/trimesh, Windows temp-path casing, absent retained gimbal-fit fixtures, and one transient Windows git subprocess handle error in the old config comparison (that pristine-base test passed separately on retry).
  - Full candidate suite `python -m pytest -q tests --continue-on-collection-errors`: 1368 passed,55 skipped,9 failed,8 collection errors,20 subtests passed (162.44s). All nine failing test cases and eight collection-error modules also failed on the pristine base; no new failures/errors. Final log: `artifacts/visual-lock-console/final-reviewed-full.log`; comparison: `comparison.json` in that directory.
  - `git diff --check`: passed. New contract tests use deterministic backends,
    fake unit/PC runners, temporary files and headless menu imports; no actual
    systemd or rendering runs are represented by those passes.
- Not verified here: Jetson CMake/VPI/Argus build and native lifetime tests,
  real systemd plan/validate, Pi native rendering and persisted menu operation,
  PC OpenGL closed-loop SIM demo, camera quality/endurance and panel electrical
  operation. The exact Jetson/Pi/PC build, plan/validate, SIM demo, camera and
  recovery checklist is in `docs/visual_lock.md`; operator/launch/config/key
  inventory docs are updated. Review/bench qualification remains separate;
  no motor commands are in that checklist.

## 2026-10-20 - visual-lock console review fixes (reviewer)

- Review of Codex `9b15a38`: PC suite 1455 passed with the base failure set
  plus `test_runtime_check_reports_immutable_config_provenance`, which also
  fails alone on the base (order-dependent, pre-existing); Pi 34 menu/editor/HUD
  unittest cases pass; Jetson release-style native build and both managed
  `--check` runs pass; plain trials still refuse port 5564.
- Fixes on top (project-lead decisions):
  - Evidence: size-based rotation (4 GB per source, 512 MB reserve, refuse
    only below 5 GB free) instead of refusing after 8 sessions; rotation touches
    only managed `session-<hex>` directories.
  - Managed receivers read Argus sensor/mode/flip/white balance and return
    hosts from `--config` like the detector (camera unit adds
    `configs/controller/local_camera.yaml`); explicit `--argus-*` or
    `--return-host` are refused in managed mode. Camera unit gains PrivateTmp.
  - SIM visual lock uses one slow drone, not Swarm: new PC
    `idcs-sim-visual-lock.target` with a streamer on
    `v2_scene.yaml,visual_lock_trial.yaml,mode_simulated_mount.yaml` and a
    controller on `detections.yaml` (Jetson perception 5564). PC allowlist,
    operator modes and agent validation updated; all modes' `pc_stop` include
    the new target.
  - `test_all_21_systemd_stacks...` (skipped on Codex's machine for lack of
    the baseline commit) updated to 25 stacks.

## 2026-10-20 - deploy-100 not staged; deploy-101 carries the PC unit allowance

- Staging deploy-100 first stopped on a non-empty live overlay
  (`controller.coast_s: 2` on PC and Jetson, set via the menu at 12:26).
  Project lead: discard. Archived to `IDCS-build/deploy100-live-overlay-archive/`
  and cleared with `tools.idcs_config --host jetson unset controller.coast_s`
  (shared; both overlays now `{}`, back to the release 0.5 s).
- The planner then refused the three new PC units (`idcs-sim-visual-lock*`):
  only the Jetson visual-lock units were allowed as additions. Fixed with a
  per-role allowance and a test. Tag `deploy-100` (`64c88eb`) stays unused;
  nothing was installed from it.
- Side finding: Jetson `~/.config/idcs/live-journal.jsonl` is 112 MB.

## 2026-10-20 - deploy-101 rolled out; managed SIM visual lock checked unattended

- deploy-101 (`64c65e9`) staged with `IDCS-build/deploy-101-config-policy.json`
  (only `operator.yaml` mode lists changed); Jetson release assets linked as
  for deploy-99 plus the visual-lock native libraries built in the release.
  Validation: PC 369 passed/4 skipped, Jetson 392, Pi 82. Activation Jetson ->
  Pi -> PC. The first Pi activation failed its live gate on a cold-start
  overlay build of 16.4 ms (> 15 ms, single sample) and rolled back cleanly;
  the retry passed (video 30.2 fps, p95 12.0 ms). Audit: every unit on every
  host references deploy-101; bridge/serial/controller inactive.
- Pi overlay p95 was ~12 ms right after activation; settled to 3.3 ms in Camera mode (deploy-98: ~2.5 ms).
- Unattended check (`IDCS-build/sim_visual_lock_demo_check.py`, operator agent
  client as used by the Pi menu; truth used only to place the test seed and
  score error; reports `IDCS-build/sim-visual-lock-check-{1,2,3}.json`):
  Camera -> Simulator / Visual lock ready; seed accepted; release clears the
  request; loss returns the box (status terminal id + reason, no active
  request); reseed after loss tracked 872/873 frames for 15 s, error p50 1.4 px,
  p95 2.5 px; textureless seed refused; back to Camera ready in 10 s.
  Harness notes: the streamer delays truth ~100 ms; re-selecting the current
  mode restarts the receiver (run 2 seeded into a closing session).
- Tracking quality: 3 of 4 seeds on the single drone ended within ~1 s (or
  were refused) on "insufficient feature spread", despite 25-33 features and
  PSR ~60; the other tracked cleanly. Pose-dependent; to examine with the
  queued reference-refresh work.
- Not tested: SIM mount following (needs the Pi lease: Manual ON + GPIO12 ON
  at the panel) and the camera visual-lock mode.

## 2026-10-20 - reference refresh measured and tried; not merged

- Measurement (baseline review replays and the recorded fusion calls from
  2026-10-19, replayed through an instrumented fusion copy): on real footage
  the reference fit is trusted only in the first 1-8 frames; afterwards every
  accepted frame is "position agrees; scale held" (41-254 frames), so DCF
  learning freezes almost at once and PSR declines before each loss
  (e.g. 25 -> 13). The failing condition is almost always an empty or
  near-empty reference set: 296 untrusted frames had 0 of 0 reference tracks
  (all failed LK status), others 1-3. Tracks decay over 10-35 frames
  (e.g. 25 -> 16 -> 11 -> 2 -> 0). When trusted, the fit is near perfect
  (residual and FB 0.00 px median).
- Trial (branch `reference-refresh`, `IDCS-trials/reference-refresh-20261020`):
  additive `vl_refresh_reference` (reference pyramid, points and box from the
  just-committed frame), fusion `rebase_reference`, session policy refreshing
  when valid reference tracks fall below 70% or every 30 accepted frames, on
  trusted frames ("trusted") or also strong adjacent flow + PSR >= 2x min
  ("confident"). Off reproduces the earlier review exactly.
- Result: "trusted" never fired on real clips (trust ends before the 70%
  point); "confident" changed little (seg1159 lost at frame 28 instead of 50,
  seg2520 at 146 instead of 141, others unchanged). Fixtures unaffected.
- Conclusion: every real-clip loss is adjacent-flow attrition ("insufficient
  forward/backward features" / "inconsistent feature motion") with few new
  corners on small targets; the empty reference is a symptom of the same
  fragile points. Not merged. Next candidate: LK initial-flow prediction from
  the DCF box motion (and/or more pyramid levels) for adjacent tracks.
- SIM "insufficient feature spread" losses were mostly the test seed: a padded
  truth box (~72x151) much taller than the drone's textured part (features
  spanned 33 px vertically against a 30 px threshold).

## 2026-10-20 - why real-clip locks end: point starvation; replenishment and min-points trials

- Per-point analysis of the recorded fusion calls (review clips): 98% of
  submitted adjacent points pass FB <= 1 px, LK status failures < 1%, and
  target motion before each loss is 1.5-6 px/frame (truth), well inside the
  3-level LK reach. Locks end because the point count drifts down (~25 -> 7-16):
  replenishment adds 0.5-1.5 new corners per frame on average and none in
  50-70% of frames, while 0.4-1 points per frame leave as fit outliers; most
  runs end with an abrupt collapse in the last 1-2 frames (e.g. 13 -> 5 -> 3).
  DCF PSR at loss is still 11-15 (minimum 6). LK initial-flow prediction was
  therefore not tried (motion is not the cause on these clips).
- Trials (branch `replenish-trial`, `IDCS-trials/replenish-trial-20261020`,
  full review set vs truth, off reproduces the earlier review):
  - `IDCS_VPI_REPLENISH` replenish-only Harris strength 0.2: identical to off
    (corner counts saturate below 0.5); NMS/spacing 2 px: small changes, same
    loss frames; 2x upsampled window: much worse (seg6565 lost at 15 vs 259,
    seg2520 at 54 vs 141; interpolated corners are unstable), +1.2 ms.
  - `min_points` 6 and 5 (review `--gates-json` pass-through): clip loss frames
    unchanged (abrupt collapse); open-tight hand now seeds and tracks; no false
    tracking anywhere; fixtures unchanged.
- Nothing merged. Candidate next step: a bounded DCF-only hold while features
  are too few (strict PSR floor, frame limit, size frozen), since DCF remains
  confident at every loss.

## 2026-10-20 - bounded DCF-only hold (trial, branch `dcf-hold`)

- `IDCS_VPI_DCF_HOLD="<psr floor>,<max frames>"` (default off, fusion only):
  when a tracking lock hits a feature-starvation reject (insufficient FB
  features, degenerate geometry, inconsistent motion, insufficient spread),
  keep it on the DCF position if PSR >= floor, the DCF jump is within the
  existing disagreement limit and the run is below max frames; size frozen,
  no template learning, surviving FB points retained so replenishment refills.
  Any normal accept resets the run; otherwise the normal loss path applies.
  8 unit tests.
- Review set vs truth (`IDCS-trials/dcf-hold-20261020`; off reproduces the
  earlier review): 12,30 and 12,60 identical: seg1159 coverage 0.08 -> 1.00
  (never lost, error p50 23 -> 8 px), seg1920 82 -> 85, seg2520 141 -> 143,
  seg5155 22 -> 25, seg6565 unchanged; 20 hold frames in total bridged gaps
  worth 560 more tracked frames. Fixtures/hands unchanged (occlusion and loss
  still lost at 57). 10,30 drifts: seg1920 coverage 0.69 with error p50 127 px,
  p95 310 px while the review's false-tracking count stays 0 (that count does
  not catch drift; use truth error). 14,30 loses the seg1159 gain (its PSR
  during starvation was ~13-14). Floor 12 is the only useful value on this
  set; margin is thin and the gain rests mostly on one clip.
- Timing: no cost (native p50 8.7 ms all variants; total p50 10.9 ms, p95
  13.3 -> 12.7 ms with the hold).
- Not merged; needs more footage (live SIM single drone, real camera) before a
  default.

## 2026-10-20 - DCF-only hold made default; deploy-102 rolled out

- Project lead: make the hold the default and try it live. `DEFAULT_DCF_HOLD =
  "12,30"`; `IDCS_VPI_DCF_HOLD=off` disables. PC suite 1467 passed, same
  environmental failure set.
- deploy-102 (`db21d48`): a first `deploy-102` tag was created on the wrong
  commit (before fast-forwarding `main`) and deleted within seconds, never
  staged or pushed, then recreated on `db21d48`. Config policy empty (no
  config change since deploy-101). Jetson assets linked as before plus the
  release-built visual-lock libraries. Validation PC 369/4 skipped, Jetson
  392, Pi 82; activation Jetson -> Pi -> PC verified first time; audit: all
  units reference deploy-102; bridge/serial/controller inactive.

## 2026-10-20 - Camera / Visual lock failed on deploy-102: PrivateTmp hid the Argus socket

- The project lead selected Camera / Visual lock and lost video: the receiver
  logged "Connecting to nvargus-daemon failed: No such file or directory",
  never produced a frame, and the operator agent rolled back to Standby
  ("incoming source/return video did not become ready").
- Cause (reviewer error): the review fix added `PrivateTmp=true` to
  `idcs-visual-lock-camera.service`; nvargus-daemon's socket is in /tmp, which
  the detector camera unit documents ("No PrivateTmp: ..."). The unattended
  checks only ran the SIM mode and `--check` for camera, so this was missed.
- Recovery: Camera mode restored through the operator agent (ready; Pi 29.9 fps).
  Fix: PrivateTmp removed with the same comment, plus a test that no Argus
  unit sets PrivateTmp. Shipping as deploy-103 with a real Camera / Visual
  lock mode switch as part of verification.

## 2026-10-20 - Pi return-video recording

- Finding: nothing recorded video; the menu's Recording runs the Jetson flight
  recorder (data only). The visual-lock session's `return.h264` evidence is
  capped at ~20 MB, i.e. its first ~8 s, so the 15:15 camera lock (open hand,
  X-large box, 11 s, 18 DCF-hold frames) has data and seed crops only
  (`IDCS-build/visual-lock-camera-20261020-1515/`).
- Project lead: record on the Pi (the PC is not always present).
  `rpi/display/recording.py`: tee after h264parse, one leaky-queue -> h264parse
  -> splitmuxsink(matroskamux) branch attached per recording, keyframe gate,
  EOS on stop, files `<start>-<segment>-return.mkv`, prune oldest beyond the
  budget. Config `rpi.operator_display.recording` {dir, segment_s 60,
  max_total_gb 15} (Pi 36 GB free). Display follows the agent's `recording`
  flag (last known value if the agent is briefly silent); report gains
  `recording`.
- Pi test with the real ReturnVideo on a spare port, fed RTP (pt 97) from the
  PC: on 5 s / off 3 s / on 14 s / abrupt stop. A static valve+split-now design
  named the second recording's file by the earlier stop or ~7 s late; the
  per-recording branch fixed it: files `154656-000` (150 frames, 5.00 s) and
  `154704-000` (234 frames, 7.80 s), both finalised and readable. An
  unfinalised Matroska file was also confirmed playable.

## 2026-10-20 - deploy-104 rolled out; Pi recording live

- deploy-104 (`70f2ddb`): Jetson/PC activated from a deploy-103 base; the Pi
  first refused staging ("unreviewed configuration drift") because the policy
  was keyed on deploy-103 while the Pi was still on deploy-102; Pi entry
  re-keyed, staged, second activation passed. Audit: all hosts deploy-104.
- Pi recording started immediately because the Jetson flight recorder was on:
  `~/idcs-recordings/video/20261020T160138-000-return.mkv` etc., 60 s
  segments of ~150 MB at ~19 Mbit/s (visual-lock receiver, all-IDR 20 Mbit/s;
  YOLO mode is 8 Mbit/s). 15 GB therefore holds ~1.8 h of visual-lock or ~4 h
  of YOLO footage before the oldest segments rotate out. Pi overlay p95 11.7 ms
  right after activation.

## 2026-10-20 - recordings did not play normally: per-segment zero start

- The project lead could not play the recordings normally (VLC). Cause:
  splitmuxsink keeps one timeline per recording, so segment -001 starts at
  1:00, -002 at 2:00, etc.; frame spacing also follows arrival (16-91 ms).
- Existing footage: joined per recording into MP4s starting at 0:00 on the PC
  (`~/idcs-recordings/export/`, GStreamer splitmuxsrc -> mp4mux, no re-encode).
  The hand test (16:07) is in `20261020T160545-return.mp4` at ~1:14-2:20; its
  Pi segments had already rotated out (continuous recording since 16:05 hit
  the 15 GB budget in ~2.6 h), so only the PC copies remain.
- Recorder rewritten: one queue -> h264parse -> matroskamux -> filesink branch
  per segment, pad offset so each file starts at 0:00, next segment attached
  before the old one's EOS. Pi test: 5 s file and 10.0/10.1/5.0 s segments, all
  start 0.000, 752 frames for 750 expected (no gap, ~2 frames overlap).
- Clock note: Jetson wall clock +2.2 s vs PC/Pi (not NTP-synced since 13 Oct).

## 2026-10-20 - seamless YOLO <-> ROI: decisions, delegated to Codex

- Project lead wants switching between YOLO and an operator box without a
  source-mode switch. Today that is impossible: the DeepStream runtime and
  the visual-lock receiver are separate processes that each need the camera.
- Decisions: one DeepStream pipeline with an idle visual-lock stage; YOLO
  (and detector selection) off while a box is acquiring/tracking, back on
  release or loss (YOLO ~11 ms + visual lock ~11-13 ms do not fit 16.7 ms);
  visual lock owns the V2 selection on 5564 while locked; Select box /
  Release / Box size directly in Camera and SIM; release/loss return the box;
  managed visual-lock modes kept as fallback.
- Delegated: `codex-bridge/tasks/seamless-roi.md`, base `lab/seamless-roi`
  (`285f962`).

## 2026-10-20 - seamless ROI v1 measured: not shippable; deploy-105 complete

- Review of Codex `28bc4ef` (branch `lab/seamless-roi-v1`): PC 1494 passed,
  same failure set as main; Jetson build and both runtime `--check` pass. YOLO
  is bypassed while locked (mux-src probe chains frames past nvinfer and
  nvtracker, with a contract check); but it is on by default and a one-frame
  "frame-owner barrier" runs on every frame.
- Live A/B, YOLO camera, no box, 60 s x 2 each
  (`IDCS-trials/seamless-roi-20261020/ab-*`): off 60.2 fps, infer+metadata
  11.6/13.3 ms, decode->infer 2.4 ms; on 50.4 fps, 14.4/16.4 ms,
  decode->infer p50 4.8 s / p95 8.7 s (growing backlog); one "on" run died on
  "ROI frame-owner barrier timed out". Not merged; follow-up delegated
  (`tasks/seamless-roi-idle-cost.md`): zero idle cost, cache only while the
  operator is selecting, barrier only while pending/locked, no fatal timeout.
- The first A/B attempt was refused by the trial guard because Camera / Visual
  lock owned the camera; the guard now also pauses/restores the managed
  visual-lock units. With the lead away and permission given, the system was
  switched to Camera mode; the Pi then activated deploy-105 on the first try
  (all hosts deploy-105) and new Pi segments start at 0.000.

## 2026-10-20 - seamless ROI v2 measured; third round delegated

- Codex `8b4207f` (branch `lab/seamless-roi-v2`): idle waits, cache copies and
  VPI work removed; Pi selecting lease over 5596 gates the frame cache;
  barrier delays cancel the ROI instead of failing the pipeline; default
  `seamless_roi: false`. PC suite 1508 passed, same failure set.
- Live A/B with an overlay enabling it (YOLO camera, no box, no lease, 60 s x 2;
  `IDCS-trials/seamless-roi-idle-20261020/ab-*`): fps 60.20 both, no backlog,
  no errors; but decode->infer 2.5 -> 3.5 ms p50 and infer+metadata
  11.6/13.3 -> 14.8/18.3 ms (p50/p95), i.e. ~4 ms p50 / ~6 ms p95 added to
  every YOLO frame. Likely the ROI Python probes attached for the pipeline's
  lifetime (per frame at several pads, per RTP packet on return_wire).
- Round 3 delegated (`tasks/seamless-roi-idle-probes.md`): attach the probes
  only while the Pi's selecting lease, a pending seed or a lock is live.
  Not merged; production stays on deploy-105.

## 2026-10-20 - seamless ROI v3: idle cost gone; lease teardown crashes; round 4

- Codex `0af9389` (`lab/seamless-roi-v3`): idle uses the off graph; probes and
  owner queue attach per lease. PC suite 1535 passed, same failure set.
- Idle A/B, YOLO camera, 60 s x 2 (`IDCS-trials/seamless-roi-probes-20261020/ab-*`):
  off 60.20/60.21 fps, infer+metadata 11.58/13.30 ms; on 60.20/60.19 fps,
  11.66/13.37 ms (difference < 0.1 ms). Idle cost resolved.
- SIM lifecycle (Simulator / Visual lock PC scene, Jetson runtime swapped in
  under the guard, seamless on): `tools.check_seamless_roi` failed after 0.2 s
  ("Resource temporarily unavailable", PUSH with IMMEDIATE), its lease
  expired, and the runtime died: "ROI teardown fault: ROI frame-owner teardown
  failed: ROI teardown moved off its frame owner". Not shippable; round 4
  delegated (`tasks/seamless-roi-lifecycle.md`): no ROI fault may stop YOLO,
  teardown on the frame owner in every exit path, robust helper.
- System returned to Camera mode (Jetson ~55-60 fps, Pi 29 fps). Pi display
  self-restarts on video loss: NRestarts 30 since deploy-105 activation.

## 2026-10-21 - seamless ROI v4: fault isolation works; reselect bug; round 5

- Codex `0bacf35` (`lab/seamless-roi-v4`): one workflow worker owns native
  work and teardown; ROI faults end only the ROI. PC suite 1567 passed, same
  failure set as main.
- Idle A/B (`IDCS-trials/seamless-roi-lifecycle-20261020/ab-*`): off 60.19 fps,
  infer+metadata 11.60/13.35 ms; on 60.19/60.21 fps, 11.65/13.38 ms.
- SIM lifecycle (two runtime runs, 6 + 15 min, both exit 0, no ROI error):
  isolated locks all tracked (~52 Hz selected); while locked pipeline 58.6
  fps, YOLO skipped, infer+metadata 5.7 ms, VPI 11.5-11.7 ms. Client killed
  mid-lock or mid-selection: ROI ended by itself within 3 s, YOLO unaffected,
  next lock worked. Textureless box refused.
- Bug: a lease arriving ~1.5 s after a release (previous teardown still
  "draining") is dropped and its renewals ignored, with no refusal; 2 of 5
  back-to-back locks never started. One unexplained early return (3 frames,
  no terminal reason). Round 5 delegated (`tasks/seamless-roi-reselect.md`).
- Test-harness note: an earlier stuck background loop resumed and ran its own
  cases concurrently with mine (lock3-5 of run 2); those refusals were correct
  single-operator behaviour, not bugs. `pgrep -f`/`pkill -f` patterns match
  their own shell; use exact process checks.
- System back in Camera mode (Jetson ~56-60 fps, Pi 30 fps).

## 2026-10-21 - seamless ROI v5: reselect still fails; root cause; round 6

- Codex `90df2dd` (`lab/seamless-roi-v5`): leases queued through teardown,
  FIFO timing fix. PC suite 1594 passed, same failure set as main.
- Idle A/B (`IDCS-trials/seamless-roi-reselect-20261021/ab-*`): off 60.18/60.20
  fps, infer+metadata 11.65/13.37 ms; on 60.20/60.19 fps, 11.63/13.32 ms.
  Locked: 59 fps, YOLO skipped, 5.5-5.9 ms, VPI ~12 ms. 30-37 ms spikes gone.
- Five locks ~1.5 s apart: 2 of 5 never started ("ROI lease retired").
  Minimal probe (`codex-bridge/runs/leaseprobe-20261021.py`, fresh lease id
  per trial, no seed) reproduces it: a lease admitted while the previous
  window tears down gets its cache for ~0.1 s, then is expired.
- Cause (reading `roi_runtime.py`): `_notify(..., False)`, `expire_cache()`
  and `retire()` act on the shared `selecting`, so the old window's teardown
  expires the new lease id. Round 6 (`tasks/seamless-roi-handover.md`):
  scope teardown to its window/generation.
- Runtime run exit 0, no faults. System back in Camera mode (Pi 30 fps).

## 2026-10-21 - seamless ROI v6: handover partly fixed; two new faults

- Codex `8e2953c` (`lab/seamless-roi-v6`): generation-scoped teardown.
  PC suite 1620 passed, same failure set as main.
- Idle A/B (`IDCS-trials/seamless-roi-handover-20261021/ab-*`): off 60.20/60.19
  fps, infer+metadata 11.62/13.37 ms; on 60.21/60.19 fps, 11.64/13.40 ms.
- Unseeded lease probe: 3/3 trials turned the cache on (fixed).
- Run 1, five seeded locks ~1.5 s apart: 1-2 tracked, then
  "ROI metadata fault: track_id values must be unique within a snapshot"
  disabled ROI for the rest of the run (YOLO kept running, ~57 fps).
  `metadata_adapter` only de-duplicates live objects against shadow tracks,
  not within either list; the duplicate appeared on a resume frame.
- Run 2, eight seeded locks: 5 tracked (~305 frames/6 s), 3 never started.
  Failed attempts: no status ever shows their selection id; status carries a
  retired lease from a later window (gen 3, after rep2's gen 1) and
  "ROI lease retired". Renewals dropped without refusal.
- Both runs exit 0. Camera mode restored (Pi 30 fps).
## 2026-10-20 - resident Camera/SIM ROI, delegated review candidate

- Branch `codex/seamless-roi`, base `285f962` (deploy-105 source). Local Windows
  work only: no lab host, GPU/camera, serial, bridge, HIL or motor contact;
  no deployment/activation, push, tag or PR. Existing managed visual-lock modes
  and their defaults remain as fallback.
- DeepStream gains a mux routing barrier and one common RGBA frame owner.
  Pending/acquiring/tracking ROI buffers bypass both nvinfer and nvtracker;
  release uses YOLO on the next admitted frame, loss on the following one.
  Actual primary/tracker input counters and a bypass-violation guard distinguish
  real GPU bypass from merely hiding detector selection. Original detector
  configuration/input pixels remain unchanged while YOLO runs.
- Reuses exact 16-frame/400 ms GPU cache, bounded catch-up, VPI session/CUDA
  borrowing, unchanged gates/DCF hold12,30 and visual OSD. Exact return identity
  5595, seed/release5596 and normal V2 on5564 remain the existing ports. Optional
  strict `roi_state` carries capability/ownership; agent commands, lock expiry
  and score actions cannot override it. Acquisition status latches authority
  before a cold VPI output. Pi exposes the existing box workflow directly in
  normal Camera and Simulator. Single's existing loopback publisher relays ROI
  selection while owned; stale ROI withholds selection, never truth-falls-back.
- The learned selector also has a shared pause/work barrier: acquisition waits
  for its current job (500 ms timeout), then no queued policy work runs while
  locked. Epochs discard pending pre-ROI jobs/results on resume. Added threaded
  fake-worker tests prove pause ordering and stale-job rejection; process/service
  ownership does not change.
- Release/loss requires an explicit new box. Missing files/dependencies/ABI
  withdraw ROI capability visibly while YOLO/video continue. Evidence is per
  lock under separate `/var/lib/idcs/visual-lock/seamless/{camera,sim}` roots,
  using existing rotation/BoundedLog limits. Only the two passive software
  units gain StateDirectory; no physical/HIL fragment changed. A serialized
  frame-owner close replaces the ROI runtime's forced interpreter exit; native
  teardown faults remain visible and require Jetson lifetime qualification.
- Tests: pure seamless contracts exercise real session/fusion with fake native
  pixels, routing and socket dispatch, release/loss/arbitration, agent acquisition
  races, Camera/SIM menus, SIM lease/relay, evidence bounds and missing native
  files/dependencies/ABI. Both RTP and local-camera runtime `--check`, compileall
  and reviewer CLI `--help` run without opening video/control sockets.
- Baseline proof: an untouched `git archive HEAD` snapshot outside the worktree
  ran `python -m pytest -q --continue-on-collection-errors --tb=short`: **1382
  passed, 58 skipped, 9 failed, 8 collection errors**, 20 subtests. Failures:
  two Windows temporary-path casing assertions; five missing-Pillow tests; one
  missing trimesh test; one absent untracked gimbal fit report. Collection:
  four missing gi and four missing Pillow imports. The first candidate full
  run reproduced those exact failure names. Final results are recorded below.
- Cost is not hardware-qualified: no idle VPI calls/payloads in fake-native
  tests, but continuous exact-frame caching and serialization add overhead.
  Payload is 56.25 MiB (59.77 MiB transient clone-before-eviction), plus driver
  overhead. At60Hz, cache read+write traffic is ~442 MB/s; an assumed25 GB/s copy
  rate alone implies ~0.30 ms/frame. Existing live VPI was ~11-13 ms vs YOLO
  ~11 ms; locked frames bypass YOLO/NvDCF. Cold allocation (~160 ms in prior
  trial) plus bounded catch-up and destruction remain switch-frame risks.
  Idle-cost equality/unchanged cadence, 16.7 ms steady budget, cold freshness,
  GPU bypass, return continuity and native normal exit remain explicit reviewer
  gates. Do not relax source-gap/freshness guards to pass them.
- `docs/visual_lock.md` holds design, cost assumptions and the exact Jetson
  build, panel-less SIM programmatic5596 check (`tools.check_seamless_roi`), Pi,
  camera, missing-native and fallback/lifetime checklist. Hardware/panel
  acceptance and actual SIM/shadow follow were not exercised here.
- Final candidate verification:
  `python -m pytest -q --continue-on-collection-errors --tb=short` -> **1407
  passed, 57 skipped, the same 9 failed and 8 collection errors**, 20 subtests,
  175.96 s. No new failure names versus the untouched baseline. The additional
  baseline skip is the historical Git comparison, available in the real checkout
  and unavailable in the archive snapshot.
  `python -m pytest -q tests/test_seamless_roi.py tests/test_deepstream_target_selection.py tests/test_deepstream_runtime.py --tb=short`
  -> **45 passed**, including all **24 new seamless contracts**.
  `python -m pytest -q tests/test_seamless_roi.py tests/test_managed_visual_lock.py tests/test_operator_agent.py tests/test_deepstream_runtime.py tests/test_live_config.py::test_all_21_systemd_stacks_validate_and_keep_base_effective_values --tb=short`
  -> **121 passed** before the two final selector-barrier tests were added;
  the complete suite includes those additions. Both normal/local-camera
  `python -m jetson.deepstream.runtime --check` invocations, changed-module
  compileall, `python -m tools.check_seamless_roi --help` and `git diff --check`
  passed. Local baseline/candidate reports are preserved outside the repository
  in the Windows temporary `idcs-seamless-roi-base-9a72ef15f11345739f04f1bfc68b3ead`
  directory; no recordings or rollback sources were removed.

## 2026-10-20 - seamless ROI idle follow-up (offline review candidate)

- Branch `codex/seamless-roi-idle`, base `28bc4ef`. Local Windows work only;
  no lab hosts, hardware interfaces, deployment, activation, push, tag or PR.
  Preserved recordings, trial data, rollback sources and model files.
- Removed unconditional frame-owner waits and idle GPU cloning. Idle and
  selecting retain multiple outstanding YOLO/NvDCF frames. A pending seed
  drains every earlier metadata completion; active ROI remains serialized,
  bypassing both GPU elements. Release/loss drains the final ROI frame before
  reopening YOLO. Route decisions are retained by buffer PTS through metadata
  and the GPU-entry guards. Seeds arriving after the drain decision remain
  queued until the next drained boundary; they cannot enter ROI early.
- Pi publishes strict session-scoped `visual_roi_select_v1` cache intent on the
  existing seed5596 socket: 100 ms renewals, 500 ms heartbeat expiry and 15 s
  absolute unconfirmed deadline. Expired IDs do not restart from heartbeats.
  Idle has zero cache images/copies, VPI work or ROI timing samples. Cache is
  still bounded to 16 frames/400 ms while selecting; release, loss, refusal and
  cancellation clear it on the RGBA owner. A serialized expiry event also frees
  images without a following video frame, once that owner can proceed. Missing
  selecting cache and absent/stale exact images refuse explicitly, never seed
  another image. Managed fallback/trial workflows and ports are unchanged.
- Barrier delays now request cancellation and resume the waiting buffer on
  YOLO instead of dropping it or raising a fatal frame-owner timeout. Sideband
  immediately withdraws the accepted request and names the reason; native
  cancellation/close stays on the owner. Already executing native calls must
  finish before inference resumes, and their late selected output is suppressed.
  Python cannot safely interrupt a hung native driver. Shutdown wakes routing;
  EOS during a lock closes resources and acknowledges the owner. Native teardown
  faults still surface. Existing selection authority/selector epochs, quality
  gates, DCF hold12,30, evidence bounds and missing-library behavior remain.
- New measurement hooks: cache state/occupancy, cumulative cache copies, VPI
  seed steps/updates, waits/timeouts, selection timeouts and max in-flight count
  in health/5595/final reports. Health's `stage_timing_ms_latest` makes growing
  decode/infer delays observable at 1 Hz. Both on/off now stamp infer input at
  the primary sink; bypass inputs are stamped at mux admission. ROI timing
  arrays exclude idle callbacks and are explicitly scoped as workflow-only.
- Offline evidence: deterministic idle test admits 120 outstanding frames with
  its wait method configured to raise if called; zero waits, clones, borrows,
  native backends and ROI timing samples. Exact cached acquisition/release,
  expiry without another frame, absolute deadline, no-cache refusal, complete
  drain, late seed, slow metadata, executing-native cancellation and locked EOS
  all pass. Pi Camera/SIM lease renew/cancel/new-ID and fallback isolation pass.
  This proves the removed work, not Jetson cadence or timing equality.
- `deepstream.seamless_roi` is **false** in base YAML and runtime defaults.
  The enabled graph retains the ROI queue, downstream metadata placement,
  per-buffer identity bookkeeping and sideband traffic, so literal idle-path
  identity/timing equality is not guaranteed by construction. No offline GPU
  throughput claim is made. `docs/visual_lock.md` updates the current design,
  remaining limitations and exact reviewer **off/on/off/on,60 s each, camera
  YOLO with no box**, followed by the normal SIM selecting/seed/release5596
  check. `tools.check_seamless_roi` now opens/renews the cache and waits for
  cached images before seeding. Real Jetson timing/lifetime, return continuity,
  camera/Pi panel behavior and SIM applied-follow remain reviewer gates.
- Verification:
  `python -m pytest -q tests/test_seamless_roi.py tests/test_visual_roi_seed.py tests/test_managed_visual_lock.py tests/test_roi_panel_workflow.py tests/test_deepstream_runtime.py tests/test_deepstream_metadata_adapter.py tests/test_deepstream_target_selection.py tests/test_deepstream_pipeline_split.py tests/test_live_config.py --tb=short`
  -> **251 passed**. A preceding unredirected run encountered Windows invalid
  inherited stderr handle in the historical Git comparison; rerunning with real
  redirected stdout/stderr passed all251 without code changes for that issue.
  `python -m pytest -q --continue-on-collection-errors --tb=short` -> **1421
  passed,57 skipped,9 failed,8 collection errors**,20 subtests,178.04 s.
  An untouched `git archive HEAD` baseline -> **1406 passed,58 skipped, the
  same 9 failed and 8 collection errors**,20 subtests,169.68 s. Failure and
  collection name sets match exactly: two Windows temp-path casing assertions,
  five missing-Pillow tests, missing trimesh and absent gimbal fit report;
  collection has four missing gi and four missing Pillow imports. One baseline
  extra skip is the historical Git comparison unavailable in an archive.
  Final `python -m pytest -q tests/test_seamless_roi.py tests/test_deepstream_metadata_adapter.py tests/test_deepstream_runtime.py --tb=short`
  -> **74 passed** after the final status/health changes.
  Both default and explicit-on RTP/local-camera runtime `--check`, reviewer CLI `--help`,
  changed-module compileall and `git diff --check` pass without starting video
  or control. Baseline and candidate test logs remain outside the repository
  under Windows Temp: `idcs-seamless-roi-idle-baseline-i6kcty27/pytest.txt`,
  `idcs-seamless-roi-idle-final-tests.txt` and
  `idcs-seamless-roi-idle-focused-tests.txt`.

## 2026-10-20 Seamless ROI round 3: lease-scoped probes and owner queue

- Delegated Windows software work on `codex/seamless-roi-probes`, based on
  `8b4207f` with this entry's changes initially uncommitted. No lab host,
  serial/bridge, motor, HIL, service activation, deployment or remote Git
  operation was used. Local Python is 3.14.4. Inputs were deterministic
  repository unit fixtures / fake native images; no model or plant was run.
- `jetson/deepstream/pipeline.py` now constructs the identical camera/RTP
  element description for on/off, with ordinary tracker/primary-src metadata
  placement. `roi_pipeline.py` installs only that ordinary metadata callback
  at construction: no ROI per-frame/per-packet/event probe or owner queue.
  Idle `_metadata_probe` branches call no ROI handlers/wrapper. Cached
  capability is included in the existing snapshot copy; source freshness is
  stored by ordinary metadata for both flags and sampled by the control timer.
  The 10 ms command timer / 10 Hz status publisher remain, so this is a proof
  about added frame/packet callbacks and graph layout, not total CPU equality.
- A selecting lease temporarily blocks the metadata source, inserts the
  queue, moves metadata to its RGBA owner and attaches routing/GPU-entry probes.
  Encoder/return BUFFER_LIST probes exist only during the live selecting
  window, not while locked. Exact completed return identities are bounded to
  128 entries per window; unmapped/early seeds get an explicit warm-up refusal.
  Late callbacks keep the old mapper and cannot publish into a later window.
- At completed lease/lock/catch-up, mux admission drains, the ordinary source
  pad blocks and a serialized owner retirement releases native/cache resources.
  After queue-src IDLE acknowledgement, GLib stops/removes the queue, restores
  normal metadata and removes all ROI probes/blocks. Expiry without video,
  dropped-metadata bounded drain, loss without a following frame, transitions
  during shutdown and a new lease during removal have deterministic coverage.
  `roi_runtime.py` retirement rejects queued old-window seeds even when video
  stops with a heartbeat/seed still pending. Native teardown faults remain
  visible. GPU bypass, selector authority, cache and quality gates remain.
- `rpi/operator_display.py` and `tools/check_seamless_roi.py` bootstrap the first
  lease from fresh session-scoped status, avoiding dependence on an idle return
  identity. The editor may open during warm-up; a seed still requires exact
  displayed identity. Preview availability preserves lamp-powered GPIO12
  sampling during warm-up/after loss, so readable OFF can select again. Managed
  fallback/trial identity gates are preserved. Base/default seamless ROI stays
  **false**. `docs/visual_lock.md` contains the code-path argument, lifecycle
  fields and reviewer off/on/off/on 60 s camera A/B, plus returned-idle and
  repeated selection/expiry/release/loss checks in the same process.
- Verification on this machine:
  `python -m pytest -q tests/test_seamless_roi.py --tb=short` -> **63 passed,
  1 skipped**. The explicit skip is the new real-GStreamer synthetic queue
  insert/remove/reopen test because PyGObject is absent; it uses no GPU,
  hardware or real sockets and must pass on a suitable reviewer machine.
  `python -m pytest -q --continue-on-collection-errors --tb=short` -> **1447
  passed, 58 skipped, 9 failed, 8 collection errors**, 20 subtests, 177.09 s.
  An untouched `git archive HEAD` baseline -> **1420 passed, 58 skipped, the
  same 9 failed and 8 collection errors**, 20 subtests, 175.18 s. Failure/error
  names match exactly: two Windows temp-path casing assertions, five missing
  Pillow tests, missing trimesh and absent historical gimbal-fit report;
  collection has four missing gi and four missing Pillow imports. Baseline's
  historical-Git-comparison skip is replaced by the candidate's new Gst skip.
  After preserving preview lamp sampling and adding the loss/reselection
  assertion, final `python -m pytest -q tests/test_seamless_roi.py tests/test_roi_panel_workflow.py --tb=short`
  -> **68 passed, 1 skipped**.
  Default-off and explicit-on RTP/local-camera runtime `--check`, reviewer CLI
  `--help`, changed-module compileall and `git diff --check` pass without
  opening sockets, video or control. Logs remain under Windows Temp:
  `idcs-seamless-roi-probes-unit.txt`,
  `idcs-seamless-roi-probes-final-panel.txt`,
  `idcs-seamless-roi-probes-final-full.txt`,
  `idcs-seamless-roi-probes-baseline-msr9k3qj/pytest.txt` and
  `idcs-seamless-roi-probes-check-dhz3vsq6/`.
- Acceptance is limited to software contracts and idle construction. Real
  GStreamer/DeepStream dynamic relinking, NVMM/native lifetime, Pi behavior,
  return continuity and Jetson latency remain reviewer gates. No FPS, GPU
  timing or hardware acceptance is inferred from these results.

## 2026-10-20 Seamless ROI round 4: isolated faults and explicit native owner

- Delegated local review candidate on `codex/seamless-roi-lifecycle`, based on
  `0af9389e82d0c8fa7327e3777c25878ab409f0c6`; changes were uncommitted during
  verification. Host: this Windows workspace, Python 3.14.4. Inputs: deterministic
  fake NVMM images/backends, fake Gst graph/threads, fake helper sockets/clocks.
  No model/plant or GPU was run. No lab hosts, serial/RS485/bridge, motors, HIL,
  deployment, activation, remote Git operation or data upload was used.
- The lead supplied a passing Jetson round-3 idle A/B: off 60.20/60.21 fps,
  on 60.20/60.19 fps; infer+metadata p50/p95 11.58/13.30 vs 11.66/13.37 ms;
  decode-to-infer p50 2.65 vs 2.30 ms. The subsequent helper failed immediately
  on pre-handshake IMMEDIATE/NOBLOCK send; ROI teardown then failed its thread
  assertion and was promoted into a fatal pipeline outcome. Those bench
  observations were supplied with this task, not reproduced here.
- `jetson/deepstream/roi_runtime.py` gives each attached workflow one lazy
  single-thread native executor. Cloning/borrowing, VPI creation/update,
  cancellation, expiry, retirement and destruction share that context. RGBA
  callbacks synchronously retain their GstBuffer until native completion;
  the GLib timer submits at most one outstanding asynchronous service task.
  No Gst custom event or IDLE callback is assumed to execute on a frame thread.
  Retirement acknowledges and joins the worker before removing the temporary
  queue; no worker exists in initial or restored idle. Release/abort cleanup
  completes before reopening YOLO. Shutdown drops new routed frames while
  native work closes, preventing inference from overlapping teardown.
- `jetson/deepstream/roi_pipeline.py` contains callback/attach/cleanup faults,
  withdraws ROI, publishes terminal reasons and restores the ordinary path.
  Partial attach rollback preserves the existing metadata probe; failed queue
  stop falls back to pad deactivation before unlinking. Cleanup attempts every
  remaining pixel/session/log/report despite individual errors and does not
  retry uncertain native destructors. `pipeline.py` no longer quits the main
  loop or overwrites the pipeline outcome for ROI faults; ordinary metadata is
  installed before optional ROI construction. Genuine bus/source failures keep
  their normal semantics. Errors remain logged and visible through status.
- The matching session/selection lease now renews through pending/tracking;
  client abandonment expires a lock after 500 ms, including without a new
  video frame. The 15 s absolute bound still applies to unseeded selection.
  Cache copying/identity probes remain gated to selecting, never to locked
  heartbeat traffic. Unseeded terminal status includes `terminal_selection_id`.
  `rpi/operator_display.py` renews the lock lease and explicitly retires its ID
  on release/loss so immediate readable-OFF reselection creates a fresh ID.
  This client change must accompany the runtime during reviewer validation;
  an older client stops renewing at seed and its lock will now time out.
- `tools/check_seamless_roi.py` keeps IMMEDIATE but uses a 2 s bounded blocking
  send, renews the same lease through lock and attempts release then cancel on
  every error/interrupt. Cleanup intent is recorded before attempting a seed
  send. Failed cleanup delivery is explicit; PUSH queueing is not runtime
  acknowledgement. Bounded linger allows queued cleanup to drain.
- Final focused verification:
  `python -m pytest -q tests/test_seamless_roi.py tests/test_check_seamless_roi.py tests/test_managed_visual_lock.py tests/test_operator_agent.py tests/test_deepstream_runtime.py tests/test_return_frame_identity.py tests/test_roi_panel_workflow.py --tb=short`
  -> **209 passed, 1 skipped**, 6.75 s. This includes all final display changes,
  shutdown admission and unseeded-terminal request scoping. The skip is actual synthetic
  GStreamer queue integration: PyGObject is unavailable on this machine.
  Fake-thread tests distinguish GLib, fake Gst caller and native worker for:
  expiry before any frame, selecting-cache expiry, cancel during warm-up,
  client loss while locked, release during blocked catch-up, EOS and shutdown.
  Every fake native creation/use/close uses one worker; 60 normal metadata
  callbacks flow after restoration. Fault tests cover queue creation/link/
  start/stop, probe/sideband attach, cache copy, seed, lock, selector, metadata,
  pixel/session destruction and retirement. Helper tests cover delayed peer,
  send failures, errors before/after seed, interruption and cleanup failure.
- Full suite:
  `python -m pytest -q --capture=sys --continue-on-collection-errors --tb=short`
  -> **1478 passed, 58 skipped, 9 failed, 8 collection errors**, 20 subtests,
  177.92 s. An untouched `git archive` of the base with a local Git-directory
  reference, running the default-capture equivalent, produced **1447 passed,
  58 skipped, the same 9 failures and 8 collection errors**, 20 subtests,
  190.15 s. Failure/error names match: two Windows path-casing assertions,
  five missing Pillow failures, missing trimesh and absent historical gimbal-fit
  report; collection has four missing gi and four missing Pillow imports.
  The earlier default-capture candidate run also had a Windows Git subprocess
  stderr-handle failure (WinError 6/50); that test passes alone and with
  `--capture=sys`, which removes this harness issue without skipping the test.
  Full-suite collection preceded only the final unseeded-terminal scoping fix/
  regression; the final focused command above covers it. No tests requiring
  unavailable dependencies are represented as passes.
  Logs remain under Windows Temp: `idcs-seamless-roi-lifecycle-syscapture-full.txt`,
  `idcs-seamless-roi-lifecycle-final-full.txt`,
  `idcs-seamless-roi-lifecycle-baseline-full.txt` and
  `idcs-seamless-roi-lifecycle-baseline-failures.txt`. The preserved baseline
  snapshot is `idcs-roi-lifecycle-baseline-b33c090266be4663bbca905cfe65ad09/`.
- Default-off `python -m jetson.deepstream.runtime --config configs/base --check`
  passes (digest `c6d47d1b39a47c47fd4d5300adaf2a81c3da192d9ff23c841a903712760a9de2`).
  Explicit-on RTP and local-camera check-only invocations pass, digests
  `8cb45a380f4726359935423b7c3c4b00ea4cfec2e0f3e12e261af73eaaf9a0da`
  and `dc4ba0395b2e6fffb632ec0ff90ed6689f93435eb889fdcd30311f036d709c6a`.
  Resolved reports/overlay remain in Windows Temp under
  `idcs-roi-lifecycle-check-km8y8x34/`. Helper `--help`, changed-module
  compileall and `git diff --check` pass. Default stays **false**; the idle
  graph/probe set, both-GPU-element bypass and managed fallbacks remain covered.
- `docs/visual_lock.md` describes the thread design and reviewer sequence:
  repeat exclusive off/on/off/on idle A/B (60 s each), then the 10 s single-drone
  helper (`530 247 96 72`) requiring accepted lock, selected frames and detector
  return; then kill only the helper during warm-up and accepted lock. Require
  terminal status, detached graph, empty cache, resumed selector, advancing
  return video, unchanged PID/session/SSRC, another 60 s at baseline rate and
  successful fresh explicit selection. Also review cancel, catch-up release,
  EOS and both fallback modes. None of these host procedures was executed here.
- Actual Jetson NVMM/CUDA lifetime, worker-handoff cost, real GStreamer dynamic
  relinking, Pi behavior and throughput remain bench gates, with all motors/HIL
  prohibited. A native driver hang/process abort is not recoverable by Python:
  shutdown logs a delay after 2 s and waits for acknowledgement before releasing
  EGL. No off-thread destruction, forced exit or automatic reseed hides it.

## 2026-10-21 - Seamless ROI round 5: release/reselection handover (local only)

- Base: `0bacf35` (`lab/seamless-roi-v4`); work stays on
  `codex/seamless-roi-reselect`. Verification used the dirty candidate on Windows,
  Python 3.14.4, injected monotonic time, schema-valid synthetic frames and fake
  Gst/native resources. No model/plant or physical camera was used. No lab host,
  serial/RS485/bridge/HIL/motor interface, deployment or activation was accessed.
- Reproduced the handover bug in all four removal phases. Router-side transition
  checks were insufficient: a timer/router call already submitted to the native
  executor could consume a new lease while the old graph was draining. Old
  metadata without source identity then cancelled that lease and tombstoned its
  ID, so every renewal was ignored. Abort cleanup also discarded queued control
  intent. The previous removal test did not execute late timer work.
- `jetson/deepstream/roi_runtime.py` and `roi_pipeline.py` now share a drain event
  set before mux blocking and cleared only after graph restoration. Worker-side
  service/routing/pixel processing honours it, preserving ordered control intent
  through draining/isolating/retiring/detaching. Retirement and abort discard
  old-window seeds with explicit refusal while retaining controls. Adjacent
  identical selection commands coalesce to their latest receipt, preserving
  release/cancel/seed ordering and bounding heartbeat traffic during teardown.
  Normal freshness checks resume after detachment. Queue-full refusal reports
  a selection-scoped reason and allows the same ID to retry. Explicit matching
  seed release allows same-ID reselection with a fresh seed; expiry/cancel/loss
  retain their tombstone policy. Nothing resumes the old tracker automatically.
- Owned cancellation stores request/selection/reason before clearing authority,
  emits the terminal result and queues a source-status snapshot. Queued status
  sequences are assigned in publication order with the periodic statuses.
  Pending -> acquiring no longer briefly clears both fields. An empty early
  return cannot leave ownership unexplained. Ordinary/orphan metadata while an
  ROI request owns selection ends it explicitly with
  `ROI released: frame routing ownership unavailable`, before any VPI update or
  detector-owned V2 publication. This guards the reported early-return symptom;
  its single lab occurrence was not reproduced here.
- Timing investigation found a distinct, reproducible measurement defect in
  `jetson/deepstream/pipeline.py`: one missing metadata callback leaves the old
  FIFO admission timestamp at the front, inflating every subsequent sample by
  one frame interval. The untouched base reports **28.2667 ms** twice for
  synthetic 60 Hz frames whose actual latency is **11.6 ms**. Candidate output
  is **11.6 ms** twice and one discarded input. Post-mux GstBuffer PTS now joins
  both ordinary and bypass admission to metadata; original frame-meta/source
  PTS is deliberately not used. Timing history is bounded to 128 entries;
  missing matches produce no sample, invalid/missing PTS retains FIFO fallback,
  and the report counts `discarded_infer_inputs`. Decode -> input remains FIFO.
  A real **37 ms** delay still reports 37 ms. Tests show no clones, VPI updates
  or ROI timing samples during removal despite late timer work and renewals.
  The supplied **30-37 ms** lab samples cannot be conclusively attributed from
  this machine: corrected PTS timing and actual GPU/queue profiling remain
  reviewer gates if they stay elevated. No claim of measured Jetson speedup.
- New fake-thread regressions in `tests/test_seamless_roi.py` cover all removal
  phases with and without abort, 25 deferred renewals, same/new ID release then
  immediate lease, blocked catch-up plus release/reselection, five consecutive
  locks both in one attached workflow and with full graph removal between locks
  (15 x 100 ms renewals during each drain), per-workflow native thread identity,
  all owned terminal paths, orphan/ordinary frame ownership, queued status wire
  order, and full-queue refusal/retry. Timing recovery, unknown PTS, bounded
  history and real queue delay are in `tests/test_deepstream_metadata_adapter.py`.
  `tests/test_live_config.py` now supplies a Gst buffer double with PTS.
- Final focused command:
  `python -m pytest -q --capture=sys tests/test_seamless_roi.py tests/test_check_seamless_roi.py tests/test_managed_visual_lock.py tests/test_operator_agent.py tests/test_deepstream_runtime.py tests/test_deepstream_metadata_adapter.py tests/test_return_frame_identity.py tests/test_roi_panel_workflow.py tests/test_live_config.py --tb=short`
  -> **363 passed, 1 skipped**, 37.25 s. The skip is the real synthetic
  GStreamer queue integration because PyGObject is absent. Default capture had
  the previously documented Windows Git subprocess stderr-handle failure;
  `--capture=sys` runs that test successfully. No unavailable test is a pass.
- Final full-suite command:
  `python -m pytest -q --capture=sys --continue-on-collection-errors --tb=short`
  -> **1506 passed, 58 skipped, 9 failed, 8 collection errors**, 20 subtests,
  182.72 s. The same nine failures and eight collection errors were reproduced
  in the corresponding untouched-base modules: **65 passed, 6 skipped, 9 failed,
  8 errors**, 3.72 s. Failures are two Windows path-casing assertions, five
  missing Pillow imports, missing trimesh and the absent historical gimbal-fit
  report. Collection errors are four missing gi and four missing Pillow imports.
  Baseline comparison command:
  `python -m pytest -q --capture=sys --continue-on-collection-errors --tb=short tests/test_hardware_config_preflight.py tests/test_hud_design.py tests/test_opengl_renderer.py tests/test_sim_score.py tests/test_ui_style.py tests/test_validate_gimbal_fit.py tests/test_streamer_frame_ids.py tests/test_streamer_gst_video_writer.py tests/test_streamer_hil_pose.py tests/test_streamer_sim_mount.py tests/test_tracking_reticle.py tests/test_ui_return_video.py tests/test_v2_hud_attitude.py tests/test_v2_ui_hud.py`.
  Base ZIP/directory are preserved under Windows Temp as
  `idcs-seamless-roi-reselect-base-0bacf35`; logs are
  `idcs-seamless-roi-reselect-final-full.txt` and
  `idcs-seamless-roi-reselect-base-failures.txt`. The earlier full log
  `idcs-seamless-roi-reselect-full.txt` also includes the subsequently fixed
  PTS-less settings test double; the final full run above includes its fix.
- `python -m jetson.deepstream.runtime --config configs/base --check` passes,
  default **false**, unchanged digest
  `c6d47d1b39a47c47fd4d5300adaf2a81c3da192d9ff23c841a903712760a9de2`.
  `python -m tools.check_seamless_roi --help`, changed-module compileall and
  `git diff --check` pass. Idle graph/probes, default-off configuration, both
  GPU-element bypass while locked and fault isolation remain covered.
- `docs/visual_lock.md` has the round-5 design and reviewer procedure: exclusive
  off/on/off/on idle A/B, 60 s each, then one-client **five** back-to-back locks
  roughly 1.5 s after each release (all must track), immediate Pi Select box
  after Release, then forced helper abandonment during warm-up and tracking.
  Require terminal reasons, detached graph/empty cache/resumed selector,
  unchanged PID/session/SSRC and progressing video, baseline timing after
  release and successful fresh selection. Actual NVMM/CUDA lifetime, native
  teardown cost, real GStreamer relinking, Pi behaviour and throughput remain
  lab review gates. No motors/HIL are needed or authorized for these gates.

## 2026-10-21 - Seamless ROI round 6: workflow generation isolation (local only)

- Base: `90df2dd` (`lab/seamless-roi-v5`), branch
  `codex/seamless-roi-handover`. Verification used the dirty candidate on Windows,
  Python 3.14.4, injected monotonic time, schema-valid deterministic frames and
  fake Gst/native resources. No model/plant, physical camera, lab host,
  serial/RS485/bridge/HIL/motor interface, deployment or activation was accessed.
- `jetson/deepstream/roi_runtime.py` closes admission at cancellation itself,
  before GLib enters draining. A successor lease stays in the ordered control
  queue, with adjacent renewals coalesced, until old native retirement, worker
  shutdown, queue removal and ordinary metadata restoration complete. Different
  unseeded selection IDs also require complete retirement. Explicit release
  keeps its same-ID reselect policy; cancel/expiry/loss retain tombstones. The
  window generation advances only at complete graph restoration. Native jobs,
  teardown methods, owner actions, attached probes and queued seeds capture/check
  their originating generation. Old events cannot cancel the successor, evict
  its cache, set its tombstone or acknowledge its retirement/close. A seed
  refusal sends its request result without retiring any selection. No automatic
  tracker restart/reseed or off-owner native destruction was added.
- `jetson/deepstream/roi_pipeline.py` exposes actual graph state to status reads,
  including while native work makes lifecycle return early. Queued terminal
  snapshots refresh live ownership/graph/counter fields at publication, keeping
  terminal request/selection/reason and `terminal_window_generation`. A stale
  graph snapshot, or inactive-probe snapshot with advanced routing/activation
  counters, increments `roi_counts.status_snapshot_mismatches` before correction.
  Current status names `roi_window_generation`, `roi_window_retiring` and
  `roi_selection_id`; obsolete events count as `stale_window_events`. Timer-only
  control processing no longer counts as routed `yolo_frames`/`yolo_skipped`.
- `tests/test_seamless_roi.py` reproduces admission before GLib draining for
  cancel, release, expiry and missing identity. Each regression fails on the
  archived base runtime at the premature-admission assertion (four failures),
  and passes on the candidate. Further fake-thread tests admit a successor,
  retain its cached pixels and seed, then deliver old retire, cache expiry,
  seed retirement/refusal/queued seed, owner retire/expire/service/close, Gst
  EOS/metadata and native job events. The lease/cache/tombstone survive and
  the successor actually reaches selected tracking. Existing removal-phase,
  abort, teardown-owner and fault tests remain. Five fresh leases each run for
  4 s with 100 ms renewals and 0.1, 0.5, 1.5 or 3 s gaps, both without seeds
  and with tracking. All five windows acquire cache/track in every case.
  Status regression publishes an idle snapshot after activation while its
  worker is blocked, and requires real active graph/ownership and mismatch
  evidence. A separate test distinguishes timer work from routed frame counts.
- Final focused command:
  `python -m pytest -q --capture=sys tests/test_seamless_roi.py tests/test_check_seamless_roi.py tests/test_managed_visual_lock.py tests/test_operator_agent.py tests/test_deepstream_runtime.py tests/test_deepstream_metadata_adapter.py tests/test_return_frame_identity.py tests/test_roi_panel_workflow.py tests/test_live_config.py --tb=short`
  -> **389 passed, 1 skipped**, 38.88 s. The skip is real synthetic GStreamer
  queue integration: PyGObject is absent. Tests retain identical idle graphs,
  no idle native/frame callbacks, both GPU elements bypassed while locked,
  terminal reasons, isolation of faults, and teardown on the native owner.
- Full-suite command:
  `python -m pytest -q --capture=sys --continue-on-collection-errors --tb=short`
  -> **1531 passed, 58 skipped, 9 failed, 8 collection errors**, 20 subtests,
  193.45 s. This run preceded only the final additive `roi_selection_id` status
  field and timer-count regression; the final focused command above covers
  both. The corresponding untouched-base modules reproduce **65 passed,
  6 skipped, 9 failed, 8 errors**, 4.11 s. Failure/error names match exactly:
  two Windows path-casing assertions, five missing Pillow failures, missing
  trimesh, the absent historical gimbal-fit report, and four gi/four Pillow
  collection errors. No unavailable dependency is represented as a pass.
  The baseline command uses the same 14 modules documented in the round-5
  entry. Base archive/tree and comparison logs are preserved in Windows Temp
  under `idcs-roi-handover-base-z8cstgpm/` (`admission-regression.txt`,
  `base-failures.txt`). Candidate logs are
  `idcs-seamless-roi-handover-full.txt` and
  `idcs-seamless-roi-handover-focused.txt` in Windows Temp.
- Check-only `python -m jetson.deepstream.runtime --config configs/base --check`
  passes with default **false** and unchanged digest
  `c6d47d1b39a47c47fd4d5300adaf2a81c3da192d9ff23c841a903712760a9de2`.
  Resolved settings are preserved as
  `idcs-seamless-roi-handover-config.json` in Windows Temp.
  Helper `--help`, changed-module compileall and `git diff --check` pass.
- `docs/visual_lock.md` describes the generation design, supplied round-5
  measurements (not new local measurements) and round-6 reviewer steps:
  exclusive off/on/off/on idle A/B, 60 s each; the exact no-seed probe with
  three fresh lease IDs, 100 ms renewals for 4 s, cancel and 2 s gap (all three
  must turn cache on); five back-to-back explicit locks at each requested gap
  (all five must track); and abandonment during warm-up and tracking, cancel,
  delayed catch-up release and EOS. Preserve statuses/generations/counters,
  terminal reasons, empty cache/restored graph/resumed selector, advancing
  video and unchanged PID/session/SSRC. Verify fresh selection after recovery.
  Actual Jetson timing, NVMM/CUDA lifetime, dynamic Gst recovery and Pi behavior
  remain reviewer gates; no hardware actuation is needed or authorized.

## 2026-10-21 - Seamless ROI round 7: Jetson lease and resume acceptance

- Base `8e2953cf21108b0bfdf1ed990cbd2b4eb58721f8` (`lab/seamless-roi-v6`),
  branch `codex/seamless-roi-lab`. Default `deepstream.seamless_roi` stays
  **false**. Check-only configuration digest stays
  `c6d47d1b39a47c47fd4d5300adaf2a81c3da192d9ff23c841a903712760a9de2`.
  This is a software/Jetson lifecycle qualification; no motor, serial, bridge,
  RS485, HIL, homing, step or sweep command, deployment, installed-unit/config
  edit, push, tag or PR. No Pi actuation or physical wiring qualification.
- `metadata_adapter.py` deduplicates native live objects and shadows by ID,
  preferring detector support then confidence, and protects the strict V2
  builder against duplicate stitcher output. The stitcher claims canonical
  identities before aliases, permits genuinely separated native hypotheses to
  split again, and never emits an already claimed fallback ID. The shadow
  metadata reader also deduplicates at its source. This fixes the resume-frame
  collision without suppressing two separated targets.
- `roi_runtime.py` skips unavailable source identities during **unseeded**
  selection, without copying pixels or resetting its original deadline.
  Pending/tracking requests still fail closed on unavailable identity. This
  removes the observed new-lease retirement on an ordinary frame during graph
  attachment. Admission/refusal/exit now logs the selection ID and generation.
  Status retains `lease_selection_id`, `lease_accepted`, `lease_reason` and
  `lease_window_generation` through publication-time graph refresh; unseeded
  exits immediately publish their own terminal status. Renewals stay coalesced
  and unlogged. `check_seamless_roi` waits for its own selection ID before
  seeding, records its lease, and surfaces a pre-seed termination directly.
- A metadata-probe exception ends the current workflow and withdraws capability
  until its native owner, queue and ordinary graph have completely retired.
  Two recoveries are allowed; the third metadata fault disables ROI with a
  reason. Destructor/native/graph/transport faults remain disabled when resource
  safety is uncertain. Tests exercise subsequent real fake-backend acquisition,
  full retirement, third-fault refusal and all existing generation/owner gates.
- Cold VPI acquisition initially took about 134-138 ms and the ordinary leaky
  two-frame decoded queue discarded enough following frames to trip the
  unchanged 150 ms source-gap gate. During a seed/lock barrier only,
  `roi_pipeline.py` retains up to **16 decoded frames / 400 ms**, non-leaky,
  through the existing source queue; its original settings return on release,
  loss, fault or retirement. Both off/on idle graph descriptions remain equal;
  no idle frame/packet callback or native owner was added. GPU input counters
  confirm neither primary nor tracker receives locked frames. No synthetic
  timestamp, automatic reseed, truth feedback or relaxed tracker gate.

### Hosts, preparation and preserved commands

- Git for Windows SSH (`C:/Program Files/Git/usr/bin/ssh.exe -n -o BatchMode=yes`)
  reached `idcs@140.124.39.68`; Jetson used nested
  `ssh -n -i ~/.ssh/id_ed25519_lan -o BatchMode=yes idcs@192.168.0.5`.
  Nontrivial operations were copied scripts, run by absolute path. Owners were
  checked before the build and every runtime with
  `systemctl list-units 'idcs-*' --state=active --no-pager`; initial Camera,
  shadow camera controller, operator and read-only recorder were active;
  physical/HIL owners were inactive. The managed manifest identified deploy-105.
- New folder on **both PC and Jetson**:
  `/home/idcs/Desktop/project/IDCS-trials/seamless-roi-lab-20261021/` (`T` below),
  with archive-copied branch source in `T/src`; modified files arrived as a
  separate tar overlay. No release/runtime checkout was edited. Linked engines:
  YOLO -> `/home/idcs/idcs-models/yolo/yolo26s_dataset2_e100_736_grey1280x720.engine`;
  swarm -> `/home/idcs/Desktop/project/IDCS-runtime/assets/models/swarm/swarm_policy.engine`;
  parser -> `deployments/native-assets/48eaa5e916ee4835d3998cc63dab8f3b7e3801891b3f80c56df7a20cb81f7ee3/libnvdsinfer_yolo26_parser.so`.
  These are resolved deploy-105 link targets, used read-only.
- Jetson build, from `T/src`:
  `cmake -S jetson/visual_lock/native -B build/visual-lock -DCMAKE_BUILD_TYPE=Release -DIDCS_BUILD_LIVE_SURFACE=ON -DIDCS_BUILD_TEST_SURFACE=OFF`
  then `cmake --build build/visual-lock -j4` -> **pass**, ABI4 main/live-surface
  libraries. `native-provenance.json` records all model/parser/library SHA256s.
- Source switches used the supplied kit's `set_mode.py` with the operator agent
  on 5590: original **Camera -> sim_visual_lock -> Camera**. No manual streamer
  or source-mode unit switching. `run_visual_lock_trial_guard.py` now also names
  the two managed visual-lock receiver units as software owners, so it can pause
  and restore the fallback selected by this authorized operator mode.
- Each video run used `T/sim.sh NAME DURATION` / `T/ab.sh`, a fresh
  `idcs-seamless-lab-NAME` transient unit, `RuntimeMaxSec=DURATION+120` (A/B 200),
  `TimeoutStopSec=40`, `KillMode=mixed`, UID/GID idcs, working directory `T/src`,
  `PYTHONPATH=T/src`, `PYTHONUNBUFFERED=1`, `XDG_RUNTIME_DIR=/run/user/1000`, and
  `bin/python3 -m tools.run_visual_lock_trial_guard --host jetson --output O/guard -- bin/python3 -m jetson.deepstream.runtime --config configs/base --config-extra T/seamless-on.yaml --duration-s DURATION --report O/report.json --health-file O/health.json`.
  The overlay only sets `deepstream.seamless_roi: true`. Camera A/B adds
  `configs/controller/local_camera.yaml`, omitting the ROI overlay for off.
  One receiver and one command helper at a time; no installed unit activation
  beyond the guard's scoped restoration and authorized operator mode switch.
- Exploratory transient runs `diagnostic-1/2/3` (240/240/120 s bounds),
  `acceptance-1/2` (350/140 s), then final `final-1/2` (**110 s each**) are all
  retained. Diagnostic-1/2 and acceptance-1 were ended early by SIGTERM to their
  own guard unit; their runtimes exited **0**. Every other runtime also exited
  **0**. Reports/logs document the early failures, not just successful cases:
  `diag1/diag4` cold source-gap losses, `diag2` success, `diag3` pre-seed identity
  loss, then `diag5/diag6` success after retention. `probe-matrix` ran after its
  short receiver had ended and timed out waiting for readiness; it seeded
  nothing. The first very-early `matrix-run2` lock lost to an actual source gap
  after 19 selected frames; its complete steady-source retry passed 15/15.
  Both later **final** runtimes passed their first and every subsequent lock.
  Startup/transient source gaps still terminate tracking; no gap gate was hidden.
- Guard restore attempts for managed `idcs-visual-lock-sim.service` returned a
  start-job error on some intermediate runs; the operator agent restored and
  the receiver was observed running between trials. These statuses and service
  journal are retained. Final Camera restoration was explicitly verified through
  the operator agent. The trial copy's linked swarm engine lacked its adjacent
  hash-bound normalization metadata, so runtime logged planner fallback. That
  does not feed the VPI tracker and is not learned-policy qualification.
- Session evidence generated by the kit's default ROI evidence root remains in
  `/var/lib/idcs/visual-lock/seamless/sim/` (about **14 MB** total, below its
  4 GB rotation budget). Own-trial sessions are additionally **copied**, never
  moved/deleted, to `T/native-session-evidence.tar.gz`. No recording, model,
  old trial, rollback source or deployment file was removed.

### Final Jetson acceptance numbers

The PC's task-local `acceptance.py` is one persistent test operator. It uses
truth only to choose each explicit seed box for that exact displayed source
frame/time; it supplies no ongoing tracker input. It records every status,
lease, seed and release, verifies unique published track IDs and stable GPU
input counters while locked, and waits the specified release-to-next-lease gap.
Commands used `PYTHONPATH=T/src venv/bin/python T/acceptance.py --output T/matrix-final1`
and `... --output T/matrix-final2`. Each seed runs 3 s before explicit release.

| Runtime | Gap | Tracked and detector returned | Selected frames per lock | Actual four gaps (s) |
| --- | --- | --- | --- | --- |
| final-1 | 0.5 s | **5/5** | 143, 152, 143, 146, 149 | .5073, .5050, .5016, .5065 |
| final-1 | 1.5 s | **5/5** | 155, 151, 154, 144, 148 | 1.5038, 1.5097, 1.5026, 1.5002 |
| final-1 | 3 s | **5/5** | 153, 148, 152, 145, 148 | 3.0097, 3.0095, 3.0055, 3.0038 |
| final-2 | 0.5 s | **5/5** | 139, 149, 148, 147, 147 | .5081, .5054, .5051, .5005 |
| final-2 | 1.5 s | **5/5** | 150, 145, 148, 155, 141 | 1.5050, 1.5007, 1.5065, 1.5061 |
| final-2 | 3 s | **5/5** | 140, 146, 150, 149, 146 | 3.0050, 3.0069, 3.0005, 3.0029 |

- Final runtimes: **6,271 / 6,251 frames**, **15 admissions, 15 activations and
  15 retirements each**, generations end at 15; **zero faults/roi_error**, empty
  cache, no probes or owner at exit; **return code 0 / 0**. VPI updates
  **2,231 / 2,200**; seed steps **45 / 46**. This does not claim sustained 60 Hz
  while locked: whole-run steady rates were **58.174 / 58.034 fps**.
- `PYTHONPATH=T/src bin/python3 T/probe.py` on Jetson, bounded with `timeout 30`:
  **3/3** fresh unseeded leases admitted and caches reached **16 frames each**.
  First cache-enabled status arrived after **4.249 / 1.600 / 5.906 ms**;
  100 ms renewal, 4 s selection, cancel, 2 s gap. Evidence `lease-probe.json`.
- PC `T/abandon.py` SIGKILLs its helper during selecting and during tracking:
  helper exits **-9 / -9**, each lease ends with **ROI lease expired**, full
  graph/cache cleanup after **0.807 / 1.508 s** from observed helper death.
  Subsequent fresh locks pass with **150 / 145 selected frames** and detector
  return. Evidence `abandon-*-result.json`, `after-abandon-*` and status JSONL.
- PC `acceptance.py --blank --count 1 --gaps .5 --output T/blank-run1`:
  **refused**, `seed: seed lacks texture`, **0 selected frames**, detector
  returned, next fresh locks above succeed. No runtime `roi_error`.
- Camera idle A/B: four exclusive **60 s** windows, off/on/off/on, with 15 s
  restoration gaps. Final table and comparison are recorded below.

| Window | Frames | Steady fps | Infer+metadata p50 / p95 (ms) | Decode-to-input p50 / p95 (ms) |
| --- | --- | --- | --- | --- |
| off-1 | 3,541 | 60.189 | 11.559 / 13.298 | 2.552 / 3.600 |
| on-1 | 3,542 | 60.195 | 11.646 / 13.356 | 2.226 / 3.649 |
| off-2 | 3,540 | 60.172 | 11.582 / 13.326 | 2.659 / 3.642 |
| on-2 | 3,535 | 60.200 | 11.645 / 13.333 | 2.276 / 3.643 |

On-minus-off p50: **+0.087 / +0.063 ms**, both below **0.2 ms**.
Both on windows have empty ROI counters, no cache/probes/owner, capability
true and `roi_error: null`; all four runtime exits are **0**.
The installed receiver preflight rejects a restore while the trial command
wrapper still lists its child module. Camera restore start-jobs returned **1**
while shadow-controller/operator restores returned **0**; the same symptom
appeared on the managed SIM fallback. After all wrappers exited, an explicit
operator-agent Camera switch succeeded, followed by stable status verification.
Final operator status is **camera**, not busy, motors not live; Camera video,
shadow controller and operator are active. Bridge, serial, motor controller and
HIL target are inactive. No trial unit remains active.


### Tests, provenance and limits

- Final Windows full suite:
  `python -m pytest -q --capture=sys --continue-on-collection-errors --tb=short tests`
  -> **1,537 passed, 58 skipped, 9 failed, 8 collection errors**, 20 subtests,
  **179.32 s**. Untouched-base comparison of the same 14 known failing modules
  (round-6 list above) -> **65 passed, 6 skipped, 9 failed, 8 errors**, **4.19 s**.
  Failure/error names match **exactly**: two Windows path-casing assertions,
  five Pillow failures, missing trimesh, missing historical gimbal-fit report,
  four gi and four Pillow collection errors. Unavailable dependencies are not
  counted as passes. An earlier full run exposed a separated-alias regression
  and an over-specific test call-count assertion; both were fixed before this
  final full run and final native matrices.
- Focused Windows command (round-6 nine modules plus
  `tests/test_visual_lock_live_trial.py tests/test_roi_seed_review.py`) ->
  **417 passed, 2 skipped**, **41.52 s** before the final canonical-alias fix;
  the final full suite covers that fix. Final smaller boundary run including
  `tests/test_deepstream_accepted_osd.py` -> **214 passed, 2 skipped**, **5.04 s**.
  Windows skips are missing PyGObject/gi for the real queue/videorate checks.
- Jetson task-local `jetson_tests.py`, bounded with `timeout 90`, runs
  `bin/python3 -m pytest -q tests/test_deepstream_metadata_adapter.py tests/test_seamless_roi.py tests/test_deepstream_accepted_osd.py --tb=short`
  equivalently through `pytest.main`: **184 passed**, **8.37 s**, including the
  real non-GPU GStreamer queue insert/remove/reopen test. The first plain
  absolute-path invocation hit the host's unrelated installed `tests` package
  during collection; the task-local runner scopes repository fixture imports
  without installing packages or changing system config.
- Check-only runtime/default-off config, helper `--help`, changed-module
  compileall and `git diff --check` pass. All lab commands and outputs are in
  the local task evidence's `actions.log`; PC/Jetson `*-evidence.tar.gz` preserve
  the scripts, health, reports, guard statuses, runtime logs and status traces.
  Windows evidence is preserved under `artifacts/seamless-roi-lab-20261021/`
  (including base archive/tree and suite logs). Remote task directories remain.
  `code-hashes.json` confirms all six runtime/helper modules exactly match the
  Jetson-tested bytes. `guard-restore-cause.txt` records the installed preflight's
  explicit false owners (sudo/systemd-run/guard wrappers listing the child).
- These checks qualify the scoped software ROI workflow and idle cost, not
  detector accuracy, controller tuning, cross-host transit latency, physical
  interlocks, Pi controls or hardware. Hardware hold remains in force.

## 2026-10-21 - seamless ROI v7 verified and merged (default off)

- Codex round 7 (`ea30bc1`, first round with lab access) reported 30/30
  back-to-back locks, lease probe 3/3, idle on-off +0.09/+0.06 ms.
- Reviewer re-check (`IDCS-trials/seamless-roi-verify-20261021`, own build,
  7 min run, exit 0): lease probe 3/3; 8/8 locks ~1.5 s apart (300-311
  selected frames per 6 s, detector returned each time); helper killed
  mid-lock, next lock tracked; no `roi_error`, no metadata fault. PC suite
  1625 passed, same failure set as main.
- Merged `lab/seamless-roi-v7` into integrate-99/main. `deepstream.seamless_roi`
  stays false; enabling it live (and a Pi panel Select box test in Camera
  mode) is a separate, bench-attended step.

## 2026-10-21 - deploy-107 (seamless ROI, off) on all hosts

- deploy-106 (`b18fc78`) staged only: Jetson validation failed
  `test_roi_lock_survives_late_image_metadata_but_releases_stale_receiver`
  (fake status lacked `agent_state`; PC skips the module). Fixed in `c87e023`,
  tagged deploy-107; 106 never activated, tag left in place.
- Jetson activation: stale `NRestarts=1` on idcs-visual-lock-sim from SIM trials
  refused verify (reset-failed), then plan+validate+activate passed.
- Side effect: the first attempt's DeepStream restart made PC `idcs-camera-ui`
  exit on return-stream loss with success (no restart) -> agent mode "mixed",
  Pi HUD UNAVAILABLE. Reselecting Camera fixed it. Same class as the Pi display
  exiting on video loss (proposed fix: keep UI processes alive / restart on
  video loss).
- Live: Jetson 59 fps, Pi 30 fps CAMERA, overlay p95 3.7 ms, recording on.
  `seamless_roi` false; enabling + Pi panel Select box test awaits the bench.

## 2026-10-21 - seamless ROI deployment mismatch corrected; menu hardening pending

- Root cause: PC/Jetson used deploy-109 (`5c18912`) but Pi still used deploy-107.
  Its Source & scene -> Camera / Visual lock sent `set_mode(camera_visual_lock)`,
  explicitly stopping DeepStream and starting the dedicated VPI camera owner.
  Operator logs show 12:37:36 -> 12:37:46 and 12:49:03 -> 12:49:13 transitions.
  The intended Targets -> Select box callback instead sends ROI lease/seed
  messages to the existing process. This is a deployment/UI routing issue,
  not a requirement to restart DeepStream for resident ROI.
- Activated the existing Pi deploy-109 through the managed installer. Initial
  activation refused a changed display owner (nine earlier automatic restarts);
  refreshed plan with the existing exact deploy109 config policy, revalidated
  83 tests in 4.709s, then activation/initial verify passed. No unit overrides,
  immutable release files or validation gates were bypassed.
- Returned once through the operator agent from dedicated Camera / Visual lock
  to normal Camera; readiness passed. That genuine source/SSRC change caused
  Pi `return_input` to fail `not-linked (-1)` and automatically restart once.
  Its subsequent strict managed verify correctly fails on NRestarts=1. Counter
  was retained. General source-change receiver recovery remains a separate
  known issue; do not claim an entirely clean deployment verification.
- Normal camera PID155062 and Pi display PID120252 stayed unchanged across
  five explicit three-second camera ROI acquire/track/release cycles. All five
  were accepted and returned detector ownership; selected observations:
  128,133,134,134,134. Tracker session `3e4c669567ba44d680cfd86ce77ebfb6` and
  return SSRC385895955 stayed identical. Camera restarts0 / Pi restarts1 before
  and after the repeated tests. No extra GPU/video owner or motor stack ran.
- Used an explicit textured poster region from the existing Pi compositor
  screenshot: source pixels x16,y210,w96,h150 at1280x720. No learned detection,
  SIM truth, GPIO injection, reseed or weakened quality/timing gate was used.
  Final cycle: command-to-first-selected observation129.43ms,
  release-to-detector28.69ms, maximum local perception receive gap91.47ms.
  These are short local protocol measurements, not photon/transit latency,
  moving-target accuracy, continuous60Hz or physical panel qualification.
- Evidence retained on PC outside source:
  `deployments/seamless-roi-fix-20261021/idcs-seamless-camera-20261021-01.json`
  through `-05.json`; local copies under
  `C:/Users/Lab412/idcs-dev/seamless-roi-evidence-20261021/`.
- Additional source hardening removes both managed visual-lock modes from the
  operator menu, including Simulator's nested fallback, even with stale/false
  capability or a currently active fallback. Maintenance API modes remain.
  Added regression coverage for both normal sources, no-source-command ROI
  callbacks, fallback states and capability loss. Extended the bounded check
  helper with explicit camera/source-clock, session/SSRC stability and timing
  reporting; it refuses an already active ROI workflow.
- Tests: focused Windows suite163 passed /22 skipped (missing real gi/cairo);
  all23 candidate real-menu tests pass on Pi with actual dependencies. Windows
  default pytest Temp directory was inaccessible; a fresh explicit task-only
  basetemp worked. The first isolated Pi runner needed the release cwd for
  relative config paths; corrected runner then passed. `git diff --check` passes.
- Source/doc changes are in local branch `fix/seamless-roi-menu-20261021`,
  worktree `C:/Users/Lab412/idcs-dev/seamless-roi-fix`, based on `5c18912`.
  No commit/push or new-release activation performed without explicit approval.
  Thus the existing deploy-109 camera fix is live, but additional unconditional
  menu hardening is not deployed. All physical/HIL units remain inactive.

## 2026-10-21 - Pi display receiver recovery implemented and verified, not deployed

- User requested display recovery. Existing uncommitted menu/ROI changes were
  preserved on `fix/seamless-roi-menu-20261021` based on `5c18912`; no commit,
  push, immutable-release edit or permanent service-path change was made.
- Split ReturnVideo into a persistent display/fallback/overlay/sink pipeline
  and a replaceable receiver bin containing RTP/RTCP, parse, decode and recording.
  Receiver ERROR/EOS no longer quits the application. EOS is intercepted at
  the receiver output before it can terminate the fallback. Screen/output
  errors and whole-output EOS remain explicit fatal failures.
- Fault handling clears the exact-frame join, local video freshness and ROI
  workflow, sends release/cancel and requires a fresh explicit operator lock.
  Menus stay open. Generation guards reject old receiver callbacks. Graph edits
  occur on the GLib/UI thread; replacement requires old decoder NULL ack.
  Initial receiver startup is isolated from the black/output startup too.
- Automatic rebuilds back off250ms,500ms,1s,2s,4s, then fail visibly after five
  retries. Ten healthy seconds reset the burst. Persistent failure leaves the
  UI alive, with Operations -> Reconnect video. Recovery state, attempts,
  rebuilds, generation and last error are reported. Retired RTP observers
  disconnect their bus handlers. Native recording finalization is polled,
  preserving the existing2s bound without a UI-thread sleep.
- Native trial development exposed/fixed actual Gst details: automatic bin
  ghosting captured RTP's not-yet-linked dynamic sink; explicit decoded-source
  ghosting fixes this. Input-selector pad names are allocated by the element,
  so use the actual fallback peer plus a requested live pad, not assumed indices.
  The old10fps fallback stalled on video-to-black transition with the hardware
  converter; matched30fps fallback passed. Initial failed trials01-04 and their
  source hashes/logs remain preserved, not counted as passes.
- Controlled native trials05 and07 passed with normal exit0 on the Pi,
  GStreamer1.26.2, real v4l2h264dec/v4l2convert/Wayland,640x360@30 CPU-generated
  H264/RTP. Three senders used SSRC70001/70002/70003. Two sender changes
  reproduced the real not-linked(-1) error; both recovered, as did explicit EOS
  and a posted receiver error. Final07 kept PID121641/display pipeline unchanged
  through four receiver rebuilds,150 decoded and536 output frames,19.21s total.
  Maximum output gap559.45ms includes the test's intentional500ms freshness wait.
  Every1.2s sender pause still produced at least21 fallback/output frames.
  Sender-change timings3.50/3.51s include recording finalization AND waiting for
  30 decoded frames; they are not first-frame or photon latency measurements.
- All five recorded native05 MKV segments start at0.000s, contain30/31 H264
  frames, and decode completely with the CPU h264 decoder without errors.
  Native05 recording-validation.json records each file. Final07 repeats the
  recording-enabled scenario with the final runtime bytes.
- Full operator-display/live-camera trials06 and08 passed with normal exit0.
  Trial08 PID121725 remained the same across receiver ERROR at4s and EOS at12s;
  its open menu survived both, local ROI/video gates were invalidated, and the
  20s report showed two rebuilds,30.12fps and overlay p95 9.34ms. The Jetson camera
  source was never switched or restarted. Active-lock invalidation is separately
  contract-tested; full UI trials did not inject a physical switch or live ROI.
- Each bounded trial paused only the previously active display unit and
  restored deploy-109 in finally; final07/08 also held an explicit exclusive
  Pi trial lock. GPIO process PID120170
  stayed unchanged. Final display restore PID121777. Jetson/PC source services,
  physical/HIL units and GPIO authority were not modified. Trial source is
  `IDCS-trials/display-recovery-20261021-01`; evidence is under
  `deployments/display-recovery-20261021-01` through `-08` on Pi, with native07
  and full-app08 recording the final runtime SHA256 hashes.
- Validation: Windows focused recovery/ROI/identity/RTP/recording set274 passed,
  32 skipped (missing real gi/cairo),10.48s. Real Pi managed-style unittest
  modules86 passed,5.225s. Final native/full-UI repeats qualify actual Gst usage.
  All generated files are outside source. No detector-quality, transit-time,
  physical-switch, motor or long-endurance acceptance is claimed.
- Recovery and earlier menu hardening remain uncommitted/undeployed, pending
  explicit commit approval and a clean managed release. Running services were
  restored to deploy-109, so current production still has the old recovery
  behavior until that rollout. No test owner was left running.

## 2026-10-21 - deploy-110 authorized and prepared

- User authorized deployment, testing and commit of receiver recovery and the
  preceding seamless-ROI menu hardening. Release110 is based on `5c18912`.
  No version-controlled configuration or native/model source changed.
- Added the receiver lifecycle, native RTP and Pi recording regression modules
  to managed PC/Jetson validation so subsequent deployments retain these gates.
- Final precommit Windows gate, including deployment safeguards:321 passed,
  32 optional-platform skips,10.95s. Native/full-display qualification from the
  previous entry uses the same runtime source bytes. Rollout receipt follows
  after stage, platform validation, ordered activation and live acceptance.

## 2026-10-21 - deploy-110 installed and live acceptance passed

- Runtime commit `a79a9b956bdb440d9b174bae7078b04ed527d362`, tag `deploy-110`,
  installed on PC/Jetson/Pi from their immutable IDCS-releases/deploy-110 trees.
  Local source branch is `fix/seamless-roi-menu-20261021`; the isolated PC Linux
  deployment checkout is `IDCS-wt-deploy110` (release/deploy-110). Existing dirty
  worktrees and the separate integration checkout were not reset or advanced.
- Archived the redundant Jetson live ROI override under
  `deployments/seamless-roi-fix-20261021/deploy110-jetson-overlay-before.yaml`,
  then removed it through the config agent. Base ROI remains enabled. Plans
  report zero version-controlled config differences on all roles. Parser/model
  links retain existing targets, and copied native visual-lock libraries have
  identical SHA256 hashes to deploy-109; no native/model source changed.
- Managed validation: PC402 passed/6 skipped (8 subtests,11.10s), Jetson431
  passed(16.57s), Pi86 unittest cases passed(5.223s). An early Pi activation
  invocation was safely refused before its validation receipt existed; no
  units changed. After all platform receipts passed, activation was ordered
  Pi -> PC -> Jetson, with exact unit backups and initial per-host verification.
  Repeat verification and reference audit after live tests passed all hosts.
- Updating Jetson first exercised a real sender change against the newly
  installed Pi app: not-linked(-1) triggered receiver rebuild1, not process
  exit. Deployed Camera -> Simulator/Single -> Camera then exercised rebuilds
  2 and3. Pi display PID122322 remained identical throughout, NRestarts0;
  recording stayed requested and return video recovered to28.52fps in SIM and
  30.12fps in Camera. The managed GPIO owner stayed PID122299 during acceptance.
- Three explicit three-second camera ROI locks/releases passed with128,133,133
  selected observations and detector return each time. Camera PID168302,
  tracker session02108d6cd8234cdc9460a44d5313194e and SSRC1107174390 stayed
  unchanged; camera NRestarts0. Pi PID/rebuild count stayed122322/3 during ROI.
  Command-to-first-selected273.37ms cold,127.49/133.18ms warm; release-to-detector
  30.49/43.92/2.05ms. These are local protocol timings, not display/transit bounds.
- Final authoritative manifests: all software source paths deploy-110, all
  automatic restart counters0, no source overrides. Jetson video57.96fps,
  return29.40fps, roi_error null; Pi30.29fps, overlay p95 3.07ms, receiver live.
  Current source is normal Camera. Dedicated visual-lock/SIM services and all
  physical/HIL services are inactive; the camera controller remains shadow-only.
- Evidence/coordinator/scripts are retained outside source under PC
  `deployments/seamless-roi-fix-20261021/`; live report and exact ROI reports are
  in its `deploy110-live-acceptance/`. Managed plans, tests, rollback, verification
  and audits are under each host's `deployments/managed/deploy-110/<role>/`.
  No previous releases, trials, recordings, model/native stores or useful scripts
  were deleted. No trial owner remains active.
- Code release tag is unchanged by this documentation-only receipt commit.
  No GitHub push was requested/performed. This is software rollout/recovery/ROI
  acceptance, not physical-panel, hardware, detector-quality or endurance proof.

## 2026-10-21 - real menu / simulated panel ROI acceptance exposes two blockers

- User requested the missing end-to-end menu test. Ran the actual deployed Pi
  OperatorDisplay/menu/editor against normal live Camera and resident Jetson ROI,
  with private IPC PanelState fixtures. Three separate joystick-right pushes
  opened Menu -> Targets -> Select box; simulated Select/joystick resized and
  positioned the box. Fixtures never reached operational GPIO, lamp or control
  endpoints. GPIO owner PID122299 stayed unchanged; all physical/HIL units
  remained inactive. No runtime/config source edits, commit or push were made.
- **Acceptance failed.** Deployed ReturnIdentityReceiver sets MAXMSGSIZE1024,
  but measured idle ROI status is already1139 bytes after a fresh camera start,
  growing to1649 bytes after prior trials. Side-by-side Pi subscribers received
  38/39 status messages in4s without that cap and zero with it. ZeroMQ disconnects
  the limited receiver; capability arrives through the separate operator agent,
  while ROI source freshness/exact displayed-frame identity remain unavailable.
  Prior direct Jetson protocol tests did not exercise this Pi receiver boundary.
- To isolate further faults, only the external harness substituted a bounded
  16384-byte receive limit in memory. Production release files stayed unchanged.
  One full camera cycle passed: real menu/editor, readable-OFF -> ON, accepted
  exact displayed source frame84982,3s hold with91 selected observations, then
  OFF release -> detector. Panel-ON-to-selected199.79ms; OFF-to-detector98.52ms
  in the Pi local observation clock, not qualified photon/transit latency.
  Initial ON and unreadable OFF followed by ON both correctly refused to lock.
- **Second blocker:** closing/reopening around lease retirement then yielded no
  exact frame. Subsequent trial also timed out before seeding. Jetson journal
  shows a queued successor lease admitted and cancelled in the same second;
  status remained roi_window_retiring=true with no probes/owner/transition and
  generation4. Inspection identifies an inactive-window cancellation path:
  _cancel sets retirement_requested, begin_frame refuses further work while it
  is set, but inactive lifecycle has no owner to deactivate/finish_window.
  This explains the persistent latch; targeted regression is still required.
- Proposed fixes, not implemented by this test-only request: share a bounded
  sideband message-size contract covering status/results/headers, test expanded
  statuses through the actual receiver socket, and explicitly finish cancellation
  of a never-activated window without bypassing active-owner drain/generation
  protection. Add queued select/cancel/reopen integration cases, then repeat all
  menu cycles. Do not treat the test-only cap or first successful cycle as rollout
  acceptance. Physical joystick/switch and moving-target acceptance remain open.
- Attempts01/02 preserved harness inproc-connect and then actual receive-cap
  failures;03 passed the first cycle and exposed retirement;04 confirmed the
  blocked successor. All Pi guards restored deploy-110 display. A single scoped
  camera-video restart cleared the test-induced retirement latch; camera PID
  changed168302 ->173414, shadow controller PID168317 stayed unchanged. Pi
  PID123277 recovered the resulting sender change in-process to29.98fps,
  receiver live/rebuild1, zero automatic service restarts. The deployed receive
  cap remains a known blocker; source is normal Camera, no test owner remains.
- Evidence and reusable harnesses: local
  `C:/Users/Lab412/idcs-dev/seamless-roi-evidence-20261021/`; PC
  `deployments/seamless-roi-fix-20261021/menu-e2e-results/`; original Pi artifacts
  `deployments/menu-roi-e2e-20261021-{01,02,03,04}/`. Preserved report/frame IDs,
  menu event traces, source/module/harness hashes, owner snapshots and journals.

## 2026-10-21 - resident YOLO/ROI mode rework and camera candidate checks

- In progress on fix/seamless-roi-menu-20261021 after cbfdb87; changes remain
  uncommitted and production remains deploy-110. User requested an explicit
  processing-mode switch, not another Camera/Visual-lock service transaction.
- Fixed both preceding blockers: shared 16384-byte sideband receive contract,
  tested through actual ZeroMQ; ownerless cancelled legacy windows now finish
  retirement before admitting a successor. Added revision/session-scoped mode
  commands and a Pi Targets -> Tracking mode: YOLO/ROI action. Release/loss does
  not silently switch back to YOLO. Source switching remains a separate operation.
- Candidate uses one fixed video queue/encoder path and a dedicated bounded ROI
  worker instead of dynamic graph relinking or waiting for VPI in video callbacks.
  Independent pre-OSD NVMM copies use a persistent CUDA-registered pool; no
  ordinary CPU readback. Exact source identities/times survive async completion;
  stale results cannot be relabelled as current observations. New explicit locks
  get distinct internal track IDs; arbitrary visual ROIs do not invent depth for
  parallax. V2 wire schema remains unchanged for existing consumers.
- Isolated camera snapshot03 and actual Pi menu/private panel fixtures passed
  three six-second locks/releases, then explicit return to YOLO. Tracker session
  b2f7da5024ad46b198c52d1120c159e2 stayed fixed. Pi return video measured YOLO
  30.025fps versus ROI 30.003fps; overall largest frame gap59.55ms, no receiver
  rebuild. ON-to-selected168.32/167.51/169.22ms; OFF-to-idle99.00/66.75/70.28ms,
  all Pi-local protocol timings, not photon or transit bounds. Initial ON and
  unreadable-OFF/ON refused to seed. GPIO PID122299 was untouched.
- Test-only verification of64 pooled CUDA frames against fresh EGL pixels had
  zero mismatches and zero maximum pixel difference. Native log recorded1089
  VPI updates across18s of lock holds. Worker processed1843/dropped19; test
  readbacks/warmup were enabled, so no production steady-state drop claim yet.
  Native main library SHA c0b7c0c8e5e68e13f79644c2bca77658f428ea7618518f62eff1ce3917c7e023;
  pool helper SHA8f59203925a21edcdf8fa96d2cc8b2cd0141c371077e14927c985a3857a84138.
- Snapshot03 full contracts initially failed one legacy dynamic-Gst reopen
  test; isolated rerun passed, then full rerun288 passed. This remains a recorded
  flaky legacy test, not a clean first-run result. Snapshot04 controller/panel/
  menu/agent contracts191 passed. Latest candidate retains explicit ROI locks
  when Manual is turned off, then uses the normal readable automatic gate;
  legacy isolated ROI auto suppression remains fail-closed.
- Added bounded moving-texture -> native VPI -> real observation/PID core ->
  stable software mount qualification tool. Initial trial failed before native
  tracking because standalone EGL was initialized on the producer rather than
  native owner; second exposed a test closure scoping error. Both harness faults
  are corrected, results retained, moving/control acceptance still pending.
- Trials stop only recorded software owners and restore them; physical/HIL/
  bridge/serial remain inactive. Snapshot03 guard restored deploy-110 sources,
  Pi display and unchanged GPIO owner. Source snapshots02/03/04 and evidence
  remain under IDCS-trials/resident-roi-20261021-* and deployments/resident-roi-
  runtime-20261021-03, menu-roi-e2e-20261021-07, resident-control-20261021-*.
  Coordinator/scripts/source archives also retained outside the local repo in
  idcs-dev/seamless-roi-evidence-20261021 and PC deployments/seamless-roi-fix-20261021.
- Not yet accepted: moving/controller loop, full software-SIM integration,
  no-readback cadence/endurance, physical panel/actuation. No commit, push or
  managed deployment performed in this rework; no historical assets removed.

### Resident follow-up: moving native loop and software-video integration

- Corrected standalone GPU verifier initializes/terminates EGL on the native
  owner, not the producer. resident-control-20261021-03 passed1080 frames at
  60.05Hz,1058 selected samples, zero queue drops and zero safety-zero failures.
  Decisions:851 tracking,120 safety_hold,60 manual,20 target_invalid and29
  capture_age_out_of_bounds during acquisition/startup. Localization p95
  0.610px; bearing-error p95 45.77mrad. Stable50ms software rate plant, PID2.5,
  no hardware gains, no LAN clock assumption. Previous harness failures retained.
- Snapshot04 camera / Pi menu attempt08 retained YOLO29.94/ROI29.99fps with
  no receiver rebuild, but first lock correctly failed seed texture. Saved crop
 96x151, extrema15..50, zero feature corners; earlier poster fixture is no longer
  usable in the dark. Camera acceptance of Manual-OFF retention remains pending.
  No quality gate relaxed; all guards restored deploy-110 and GPIO stayed122299.
- Further inspection corrected an initial diagnosis: existing SimRoiSelection
  already relays locked Jetson ROI on5574; Single SIM was not wholly disconnected
  from ROI. Candidate now feeds Single directly from Jetson V2, as Swarm already
  does, so normal YOLO and ROI use one visual input rather than the truth/ROI
  relay. Unit/config contracts cover all three software SIM controller templates;
  loopback intent endpoint and panel gates stay unchanged. No hardware tuning
  changes were made.
- Added deterministic textured software-video source (resident_sim_fixture)
  for transport/control checks without YOLO-recognition dependence. Snapshot05
  archive SHA4d71c529ec3fb4565bea62e2edb33e09791ea4b656b9ef390316e2bd1b6320ee.
  Pi menu tests passed including new explicit mode routing and Manual-OFF lock
  retention;159 local resident/managed/live-config tests passed;59 focused
  receiver/panel/protocol tests passed. Default Windows pytest temp directory
  was inaccessible; rerun used a new external evidence subdirectory, no deletion.
- Full PC fixture -> Jetson -> Pi menu / PC software-controller trial is in
  progress. Preserved harness faults: null optional controller values rejected
  by config schema before trial; stale fake operator receipt blocked UI readiness;
  seed fixture initially read5574, which is deliberately the ROI relay in ROI
  mode, not raw truth. Harness now uses source-frame catalog from5572 for seed
  geometry only, with matching frame ID and canonical source millisecond stamp;
  the actual seed still names the exact displayed nanosecond identity. No ongoing
  truth boxes enter the visual tracker or controller. All failed attempts restored
  prior software owners and kept physical/HIL services inactive.

### Resident acceptance receipt (software only, no managed rollout)

- Full software-video trial passed on snapshot05: PC60fps verified RTP fixture
  -> Jetson resident YOLO/ROI -> Pi actual menu/receiver -> PC real video
  controller -> stable50ms software mount. Pi private panel fixture alone
  supplied test authority, forwarded only to PC loopback; no GPIO publication,
  physical pose, bridge, serial or motor activation. One explicit seed per lock
  used source catalog geometry; ongoing VPI and control used only image-derived
  Jetson V2 observations. The PC truth/seed evidence relay was test-only and closed.
- Pi attempt12: three locks,252/180/180 selected observations across8.3/6/6s
  holds. First lock survived Manual OFF for2s, drove the software camera under
  ordinary automatic gate, then survived Manual ON. OFF released; explicit
  menu YOLO restored detection. Session986343ba1f354211a33da256a77eca05 stayed
  unchanged. ON-to-selected334.63/200.09/202.56ms (cold acquisition is finite,
  video does not wait); OFF-to-idle96.68/97.88/65.50ms, local Pi timings only.
- Return YOLO29.992fps versus ROI29.999fps,1440 decoded intervals, overall
  p95gap42.30ms/max60.96ms. No receiver rebuild, lost or late RTP packets.
  Native final report:3157 frames,2022 worker inputs processed, zero drops,
  zero pending, no worker/ROI error;1265 VPI updates. Tracking native p95
  17.45ms; worker completion lag p95 85.94ms, median17.55ms (bounded transient
  backlog, not a negligible-latency claim). Selected-frame exact truth scoring:
  1262 frames, localization p95 0.031px, VPI p95 17.50ms. Texture fixture is not
  real-drone detector-quality evidence.
- Real PC runtime:3104 ticks,101 automatic tracking ticks during the2s Auto
  interval, all on verified visual-class source observations; zero nonzero
  commands when test authority was disallowed. Median pointing-error magnitude
  first20 tracking ticks115.35mrad ->last20 8.61mrad; pose0/0 ->0.0904/0.0387rad.
  Tracking capture-age upper-end p95 78.96ms. This verifies actual networked
  perception/control plumbing, not physical gains or operational latency bounds.
- Final snapshot05 Jetson contracts346 passed(19.02s); Windows322 passed,
  24 optional platform skips(13.10s). Final fault-only teardown hardening ensures
  worker errors cannot skip pool/socket/probe cleanup; focused10 tests passed.
- Restoration audit caught a guard omission: SIM conflicts with camera.target,
  indirectly stopping its shadow controller; restoring source services alone
  left the target/shadow inactive. Preserved initial receipt, checked effective
  controller mode shadow/check-only/no motor authority, then restored ordinary
  camera.target. CameraPID214692, shadow216323, recorder167323 active on deploy-110;
  source/agent have no overrides, automatic restart counters0. GPIO122299 stayed
  unchanged; Pi deploy-110 display restoredPID126074. Physical/HIL units inactive.
  Guard inventory now includes camera.target, shadow controller and recorder;
  source overrides remain scoped to source/agent units only.
- Evidence consolidated on PC under deployments/seamless-roi-fix-20261021/
  resident-final-evidence-02 (summary, complete native shutdown journal/reports,
  three native acquisition sessions, Pi reports/events, controller trace and
  fixture truth, owner receipts and explicit restoration correction). Original
  artifacts remain in resident-roi-runtime-20261021-08, resident-sim-pc-20261021-05
  and menu-roi-e2e-20261021-12. Earlier harness failures and dark-camera refusal
  retained; no assets deleted. The first evidence copy hit socket-file warnings
  and a root-owned evidence-directory permission error; corrected collector
  copies regular Pi files and uses scoped sudo for retained native evidence only.
- Software candidate is ready for release review, not installed. Outstanding
  authority: explicit commit/deployment approval. Live camera repeat needs a
  visible textured target; physical panel/motor acceptance remains behind the
  wiring/bench hold. No restart-free physical motion or endurance claim is made.

### Final cleanup/qualification follow-up

- Snapshot06 first full Jetson run reproduced the previously recorded legacy
  dynamic-queue stall (346 passed/1 failed), despite resident live acceptance.
  Did not hide it by declaring a rerun clean. Added failure-only Gst pad/task/
  last-flow/bus diagnostics. Diagnostic-only fresh-process repetitions passed3x
  347, so the intermittent cause is not proven solely by those measurements.
- Hardened legacy removal ordering: after upstream idle blocks, unlink the queue
  inlet before setting NULL, leaving the outlet connected until the task stops.
  This isolates upstream from queue-deactivation flushing without allowing a
  live task to push into a disconnected return tail. A deterministic order
  regression asserts both conditions. Resident switching never calls this
  dynamic removal routine; its fixed queue remains in place.
- Windows legacy/resident contracts153 passed/1 optional Gst skip. Five fresh
  Jetson full-suite diagnostic runs with the exact candidate removal method
  applied in memory each passed347; logs and method source preserved under
  PC deployments/seamless-roi-fix-20261021/legacy-queue-diagnostics-02.
  This is repeated bounded evidence, not a proof that all scheduling races
  or every legacy teardown fault have been eliminated.
- An earlier ad-hoc repeated diagnostic runner omitted the repository cwd and
  produced unrelated config-path/fixture errors; its results are not source
  regressions or acceptance. Corrected to fresh processes with explicit cwd.
- Final status-only restoration check passed: ordinary Camera, busy null,
  motors_live false; Pi30.16fps/live/no receiver restart; one Jetson perception
  owner214692 and shadow controller216323, one Pi display126074, no PC trial
  source/controller. deploy-110 remains installed. Receipt is
  resident-final-evidence-02/post-restoration-check.json. Commit/deployment
  approval remains outstanding; no commit/push/managed activation performed.

- Final ordinary (no in-memory code substitution) snapshot07 Jetson validation:
  **348 passed in19.38s**; Pi menu unittest validation also exited0. Final source
  archive before this documentation-only receipt has SHA256
  4a0cfaa2cba8f3246179b89df80b49013670ca03f45c23871e70267a211fc7ef,
  staged as IDCS-trials/resident-roi-20261021-07 on PC/Jetson/Pi, not activated.
  It includes the cleanup/order regressions and reused verified native binaries
  on Jetson. Local evidence copies include the successful video/control summary,
  final restoration check and five diagnostic suite logs. Code remains dirty/
  uncommitted for review; the only difference from that archive is this receipt.

## 2026-10-21 - deploy-111 software rollout approved, preparing commit

- User replied proceed to the explicit commit/software-deploy question. Scope:
  resident YOLO/ROI mode rework, validated fixes/tests/tools/docs, PC/Jetson/Pi
  managed deployment. No GitHub push or physical motor/HIL activation authorized.
- Preflight restored Camera, busy null, motors_live false, Pi30.02fps; one
  Jetson perception owner214692 and shadow216323, one Pi display126074, no PC
  trial source/controller. Production remains deploy-110 at preparation time.
- No version-controlled YAML changes. Reviewed functional unit difference:
  Single SIM now directly subscribes Jetson visual perception via detections.yaml;
  loopback SIM intents and panel policy unchanged. Main VPI library unchanged;
  the validated surface helper has additive NVMM pool-copy/CUDA-view functions.
  Reuse only binaries whose native source matches this release and retain hashes.
- Expanded managed validation with resident-mode, receive-boundary, exact seed,
  legacy lifecycle, observation and PID-core tests, in addition to existing
  UI/operator/deployment checks. Validate all hosts before activating Pi -> PC
  -> Jetson; preserve rollback plans and never start inactive physical services.

## 2026-10-21 - deploy-111 committed, deployed and software acceptance passed

- Committed resident YOLO/ROI rework as d0e95029bc29ffbe239339a41ee9d7ae41a8af01,
  tag deploy-111, with Codex author/committer/trailer. Incremental Git bundle
  transferred to PC shared IDCS repository and clean detached IDCS-wt-deploy111;
  immutable IDCS-releases/deploy-111 staged on PC/Jetson/Pi. No user branch reset,
  useful-source deletion, GitHub push or physical-motion authorization inferred.
- Native asset safeguard initially refused tracker.cpp byte mismatch. Independent
  diff --strip-trailing-cr across the complete native directory found no source
  differences: Windows trial archive was CRLF, Git release LF. External rollout
  helper now compares normalized line endings, not arbitrary whitespace/code.
  Validated snapshot07 binaries copied unchanged: main VPI SHA256
  c0b7c0c8e5e68e13f79644c2bca77658f428ea7618518f62eff1ce3917c7e023;
  additive pool/CUDA helper SHA256
  8f59203925a21edcdf8fa96d2cc8b2cd0141c371077e14927c985a3857a84138.
  Model/parser links retain their existing bytes. Asset receipts preserved.
- Managed plans: zero YAML differences. Reviewed unit change is Single SIM's
  direct visual V2 input; no physical tuning changes. Managed validation passed
  PC592/6 optional skips/8 subtests, Jetson623, Pi88 unittest cases. Existing
  resident/native candidate evidence remains in resident-final-evidence-02.
  Activated Pi -> PC -> Jetson with rollback backups, then managed verification
  and audit passed all roles. No unmanaged overrides or automatic restarts.
- Deployed real Pi menu/input-path canary (menu-roi-e2e-20261021-15) passed
  three YOLO -> ROI -> YOLO cycles. Harness replaces only the scenario and
  private panel/control/lamp endpoints; no production module/receiver overrides,
  no physical GPIO publication, no motor APIs, no additional GPU/video owner.
  Sole display guard restores installed display in finally; GPIO PID126878
  unchanged during trial. Camera229302 and shadow229317 unchanged, same
  source session4a82d20b622f4313a250b420e436786d. Return YOLO29.976fps,
  ROI29.974fps, maximum decoded gap57.95ms, receiver rebuilds0; lost/late RTP0,
  one jitter-buffer latency drop. Idle ROI correctly has no invented selection;
  explicit YOLO restores detector ownership. This is switching/video acceptance,
  not a new camera texture lock, physical panel or photon-latency measurement.
  Raw harness acknowledgement wait times start after joystick pulse completion,
  so they must not be represented as full command-to-applied latency.
- Ordinary software source acceptance passed Camera -> Simulator/Single ->
  Camera via real operator/mode agents. Pi display127141/NRestarts0 unchanged
  across source changes; receiver-only rebuilds0 ->1 ->2 handled sender changes.
  SIM YOLO and idle ROI30.30fps; same perception231935/session
  c861a790899c4a648fe18d110438c9d9 throughout processing-mode changes, with
  no added receiver rebuild. Returned Camera29.68fps. Both source transactions
  succeeded; normal camera target/shadow restored, no trial units/overrides left.
- Current Camera/YOLO is software/shadow only; physical controller, bridge,
  serial and HIL target remain inactive. Bounded native moving-texture tracking
  and actual PC software-control evidence from snapshot05 still applies to the
  committed implementation: no claim of hardware tuning, real-drone quality,
  negligible worker delay or endurance acceptance. The actual camera's previous
  dark zero-corner seed refusal remains a scene prerequisite, not concealed.
- Receipts/scripts on PC: deployments/seamless-roi-fix-20261021/deploy111-*,
  including deploy111-menu-acceptance/report.json and
  deploy111-source-acceptance/report.json. Managed host receipts and authoritative
  current manifests under deployments/managed. Local copies retained outside
  repo in idcs-dev/seamless-roi-evidence-20261021. Documentation receipt updates
  current launch/menu/controller/config-stack guidance; legacy dynamic graph and
  check_seamless_roi's release-to-detector contract explicitly marked historical.
  Documentation-only follow-up does not move the deployed code tag.

## 2026-10-21 - comprehensive resident runtime migration plan

- User requested a plan covering all features/services after reviewing the26
  services and restart-based source groups. Added
  docs/resident_runtime_migration_plan.md and a short task-reference link.
  Planning only: no application code, unit/config, service state, deployment,
  hardware, commit or push changes in this task.
- Proposed final ownership: Jetson6, PC5, Pi2 (13 roles). Jetson controller and
  fake/real/disabled bridge share the operational control path; PC renders
  selected-backend pose without a second plant/controller. Stable fake motion
  has independent SIM settings, not bench gains/F6 quantization.
- Maps all26 current services and6 groups; inventories operator/menu/panel,
  YOLO/NvDCF/ROI, planner/ranging/parallax, PID/FF, timing, HUD, score/error,
  recording, live config, serial, recovery and useful maintenance tools.
  Explicit source/processing/backend/profile generations, real stop/queue
  fencing, alignment, panel authority and requested/applied receipts prevent
  process residency being mistaken for safe motion authority.
- Added ordered P0-P7 work packages, file/module boundaries, software acceptance
  matrix, warm-source resource/plugin-reset investigation gates, bounded and
  endurance tests, unit-inventory migration and rollback/removal policy. Real
  activation remains behind the existing wiring/RS485/bench gate. No automatic
  real/fake fallback, homing, synthetic physical availability or truth-driven
  operational control is permitted by the proposed design.
- Planning identifies two important migration traps: moving SIM control onto
  Jetson adds a pose-network timing leg; old serial queues also need epoch
  fencing, not only the bridge. No unmeasured zero-latency or universal seamless
  cold model/source startup claim. Existing deployed YOLO/ROI mode switch is
  preserved rather than rebuilt.
- Plan checks: PC14 and Jetson10 service mappings exactly match installed-unit
  templates; Pi2 are retained explicitly. Relative document links resolve and
  git diff --check passes. Software tests were not rerun for this documentation-
  only change; proposed acceptance thresholds and phases are not test results.

## 2026-10-21 - merge resident ROI branch into local main

- User requested current-branch merge first, then proceed. Committed the
  comprehensive migration plan/reference/journal changes as f6c727b with Codex
  author/committer/trailer. Local main was stale but had no independent commits;
  fast-forwarded it to fix/seamless-roi-menu-20261021 at f6c727b without conflicts.
  This includes the already validated deploy-110/deploy-111 work and receipts.
- origin/main was confirmed at5c18912; only five commits are new relative to
  that shared remote. Its push URL is the internal39.68 SSH repository, not
  GitHub. The root server checkout is clean on live-config; main is not checked
  out by any listed server worktree. Existing branches/worktrees were preserved.
- Remote sync command was rejected before execution by approval review as a
  potentially unauthorized default-branch/GitHub push. No push occurred and no
  workaround was used. Shared remote main remains5c18912 pending explicit
  approval; GitHub and deployed immutable deploy-111 sources are unchanged.
- Local merge has identical code to the validated branch; documentation links,
  complete service mappings and diff whitespace checks passed. No GPU/hardware
  tests or service restarts were needed/performed for the fast-forward and plan.

## 2026-10-21 - resident normal-camera software implementation in progress

- User completed the baseline GitHub push and requested implementation of the
  normal camera path, software validation and service consolidation, explicitly
  skipping physical hardware validation. Working branch work/resident-normal-
  camera, based on3aed196. Existing deployed deploy-111 services are unchanged;
  no physical bridge, serial or HIL activation, device access or motor commands.
- Extracted the existing LiveIntentGate into device-independent jetson.motion.gate,
  retaining its legacy bridge imports/API. Initial regression baseline63 passed.
  Added strict RuntimeSelection/Token, fenced MotionIntent/Pose envelopes,
  stable first-order fake backend, resident bridge and existing assembler/PID/
  estimator composition for sensor-local camera timing. Stable SIM has no F6
  floor or bench-gain dependency. Non-real feedback explicitly reports physical
  hardware unavailable; backend switches need confirmed stop and fresh epochs.
- A subprocess import guard found eager serial loading through common package
  exports. Made common/gimbal exports lazy while preserving explicit imports.
  Fake controller/bridge imports now pass with serial/SMBus imports prohibited.
  Pose samples update the actual estimator history and retain measurement age;
  unreadable automatic permission is withheld without excluding manual control.
- Pure coordinator supports prepare/quiesce/commit/applied receipts, sessions,
  revision checks, idempotency, bounded deadlines and partial-commit failure.
  Failed proposals burn their backend epoch so later requests cannot reuse a
  generation already observed by one participant. Real activation is unavailable
  in this software protocol, not silently emulated or claimed qualified.
- Added private loopback-only resident controller and fake-motion entry points.
  Actual two-process IPC test retained both PIDs across profile/FF changes,
  produced >25 pose samples and motion, and reported no physical availability.
  Source, panel and RPC endpoints were private fixtures; all children exited
  within their bounded9s duration, no production services were replaced.
- Focused controller/bridge/coordinator tests66 passed; resident owner suite7
  passed including the real-process test. Preserved earlier fixture failures:
  missing required missed_frames/joystick_raw and wrong wire type string were
  corrected; the runtime rejects invalid V2 rather than accepting the fixture.
  Native camera/YOLO effectiveness and optical timing were not tested here.
- tools.verify_normal_camera_software replay uses exact prior-tick fake pose,
  camera-local synthetic V2 and actual shared control components. PID and FF0.5
  cases each600 ticks, zero injected safety violations,536 valid estimator ticks;
  p95 raw pointing error12.234mrad versus7.007mrad for this stable substitute.
  E-stop, auto off, unreadable contact, missing pose/frame and manual zero cases
  covered. These are not physical-gain selection or operational tracking claims.
  Local artifacts: idcs-dev/seamless-roi-evidence-20261021/normal-camera-*-01.json
  and resident-*-tests-*; failures retained, no broad cleanup.
- Added a resident recorder session owner reusing SegmentWriter/rotation/format.
  Start/stop uses independent revisions and idempotent requests, retains stream
  subscriptions, creates unique session directories and does not restart video/
  control. Recorder/legacy tests7 passed. Full service/scene/source migration,
  production real adapter/serial dispatch fencing and software rollout remain
  in progress; this is not completion of the13-service deployed topology.

## 2026-10-21 - resident software validation; native shared-ingest gate blocked

- Continued normal-camera/controller and resident-owner work without physical
  activation. Fixed profile loading of the established omitted acceleration
  setting (3.5 rad/s2 default), validated finite/bounded profiles, and verified
  configured coasting/idle-return/prediction/FF in the deterministic600-tick
  camera replay: no injected-safety violation, p95 raw error9.298mrad. CLI
  evidence includes resolved config/plant/scenario, source/content hashes,
  commit/dirty state, host/runtime and timestamp domains.
- Added transactional execution around pure coordinator state. Bridge commit
  binds an epoch but stays inhibited; only a <=100ms coordinator lease, after
  all required exact commit receipts, enables fake application. Expiry/stop
  cannot be undone by a cached commit/permit. Prepare/partial-commit failure,
  owner restart, missing lease, old-frame completion, outgoing SIM departure
  and standby are covered. RuntimePerception preserves original V2 timestamps
  and admission-time source/profile/backend tokens; old async results cannot
  be relabelled as a new session.
- Added resident scene preparation/application on the existing SimCamera,
  preserving renderer/context and pose, resetting only scene-local motion/
  score state. Extracted shared pc.video_writer and common.source_frame_ids;
  legacy pc.streamer imports remain compatible. Broader regression caught an
  accidental same-name extraction collision with common.frame_identity; its
  original tracked exact RTP joiner content was restored before operational use.
  New counter lives in its own module. Candidate trial01 is evidence only and
  must not be deployed. Added strict cross-clock pose age/epoch rejection and
  a private resident-renderer CLI with no local PID/plant integration.
- PC native OpenGL/encoder canary passed on GTX1080Ti with nvh264enc: one
  context/pipeline/RTP SSRC,60/60 encoded frame identities, no missing metadata,
 45 distinct images across source/scene/processing changes. Resident PTS uses
  running clock, including idle intervals. Extended canary02 initially counted
  initial3.13s OpenGL resource loading as a source idle interval; retained that
  failure, isolated the intended source3->5 idle boundary, and canary03 passed.
  This is not Jetson camera/RTP handover, detector or physical-motion acceptance.
- Windows regression184 passed plus3 subtests before the final native-ledger/
  departure additions; Linux PC writer/streamer/identity suites53 passed, one
  GLib deprecation warning. Private actual two-process owner tests retain PIDs
  and renew permission explicitly. All bounded local children exit; no armed
  publisher, GPU or physical device is needed for those tests.
- User explicitly approved a bounded camera-only maintenance test. New native
  input-selector/NvDCF/reset/encoder experiment uses guaranteed synthetic object
  metadata, avoiding YOLO recall as a confounder. Official installed pyds/C reset
  APIs were inspected. The guard checks physical units read-only, stops only
  previously active software units and restores those same units in finally.
  Native source helper is experimental and NOT connected to production.
- Native attempts and preserved failures (Jetson deployments root):
  resident-ingest-20261021-01 timed out124;02 ended -9 with SMMU/NVENC errors and
  Argus failure;03/04 failed closed at the drain barrier. Exact source-buffer,
  mux-batch and encoded-buffer PTS cannot be naively treated as the same key.
  Added an explicit exact mux rekey (not a fuzzy/FIFO source-identity fallback),
  normalized common NVMM pool and encoder-drain barrier. Attempt05 then passed
  camera->synthetic commit but again lost Argus and ended -11/SIGSEGV. Native
  data-plane handover is still unqualified; do not remove old services or wire
  this helper into the operator menu. A reset receipt is not safety proof.
- Stopped further live retries at this blocker. All five guard status.json
  receipts show restoration of deepstream-camera, controller-camera (shadow)
  and operator-agent. Final camera PID250777,59.661fps pipeline/29.786fps return,
  ROI error null. Argus daemon auto-restarted twice during failed tests. Physical
  controller/bridge/serial/HIL stayed inactive with no motor commands. No native
  canary remains running. Deployed source is still immutable deploy-111; only
  the expressly approved maintenance tests changed its process lifetimes.
- Full dirty snapshot03 SHA256 dbec9a5338fcceb09600b1d102b0d69e4a0bea140b44a450b7d9a2714f3b5cc4;
  native delta07 d06780108bde62668615d3961ee0238182b40756ee1b4bfd699006582837e52d.
  PC/Jetson trial directories resident-normal-20261021-* and deployments
  resident-ingest-* / resident-renderer-native-* are retained, not service
  sources. Local evidence remains idcs-dev/seamless-roi-evidence-20261021.
- Implementation/limits/remaining gates: docs/resident_runtime_implementation.md.
  Operator/PC outbound integration, real adapter/serial wire fencing, full native
  ingest/ROI retirement and managed26->13-unit migration remain incomplete.
  No new commit or GitHub push, no deployed unit/config/template edits or cleanup.
- Final local software regression208 passed plus3 subtests in36.98s, including
  exact mux completion rekey, duplicate/unmatched-buffer fault handling and
  all control/identity/renderer/owner/deployment regression selections. Three
  candidate --check entrypoints passed without hardware/GPU activation;
  git diff --check passed. The native shared-ingest failure remains a failed
  boundary regardless of these CPU/unit results.

## 2026-10-22 - checkpoint commit and continue native diagnosis

- User requested a commit and continued fixing/consolidation, clarifying that
  a software defect is work to resolve rather than a reason to end the task.
  Checkpoint includes passing software components and explicitly unqualified
  native experiments/evidence references; no claim of completed migration.
- Continue with minimal native isolation fixtures and bounded camera-only
  maintenance/restoration. Physical controller/bridge/serial/HIL remain off;
  no physical activation, GitHub push or deployment is implied by this commit.
- Checkpoint committed as156402d. Found and fixed incomplete synthetic NvDCF
  metadata (detector bbox/bInferDone), and a fixture callback shadowing the
  injection-enable flag. Sequential isolation reproduced Argus failure even
  without tracker/reset/injected objects. input-selector upstream RECONFIGURE
  on active-pad changes recreated the fixed capture session. Allow initial
  negotiation, suppress only subsequent RECONFIGURE for explicitly fixed
  capture sources; preserve other events. NvDCF retains a final async output,
  so require mux admission completion before serialized native reset rather
  than an impossible empty encoder queue. Keep old-buffer token fencing and
  exact completion accounting. Release GIL/session lock across native reset
  to let old output callbacks retire without deadlock.
- Five isolation cases passed four selections each: synthetic transport,
  synthetic tracker images, synthetic full, camera transport and camera full.
  Twenty-selection follow-up passed:494 encoded frames, no old class across
  reset, zero unmatched completions,19 suppressed capture renegotiations.
  Native acknowledgement0.44-8.98ms (not end-to-end or menu latency). Argus
  NRestarts remained3 before/after soak. Prior services restored by scoped
  guard; physical services off, no motor commands or deployed source changes.
  Evidence: Jetson deployments/resident-isolation-20261022-04 and
  resident-soak-20261022-01.json, corresponding guard status receipts.
  Snapshot01 SHA25662416331a045f80bcc9c9e244ea3fc8f3242b0946f40dd4c4fd261e9a8e799f6;
  delta03 SHA2569d7039de6d992603d966d2953dc25d235770d94e8cd1f0e66e9bf00f40f822f0;
  delta04 SHA2563ef8561f4c7ff660fbe538f54342fea4e713887b1f174b928503d61956613598.
  Native camera/synthetic component failure repaired; production camera/RTP
  identity, ROI/selector retirement and full13-role migration still pending.
- Continued beyond the isolated fix: opt-in production camera+RTP graph,
  private owner RPC and RuntimePerception publication, preserving exact V2
  identity/timestamps. Added native-owner ROI rebind/queue/cache/return-map
  retirement and persistent selector/model source-history reset. Fixed the
  hardcoded camera operator source. Profile-only changes retain target state.
  Renderer commits before incoming-source progression checks; controller last,
  bridge permission only after all exact receipts.
- Native production integration exposed and fixed generation-zero expiry on
  permanent resident callbacks and mux-ledger registration behind ROI bypass.
  Startup readiness/sampling is explicit rather than assumed from RPC socket
  availability. Failed canaries01-04 retained. Camera canary05 passed5 mode
  selections in one PID:648 sensor-identified publications/323 return frames;
  warm ack1.39-2.96ms, first matching frame18.8-55.3ms. Startup had533ms to first
  publication and560ms source age, not warm latency; controller freshness gate
  remains necessary. ROI mode tested idle here, not actual native box lock.
- Cross-host canary07 passed Camera/YOLO -> PC RTP/YOLO -> PC RTP/ROI ->
  Camera/ROI -> Camera/YOLO, same PID, exact real PC-time RTP headers,41-45
  received frames per phase. Warm ack1.37-7.21ms; first new-token frames
 32.3-56.4ms. No cross-host latency inferred without calibration. PC fixture
  first failed because x264enc is absent; replaced with installed nvh264enc,
  no OS/package/config changes. PC fixture has deterministic moving texture,
  no controller, GPIO, plant or truth publication. Native input/media test only.
- Evidence Jetson deployments/resident-production-canary-20261022-{01..07},
  corresponding guards; PC resident-uplink-20261022-02.json/guard. Snapshot
  delta09 SHA25602a854e4c53d116ba7f4e07dc64f65c3cba39cff19a6d74665aa165e9c6bb732;
  delta11 SHA25638333b81ab22d5381830d934bf1a27f64a2c2b1d1a1cdf2e3a5b8b4ee0dceda4.
  Windows366 passed/1 skipped, Linux writer/streamer25 passed (GLib warning).
  Earlier Windows GI-dependent collection and Linux external tests-package
  shadowing were harness/platform issues, not qualified passing coverage;
  platform-specific suites were rerun separately. Prior software restored;
  Argus NRestarts3 unchanged, no physical activation or production deployment.
  Continue full textured-lock/pose loop, console/coordinator integration and
  managed service migration; do not claim completed13-role consolidation.
- Committed native integration as4309d78 (no push/deployment), then continued
  to an actual texture lock. New guarded test08 exposed a real asynchronous
  ordering race: returned source-frame identity may precede that image's ROI
  worker processing. A seed was consumed on an earlier queued frame, so exact
  lookup failed. Worker now admits the seed only through its actual matching
  source-frame boundary; no nearest-frame substitute or reseed. A queued seed
  still expires within0.5s without video. Temporary legacy-window retirement
  behavior is preserved. Stale-generation queued frames cannot admit seeds.
- Actual native lock test09 passed41 selected observations, maximum horizontal
  error0.264px on a deterministic moving random-texture patch, initialized from
  exact returned identity. Three cloned NVMM images verified against fresh EGL
  pixels: zero differences. However median worker lag274.8ms/p95 285.0ms exposed
  a FIFO backlog even though native updates took17.1ms median. This passing
  geometry result was not considered adequate timing evidence.
- Added bounded steady-tracking queue coalescing: keep exact selecting/seed
  images; after seeding choose known queued images within half the unchanged
  native150ms gap budget. Real gaps, repeated/foreign identities and geometry
  changes are never hidden. Retired images release on the worker outside its
  producer mutex. Separate coalescing diagnostics distinguish intentional
  sampling from overload drops. Actual source/completion times remain intact.
- Guarded native test10 passed the full5 camera/RTP/YOLO/ROI handover phases
  plus41 actual selected texture observations. Max x-error0.0026px on this short
  controlled fixture; not real-target accuracy qualification. Worker lag fell
  to26.7ms median/34.7ms p95 (113ms maximum including cold catch-up), versus
 274.8/285.0ms. Native updates15.7ms median/19.2ms p95. Same3-image pixel check
  passed. No tracker/worker error. Guards restored previous PC/Jetson software;
  physical units remained off. Native artifacts resident-production-canary-
  20261022-{08,09,10}, corresponding guard receipts, PC uplink{03,04,05}.
  Base02 (4309d78) SHA256de325c6897d04a164f669ad0cc92d651cc0f85c05ae0528ec4b09c16faf92e18;
  delta13 SHA25628f632549a949ac1d791fc181e8a1b1f2df84dca8c6a8d8bcf64252f2098d743;
  delta14 SHA256b7d5259701feac3581928a2684f7d5a57aa6ca668c8a29be619ede4e7b0ef589.
  Subsequent coalesced-counter and stale-generation admission safeguards have
  CPU regression coverage; native test10 used the delta14 snapshot.
- Final expanded regression424 passed/1 skipped in23.63s, including panel,
  legacy-window, exact-frame, resident owner, planner and deployment contracts.
  Evidence copied to local idcs-dev/seamless-roi-evidence-20261021/
  resident-handover-evidence-20261022; original remote trials/results preserved.
  Final read-only check: prior PC mode agent and Jetson camera/shadow-controller/
  operator active, physical controller/bridge/serial/HIL inactive, Argus active
  with NRestarts3 unchanged. No native canary remains running. No push,
  production deployment, service removal or physical qualification performed.

## 2026-10-22 - continue consolidation; commit validated checkpoints

- User clarified completion remains the objective and requested checkpoint
  commits. No confirmed external blocker; prior stopping at a native test
  checkpoint was premature. Continue implementation/verification, keeping
  physical actuation excluded and obtaining separate managed-cutover authority
  before changing startup policy under existing physical service names.
- Added narrow outbound PC runtime contracts/channel/worker, independent of
  service actions or the PC's address. Commands are renderer-owner IPC or
  actual four-timestamp clock probes only; real backend, serial roles and
  motion permission are not accepted. No new network listener/deployed service
  is active at this checkpoint. The worker keeps local socket calls on its
  executor; the poll loop remains responsive during owner work.
- Bounded cancellation preserves the outstanding slot until a receipt/restart:
  timed-out old work cannot silently overtake new work or replay into another
  PC process. An already-executing call reports uncertain completion, not fake
  rollback. Poll sequence replay, peer replacement, duplicate bodies and config
  readiness are fenced. Pure/fake-owner tests plus coordinator/transaction
  regression21 passed in2.95s; actual LAN transport integration remains next.
- Added embedded outbound transport/server plus a private clock proxy, keeping
  all sockets on their owner threads. Clock replies use actual PC service
  timestamps, with no assumed offset/drift or elapsed-time retimestamping.
  Tiny clock requests bypass native-owner executor wakeup and flush their
  receipt immediately. Cold TCP handshakes may miss the existing50ms budget;
  clients retry/fail closed rather than loosening it. Private owner RPC uses
  one end-to-end deadline, not a fresh timeout after sending.
- Actual PC->Jetson LAN canary passed five shadow/software-owner transitions
  (Single, Swarm, ROI, Camera and Standby), preserving both process IDs, with
 26.0-30.6ms transaction times. All20 actual four-timestamp exchanges completed;
  median offset interval width4.81ms, below the existing15ms policy. This is
  transport evidence, not oscillator-drift qualification or video/motion
  acceptance. PC address was never configured on Jetson; PC initiated polls.
  No native video, panel publisher, installed service changes or motor access.
  Evidence: Jetson deployments/resident-pc-transport-server-20261022-01.json,
  PC resident-pc-transport-pc-20261022-01.json. Delta15 source SHA256
  bfdfa058da8341cbf77fcb65a3b5ac350416e156d5b5bdef178411897bf2788b;
  later deadline/shutdown hardening has local coverage, not this LAN snapshot.
- Added an opt-in resident console transition actor and OperatorAgent adapter.
  Existing source-scoped target selection consumes Jetson V2 catalogs in both
  Camera and SIM; transitions queue without blocking the console or invoking
  systemctl. Requested/applied state stays distinct, physical presets are
  refused, and SIM profiles do not inherit camera/bench gains. Recording/score
  commands explicitly report unconfigured adapters rather than false success.
- Windows expanded regression488 passed/1 skipped in43.00s. Linux CPU-only
  console/ROI/transport regression71 passed in6.21s using isolated trial16;
  no native graph, production service or device was started. Explicit tests
  package prevents installed Linux packages shadowing repository fixtures.
  Delta16 SHA25673ea39465ac0daab830ccd659fe8154069205351653b6476ed43ecc39b778c65.
  This checkpoint is not deployment or completed console feature parity.
- Routed opt-in resident console YOLO/ROI requests through the same runtime
  transaction as source changes. The existing console seed socket relays only
  processing requests over private loopback IPC; exact-frame seeds/leases stay
  on perception. Native revisions (which also count source retirement) are
  checked independently of runtime tracking revisions. Stale/replayed requests
  cannot mutate mode or unnecessarily stop a healthy runtime. Preparing keeps
  current video routing; all participants receive the new token at commit.
  A resident graph without a coordinator refuses local mode mutation.
- Expanded Windows regression491 passed/1 skipped in43.18s, including a real
  loopback console relay/private owner RPC with deterministic native doubles.
  Jetson CPU-only menu/owner/relay checks10 passed in6.51s. No physical owner.
- Guarded native console test01 failed its initial idle barrier: source-input
  readiness preceded native video warm-up. Kept its failure/evidence. Test
  startup now additionally requires an actually encoded return frame, not a
  guessed delay or increased handover timeout. Native test02 passed Camera
  YOLO/ROI/YOLO/ROI/YOLO through the existing console message wire: same PID,
 23-25 qualified frames/phase, warm console completion12.1-22.9ms, first
  observed new-token frame5.4-57.7ms later. No tracker lock or motion acceptance
  is inferred from this idle-mode test. Native controller/bridge roles were
  in-process software-only objects; physical services stayed off.
- Evidence: Jetson deployments/resident-console-canary-20261022-{01,02},
  corresponding guard receipts; trial17/18. Delta17 SHA256
 82d0506dffee72d6e835c581f57c2216ddf1f2c21c70b0c95f66e7febdc8388b;
  delta18 SHA256c93b8bc5f69d12788e138a44a368be7e69aa2835c5f774b38c469a82eef0d7ef.
  Guards restored all three previously active software services. Argus restart
  count remained3. Subsequent relay-error hardening has local coverage, not
  this native snapshot. No production deployment/push/service removal.
- Added explicit resident agent startup wiring: `jetson.resident_operator`
  composes the coordinator, private mode/clock relays and outbound PC server,
  starts inhibited in Standby, and reuses the existing console/config/selection
  loop. `pc.mode_agent --resident` retains the shared config participant but
  never operates legacy mode units. Until versioned unit migration is ready,
  managed config restart requests are explicitly refused, not redirected to
  old source-owner services. Default installed entry points are unchanged.
- Added opt-in config-driven resident ingest to the existing portable native
  launcher, preserving nvinfer asset materialization and both Argus/RTP inputs.
  Requires NvDCF, seamless ROI, verified headers, 1280x720 capture and distinct
  private owner/snapshot/mode endpoints. Default configs still select old mode.
  PC renderer can consume explicit read-only LAN pose; software bridge may
  export pose on a second PUB binding. Owner/intent endpoints stay loopback.
  Actual bridge activity (current token/sample age/sequence), not unit state,
  supplies SIM lamp evidence; fake feedback cannot claim hardware availability.
  Profile-only changes no longer discard source-scoped operator locks.
- Windows runtime/UI/owner regression502 passed/1 skipped in43.75s, plus197
  config/shared-config/startup checks in170.47s. CLI checks did not open GPU,
  hardware or runtime sockets. Isolated Linux four-process entry-point canary
  passed real Jetson-agent/PC-agent config readiness and outbound handshake,
  disabled Standby transaction through separate software controller/bridge,
  and clean retirement of all four children. No video/physical qualification.
  Evidence PC deployments/resident-startup-canary-20261022-01/result.json and
  per-child logs; isolated state retained at /tmp/idcs-startup-nq6s9f_b.
  Snapshot delta19 SHA2569472e2163e9f7d8ad6ad520ba4bf4871d77df281331c3c7eab0ef10e3b6735ce.
  No production units/configs modified, source removal, push or deployment.
- Follow-up health check found shadow Camera was exempt from coordinator
  participant monitoring because inhibition also describes shadow execution.
  It now checks owner PID/token/fault at100ms intervals without ever granting
  a bridge permit. Owner loss inhibits/stops; repeated preset selection is a
  no-op instead of resetting a healthy controller/target history. Focused
  transaction/menu/relay/startup regression25 passed in3.71s, no hardware.
- Added resident console recording and Swarm score commands without service
  actions. RecordingCommand is now a shared contract (old recorder import
  remains compatible). A separate bounded outbound PC lane/executor handles
  recording/score only; both ends reject mixing it with renderer/clock work.
  No new service role. Slow ancillary work cannot occupy the motion-lease or
  source-clock queue. The console actor does not set runtime busy or suppress
  target catalogs. Recording uses actual owner revisions/receipts on both
  logical hosts; partial/unconfirmed results remain explicit, without guessed
  rollback. Score reset is current software-Swarm/session scoped and executes
  on the renderer thread through existing idempotent score logic.
- Windows expanded regression508 passed/1 skipped in45.36s. Tests held PC
  recording I/O while coordinator permission stayed fresh, and exchanged clock
  probes while a separate recording lane was busy. Linux targeted checks20
  passed in3.12s (earlier trial20 checks20 passed in3.44s). No physical I/O.
- Isolated Linux entry-point canary03 passed six actual child processes:
  operator/PC agents, software controller/bridge, and two resident recorders.
  The real console wire confirmed recording on/off on both recorders without
  changing the Standby runtime epoch; all children retired cleanly. Evidence
  PC deployments/resident-startup-canary-20261022-03, including recorder session
  metadata/logs; scratch /tmp/idcs-startup-wzforxok retained. Prior canary02
  passed four-process startup with independent auxiliary connections.
  Delta20 SHA256ba54d2a1061dba25b556e758e68065d57630d40cb5e6b34471124b1e5ef2d018;
  delta21 SHA2561d20a5488f7ff8af3dd1d2dc0fd39c27e39165cc30062951335f058d44e30dca.
  No live native video/physical trial or installed service/config change.
- Restored the resident renderer's missing visual-selection-to-Swarm-score
  feedback path. RuntimePerception can be exported on an explicit read-only
  second PUB binding; PC `sim_runtime --feedback` consumes it for scoring only.
  No visual/control estimator receives truth. Feedback requires exact current
  token, source frame/time and verified PC clock identity, <=250ms same-PC
  source age, and advancing frame IDs. Unknown/replayed/retired frames drop.
- Scoring freezes projected target/aim geometry at rendering, avoiding the old
  feedback API's use of today's camera pose for an earlier box. A scored dwell
  requires clock-qualified applied tracking/coasting evidence within50ms;
  stale activity, no selection or a >100ms feedback gap resets dwell. Score
  reset retires old pending score samples without changing source/controller
  epochs. This is score bookkeeping, not physical fire or tracker feedback.
- Windows expanded regression512 passed/1 skipped in47.29s. The separate local
  legacy score/HUD test could not import Pillow; no package was installed or
  dependency failure described as a product pass. Linux scoring/camera/transport
  regression57 passed plus3 subtests in3.31s. An initial Linux provenance test
  read the host's live overlay; its fixture now isolates ambient config, and
  the full focused suite was rerun. Production config was not modified.
  Delta22 SHA25634ae00ae09f61874d60588280cf323f3eb6c39dd5c5c81eb1aab9d0c05e80226;
  delta23 SHA256b1a8ae85101170d04910755d808a6715cf34a3e6f35d9bb165b975dafa941a36.
  Evidence trial22/23 and deployments/resident-linux-tests-20261022-{07,08}.
  These are deterministic scoring/transport tests, not a live Swarm tracking
  acceptance, full software pose loop or installed service migration.
- Filled the Pi recording tri-state presentation gap: a partial/missing
  recording receipt no longer becomes a false "off" toggle or stops an
  already-running return-video tap. Unconfirmed status opens explicit Start /
  Stop choices plus per-host status; confirmed Boolean state keeps the normal
  toggle. Deterministic console/workflow regression201 passed/1 skipped in
 10.66s; focused tri-state/menu checks7 passed in1.95s. No GPIO, native video,
  recorder hardware or deployed Pi process was touched.
- Found/fixed a source-origin gap before combining the video/pose loop: RTP
  frame identity previously preserved time/ID but not the PC renderer's runtime
  epoch. A decoded old scene frame could therefore be relabelled by a newer
  input admission token. PC now retains each captured frame's immutable token
  through asynchronous encoder completion. The token participates in exact
  RTP-key/decoded-PTS correlation; mismatched/untagged PC images are dropped
  at selector output, before mux/inference/NvDCF/ROI or control admission.
- Resident header ingress has a dedicated bounded socket-owner thread so the
  decoded-admission guard never waits for metadata publication or shares a
  receiver across threads. Metadata uses the already-admitted exact header,
  not a second FIFO match. Legacy nonresident streamers/consumers are unchanged.
  Core transport now uses common.frame_identity, not its old controller copy.
  The native PC fixture obtains tokens over the tested outbound peer protocol;
  it cannot bypass the guard with fabricated/nearest-frame tags.
- Windows expanded checks516 passed/1 skipped in47.19s; focused tag/native/
  transport checks21 passed in2.37s. Guarded cross-host native canary01 passed
  all five Camera/PC RTP/YOLO/ROI phases,41-43 qualified frames per phase, plus
 37 actual textured ROI observations (max x-error0.491px on this controlled
  fixture). Steady native rate59.722fps. First matching publication followed
  commit in17.1-58.3ms. This is input-token/native ROI integration, not full
  closed-loop pose, detector effectiveness, optical latency or endurance proof.
- Evidence Jetson deployments/resident-tagged-native-20261022-01/ and guard,
  PC resident-tagged-uplink-20261022-01.json/guard (1920 encoded frames,656
  tagged headers while the fixture peer was active). Delta24 SHA256
 1b8dc35695abf1eac45978651fa5d7946866f16064a2c0a34402d669d5c4da96.
  Both guards restored previous software; Argus NRestarts3 unchanged. No
  physical services, installed configuration changes, production deployment
  or push. Later per-phase rejection-report detail is local-only at checkpoint.
- Isolated clock calibration from renderer-owner RPC, in addition to the
  existing ancillary lane. Three connections/executors remain embedded in the
  same PC/operator-agent roles, not new services. All PC lanes share one
  process-session identity. Jetson rejects clock/auxiliary lanes from another
  PC process and retains the committed renderer's namespace, so coincident
  numeric PIDs on different/restarted PCs cannot pass participant health.
  Owner work cannot occupy the actual four-timestamp exchange slot.
- Windows expanded regression518 passed/1 skipped in48.60s; focused process-
  namespace/clock/transaction tests31 passed in4.05s. A deliberately held
  renderer still allowed actual clock exchanges under the unchanged50ms
  transport policy; foreign-process clock replies were refused.
- Linux six-process startup/recording canary04 passed all three outbound lanes,
  actual process-scoped clock proxy, disabled Standby and both recorder toggles,
  then clean retirement. Real PC->Jetson LAN canary03 passed five shadow
  transitions (29.1-40.9ms) and20/20 clock exchanges; median interval width
 5.21ms. Renderer/clock process-session IDs matched. This is isolation and
  namespace evidence, not a latency improvement claim, drift qualification or
  sustained video/control acceptance. No installed services were interrupted.
- Evidence PC deployments/resident-startup-canary-20261022-04 (scratch
  /tmp/idcs-startup-5ckvho0b), PC/Jetson resident-pc-transport-{pc,server}-
  20261022-03.json. Initial LAN test02 failed because the SSH command started
  in /home/idcs rather than the trial; failure retained, rerun03 used correct
  cwd. The tool now resolves base config from its source root independently
  of cwd (local-only final fix). Delta25 SHA256
 19bcf74c65a396042a55e1981147ccbe7775706f0f8816465f7b559fea595f12.
  No GPU, panel publisher, physical activity, production config/unit changes
  or push in these clock/startup checks.

### 2026-10-22 — Resident consolidation continuation: recorder recovery

- Found a recorder recovery trap: latched disk/write errors also set the status
  query's `ok=false`, so console preflight could never obtain a usable revision
  to explicitly stop/restart after storage recovered. Status/command admission
  now stays acknowledged, with independent `healthy` and retained `error`.
  Auxiliary receipts preserve those warnings without pretending an unknown
  state is off. Failed session creation retains its fault and does not advance
  the revision. New successful recording clears the writer fault, not history
  or source/controller state.
- Focused Windows recorder/auxiliary checks12 passed in2.22s, including injected
  disk-full, explicit stop/restart, session-creation failure and partial-host
  receipt tests. Combined fixture-geometry/recorder/auxiliary checks16 passed
  in2.42s. These use temporary test storage only; no deployed recorder, retained
  recording or physical service was touched. Checkpoint is not deployment.

### 2026-10-22 — Distributed software video/pose integration

- Added an isolated controlled-texture PC source using the actual resident
  renderer/encoder/outbound clock/owner contracts. Native ROI receives one
  exact-frame seed, thereafter pixels only. Separate Jetson controller/bridge
  processes own PID/stable plant and publish clock-qualified pose back to PC.
  The test-only panel uses private loopback and refuses real-capable owners;
  no operational GPIO publisher, serial/physical command or truth observation.
- Found/fixed genuine pose freshness rejection: the clock interval's upper
  endpoint could lie just beyond an actually received fresh sample, causing
  nearly every pose to be refused. Intersect that endpoint with the original
  causal message-receipt bound; preserve oldest sample time, conservative max
  age, drift and150ms mapping lifetime. Duplicates cannot renew receipt, and
  definitely future/stale samples remain rejected. This is not guessed clock
  offset, extrapolation, relaxed age policy or artificial buffering.
- Kept all failed evidence:01 startup timeout/forced child retirement (initial
  DISPLAY override removed for the next diagnostic; causation not established);
 02/03 bad test seed coordinates/origin plus original pose rejection;04 native
  SIGSEGV during acquisition. Fixed fixture wire admission to validate integer
  pixel ROI against the exact epoch-prefixed source frame, not a local counter
  or normalized V2 box. GDB run05 completed normally, so it supplies no crash
  backtrace. CPU peers now start before the GPU graph, avoiding fork/exec from
  a live multithreaded CUDA process. Subsequent ordinary06/07 passed; this is
  not a proven root-cause resolution or endurance claim for04.
- Native05/06/07 closed the actual visual/fake-motion loop:253/247/242 tracking
  ticks, steady image-error p95 11.505/11.504/11.507mrad. Run07 recorded273 visual
  tracking observations and29 zero intents after private panel automatic OFF.
  Return to Camera/shadow preserved all four owner PIDs. Warm encoded-return
  counter30.021fps; decoded-screen gap/optical timing remain unqualified.
  Run05 PC pose-age upper-bound p95/max7.255/10.736ms. Truth stayed scoring/test
  reference only; no physical readiness or detector effectiveness inferred.
- Windows expanded regression529 passed/1 skipped in49.43s; final focused
  pose/scoring/fixture checks20 passed in1.56s. Earlier local and Linux CPU
  owner/fixture checks24 passed in13.67/11.88s. The earlier test command used
  a nonexistent test filename, failed before collecting anything, then reran
  with discovered paths; no failed invocation is counted as a pass.
- User explicitly approved scoped changed-source transfer after auto-review
  blocked full archives. Trials26-32 reuse preserved25 and overlay only listed
  changed/test files. Main code checkpoint basecc031ae (recorder checkpoint
  e2035c5 is unrelated/not needed in native fixtures). Snapshot30 SHA256
  efef88b220e1b31296de04f6d74b718be674e28c17c9f00fe2c97eb066b44cdb;
 31 93ab24ad337af0771989b2296fcb4cc8fdb40173a7de702ea5dc9126dab3a73e;
 32 9ded9d115fab0538b0964fa61b63cf7fd666a3e9ce0c505c85b0f38fa3a7fa07.
- Artifacts: both hosts' deployments/resident-pose-{pc,jetson}-20261022-01..07
  reports/guards, including startup traces and failed runs; local evidence
  resident-pose-{pc,jetson}-evidence-20261022-01.tar.gz. Every guard restored the
  previously active software, Argus NRestarts remained3, and physical units
  stayed inactive. No deployed config/unit edit, GitHub push, useful source or
  recording deletion. Continue telemetry/recovery/managed migration; short
  closed-loop success does not mean the entire13-role transition is complete.

### 2026-10-22 — Resident controller diagnostics, recording and panel ingress

- Added strict `RuntimeControlTelemetry` carrying the current token, actual
  atomic observation/intent, existing PID/FF diagnostics and clock reason,
  plus optional existing engagement/refusal event. Sequence, rate and source
  decision consistency are validated; there is no new control/effector API.
  Original capture/receive/observe/sample times remain distinct. Configuration
  digest is the bundle digest, not the separate profile digest. Latest HUD
  telemetry is still not an exact returned-video-frame join.
- The resident controller exposes optional read-only telemetry/recording PUB
  binds, nonblocking bounded queues and one serialized record per tick. Private
  real-process tests receive both streams across profile epochs with stable
  owner PIDs. `--panel` additionally permits explicit trusted-LAN ingress for
  existing Pi PUSH input; default remains loopback, no fake panel is generated,
  and operational Pi input/deployed endpoints have not been changed or tested.
- Fixed watchdog bypass: if its explicitly configured source-clock poller
  supplies no usable bounds (including drift fault), the controller cannot
  silently use its cached pose mapping. A configuration intentionally lacking
  a separate poller can still use actual qualified bridge mapping. Camera
  identity timing is unchanged. Added deterministic fault/provenance and
  record-only fire-edge tests; held fire does not repeat an engagement.
- Windows focused checks21 passed in14.70s; expanded540 passed/1 skipped in
 44.45s. Linux private telemetry/owner/recording checks32 passed in15.92s.
  Six actual isolated entry-point processes again passed config, outbound
  clock, Standby and recording on/off, then clean shutdown: PC deployments/
  resident-startup-canary-20261022-05 (scratch /tmp/idcs-startup-5tjtwgl_).
  Source33 uses approved changed-source transfer and SHA256
  bf40ebdb8d4bb4618bc76bc52ac256c2c23b5712a27aac22f19d15a850a3befa.
  No GPU/physical owner, installed unit/config edit, deployment or GitHub push.

### 2026-10-22 - Explicit resident software recovery

- Fixed restart lockout: monitoring still inhibits on owner PID/process-session
  replacement, but an explicit new transition can query/prove both local
  software owners, confirm their stops under the queried identities, then bind
  fresh prepare/commit receipts in a new epoch. No automatic re-arm or real
  backend recovery. Unknown capability permits reads only, not inferred cleanup
  writes. Receipt PIDs reject bool values and malformed peer sessions.
- Fixed optional PC dependency after Camera handoff. A departed renderer is not
  a Camera health prerequisite; a restarted inactive renderer can join a later
  SIM transaction. Unavailable outgoing software SIM may enter disabled/shadow
  Camera/Standby only after qualified fake stops. Missing PC ACK stays explicit
  in unconfirmed_departures; a returning SIM renderer must abort exactly that
  pending request before fresh preparation. Incoming SIM/active/real handovers
  cannot use this exception. Migration plan amended to describe this boundary.
- Windows transition/menu/PC/owner integration46 passed in15.36s before final
  guard cases; Linux transition/menu/coordinator36 passed in4.00s includes all
  final quarantine guards. Actual two-process restart canaries each passed two
  replacements on Windows (local evidence resident-recovery-20261022-03) and
  Linux (PC deployments/resident-recovery-20261022-02). They supply no target,
  panel publisher, video/GPU, services or physical device. Perception is an
  explicit empty double, not native source recovery evidence.
- Scoped source/test overlay34 SHA256
  d7e0bb62db3ff46d6ffdb7740dc836b7897b536246498a8a9660ac1ca8ffaece,
  copied to a fresh isolated PC trial under existing transfer approval.
  No installed deployment/config change, physical activation or GitHub push.
  Continue display adapters and remaining resident migration after checkpoint.

### 2026-10-22 - Resident PC/Pi display cohort and score path

- Added a shared read-only applied-token display adapter and explicit opt-in
  PC/Pi `--resident` paths. Only coordinator status chooses the cohort; all
  telemetry must match source/session/tracking/backend/profile. Changed epochs
  clear pose, perception, diagnostics and Pi target/error/engagement rows while
  retaining the actual physical panel sample. Old revisions/coordinators and
  duplicate/frozen samples cannot restore or renew old values. PC status polling
  is bounded/nonblocking/status-only; Pi reuses its existing console client.
- Added actual-frame-only scene/counter publication and outbound PC HUD relay
  support, with no truth targets, pose or authority in that contract. Matching
  fresh Swarm counters attach to real selected-backend display pose; Single
  error remains controller-owned. Applied ROI/YOLO indication survives the
  empty-box interval. Simulated pose draws tapes but never hardware-availability
  lamps. No receiver-owned second target boxes, ranks or target labels added.
- All ages preserve same-producer sample lag and receiver residence. Network
  transit remains unknown; no unrelated-clock subtraction, exact video join
  claim or control consumer. No fixed inbound PC address added.
- Windows expanded576 passed/4 skipped in47.42s. Linux initial suite had24
  import failures from absent PC GstVideo typelib, not an identified display
  logic fault. Deferred video import to actual Pi display startup, retaining
  its runtime dependency check; rerun112 passed/5 skipped in5.04s. Optional
  GPIO/video dependencies remain unqualified on this host.
- Headless actual OpenCV and Cairo HUDs over120 controlled one-target samples
  passed matching inventory; images were copied locally and visually inspected.
  PC p95 adapter/view1.059ms, OpenCV4.004ms, Cairo1.442ms. This is component CPU
  cost on PC, not Pi-device, dense-scene or decoded-video cadence/latency proof.
  Evidence PC deployments/resident-display-cost-20261022-02 and local
  resident-{pc,pi}-hud-20261022-02.png. Failed cost01 retained: verifier advanced
  frame IDs without its selection ID; fixed test fixture and repeated as02.
- Approved scoped overlays35 d1c1b4ffca6b57b4f39d202701a5ca50e3f9a23e58338df40f55b994fc9ba286,
 36 6ec57f54c89c2cfb9e96743fc7c0caf285afd05ac905395ba42f0317928eb184,
 38 e1e3263cca528fb0af64d09db05aacc3b54a803a913a4c6b9751fb0189a62c08.
  Sources/tests copied only to fresh isolated PC trials; installed deploy-111,
  service/config state and physical owners unchanged. No deployment or push.
  Continue managed topology/config and remaining feature parity after checkpoint.

### 2026-10-22 - Versioned resident topology and actual config consumers

- Added separate13-role candidate units (Jetson6, PC5, Pi2), not extra running
  services. Host-local software targets exclude serial; no new physical
  authorization file is created. Controller/bridge candidates are fake-only,
  but physical-named activation still needs explicit permission. Existing26
  deployed templates/manifests remain untouched.
- Added offline topology/migration receipt tool with exact26-to-13 mapping,
  cross-host PC controller/panel -> Jetson controller ownership, unknown-fragment
  rejection, retained complete rollback inventory and fresh unit artifacts.
  No install/start/stop/enable/delete/activation code is exposed by this tool.
  Actual managed retirement/rollback executor remains pending.
- Registered actual resident config modules and both renderer scene branches;
  unknown topology fails closed. Resident startup overlays/consumer receipts now
  exist for controller, fake bridge, renderer, viewers/relay and recorders.
  Unsupported hot changes stay restart-pending, never falsely applied by a
  no-op callback. Windows uses durable polling instead of unsupported Unix ZMQ
  IPC (the first focused test exposed that thread error; fixed and reran with
  thread exceptions treated as failures).
- Shared keys now follow actual topology (removed PC PID owner does not keep
  hardware gains shared). Mixed peers fail before writes; old shared-state
  files require reviewed backup/reconciliation rather than silent reuse.
  Console perception now uses strict current-token envelopes, closing a late
  tracking/backend epoch gap that source-session-only checking could miss.
- Windows expanded808 passed/4 skipped in231.69s before final shared guard;
  final topology/startup/shared87 passed in115.75s. Linux PC final87 passed in
 86.84s; Jetson37 passed in7.21s. Earlier local console regression failure was
  a test mutating the transaction behind the actor's cached status; corrected
  to execute a real same-source ROI transition, then26 passed in14.47s.
- Six-process software startup06/07 passed config/clock, Standby, independent
  recording on/off and teardown.07 uses actual resident topology handshake,
  private snapshots/ports and scratch /tmp/idcs-startup-9tr0uneu. Offline PC and
  Jetson unit verification passed; only unrelated existing host-unit warnings.
  Plans/rendered artifacts remain in deployments/resident-{pc,jetson}-{plan,
  units}-20261022-01. Approved source40 SHA256
 037e6ec0a90b059b8a4a32c3f9f12bea32213ced5a21269cb56e8b6ca0e192ce.
- No installed unit/config write, Pi deployment, GPU owner or physical service
  activation, deletion or push. Remaining work includes dynamic return routes,
  serial/real adapter software fences, cold-config coordination, managed cutover
  executor and the still-open native video/endurance/Pi-device qualification.
  Continue after checkpoint; this does not complete the13-role migration.

### 2026-10-22 - Session-scoped PC return registration

- Added typed read-only return receiver/lease contracts, actual TCP-peer address
  checking, retired PC process rejection, reconnect route discovery and an
  independent embedded coordinator renewal actor. PC return address comes from
  its outbound route, not a fixed net.pc_bind_ip; resident PC receiver likewise
  does not bind an obsolete configured PC address. Dynamic resident perception
  no longer requires/uses net.return_ip, while static mirror routes are retained.
- Native multiudpsink add/remove signals change only RTP/SR recipients. A500ms
  same-Jetson-clock lease expires on coordinator/peer loss; duplicates cannot
  renew it. No sink clearing, encoder/source/decoder rebuild, service action,
  camera/controller stop or motion authority is added. Route application faults
  remain visible. The private native owner RPC additionally bounds input size.
- Found/fixed candidate PC recorder default25571 vs unit25570 mismatch. Both
  candidate endpoints now use25570 on their own hosts. No installed endpoints
  were moved. Resident unit/config flags are opt-in, not deployed behavior.
- Windows expanded767 passed/4 skipped in105.56s before final builder assertions;
  final focused44 passed. PC focused44 passed in4.36s; Jetson44 in7.17s.
  The final parser fixture initially referenced an incorrectly named helper/
  argument; fixed to the discovered private builder, then9 passed in1.51s.
  Failed source42 archive retained but not run/deployed; source43 supersedes it.
- Native UDP route canaries passed on PC GStreamer1.28.2 and Jetson1.24.2:
 20/20 arbitrary labelled datagrams reached the protected loopback mirror in
  each PC1, PC2 and expired phase; only the intended dynamic recipient received
  each phase. This is not real Pi delivery, H264/RTCP or decoded-frame proof.
- Real LAN registration passed, recipient192.168.0.1 derived and TCP-peer checked;
  five shadow/software transactions and20 actual timestamp exchanges passed,
  median interval width4.825ms (not drift qualification). No panel publisher,
  native video, installed unit or physical device in this control-plane trial.
- Evidence deployments/resident-return-routes-20261022-01/result.json on both
  hosts, resident-return-registration-{pc,jetson}-20261022-01.json and PC server
  log. Approved changed-source41 SHA256
 535a9709a537c0f0b537aaca4a206ae7a9c79a57a7814a0205d05850f8ea6339;
  tool/test43 657f017cc995f2bef26c57d6a9f935bf516481955d3ceb34dd1d3f1091d8078f.
  No deployment, physical activation, deletion or GitHub push. Native encoded
  route/PLI/cold-readiness/endurance and remaining13-role parity still pending.

### 2026-10-22 - Serial admission/dispatch fence with protocol fake

- Added strict serial-session/bridge/token permission and timed F6 batch
  contracts. Explicit fresh epoch requires independent fresh F1 stopped status
  for all configured motors after prior actual motion writes. Enqueue/F6 ACK
  is not stop evidence. In-flight or unknown writes block handover; expired
  permission cannot renew. Revocation is not a physical stop claim.
- Added an injected real-side serial queue (no main/public permit RPC/bus open)
  and optional hook in the existing sole `_process_command` path. Scoped motion
  is checked at admission and again directly before the bus call. Latest-wins
  queues preserve stop/query priority and issue terminal cancellation receipts;
  scoped writes force a single attempt. Configured F7 cleanup is separate from
  nonzero/enable/config authority. All tests inject fake buses; installed serial
  service/legacy IPC is not yet switched to this composition.
- Caught/fixed two evidence gaps: equal-counter command IDs could collide after
  a coordinator restart (now include batch-scope digest), and the old fallback
  could label publication time as wire completion (fenced path now latches
  wire_uncertain). Typed read-only SerialRuntimeOutcome retains full token,
  bridge and actual/requested serial sessions separately from unchanged V1.
- Windows serial/bridge/F6 regression106 passed in2.73s. PC106 passed in1.41s,
  Jetson106 in1.78s; preceding component/scheduler51 passed on each host. Pure
  fence import proves no serial/SMBus/physical driver import. Timed-payload
  ceiling and stopped-sample age remain software policies, not newly qualified
  firmware expiry or mechanical-stop guarantees. Real timing/provenance,
  MKS adapter/initialization/anchoring and production serial admission remain
  pending and cannot be inferred from these fake-queue tests.
- Approved scoped source45 SHA256
 8c7ed552e49abfee67f9ed3908f64db8b2f2ffabe566e25cedabe9e416f5c800,
  fresh PC/Jetson IDCS-trials/resident-serial-20261022-45. No physical serial
  port, GPIO, motor enable/parameter/home/calibration operation, installed unit
  change, deployment, deletion or push. Continue remaining resident software
  composition/qualification after this checkpoint, not completion of migration.

### 2026-10-22 - Decoded return recipient handoff, CPU-only

- Added a bounded live OpenH264/RTP/RTCP route canary with persistent encoder
  and three CPU decoders. Actual decoded receipts qualify mirror cadence/gaps,
  cold PC2 acquisition and old/expired destination withdrawal independently.
  Source hashes, clock domain and raw local decode timestamps are retained.
- Windows27 transport/acceptance checks passed in1.93s. Final PC run03 passed:
  210/210 mirror frames,29.999fps warm,max36.67ms gap,80.72ms cold PC2. Jetson
  run03 passed210/210,29.999fps,max37.38ms gap,100.89ms cold; no encoder or
  decoder reconstruction. The fixed mirror here is loopback, not the Pi device.
- Initial PC run01 lacked x264enc; Jetson run02 lacked avdec_h264. Switched to
  installed OpenH264 encoder and explicit CPU decoder choice without installing
  packages. Retained failures. Jetson printed an OpenH264 EncodeFrame/
  cmInitParaError at EOS, despite all frames decoding and no Gst bus ERROR;
  this warning is not claimed fixed or evidence of production encoder health.
- Approved changed source/tests staged as fresh trials46/47/48. Evidence both
  hosts deployments/resident-return-route-video-20261022-03/result.json.
  No installed service/config changes, GPU/camera/physical activation or push.
  Native loaded source switching/Pi/endurance gates remain pending; continue
  source fault isolation and remaining migration work after this checkpoint.

### 2026-10-22 - Isolated input faults and native SIM without camera

- Added independently started resident input bins and scoped fault quarantine.
  Shared inference/encoder errors remain fatal. Failed inputs cannot regain
  readiness from late buffers or publish late results. Normal switches keep
  warm bins; there is no automatic driver recovery or new physical authority.
- Controlled tests found/fixed a live-selector teardown deadlock: do not set an
  individual linked input NULL from its bus handler. Fence it, retain native
  resources and close locked bins only after the parent/selector stops. Failed
  traces in resident-source-fault-20261022-01/debug01 are retained.
- Native absence testing found three additional gaps. Sensor9999 caused a Gst
  warning and fallback to camera0 (now explicit0..255 validation). Unavailable
  sensor255 emits EOS, not Gst ERROR (now intercepted per selector input before
  mux). Its inactive NV decoder required negotiation before first-frame ready
  (cold commit may prime only an unbound source, never grant a token or bypass
  an existing-source handover). Failed native runs01/02/03 retained.
- Windows explicit resident suite217 passed/3 skipped in25.51s. A broader
  whole-directory collection failed on existing missing GI/Pillow and import
  dependencies; not counted as a pass. Final focused PC52 passed in3.60s,
  Jetson52 in5.23s. CPU missing-input/ERROR/EOS canary04 passed on both hosts,
  continuing SIM91 frames per case,~30fps,max gap<=36.51ms.
- Native camera-only console canary01 passed five YOLO/ROI transitions with one
  PID and normal teardown. Native camera-absent canary04 passed five SIM modes
  with one PID and40-45 qualified frames per phase; warm first-result delays
  16.17-42.70ms,cold564.72ms. This proves native identity/mode operation, not
  decoded-return continuity, physical tracking, real driver unplug recovery or
  endurance. Source56 SHA256
  3db28540c0397405efe40ee1a97f65825355fb4f50ff77c6c7513eb2b88d5dd8.
- All bounded guards restored only the previously active software units; all
  physical controller/bridge/serial/HIL units remained inactive. deploy-111,
  installed config and units unchanged. No push/deletion. Continue decoded
  loaded-native return measurements and remaining13-role migration after commit.

### 2026-10-22 - Warm native decoded return across Camera/SIM/ROI

- Added an optional persistent CPU return decoder to the native canary, actual
  decode/marker/parser timestamps and jitter-event post times. Window boundaries
  count toward maximum gap. No fabricated timestamps, pixel truth, service
  mode switching or physical permission is introduced by this observer.
- Runs01..03 failed PTS despite good cadence. Traces distinguish progressing
  RTP keys from temporarily absent parser PTS and reconstructed/repeated CPU
  decoder timestamps during startup. The controlled warm test now requires30
  consecutive valid progressing timestamps at all three stages before warm
  switches; cold acquisition is measured separately,6s deadline,not claimed fixed.
- Native Camera console run04 passed five modes:29.473 decoded fps,max62.49ms
  warm gap,one decoder,cold startup-to-stability3.931s. Whole-run18 jitter drops
  are not omitted. Full native run01 passed Camera/YOLO -> SIM/YOLO -> SIM/ROI
  -> Camera/ROI -> Camera/YOLO with one perception PID/decoder. Warm126 frames
  over4.276s,29.466fps,max92.32ms gap,strict PTS,no warm drop events. Whole-run
  one jitter drop/7 keyframe requests and4.049s cold acquisition retained.
- Moving-texture ROI used one exact initial seed, then pixels only:35 visual
  observations,max horizontal error0.4375px.41-42 qualified metadata frames in
  each phase. Not learned-model effectiveness, physical tracking, actual Pi/
  PC decoder/network or endurance acceptance. All short/failed receipts retained.
- Windows resident221 passed/3 skipped in26.27s before final observability;
  final focused PC56 in3.51s,Jetson56 in5.11s. Source61 SHA256
  e0810c0395e1bc8737b2847e46511e3061b861b4ce116241376b7595b3746a98.
  Evidence Jetson deployments/resident-decode-native-20261022-01..04 and
  resident-decode-full-native-20261022-01, matching PC fixture/guard receipts.
- Guards restored all previously active software; physical units inactive,
  deploy-111 unchanged. Checkpoint only; continue composition/config/managed
  migration and remaining software parity. No push, deletion or deployment.

### 2026-10-22 - Separate serial queue admission from actual application

- Added explicit pending submission and actual sink-completion receipts. A real
  kind injected backend cannot claim applied by returning legacy None. Bridge
  activity stays clear until full matching completion, and late/foreign/expired
  or already-stopped work cannot reactivate it. A failed matching submission
  can fault/inhibit; completion never renews the original watchdog/permission.
- Added pure real-side serial aggregation across every configured motor using
  typed current-service wire outcomes and exact bridge/token/batch/CID scope.
  Queue ACK/F6 ACK/partial batch are not full application or stop proof. Shared
  pure CID construction removes duplicate identity logic from the bus service.
- Windows102 passed in6.59s; PC102 in3.66s,Jetson102 in4.88s,all protocol fakes.
  Pure receipt import does not load serial/physical driver. Source62 SHA256
  c5c36b3494f2bc1cf40b48c3828e0476a93b14b16787d1223a1a580c7ae817a3.
- This is a component, not a new real backend or public permit endpoint. Current
  entry points remain fake-only; real MKS composition/feedback provenance and
  managed migration are still pending. No device or installed unit touched,
  no deployment/deletion/push. Continue remaining software work after checkpoint.

### 2026-10-22 - Cutover preservation/rehearsal and long config IPC paths

- Added read-only resident migration packages: exact fragment/drop-in bytes,
  file modes, dependency-link targets, full inventory, explicit live-overlay
  and shared-marker backups. Unknown units, masks/aliases and unreviewed
  overrides refuse implicit changes. No boot enablement/config-ready state is
  silently inferred. No actual install/start/stop/enable API in this tool.
- Fresh isolated POSIX rehearsal archives/replaces/restores candidate trees;
  tests inject failure after each completed file action and retain artifacts.
  It is not crash-durable OS rollout or ACL/ownership/boot acceptance. Initial
  Windows mode roundtrips failed (Windows cannot represent Unix modes); Windows
  rehearsal now refuses before writes, package preparation remains supported.
- Captured actual PC/Jetson inventories read-only,20/14 filesystem objects;
 23/16 candidate changes successfully rehearsed/restored in new artifact
  folders. Packages deployments/resident-{pc,jetson}-migration-package-20261022-01.json,
  matching rehearsal folders and managed/resident-capture-20261022-01 inventories.
  Pi capture/test transfer permission requested separately; Pi untouched.
- Linux tests exposed and fixed a real worker crash from overlong Unix socket
  paths. Long config namespaces now use deterministic current-user0700 short
  IPC directories; short normal paths unchanged. ZMQ/path notification failures
  are visible in config_notification_error and durable polling continues.
  No TCP listener, guessed config application or permission relaxation added.
- Final Windows167 passed/7 POSIX skips in37.92s. PC172 passed/2 historical
  baseline skips in18.29s; Jetson172/2 in25.48s, unhandled-thread warnings are
  errors. One injected-fault fixture initially checked before asynchronous
  cleanup completed; fixed readiness wait and final polling/application passed.
  Isolated six-process startup08 also passed on both hosts, all children exited.
- Source65 SHA256
  8c09c0fd5340681e400c9d73199a062b7193e886e727e8b5f3f74c8173c1eb51.
  Installed units/config/source remain deploy-111; no physical activation,
  deployment, push or deletion. Continue actual normal-Camera composition and
  remaining managed migration/qualified device work after this checkpoint.

### 2026-10-22 - Normal Camera with actual resident CPU entry points

- Extended the bounded native verifier with a CPU-only fixture launched before
  GPU initialization. It uses actual controller, fake bridge, coordinator,
  PC-agent and two recorder processes, private endpoints/config namespaces,
  explicit decoder/native readiness and software capability/PID proofs. Logical
  PC/Jetson roles are co-located for this test, not deployed/cross-host parity.
- Actual console path passed Standby -> Camera and five YOLO/ROI phases with
  candidate camera settings sensor0/mode4,1280x720@60,flip2,WB3. No synthetic
  panel publisher. Run01 controller consumed115 frames/180 ticks; run02
 119/140 with no panel ingress, safety_hold and only zero shadow intents.
- Recording on/off preserves epoch. Strengthened the second run to await
  healthy writer counts and decompress both closed segments:6 progressing,
  current-token, zero-shadow records per logical host. All six child exits0.
- Run02 warm decoded30.237fps,max55.12ms gap,strict PTS/no warm jitter drops;
  cold startup-to-stability4.146s. Whole-run33 jitter drops/17 keyframe requests
  outside the accepted short window remain visible; not endurance/all-time
  latency, detector quality or tracking proof. Candidate camera config digest
 92c1b1b9db85fe7534dc42b11d04ce21d181fa6a63d703d98cf1841f91ffce4e.
- Windows resident233 passed/9 skips in25.26s before the stricter recording
  validator; final local focused21 passed. PC58 passed in5.62s,Jetson58 in7.88s.
  PC ordinary six-process startup09 passed. Source68 SHA256
 3cfdbf8cc8ac66dd2894f57f42d8351f65511875778fa8a60cd672f674892ed4.
- Evidence Jetson deployments/resident-services-native-20261022-01..02,
  matching guards, services/result.json and closed recorder segments. Final
  process audit found no fixture owners; guards restored previous software,
  physical controller/bridge/serial/HIL inactive. No deployment/deletion/push.
  Continue managed cohort/remaining software parity; Pi test permission pending.

### 2026-10-22 - Resident config presence and actual snapshot safety

- Replaced resident config's false inactive inference from legacy unit lists
  with fresh Linux boot/PID-birth/module/cwd/monotonic receipt proof. Missing,
  malformed or unmatched proof stays unknown. Custom stacks retain local
  module contracts, not installed identities; no liveness signals or restarts.
- Geometry/controller changes remain restart-required across resident owners.
  Hazardous edits require current controller PID/token plus an original fresh
  readable-OFF panel receipt. Status cannot renew receipt age; epoch changes,
  stale/unreadable/missing panel or real-capable owner refuse publication.
- Actual startup11 exposed unrelated overlay changes altering a resident's
  reported applied digest; fixed by preserving unconsumed snapshot keys and
  not calling its apply callback. Requested revision remains observable.
- Windows focused48 passed/2 skips5.32s; legacy/config120 passed53.75s.
  Final PC168 passed/2 historical skips32.32s,Jetson168/2 40.46s; unhandled
  thread warnings are errors. Six-process startup12 passed on each host:
  actual harmless hot ACK, honest custom-stack unknown, cold controller
  restart-required and unchanged applied digest, calibration refused without
  panel. All six exits0, final fixture-owner inventory empty.
- Startup10 invalid fixture cap and startup11 digest failure are retained.
  Evidence deployments/resident-config-startup-20261022-10..12-{pc,jetson},
  resident-config-{tests,startup}-20261022-71-{pc,jetson}.log. Source71 SHA256
  b3cc4f028dad0ac7aa7600899146bc02495426dd42829c3885a63e28c32a31f5.
- No installed service/config change, GPIO/device/GPU activation, deletion or
  push. Deploy-111 unchanged. Commit checkpoint then continue managed cutover;
  actual activation/Pi qualification/endurance/physical acceptance still pending.

### 2026-10-22 - Authorized isolated Pi HUD/menu and rollback checks

- User authorized changed-source transfer, headless checks and read-only
  inventory/rehearsal only. Staged clean deploy-111 tracked files plus changed
  source72 in fresh Pi trial73; no installed checkout or service changes.
  Initial whole-tree copy correctly refused an active .lgd named pipe; partial
  trial72 retained. Final copy excludes untracked runtime files entirely.
- Pi project Python had no pytest. Supplied existing PC pure test-runner code
  in isolated artifact deps, not the operational environment. Incomplete
  dependency attempts retained; final standalone import validated before use.
- Pi213 tests passed34.85s: resident HUD cohorts/ages, menus, ROI workflow,
  rendering/layout, topology and migration. No GPIO or real panel qualification.
-120 synthetic resident frames at1280x720: adapter p95 3.185ms; Pi Cairo p95
 5.241ms/max12.265ms. PC-renderer code executed on Pi p95 13.889ms/max39.178ms,
  not PC hardware evidence. Inspected both PNGs: matching sparse HUD, no added
  target boxes. Excludes decoded cadence, blending, network/optical delay and
  complete operational foreground-strip integration.
- Actual Pi read-only capture4 objects/5 changes, isolated application/rollback
  passed exact restoration. Package SHA256
 19d11b7512b9790b7fa024c48770fcbf00099be52df0a2c9bd4e61f9d90de1f5.
  PIDs126878/127141 unchanged active deploy-111,zero restarts/no overrides.
- Artifacts: Pi deployments/resident-pi-headless-20261022-74/pytest.log,
  resident-pi-hud-20261022-75 PNGs/result, resident-pi-migration-20261022-75
  package/audit/rehearsal, managed/resident-capture-20261022-75/pi/inventory.json.
  Source72 SHA256
 723f8de34b68dcc27e9fbfabb07b47c4f3036784d63622c430106ed8ee97db94.
- No deployment, GPIO/device access, restart, source/evidence deletion or push.
  Commit evidence checkpoint, then continue managed cutover implementation;
  fake physical-named unit activation still requires separate approval.

### 2026-10-22 - Durable file recovery and cross-host cutover barriers

- Added sealed file before/after snapshots with POSIX UID/GID/modes/bytes/links,
  fsynced write-ahead receipts, same-filesystem atomic placement, exact read-back
  CAS and repeatable recovery/restore. Interrupted staging evidence stays in
  its artifact tree; no unit/source/recording tree is recursively removed.
  Unsupported extended attributes/special files, linked parents, changed files
  and malformed/foreign state refuse. Explicit IDCS namespace leaves unrelated
  systemd objects alone. Host maintenance locking remains a caller requirement.
- Tests interrupt every intent/stage/rename/receipt in both directions and
  actually kill only an owned CPU writer between rename and receipt, reopen,
  complete and restore. This is process-crash proof, not power-failure proof.
  Initial harness Event lock stranded cleanup until180s timeout; removed shared
  synchronization from the intentionally killed child. Failures preserved.
- Final Windows21 passed/19 POSIX skips2.72s. PC40 passed20.58s,Jetson40
 29.74s,Pi40 47.51s. All three actual captured migration packages placed and
  restored exactly in fresh sandbox trees; no installed destination changed.
- Added injected-host cohort protocol: whole-cohort quiesce/file/reload/verify
  barriers precede any new startup. Restore confirms every host fenced and all
  baseline files/config/boot links restored before previous software starts.
  Exact package/host/cohort/operation receipts, absent real authority and scoped
  software-only maintenance/fake-unit grant required. Interrupted forward replay
  refuses guessing; explicit restore repeats all barriers. No SSH/systemctl API.
- Cohort46 tests passed Windows and PC0.57s/Jetson1.13s/Pi2.93s; each forward
  phase/host failure, each restore barrier failure, foreign proof and coordinator
  interruption covered. Concrete installed host adapters remain pending.
- Source78 SHA256
  d7cfaff09623004462e41ce48fa283f8d4d993b228ef02d9a454cc7f4908b233;
  source79 d7cb8a4c6c683f3bbe2a61ef4a8a1bb1d93a7f838a0865531023a451f4f02ec5.
  Evidence deployments/resident-files-tests-20261022-76..78-{pc,jetson,pi},
  resident-durable-rehearsal-20261022-77..78-{pc,jetson,pi},
  resident-cohort-tests-20261022-79-{pc,jetson,pi}.
- No installed service/config/boot mutation, GPIO access, physical activation,
  deletion or push. Commit checkpoint then continue actual managed host adapter
  work; old installer still cannot implicitly migrate26 ->13.

### 2026-10-22 - Concrete host unit/config file transactions

- Added HostFiles: exact reviewed IDCS fragments/overrides/links and explicit
  overlay/shared-state files; unrelated config files and Unix sockets untouched.
  Unit UID/GID, overlay contents and boot links are mandatory explicit policies;
  only the host runtime.target boot link is accepted, no serial autostart.
- Archive actual final quiesced legacy marker bytes while checking reviewed
  shared values/topology and refusing unresolved prepares/decisions/conflicts.
  Do not inherit ready=True. New peers must reconcile fresh resident state.
  Retain the original package and exact final rollback backup separately.
- A candidate-generated resident marker requires exact final record-hash review
  before transactional retirement; its bytes are retained. Interruption during
  old-marker restoration resumes safely. Runtime overlay edits refuse rollback
  overwrite rather than lose useful operator progress. Caller must establish
  whole-cohort quiescence; no service/network/physical API added here.
- Windows67 passed/31 POSIX skips3.80s. PC98 passed27.52s,Jetson98 38.46s,
  Pi98 59.16s. Actual captured packages passed sandbox-rebased unit+config
  placement/rollback on all three hosts; original/rebased hashes explicitly
  separated. No installed paths used for mutation; no boot policy inferred.
- Evidence deployments/resident-host-files-tests-20261022-80-{pc,jetson,pi},
  resident-host-files-rehearsal-20261022-80-{pc,jetson,pi}/result.json.
  Source80 SHA256
 056c26d922197c09362fa5d6b96b9d73806dfd0ba0755332fd6d4e8d35e7564c.
- No installed service/config change, GPIO access, activation, deletion or push.
  Checkpoint then continue concrete lifecycle/provenance/manifest adapters;
  full managed activation still awaits implementation and explicit authority.

### 2026-10-22 - Scoped service lifecycle and immutable source checks

- Added concrete scoped stop/start/reload adapter, not invoked against installed
  services. Requires exact package/grant/source/file review. Refuses unknown or
  replaced process/source, unit drift, real permission, unmanaged serial/physical
  bridge and standalone GPU fixture owners. Fake bridge/controller need actual
  scoped status RPC PID/capability replies. Serial excluded from new target;
  rollback only restores the previous software set, never physical permission.
- Readiness is not systemctl ACK: actual PID/module/cwd/restarts/duplicate checks
  are separate. Config/Standby/media/stability integration remains pending.
  Duplicate startup preserves verified owners instead of restarting them.
- Added read-only immutable commit/template/external-asset proof with explicit
  reviewed roles, resolved targets and streaming hashes. Requires Jetson engine,
  parser, ROI and tracker records; no ABI/model-quality/performance inference.
  Windows fstat/path ctime mismatch exposed by tests was handled only on Windows;
  production Linux metadata checks remain strict.
- Final Windows95 passed/32 platform skips5.25s. PC127 passed27.75s,Jetson127
 39.77s,Pi127 73.14s, all service operations mocked. Actual read-only parser/PID
  diagnostics passed on three hosts. Initial real Jetson target query omitted
  MainPID unlike the fake; corrected both with explicit non-process target
  semantics. Missing service PID still refuses. Failed diagnostics retained.
- Active source remains deploy-111; observed automatic restarts0; Pi PIDs
 126878/127141 unchanged. Jetson physical controller/bridge/serial/HIL inactive.
  No installed service writes, GPIO/device access, deletion, deployment or push.
- Evidence deployments/resident-lifecycle-tests-20261022-81..83-{pc,jetson,pi},
  resident-lifecycle-readonly-20261022-83-{pc,jetson,pi}.json. Source83 SHA256
 98fbc399dcef7dd92a1723f1250135a8103f0d21515376bf7239851214df9d40.
- Checkpoint then continue readiness/manifest/host-cohort dispatch and staging.
  Requested separate software-only installed cutover authority; isolated test
  permissions do not imply approval. Installed/endurance/physical gates pending.

### 2026-10-22 - Durable manifests and actual Standby readiness

- Added exact-CAS current-manifest publication with archived original bytes,
  interruption recovery and fresh owner/cohort/source/commit checks. Restoring
  previous services publishes restored-unverified metadata, not stale accepted
  PIDs. Standby, config and stable-owner proofs are mandatory separate gates.
- Missing initial file-transaction cursor is recoverable only while the actual
  destination exactly matches its sealed before snapshot. Mixed candidate
  commits refuse the whole-cohort baseline before service changes; read-only
  baseline failure no longer interrupts the working old deployment on rollback.
- Coordinator status now reports cached PID/birth/boot/source identity. Added
  status-only private Standby checks with current OS proof before and after,
  matching applied tokens, disabled/stopped bridge, absent real permission and
  no serial owner. Protocol status alone cannot claim config/stability/video.
  New-owner exclusivity also scans old modules, not merely candidate modules.
- Windows focused103 passed/28 platform skips3.51s. Source85 suite184 passed on
  PC33.06s,Jetson48.32s,Pi78.22s; startup13 passed on PC/Jetson. Source86 revised
  suite162 passed PC31.17s,Jetson44.29s,Pi71.64s; actual six-process startup14
  includes the Standby probe and passed on PC/Jetson with all exits0.
- Evidence deployments/resident-readiness-tests-20261022-86-{pc,jetson,pi},
  resident-startup14-20261022-{pc,jetson}. Source86 SHA256
  32f95d46a90a193e2e7de99b54616de813e9cba096d3125c65b8ec46f098261f.
- User explicitly approved software-only cutover AFTER remaining gates, including
  fake-only controller/bridge under existing names, serial/real permission off
  and scoped rollback to deploy-111. No installed cutover or GitHub push yet.
  Continue config/readiness/cohort composition; panel receipt gap identified.

### 2026-10-22 - Applied-config, loop progress and concrete host composition

- Added read-only ConfigProbe: complete current local software consumers, exact
  startup config digests, requested overlay digest, no pending/restart/error,
  current PID/birth/boot/source, fresh owning-loop tick and before/after OS/file
  checks. PC/Jetson shared markers now carry their local publisher identity and
  monotonic receipt; require current reconciliation, not saved ready=True.
- Pi panel now reports its actual original immutable startup bundle through
  resident settings. GPIO/inversion changes remain restart-required; no hot
  wiring application. Settings teardown follows GPIO/socket cleanup. No GPIO
  access was performed in these headless tests; existing deployed panel unchanged.
- Owning-loop tick is separate from the background receipt writer: a blocked
  controller/UI/native owner cannot appear healthy just because config I/O runs.
  Added bounded repeated stability checks; replacement/config/applied changes,
  lost inhibition/serial absence, slow observations and gaps refuse qualification.
  This is not endurance/video proof.
- Host adapter now composes lifecycle/files/current health/manifest operations
  behind existing whole-cohort barriers and an across-barriers maintenance lock.
  Publication recollects fresh health after the inter-host verification barrier.
  Partial placement, restart, bad config/health/publication and changed-candidate
  source tests restore the previous software set. Candidate integrity failure no
  longer prevents scoped rollback stop/restore; all permission/identity/module/
  fake-capability/foreign-owner checks remain. New startup still requires source
  integrity. No installed CLI/SSH dispatcher or activation exercised yet.
- Added concrete host health composition: Jetson local private Standby proof,
  PC parked renderer and recorder PID/request identity, Pi local loop/config
  receipts, fresh remote coordinator protocol on PC/Pi. Remote OS qualification
  stays explicitly the separate Jetson cohort gate; no remote-clock subtraction.
  Only Jetson may initialize explicit disabled Standby. No auto-rearm/restart.
- Source87 config suite156 passed PC100.08s,Jetson132.66s; startup15 passed both.
  Pi155 passed/1 failed365.28s: artificial two-agent warm mutation benchmark max
  1.100s vs0.800s budget. Pi runs neither config agent; retained failure and
  unchanged threshold, not relabelled a Pi operational-agent performance pass.
- Source88 broader regressions: PC341 passed/2 skipped120.70s,Jetson341/2
 159.99s,Pi340/2/1 deselected422.80s (only the above non-Pi timing benchmark).
  Actual six-process startup16 passed PC/Jetson, all exits0, fresh owning-loop
  receipt stamps confirmed. Windows focused108/1skip20.68s; subsequent concrete
  health/recorder/renderer readiness86/1skip2.91s; native-entry configuration and
  service helper35 passed2.07s. GPU entrypoint trial still pending this checkpoint.
- Artifacts deployments/resident-config-readiness-tests-20261022-87-{pc,jetson,pi},
  resident-host-composition-tests-20261022-88-{pc,jetson,pi},
  resident-startup15..16-20261022-{pc,jetson}. Source88 SHA256
  612ac40515c1e2eee15c1caae618718340f6decd98ea78539a035a6dae2304c7.
- Read-only staging inventory confirms unit/config/artifact directories share a
  filesystem on each host (atomic rename prerequisite). Retain deploy-111 model/
  native assets and rollback sources. Added actual native runtime entrypoint
  canary with loopback return and six isolated CPU owners; to run under camera
  maintenance guard, never a motor/panel publisher. No installed cutover,
  real activation, source/evidence deletion or GitHub push at this checkpoint.

### 2026-10-22 - Native entrypoint preflight and module-owner guard correction

- Source89 focused91 tests passed PC1.79s,Jetson2.35s,Pi6.75s. Copied only
  reviewed deploy-111 ignored engine/parser/ROI libraries into a fresh isolated
  Jetson trial with retained per-file hashes; native sources unchanged from111.
- First camera-only guarded attempt refused before opening GPU: generic module
  scan treated sudo/systemd-run and a waiting guard's child argv as actual native
  owners. Corrected parser to identify Python's first actual -m after interpreter
  flags, stop at script/-c/--, and never match nested launch arguments. Shared
  lifecycle/video guards use that parser; actual -u/-X/-W invocations stay visible.
- Source90 focused68 tests passed PC1.27s,Jetson2.00s,Pi9.10s; Windows66/2skip
 2.35s. Second guarded attempt passed exclusivity but stopped at provenance
  preflight because historical isolated trial snapshots deliberately contain no
  Git metadata. No GPU owner launched in either attempt. Do not invent a commit
  for that snapshot: stage a clean immutable Git candidate before rerunning.
- Both guards restored only their previously active deploy-111 DeepStream Camera,
  passive Camera controller and operator (all restore ACKs0). Physical controller,
  bridge/serial/HIL not activated. Reports retained at deployments/resident-
  entrypoint-native-20261022-01..02, resident-entrypoint-guard-20261022-01..02,
  resident-native-entrypoint-tests-20261022-89-{pc,jetson,pi} and resident-owner-
  guard-tests-20261022-90-{pc,jetson,pi}. Not a native/video acceptance pass.
- Source90 SHA256
 4ce0ff505fedb500b70b72ac06efea8985b49e3bbf881e2c753a4012c08cd58f.
  Checkpoint then immutable source staging and actual native gate; installed
  topology still deploy-111, no cleanup/deletion, push or real-motion authority.

### 2026-10-22 - Immutable candidate and native completion-race repair

- Staged fresh clean Git candidate IDCS-releases/resident-20261022-01 on PC,
  Jetson and Pi at4f181ef6064754e30b5c3c4f030d7e956ebda10f. No installed units
  changed. Git bundle delta from deploy-111 reviewed for non-Codex addresses
  before LAN transfer; bundle SHA256
  80d0561b490d9ad8c13ffdde4862483f0c69c482b7f8d27cc7c8c629b3369a91.
  Exact ignored native/model copies and hashes archived separately; deploy-111
  remains intact. Evidence deployments/resident-stage-20261022-01-{pc,jetson,pi}.
- Guarded actual runtime-module attempt03 completed Camera YOLO/ROI five-phase
  service/recording/config exercise; native exit0, source337 stamped snapshots,
  steady source59.53fps. Warm loopback CPU decode60 frames/29.021fps/max63.994ms,
  strict PTS/receipt progression passes28fps/100ms budget. Actual native PID/
  source/config/owning-loop receipt validated. No target-detection quality claim.
- Overall attempt03 still FAILED: parent saw final CPU helper report before that
  process finished interpreter exit, then close() sent SIGTERM, racing completion
  into exit-15. Its report and all six child exits were already successful.
  Fixed helper.result() to wait bounded3s for natural exit; cache actual exitcode
  so cleanup cannot signal a reaped successful child. Nonzero/hung exit remains
  failure, cancellation without result still terminates the owned child.
- Windows19 targeted tests passed2.36s. Need actual native rerun before accepting
  this gate. Attempt03/guard evidence retained at deployments/resident-entrypoint-
  native-20261022-03 and resident-entrypoint-guard-20261022-03. Guard restored all
  three previously active software units (ACK0); serial/physical remained off.
- No installed consolidation/cutover, source/evidence deletion, GitHub push or
  physical qualification. Commit repair checkpoint, stage next immutable source,
  then rerun actual native gate and continue consolidation.

### 2026-10-22 - Native module accepted; sealed cohort runner/recovery

- Clean candidate02 atf91267e791b7e6597426b7ff5afac453acb5f715 staged on all3;
  focused52 tests pass PC3.18s,Jetson5.50s,Pi7.46s. Bundle SHA256
  67192c2b9cd380535982533263de094dca876344e7697025aef0dfac13e9c6ad.
- Actual native entrypoint attempt04 PASSED, errors[], native exit0 and CPU
  helper/six child natural exits0. Five Camera YOLO/ROI phases, closed recordings
  and actual native config/loop identity receipts pass. Warm decoded return61
  frames29.360fps/max73.805ms/strict progressing PTS meets28fps/100ms gate.
  This is loopback Camera/shadow/CPU decode, not physical, optical, Pi decoding,
  target quality or sustained/endurance qualification. Guard restored all3 prior
  software units (ACK0). Deploy-111 remains installed.
- Added sealed host endpoint and explicit PC-side check/activate/rollback runner.
  Fixed project host routing only, full source/package/grant binding, read-only
  profile/asset preflight, bounded partial-line-safe stdio, host-wide flock across
  all barriers, durable journals, no blind forward replay; activation failure
  attempts whole-cohort restore. Broken/unknown channels cannot be reused; fresh
  endpoint must acquire the same host lock before recovery. No real/serial path.
- Repeated restore now retains exact quiesced legacy status bytes if only peer
  metadata advanced after previous-source startup, without dropping durable edits
  or unresolved prepares. Crash after that archival rename recovers. Restored
  manifest suboperations bind fresh owner identities and current file instead of
  reusing an incompatible immutable publication body. prepare_unknown now refuses
  file preparation/recovery. New-owner startup retries only bounded status-RPC bind
  timeout, never wrong source/PID/capability or permission.
- Source91 recovery132 tests pass PC37.09s,Jetson54.71s,Pi84.37s. Source92 adds
  runner/real Linux pipe tests:143 pass PC40.31s,Jetson55.17s,Pi87.82s. Windows
  focused91/3skip3.76s; startup bind-grace/lifecycle/server66/3skip3.33s.
- Artifacts deployments/resident-entrypoint-native-20261022-04, resident-entrypoint-
  guard-20261022-04, resident-stage-20261022-02-{pc,jetson,pi}, resident-host-endpoint-
  tests-20261022-91-{pc,jetson,pi}, resident-cutover-runner-tests-20261022-92-{pc,jetson,pi}.
  Source92 SHA256
 409bcc7f6e1952bbb14f0a429a71a33e3424a27514793a913e67fceb6974ef95.
- AGENTS safety wording now explicitly distinguishes approved fake-only resident
  startup from still-prohibited real bridge/serial/HIL authority. No installed
  cohort invocation/cutover yet; proceed to fresh reviewed packages/preflight,
  activation/installed video checks and endurance. No deletion or GitHub push.

### 2026-10-22 - Preflight configuration parity: PC receive binding

- Final old/new stack review found the resident PC viewer template omitted
  configs/pc/operator_local.yaml, which keeps receive binding independent of a
  fixed PC IP. Restored that existing profile in the resident UI template; no
  video/renderer/control settings changed. Added a unit-stack/digest regression
  requiring net.pc_bind_ip=None for the actual resident viewer command.
- Windows startup/topology/host-preflight/lifecycle67 tests passed5.74s. Actual
  installed unit/source remains deploy-111; next immutable stage includes this
  correction. No deployment, physical activation or GitHub push.

### 2026-10-22 - Final candidate regression and recorder ownership declaration

- Clean candidate03 at516fdd0e83848cb6a4f2569fdfbff7ed09011fbd passes189 tests
  on PC44.87s,Jetson68.22s,Pi121.21s. Fresh read-only inventories/packages show
  no drop-ins, live overlays{} on PC/Jetson (Pi absent), serial/real units inactive.
  Old boot links archived exactly. No installed unit changes. Package evidence
  deployments/managed/resident-20261022-03/{pc,jetson,pi}; staging evidence
  deployments/resident-stage-20261022-03-{pc,jetson,pi}.
- Added missing LogsDirectory=idcs/resident-flight to the candidate Jetson
  recorder, matching its configured /var/log/idcs/resident-flight root and idcs
  service user. Read-only OS check shows current /var/log/idcs is ALREADY owned
  byuid1000/mode755/writable, so this is explicit managed ownership and future
  startup robustness, not evidence of an existing permission failure. New
  subdirectory does not yet exist; old recordings unchanged.
- Windows startup/topology24 tests passed4.02s, including exact managed log-path
  and PC identity-independent receive-profile regressions. Need next clean
  candidate/package refresh for changed unit bytes before preflight/activation.
  No installed cutover, GPIO access, real activation, deletion or GitHub push.

### 2026-10-22 - Read-only remote endpoint preflight correction

- Clean candidate04 at3f8621025e4acd01aeaf129cd4c29c3e55e40d22 passes78 focused
  tests PC5.67s,Jetson9.63s,Pi14.41s. Fresh package/unit/xattr/config ownership
  review passes on all3; same filesystem confirmed. Sealed node/cohort plans
  retain exact overlay bytes and original boot links; proposed runtime.target
  boot links exclude serial. No drop-ins or physical owner activation.
- Actual distributed --action check passed PC but refused Jetson/Pi BEFORE any
  service operations. SSH launched endpoints in /home/idcs, while common config
  validation resolves model profiles against process cwd. Immutable source/asset
  checks succeeded; subsequent profile validation looked in wrong directory.
- Endpoint now establishes its validated candidate WorkingDirectory and explicit
  host config path before preflight/serving. No guessed base directory or relaxed
  file check. Added remote-home-context regression; Windows45/2skip3.97s.
- Evidence deployments/managed/resident-20261022-04/preflight-*.json,
  check-launch.json and per-host packages/reviews. Bundle04 SHA256
  1d881ede5e94efedd24e669817c231f5acaa9fd26c01bfcc7ba58dd453f69dea.
- No installed cutover or cohort-state journal yet; deploy-111 services unchanged
  by preflight. Keep failed plans/evidence, stage corrected immutable source and
  rerun. No source deletion, GitHub push or serial/real authority.

### 2026-10-22 - Distributed preflight pass and disjoint archive constructor fix

- Clean candidate05/c5e58133dca634382017ea8d8ace3932614826ea passes47 focused
  tests PC7.63s,Jetson11.49s,Pi13.46s. Fresh sealed plans pass actual distributed
  --action check on all3 (source/assets/config profiles); no service actions.
  Evidence deployments/managed/resident-20261022-05/preflight-*.json.
- Approved activate invocation refused at FIRST endpoint construction, BEFORE
  any lifecycle phase or cohort-state journal. ManifestPublisher correctly rejects
  archives nested inside its current-manifest destination tree; composed host
  had put them under managed/cohort/host/manifest. Deploy-111 never stopped.
- Keep that disjoint-tree safety gate. Host now uses the separately scoped
  deployments/resident-manifest-archives/<cohort>/<host> tree, validates canonical
  disjoint placement during check and creates parents only during serve. Added
  actual durable-publisher constructor regression with injected lifecycle/no
  service API. Source93 Linux49 tests pass PC5.33s,Jetson5.90s,Pi12.58s; Windows
 32/3skip2.71s. Existing manifests untouched; rejected activation logs retained.
- Evidence deployments/managed/resident-20261022-05/activation-launch.log,
  activation-exit.json, jetson-channel-*.log; resident-archive-scope-tests-
  20261022-93-{pc,jetson,pi}. Source93 SHA256
 73fada641b5f68823e2f3a8a81c2159c07b09505b75aaee435a2293e4bdfeb1b.
- No installed cutover, GPIO access, deletion, GitHub push or real/serial authority.
  Commit then stage corrected immutable source and continue; do not relax gates.

### 2026-10-22 - Actual whole-cohort recovery; registered-return validation gap

- Candidate06/tag resident-20261022-06 at5d58b70c1507490db06c963fe8512f2901657f94
  passed49 focused tests PC5.28s,Jetson6.29s,Pi10.56s and all3 distributed
  preflights. Approved cutover progressed through all-host quiescence, exact
  unit/config/boot placement, reload/verification and software target startup.
  Pi panel/ADC/GPIO ran normally during this approved maintenance start; no
  motor/serial/real permission was activated. Fake bridge/controller exited0.
- Standby gate REFUSED Jetson perception startup after automatic restarts. Native
  CLI still required a static return host for seamless ROI, contradicting resident
  agent registration (host intentionallyNone). The static loopback canary had not
  exercised this production combination. Native parser rejected before GI/pipeline
  startup; retained journal shows INVALIDARGUMENT and5 automatic restarts.
- Whole-cohort rollback PASSED all barriers on actual hosts: all new owners
  quiesced, exact old files/overlays/boot links restored, only previous deploy-111
  software restarted, sources/PIDs stable and fresh restored-unverified manifests
  published. Serial, physical controller/bridge inactive/MainPID0 afterward. Do
  not call this installed resident acceptance. Failed unit/evidence retained.
- Fixed ROI validator to accept a qualified registered RTP destination path
  without weakening metadata/live-identity/encoder requirements; report now labels
  registered RTP instead of encoded_fakesink. Added native argument validate-only
  boundary before fonts/GI/sockets/signals/readiness files. Runtime --check and
  cohort profile preflight now validate the SAME native CLI constraints, preventing
  this class of mismatch from reaching service startup.
- Added --registered-return native canary: actual PC/operator registration actors,
  private receiver, matching native/agent/session receipts AND decoded pixels.
  This native variant is pending next checkpoint, not yet qualified. Activation
  refusal now includes host error and archives original failed state before
  rollback clears current error. Windows113/3skip4.61s before final error test.
- Evidence managed/resident-20261022-06/{cohort-state.json,activation-launch.log,
  activation-exit.json,jetson/events/*.json}, per-host file/restore transactions,
  deployments/resident-manifest-archives/resident-20261022-06/{pc,jetson,pi}.
  Bundle06 SHA256
  ebd26a83fdef2fa469ca8079623501be22b4430351a089e3fa28faab37f8f7e3.
- Useful unit/boot files were temporarily retired but recovered exactly from
  archived bytes/UID/GID/modes; old source/recordings never deleted. Continue
  registered-return native proof, then retry reviewed software rollout. No
  GitHub push or physical authority. Current installed topology is deploy-111.

### 2026-10-22 - Registered-return proof and bounded inspection overhead

- Clean candidate07/352b175 passes117 focused tests on PC8.59s, Jetson12.03s,
  Pi21.00s. Registered-return actual native canary PASSES: matching native/agent
  session-route receipts,61 decoded frames at28.949fps, maximum gap64.938ms,
  native/helper exit0. Guard restores previous software; no leftover canary
  owners. Scope is Camera/shadow plus loopback CPU decode, not installed Pi,
  optical latency, motion, endurance or detector effectiveness.
- Approved all-host cutover07 passes source/config/unit gates and actual owner
  startup, then refuses Jetson's two-second single-health-observation deadline.
  Automatic rollback completes every barrier; deploy-111 restored on all3,
  with fresh restored-unverified manifests. Original refusal is retained in
  activation-failure-*.json before rollback. No serial/real activation.
- Inspection performed repeated sudo/systemctl subprocesses per unit across
  nested fresh health proofs. Added exact-set batched OS queries, not a cache:
  mandatory unique Id, complete blocks, live per-PID identity checks; malformed,
  duplicate, missing and foreign replies fail closed. Candidate verification
  needs2 systemctl queries instead of one per guarded/software unit. All
  source hashes, permission checks and timing limits remain unchanged.
- Windows lifecycle/health/host/config/stability132 pass,2skip20.98s. Installed
  deadline/performance improvement is pending next immutable candidate, not
  yet claimed. Native07 evidence deployments/resident-entrypoint-native-
  20261022-05 and resident-entrypoint-guard-20261022-05; failed cutover evidence
  deployments/managed/resident-20261022-07. Continue software rollout and
  installed parity gates. No deletion or GitHub push.

### 2026-10-22 - Minimum stability sample-count correction

- Candidate08/6f20ca5 passes134 focused tests on PC13.72s, Jetson21.78s,
  Pi73.20s and all-host preflight. Actual startup passes the prior two-second
  observation limit, then exposes a separate minimum-window bug: a3s window
  ended after2 healthy non-instantaneous samples and refused instead of taking
  the required third. Whole-cohort automatic rollback again completes; source
  remains deploy-111, restored-unverified. No real/serial activation.
- Stability now requires BOTH the full minimum duration AND at least3 fresh
  samples. Every sample retains the2s deadline, gaps/clock/identity/config and
  permission checks; no cached receipts or longer per-sample budget. Receipts
  record sample spans. Deterministic1.5s/sample case takes3 samples over4.9s;
  unhealthy third sample still refuses. Windows106pass16skip2.74s.
- Read-only Jetson timings: full source integrity proof54.3ms; one systemctl
  query79.8ms versus seven units batched87.6ms. These are inspection costs, not
  control/video latency measurements. Preserve actual failed cutover receipts
  under deployments/managed/resident-20261022-08/activation-failure-*.json.
  Proceed to fresh candidate and installed gates; no push/deletion.

### 2026-10-22 - Installed resident Camera parity and SIM timing failures

- Candidate09/4e1028d passes122 regression tests PC5.08s, Jetson6.47s,
  Pi12.57s. Whole-cohort cutover ACCEPTS actual immutable13-role topology:
  12 software processes, serial inactive, source/Standby/config/owning-loop
  readiness and fresh manifests across all3. Final health sample spans PC
  631.64-688.85ms, Jetson1945.73-1985.81ms, Pi1058.35-1074.09ms.
  This was Standby acceptance, not full migration or physical qualification.
- Installed Camera YOLO/ROI/YOLO gives482/484/483 unique observations over8s
  phases,60.11/60.33/60.17Hz; warm processing changes72.58/61.55ms. Same
  native process443818 and PC/Pi owners remain. PC/Pi return is about30fps,
  Pi decoder recovery0. No detector-quality or optical-latency claim.
- Exact-frame headers are intentionally idle outside selection, not a broken
  route. Bounded installed ROI selection lease publishes388 headers; Pi's
  periodic sample has259 received/matched, invalid0, recovery0. No seed/lock,
  GPIO event injection, fake armed publisher or physical movement.
- FIRST actual Camera-to-SIM attempt fails perception RPC deadline. Warm second
  attempt admits SIM by225ms then refuses renewal of the unchanged100ms fake
  coordinator lease. PC renderer stays alive and progresses roughly60frames/s,
  while coordinator safely inhibits. Do not claim successful SIM operation.
  Retained failed source traces and Camera recovery; explicit whole-cohort
  parity rollback then restores deploy-111 on all3. Serial/real remain inactive.
- Fix candidate: independent status-only owner RPCs run concurrently; every
  matching receipt remains mandatory before renewal, failures drain all status
  calls then stop, no cached health or extended lease. Pool has explicit teardown.
  Added bounded per-owner/phase RTT counters/failures for next device diagnosis.
  The non-actuating native commit now has1.5s transport budget for its cold
  first-input wait (bounded1s) plus native barriers; status/permit deadlines and
  actuation watchdogs unchanged. Cold acquisition remains unpublished/fenced.
- Windows96 tests pass5.88s, including deterministic concurrent-status barrier,
  failure/no-renewal, unchanged100ms expiry, cold750ms acquisition and1s refusal.
  Actual installed correction remains pending. Evidence deployments/managed/
  resident-20261022-09/{cohort-state.json,parity-rollback-launch.log}, Jetson
  resident-installed-camera-20261022-01, resident-installed-selection-20261022-01,
  resident-installed-source-20261022-01; PC resident-installed-source-20261022-02.
  Useful old files/sources/recordings retained. No GitHub push or real authority.

### 2026-10-22 - Native composition catches recording RPC regression

- Candidate10/60975dd passes137 focused tests PC6.52s, Jetson11.82s,
  Pi22.44s. Guarded registered-return native test REFUSES recording state:
  shared LocalOwnerRpc's new default deadline selector assumed every message
  had OwnerCommand.phase. RecordingCommand intentionally has no such field.
  No installed cutover attempted. Native exits0; guard restores prior software.
- Default deadline now treats phase-less auxiliary messages as ordinary0.5s
  RPCs; only perception/commit uses its reviewed cold budget. Added transport-
  stub regression that sends an actual RecordingCommand unchanged and proves
  normal timeout and socket/context cleanup. Windows45 tests pass4.57s.
- Evidence Jetson deployments/resident-entrypoint-native-20261022-06/services.log,
  result.json and resident-entrypoint-guard-20261022-06/status.json. Candidate10
  is retained failed validation, not deployed/qualified. Continue corrected
  native composition and installed parity. Serial/real inactive; no push.

### 2026-10-22 - Native correction passes; final fresh inspection margin

- Candidate11/f672a5a passes88 focused tests PC6.10s, Jetson11.86s,
  Pi18.32s. Registered-return native composition now PASSES recording/config/
  Camera mode gates:60 decoded frames,28.955fps,max gap65.245ms, native exit0,
  guarded previous-software restoration confirmed. Evidence Jetson deployments/
  resident-entrypoint-native-20261022-07 and resident-entrypoint-guard-20261022-07.
- Approved cutover11 passes all-host Standby verification, then the deliberately
  FRESH Jetson publication recheck exceeds2s. Automatic all-host rollback fully
  restores deploy-111; failed verification is not reused or published as ready.
  Earlier candidate09 samples near1.98s had insufficient inspection margin.
- Combined candidate software/physical-guard states into ONE current systemctl
  query per verify_new, not two queries and not a cache. Reuse is only inside
  that one inspected response; source integrity, live process identities,
  fake-capability RPCs, real-permission lstat and unmanaged-owner scans remain.
  Explicit tests reject active serial, foreign bridge module/capability and
  real permission through this combined path before any service mutation.
- Windows broad153pass2skip19.03s before final guard cases; focused final52pass
  1.48s. No per-observation deadline relaxation. Next immutable candidate/device
  inspection margin and installed SIM admission/lease validation remain pending.
  Preserve managed/resident-20261022-11/activation-failure-*.json and rollback
  files. No physical activation, deletion or GitHub push.

### 2026-10-22 - Fresh cutover passes; isolate cold renderer startup

- Candidate12/a852d87 passes159 tests PC13.84s, Jetson22.22s, Pi68.93s.
  All-host cutover including FRESH final publication PASSES with the combined
  OS query; all roles run from one immutable source, serial inactive.
- Bounded installed source check: Camera363 unique frames,60.228Hz,290
  controller ticks/6s, transition64.65ms. FIRST SIM still refuses after the
  full1s native acquisition wait, now explicit rather than transport timeout.
  Timing diagnostics show perception commit1002.56ms; renderer prepare14.55ms,
  commit16.38ms, later abort times out500ms. Renderer produces only1 frame on
  cold attempt. Native warm-up budget alone was NOT a demonstrated fix.
  Preserve Jetson resident-installed-video-20261022-03 and PC adjacent launch
  log. Controlled helper retained outside repo under idcs-dev and copied to
  PC deployments/resident-installed-video-check-20261022-01.py.
- Camera recovery is confirmed, then full parity rollback again restores
  deploy-111. No overlapping GPU owners, fake panel or physical permission.
- Candidate change pre-renders/discards ONE image before accepting renderer
  RPCs, warming lazy GPU resources without RTP/header/source ID/pose or tracker
  publication. First actual SIM commit still prepares/resets its own scene.
  Startup warmup duration and separate render/write-loop durations are exposed
  in renderer status for diagnosis; this is not yet measured as the root cause.
  No permit/watchdog extension. Windows69 tests pass4.61s; native device startup
  and installed source/lease gates remain pending next immutable checkpoint.

### 2026-10-22 - Cold render measured; late uplink identities isolated

- Candidate13/00f2f9e passes102 tests PC4.97s, Jetson8.29s, Pi13.42s.
  Exclusive native PC startup canary measures FIRST render2369.41ms, no source
  token/frames published, native exit0; installed startup measures2403.03ms.
  This explains first-activation stalls beyond the1s incoming-input budget.
  Warmup now finishes before renderer RPC readiness, without extending leases.
- Actual all-host cutover13 PASSES. Installed check Camera363 observations at
  60.229Hz,290 controller ticks/6s. FIRST SIM now admits227.58ms and keeps its
  fake coordinator lease through6s, with292 ticks. But verified input only
  41.292Hz/244observations, so cadence gate REFUSES; not full SIM acceptance.
  PC renders346frames, render max27.50ms/write max13.10ms; Pi return29.56fps,
  decoder recovery0. Camera recovers, then scoped all-host rollback succeeds.
- Native shutdown identity report pins down92 losses: source_header_missing92,
  accepted headers346/markers346, matches248, ambiguous late headers92,
  invalid0. Resident sender drained encoded identities on its render/RPC loop,
  unlike legacy's independent header sender. Video can outrun that loop.
- Added independent RuntimeHeaderSender owning its ZMQ context/socket on its
  worker, plus thread-safe captured epoch tags. It never retags an old frame
  with current state, repairs identity, relaxes matching or retries actuation.
  Sent/drop/discard/error counters exposed; all resources are attempted during
  renderer cleanup even if one teardown fails. Windows41 tests pass3.00s,
  including render-independent dispatch, old epoch, socket ownership, drop,
  error, invalid/unbound identities and orderly worker exit.
- Evidence PC resident-renderer-startup-20261022-01; Jetson resident-installed-
  video-20261022-04/result.json; managed/resident-20261022-13 rollback receipts;
  native idcs-perception journal shutdown report. New dispatch remains pending
  device/native/installed cadence proof. No real activation, deletion or push.

### 2026-10-22 - Installed eight-phase continuity; fixed cadence/return receipts

- Candidate14/da89aa8 passes86 tests PC5.25s, Jetson9.92s, Pi16.26s.
  All-host cutover accepts; eight installed phases PASS: Camera YOLO, SIM
  Single YOLO/ROI/YOLO, SIM Swarm YOLO/ROI, Camera ROI/YOLO. Camera60.22-60.67Hz,
  SIM54.33-56.04Hz,289-292 controller ticks per6s. Source/mode commands58.47-
  257.27ms (command completion, NOT decoded-video gaps). Fake leases remain
  valid throughout. Steady Single/YOLO has0 epoch rejects; subsequent cumulative
  rejects2/3/4/5 coincide with retired transition tokens, not steady missing
  headers. Outbound sender1286 sent,0 dropped/discarded/errors at sample.
- Fresh post-trial OS audit confirms ALL12 software PIDs/births/source/argv
  unchanged, NRestarts0; exactly Jetson6/PC5/Pi2 service fragments, one software
  boot link each, no drop-ins. SerialMainPID0/inactive, real permission absent.
  Current source remains14/Camera-YOLO; bounded smoke does not establish full
  performance, optical latency, target acquisition quality or physical tracking.
- Remaining cadence shortfall: loops rebased each due time to now+period,
  accumulating polling/IPC overshoot. Candidate uses fixed-phase deadlines
  advanced AFTER work; missed periods are skipped without catch-up bursts.
  No gains, TTLs, watchdogs, source timestamps or physical paths changed.
- Add bounded512 raw Gst-buffer receipt/PTS/generation samples to PC/Pi
  diagnostics, separate from UI redraw/source/optical timing. PC report is now
  periodic/atomic and its resident unit declares the external state path. These
  receipts are for actual return-gap qualification, not FPS-only inference.
- Windows99pass8optionalGI skips/3subtests19.72s, including exact probe PTS,
  receiver generation, bounded snapshots, drift/skip policy and atomic report.
  UI Pillow dependency was isolated in evidence/windows-ui-test-deps-20261022-01;
  no global/remote package change. Device pacing/gaps remain pending source15.
- Evidence Jetson resident-installed-video-20261022-05/result.json; all3
  managed/resident-20261022-14/<host>/post-video-owners.json. Current docs now
  identify the bounded installed checkpoint and distinguish legacy deploy.sh
  from sealed resident cutover. No GitHub push, deletion or real activation.

### 2026-10-22 - Source15 raw return failure and single-policy pacing checkpoint

- Source15/11eedc6 cutover and eight source/processing phases pass. Controller
  diagnostics record300-301 ticks/6s; Camera observation subscriber60Hz and
  SIM54-57Hz. These subscriber rates are NOT native inference throughput.
- Strict70s actual decoded-return gate FAILS: PC2014frames/28.771fps/max256.002ms;
  Pi1949frames/27.843fps/max462.188ms. Delta invalid/nonmonotonic PTS, local clock
  regressions and decoder generations all0. Gaps occur throughout SIM, not just
  mode transitions. Receiver jitter-buffer latency drops rise32PC/130Pi and
  keyframe requests12PC/48Pi; zero reported lost/late packets does not erase
  those drops. No claim of seamless installed return or full consolidation.
- Device source15 tests: PC102pass5skip, Jetson106pass1skip. Full Pi suite has
  1fail106pass: the private two-process controller/bridge benchmark misses its
  unchanged100ms lease; isolated rerun also fails. Pi does NOT run those roles.
  Explicit Pi-role qualification106pass1deselected retains both failed receipts
  and scope.txt; this is not a claim that the full Pi suite passed. No watchdog
  deadline or required operating-host qualification was relaxed.
- Existing-process20s steady SIM diagnostic: actual renderer55.07Hz, native
  pre-encode return counter27.39Hz, max recorded render38.38ms/write12.18ms;
  PC raw decoded gap219.95ms. All2797 total uplink identities sent,0 drops,
  discards or sender faults. Camera restoration command acknowledged. No new
  GPU owner, panel injection, physical permission or motor command.
- Found two independently phased limiters in series: wall-arrival fallback and
  timestamp-based native drop-only videorate. Resident inputs now use continuous
  running-time PTS; candidate removes ONLY their redundant timestamp limiter,
  retaining the resynchronizing wall-arrival gate and nominal encoder caps.
  Legacy/file policy unchanged. No image duplication, source PTS rewrite,
  identity repair, queue growth, increased jitter allowance or motion change.
  Add read-only native metadata/encoded counters for actual throughput diagnosis.
  This addresses a demonstrated rate shortfall hypothesis, NOT yet the full
  receiver-stall root cause; native/installed remeasurement remains required.
- Windows73pass3optionalGI skips1.96s; new CPU Gst irregular-cadence identity
  regression awaits Linux. Current installed source remains15. Archived the
  complete legacy launch guide, replaced current guide with13-role resident
  ownership/transactions, corrected stale uninstalled claims and acceptance
  limits. General13-to13 updates/native-trial guard still pending qualification.
- Evidence: all3 managed/resident-20261022-15; Jetson resident-installed-video-
  20261022-06; PC/Pi resident-return-samples-20261022-01-{pc,pi}; PC resident-
  video-diagnostic-20261022-01. No deletion, real activation or GitHub push.

### 2026-10-22 - Rate experiment refused; instrument the actual video boundary

- Candidate16/54f2969 passes76 focused tests on EACH PC/Jetson/Pi, including the
  CPU Gst fractional/irregular-cadence image/PTS fixture. Exclusive guarded native
  Camera entrypoint08 PASSES:62 decoded frames,29.996fps,max56.150ms, native exit0;
  prior software services restored. All-host sealed cutover16 then accepts.
- Installed70s study still FAILS: PC1984frames/28.343fps/max266.981ms;
  Pi1900frames/27.143fps/max705.031ms. Invalid/nonmonotonic PTS, local clock
  regressions and receiver generation deltas all0. Eight source/processing phases
  pass, but those command receipts do NOT qualify decoded return continuity.
  Newly exposed actual native metadata rates match55-57Hz SIM/60Hz Camera;
  pre-encode return rates only26.5-28.5Hz SIM/30Hz Camera. Removing the second
  limiter is not enough and did not demonstrate a performance improvement.
- Retain the failed experiment in immutable tag16 and its evidence; revert its
  pacing-policy change in the next candidate. Do not increase queue/jitter limits,
  duplicate/retimestamp frames or relax acceptance to turn these failures green.
- Approved scoped rollback16 completes all3 hosts through fresh previous-source
  verification/publication, restoring deploy-111. Manifests remain explicitly
  restored-unverified; stored prior video acceptance is not replayed as fresh.
  Source15's preserved final audit confirms all12 owners/births/argv stable,
  NRestarts0/no drop-ins, serial inactive, real permission absent.
- Add resident-only bounded raw pad receipts at selected input, inference input,
  return input/output and encoded AU output. An explicit private read-only
  ReturnVideoDiagnostics request exposes these independently sampled local-clock
  records. It cannot mutate source, acquire a region, renew readiness/permission,
  repair timestamps or feed control. This is diagnostic, not a cross-host/frame
  identity join or screen/optical latency claim. Pure trace/admission tests pass;
  native/device timing qualification remains pending the next checkpoint.
- Evidence: all3 managed/resident-20261022-16; Jetson resident-entrypoint-native-
  20261022-08 and guard08; PC/Pi resident-return-samples-20261022-02-{pc,pi}; Jetson
  resident-return-samples-20261022-02-source. No deletion, hardware activation or
  GitHub push. Device/source histories and all failed receipts are preserved.

- Diagnostic candidate Windows regression78pass3optionalGI skips2.11s. Explicit
  tests cover bounded immutable snapshots, real probe admission/PTS unchanged,
  exact read-only request shape and no source/session/permission side effects.
- User-requested process audit after rollback: no IDCS unit with stranded live
  PID/control PID/cgroup, no activating/deactivating units or pending jobs on
  any host. Historical failed transient-unit counts PC2/Jetson66/Pi14 are dead,
  not live test workloads. Expected legacy Camera services/child workers remain;
  no resident/test GPU owner persists. Unrelated PC speech/Jetson RustDesk zombie
  records each have0CPU/0RSS. Idle SSH/grep and other users' desktop/agent sessions
  were not terminated. PC available memory20.3GiB, Jetson4.1GiB, Pi6.7GiB;
  Jetson GPU43-45% during this Camera sample. This does NOT qualify resource
  pressure during the earlier SIM stalls. PSI unavailable on Jetson/Pi kernels;
  the initial diagnostic's unsupported-path failure is retained, then corrected.
  Evidence PC deployments/resident-process-audit-20261022-{01,02}; no service or
  process was changed by the audit, and no failed-unit history was cleared.

### 2026-10-23 - Trace locates upstream SIM holds; clock-lane scheduling candidate

- Candidate17/0ffd408 passes81 focused tests on each device. Exclusive guarded
  native entrypoint09 passes60frames/29.079fps/max77.764ms, native exit0 and
  prior software restoration confirmed. Sealed all-host cutover17 accepts.
- Trace study01 REFUSES at SIM Swarm YOLO observation49.736Hz; Camera restored.
  Seventy-second return gate also fails: PC28.686fps/max261.127ms;
  Pi27.886fps/max797.082ms. PTS and decoder-generation deltas stay0. Pi receiver
  study deltas:71 drop-on-latency,50 keyframe requests,0 lost/late/too-late.
  That separate341 tally needs its original field/window to classify; keep
  native counter names distinct rather than calling every drop a late packet.
- Independent native stage receipts show first long gaps BEFORE inference:
  selected-input max201.706ms in Swarm, encoded max211.926ms. Single phases
  selected-input68-104ms, return-input74-117ms; rate selection magnifies sparse
  inputs to88-147ms. Encoder delay median11-13ms, occasional70ms. Internal PTS
  matches are absent across mux and are NOT repaired with FIFO/clock guesses.
  Trace snapshot median1.270ms/max2.407ms; observer overhead is not assumed zero.
- Retained source15 PC diagnostic already captured actual holds:170 qualified
  renderer samples,13 mapping-unavailable,6 mapping-stale/future; two~102ms
  intervals render0/1frames while reporting stale mapping. Renderer deliberately
  withholds images when pose timing is unqualified. This explains an upstream
  stall mechanism, NOT every downstream Pi freeze or a demonstrated full fix.
- User-reported75s startup interval is independently confirmed: Jetson service
  start00:02:58.687, first admitted metadata00:04:13.572. Saved initial state is
  Standby/source=none/backend disabled/shadow. Camera command completes95.49ms
  and its first phase delivers~60Hz. The frames counter is admitted metadata,
  not all sensor buffers; lifetime wall_fps includes deliberate Standby. Clarify
  log scopes rather than labelling this sensor downtime or inflating counters.
- Generic clock-only outbound channel candidate parks an empty PC poll for at
  most20ms and wakes it on a real queued request. The ready clock client reissues
  immediately instead of leaving a blind5ms polling gap; unready/error backoff
  remains. Renderer/recording/score lanes cannot request this wait. Actual peer
  receipt is still mandatory; timeouts, timestamps, session/cancellation fences,
  150ms mapping freshness,15ms exchange width, drift and permissions unchanged.
  Add read-only cumulative renderer hold counters; no image/ID/PTS on a hold.
  This remains an unqualified transport candidate, not a repaired-video claim.
- Windows generic transport/renderer regression62passed5.34s. Device/isolated
  LAN, native and installed comparisons remain pending. Current installed source
  is17/Camera; all trials are bounded software-only with no real/serial authority.
  Evidence: managed/resident-20261022-17; native09/guard09; all devices'
  resident-return-samples-20261023-01; Jetson source result/video-trace-summary.
  Helpful study/trace-analysis scripts retained on PC deployments. No deletion,
  hardware activation or GitHub push.

- Final local transport/renderer/metadata regression95passed5.51s, including
  parked-poll wakeup, no fabricated acknowledgement, unsupported lane/wait
  refusal and unchanged stale-pose/no-frame behavior. Device verification is
  still required before promoting the transport candidate.

### 2026-10-23 - Clock candidate measured; reproduce receiver backpressure

- Candidate18/4e397bf passes95 focused tests on EACH PC/Jetson/Pi. An isolated
  real-LAN clock comparison completes100/100 exchanges each: source17 interval
  width median6.752ms/p959.267ms/max13.096ms versus18 median3.068ms/p954.806ms/
  max5.613ms. This is a scheduling improvement, not drift qualification or an
  installed-video claim. Both benchmark clients record a final coordinator
  reply timeout during bounded server retirement; threads exit and no owner
  remains. Retain that teardown artifact rather than claiming an error-free run.
- Native Camera canary10 refuses a102.114ms decoded gap (28.540fps); PTS and
  native exit0 remain valid. The gap is already visible in RTP markers, so it
  is not purely decoder work. Diagnostic canary11 adds ONE read-only pad
  snapshot after the measured window, passes29.488fps/max73.610ms/native0;
  both guards restore the previous services. The failed sample is preserved.
- Sealed cutover18 accepts; installed eight-phase source test02 passes. Actual
  70s decoded-return gate still FAILS: PC2032frames/29.029fps/max236.730ms,
  Pi1963frames/28.043fps/max433.791ms. PTS/clock/generation error deltas remain0.
  PC holds record4 initial unavailable-pose ticks and6 stale-mapping ticks over
  the SIM phases; no acceptance limits or pose fallback were changed. Pi adds
  33 drop-on-latency and48 keyframe requests with0 lost/late/too-late packets.
  Camera restoration and all-host scoped rollback18 to deploy-111 complete.
- CPU replay of retained source17 input receipts reproduces the same selected
  frames with arrival+PTS versus arrival-only filters. Removing videorate alone
  cannot solve these samples; the original rate policy remains in place.
- Controlled CPU loopback H264 experiment injects75ms consumer stalls. Without
  task separation:268frames,2 latency drops,3 keyframe requests,0 network loss.
  With a non-leaky2-AU queue before parser/decoder:270frames,0 latency drops,
  1 initial keyframe request,0 network loss. Both cases keep20ms RTP jitter.
  This establishes a downstream-backpressure loss mechanism, not the complete
  explanation of every live gap. The real Pi comparison remains pending.
- Shared return receiver now separates complete-AU delivery from parser/decoder
  work with a native queue bounded to2 AUs. It has no timed playout delay, never
  drops compressed reference frames, and still backpressures under sustained
  overload. No bitrate, frame identity, timestamps or acceptance thresholds are
  changed. Native CPU test exercises the bounded stall and exact AU bytes/PTS.
- Local regression39pass/1native-GI skip; first two restricted runs cannot load
  existing isolated Pillow dependencies, then the same suite passes with their
  required filesystem access. Device/native/installed receiver qualification is
  pending. Evidence: managed/resident-20261023-18; native10/11 and matching
  guards; resident-return-samples-20261023-02; resident-clock-transport-
  20261023-01-{baseline,candidate}; resident-return-rate-replay-20261023-01.json;
  resident-return-backpressure-20261023-01.json. Diagnostic helpers are retained
  outside the repo. No physical activation, deletion or GitHub push.

### 2026-10-23 - Separate packet task, correct media-time rate selection, reconcile failed source switch

- Candidate19/1688ba6 passes40 focused tests on EACH host and native canary12
  (29.407fps/max77.038ms/native exit0, old services restored). Sealed cutover
  accepts. Study03 Camera-only return passes PC30.0fps/max61.496ms and
  Pi29.9fps/max85.471ms, strict PTS and zero counter-error deltas. Its first
  Camera-to-SIM command fails incoming-source readiness; therefore the full
  mixed-source test does NOT pass. A later20s warm retry succeeds without
  restarting native perception (~55Hz). Cold-start cause is not yet proven.
- That failure exposes a lifecycle bug: renderer commit can apply before a
  later participant refuses, while coordinator selection remains Camera. A
  Camera retry then omitted the renderer. Record an unreconciled renderer
  before dispatching its commit, require its receipt on subsequent recovery,
  and inhibit the renderer on abort of its matching committed request. Late
  unrelated aborts and replayed old commits cannot resume/stop the new epoch.
  Tests cover lost commit receipts, downstream refusal and Camera/Standby retry.
- Study04 includes native stage traces and actual clock receipts. Camera input
  is60.16Hz/return30.00Hz; Single SIM57.32Hz/return27.99Hz. The software lease
  check refuses after the SIM phase. Full70s raw return FAILS PC29.657fps/
  max205.728ms, Pi29.229fps/max749.666ms; strict PTS and error deltas remain0.
  Pi adds125 drop-on-latency,46 keyframe requests,0 network lost/late/too-late.
  Native SIM input socket drops are0. Do not conflate receiver latency drops
  with proven network loss. All-host scoped rollback19 to deploy-111 completes.
- The earlier AU queue left Python packet-identity callbacks on the timed
  jitter-buffer source task. CPU packet-callback stall experiment reproduces
  2 latency drops/3 keyframe requests versus0/1 with the native task boundary
  BEFORE callbacks/depay; network loss0 in both. Move the non-leaky queue there,
  bounded by512KiB/one nominal30fps timestamp interval (plus crossing buffer).
  Preserve actual ordered RTP bytes/PTS/identity; jitter remains20ms. Sustained
  overload still backpressures. This is not a claim that every stall is fixed.
- CPU replay finds resident nonzero starting PTS causes drop-only videorate
  without skip-to-first to pass all inputs while catching up from time zero.
  Wall-arrival gating alone therefore selects the same frames as the old pair,
  losing extra frames when delivery is bursty. Native skip-to-first selection
  alone gives29.92-29.96fps on retained SIM traces versus27.4-28.7fps previously,
  with every selected original PTS/payload preserved. Genuine upstream gaps
  remain. Apply this only to resident inputs; legacy/file policies unchanged.
- Add read-only first encoder input/packet/marker timestamps and decoded-input/
  RTP counters for cold-start diagnosis. No fabricated frames or identities,
  longer deadline, drift assumption, permission or watchdog relaxation.
- Windows regression128passed/5native-GI skips4.87s. One earlier collection
  attempt included a Linux-only writer test and fails missing gi; native writer
  and rate/queue tests must run on Linux, not be counted as Windows passes.
  Candidate20 device/native/installed qualification remains pending.
- Evidence: managed/resident-20261023-19 and rollback log; native12/guard12;
  resident-return-samples-20261023-03/04; resident-video-diagnostic-20261023-02;
  resident-return-packet-task-20261023-01.json; resident-return-rate-replay-
  20261023-02.json. Existing releases/helpers/evidence preserved. No physical
  activation, deletion or GitHub push.

### 2026-10-23 - Candidate20 transitions pass; residual return stalls remain

- Checkpoint42a0f01 / resident-20261023-20 passes135 tests on EACH PC/Jetson/Pi.
  Native canary13 passes28.582fps/max79.782ms with native exit0 and previous
  services restored. Sealed cutover accepts. Full study05 passes all8 source/
  processing phases without perception restart; all12 process owners retain
  NRestarts0. Camera~60Hz, SIM56-60Hz, native return~30Hz in each phase.
- Complete70s return gate still FAILS: PC2089frames/29.843fps/max186.795ms;
  Pi2047frames/29.243fps/max221.584ms. Strict PTS and invalid/nonmonotonic/
  clock/generation counter deltas remain0. Pi latency-drop delta81 and keyframe
  request delta15; PC deltas4 and7. Both have0 network lost/late/too-late. This
  improves the prior run but is NOT a full fix or causal A/B qualification.
- Native steady SIM stage gaps: selected decode<=65.5ms, pre-return<=78.4ms,
  selected return up to105.6ms, encoded up to106.4ms. Camera encoded<=50.7ms.
  PC max delivery gap186.8ms has only36.2ms PTS separation. Pi221.6ms delivery
  gap has207.9ms PTS separation. Transport/recovery and decoded delivery must
  be separated; the prior decoded_cadence probe is downstream of a leaky raw
  queue (and PC conversion), not immediately on decoder output.
- Cold first SIM commit250.0ms succeeds; first encoder packet24.8ms/marker58.0ms
  after first actual input. This sample does not reproduce candidate19's cold
  timeout. Renderer hold totals10 stale/future mapping ticks and2 initial
  unavailable-pose ticks. Final renderer Camera departure is confirmed; it
  need not track later Camera-only processing revisions. Scoped rollback20
  verifies/publishes previous owners on all3 hosts: restored-unverified.
- CPU producer-burst experiment injects75ms send stalls with no dropped or
  modified datagrams. All20/40/60ms jitter cases decode300/300 frames with0
  latency/network drops and1 initial keyframe request. The injected~109ms
  delivery gap remains. Bursts alone do not justify increasing jitter; retain
 20ms. No receiver buffering/acceptance/freshness/permission limits are changed.
- Candidate21 adds passive complete-H264-input and raw-decoder-output receipts
  to existing PC/Pi reports, retaining the original delivery gate unchanged.
  Generation fencing excludes retired receivers. Local diagnostic/display/
  recovery regression71passed/10native-GI skips. Device checks pending.
- Evidence: native13/guard13; managed/resident-20261023-20; all hosts'
  resident-return-samples-20261023-05 and Jetson video-trace-summary; CPU result
  resident-return-burst-20261023-01.json. No physical activation or GitHub push.

### 2026-10-23 - Separate PC decoder hold from Pi pre-decoder stalls

- Candidate21/a000259 isolated suite: PC92pass/6skip, Jetson97pass/1skip,
  Pi98pass. Installed cutover and eight-phase study06 source transitions pass.
  Native source/encoder code is unchanged from canary13-qualified20. Full70s
  decoded delivery still FAILS: PC29.90fps/max249.642ms; Pi29.014fps/max198.400ms.
  Strict PTS and clock/decoder-generation error deltas remain0. Scoped all-host
  rollback21 completes; previous manifests are restored-unverified.
- Unique local-PTS pairing: PC compressed-input to decoder-output median33.38ms,
  p9557.24ms/max251.23ms; decoder-to-delivery median3.92ms/max8.49ms. Pi decode
  median8.43ms/max21.24ms; decoder-to-delivery median0.29ms/max24.71ms. Pi's
  worst gaps already exist before decode;50 decoded images are not in the
  downstream latest-frame delivery sample. Original delivery gates unchanged.
  PC receiver delta3 latency drops/6 keyframe requests; Pi71/13; network lost/
  late/too-late0 on both. Slow decode alone cannot explain upstream AU gaps.
- Controlled exclusive PC fixtures compare150 exact original PTS/images each.
  max-display-delay auto versus0 gives the same~33.9ms median hold. Decoder
  compliance auto versus flexible also does not improve it; neither change is
  applied. Installed GStreamer1.28.2 already chooses preferred output delay0
  for live input ([upstream implementation](https://raw.githubusercontent.com/GStreamer/gstreamer/1.28.2/subprojects/gst-plugins-bad/sys/nvcodec/gstnvh264dec.cpp)).
- Identical synthetic no-B-frame comparison: NVDEC median33.313ms/max153.188ms;
  avdec_h264 max-threads=1 median0.845ms/p951.280ms/max3.706ms; openh264dec
  median1.162ms/max4.375ms. All150 inputs/outputs/PTS match, errors0. Every
  exclusive guard exits/restores successfully. Prefer single-threaded libav
  for PC reference display, logging the selected decoder and retaining NVDEC
  only as an availability fallback. This is NOT a change to detector/render/
  encoder GPU usage, nor a claim that upstream gaps are fixed.
- Add128-entry bounded receiver drop-event details (sequence, original event
  timestamp/reason/counters, actual local observation time) alongside counters.
  Event observation is not packet-arrival time. No bitrate/jitter/threshold/
  timestamp/permission changes. Local regression75pass/10native skips.
- A five-second passive Jetson header-only RTP capture validates1473 captured
  packets/capture drops0, userCPU0.086s/system0.020s. It retains only project
  UDP5000/5002 header numbers/kernel timestamps, no video payloads, and sends
  nothing. This optional observer does not alter pipeline ownership or timing.
- Evidence: resident-return-samples-20261023-06 and receiver-summary.json on
  PC/Pi; source result on Jetson; resident-nvdec-delay-20261023-01/02/03.json
  and matching restore guards; resident-wire-20261023-01. Hardware remains
  inactive. Candidate22 installed qualification pending; no GitHub push.

### 2026-10-23 - Reproduce burst backpressure; preserve the remaining failures

- Candidate22/a69de79 isolated tests pass PC96/6skip, Jetson101/1skip, Pi102.
  Sealed cutover and eight-phase study07 source transitions pass. Full70s
  delivery FAILS PC29.871fps/max132.197ms and Pi29.20fps/max226.396ms; each has
  one repeated receiver-local PTS. All-host scoped rollback22 completes;
  restored manifests remain unverified. No physical activation or GitHub push.
- PC actual compressed-input to decoded-output median4.072ms/p955.612/max12.841,
  versus candidate21 median33.38ms. Pi median8.115/max19.950ms. The PC change
  removes the measured decoder hold, not all upstream gaps. Candidate22 adds
  PC59 latency drops/8 keyframe requests; Pi156/12; network lost/late/too-late0.
- Native encoded original PTS are strictly increasing; its largest gap114.657ms
  precedes receivers. A CPU-only replay of1050 synthetic H264 AUs with retained
  native PTS/arrival intervals reproduces one repeated jitter-output PTS with
  zero packet loss and zero latency drops. Native jitterbuffer clock-skew
  correction can clamp an output PTS to the previous value. Diagnostic
  buffer-mode=none removes that repetition but is NOT applied: loss/reorder,
  delayed-start and clock-drift behavior require qualification. Increasing
  jitter from20 to60ms does not fix the repeated PTS and introduces a drop in
  this fixture; the deployed20ms policy stays unchanged.
- Controlled24ms downstream service time is below the nominal33.3ms period,
  yet the same recorded bursts with the one-frame packet queue cause168
  latency drops/17 keyframe requests,982/1050 decoded frames and max694.6msgap.
  Three-frame capacity yields1050/1050,0 latency/network drops, only the initial
  keyframe request, max113.6ms (the original upstream gap remains). Increase
  only the non-leaky native packet queue to100ms of media time, retaining512KiB
  byte bound and Gst's one crossing buffer. It introduces no timed playout
  wait; sustained overload still backpressures. Original bytes/PTS remain
  untouched. Native queue tests explicitly verify bounded stalled consumption.
- Header capture02 had0 capture drops but captured only incoming uplink RTP:
  Linux protocol-specific packet capture did not observe egress. Do not use it
  as return-wire evidence. Correct the external observer to ETH_P_ALL with the
  same project-only retained header filter. Five-second capture03 observes9271
  outgoing packets to EACH receiver,0 capture drops; no payloads retained.
- The earlier decoder fixture's matching150 images means frame counts and
  original PTS matched; pixel equality was not measured. Evidence: study07 and
  PC/Pi receiver-summary.json; resident-return-trace-replay-20261023-01/02.json;
  resident-wire-20261023-02/03; managed/resident-20261023-22 rollback log.
  Candidate23 installed qualification pending. No acceptance limits relaxed.

### 2026-10-23 - Candidate23 warm transitions pass; cold decoder remains unresolved

- Candidate23/6b0180f isolated tests pass PC87/5skip, Jetson91/1skip, Pi92;
  Windows46pass/1skip. Sealed cutover accepts. Study08 first SIM commit refuses
  after1s:490 RTP packets pushed by the end,0 reported lost/late/duplicates,
  but no first decoded SIM frame/queued raw frame. Camera persists. Pi's
  Camera-only70s return passes30fps/max62.099ms; PC29.971/max113.103ms fails.
  The warm branch assumption is NOT proven merely by a PLAYING native bin.
- Same-process study09 warm retry passes all eight source/processing phases.
  Complete70s delivery still FAILS PC29.971/max152.748ms and Pi29.429/max150.611ms;
  PC has2 nonmonotonic-PTS increments/Pi1. PC median decode4.034ms/max12.572;
  Pi8.277/max23.989. Receiver counter deltas: PC1 latency drop/2 requests,
  Pi194/6; network lost/late/too-late0. Do not call this a causal installed
  queue A/B or full fix: startup history/scenarios differ, and native drop
  messages can aggregate earlier events until another drop posts a message.
- Scoped rollback23 completes on all hosts, with previous manifests explicitly
  restored-unverified. No serial/real permission/GPIO injection or GitHub push.
- The timestamp replay's exact marker trace confirms distinct original RTP
  timestamps were clamped to one Gst PTS. Its CPU decoder produced an invalid
  PTS for that picture (rather than pixel duplication); the live receivers
  instead reported a repeated PTS. Neither is fixed or filtered from gates.
  Diagnostic mode=none is REJECTED: a synthetic5ms reorder is correctly handled
  by slave mode after both immediate and500ms-delayed starts, but mode=none
  declares the delayed-start packet lost/late. Do not disable clock slaving.
- Wire capture04 observes egress but reports11 observer-socket drops among
  536026 captured packets. Retain evidence, but do not infer complete lossless
  return delivery from it. No source pixels or payload recordings are retained.
- Candidate24 adds passive first/last parsed-H264 and native-decoder-output
  counters, first non-delta buffer time and negotiated caps. These distinguish
  ingress/parsing/allocation/selector readiness; they grant no readiness/token,
  mutate no PTS and change no deadlines. Pure regression37pass/4native skips.
  Do not assume the cold issue is lost first-keyframe or slow allocation before
  these boundaries are observed. Both input bins already start with the owner.
- Evidence: study08/09 (receiver summaries09 on PC/Pi), wire04, managed23
  rollback, resident-jitter-reorder-20261023-01.json and timing replays01/02.
  Native and installed candidate24 checks remain pending.

### 2026-10-23 - Localize cold SIM failure to fragmented startup video

- Candidate24/5cd3284 tests pass65 each on PC/Jetson/Pi. Native canary14 passes
  29.56fps/max68.54ms,62 frames, strict PTS/native exit0 and guard restoration.
  Sealed installation accepts; study10 cold first SIM switch fails:50 parsed
  AUs but0 decoded frames within1s. Camera-only70s delivery passes both:2100
  frames/30fps, max57.922ms PC/65.016ms Pi, strict PTS/error deltas0. This is not
  mixed-source acceptance. Scoped rollback24 completes all hosts to explicitly
  restored-unverified deploy-111. No hardware permission/serial activation.
- Cold component01 (fresh encoder) and02 (encoder idle6s before first image)
  use normal NVENC with deterministic CPU texture. Both decode promptly:
  first parsed-to-decoded38.631/28.964ms. Both guards restore/native exit0.
- Actual OpenGL producer, same native Camera-selected consumer, no pose/control
  inputs, reproduces delay in cold03: first parsed-to-decoded1023.245ms. Native
  depay starts fragmented first IDR, then waits for a new fragment start before
  completing it. Parser receives SPS/PPS but no first IDR; next IDR~0.5s later
  has no repeated headers; decoder starts on the~1s IDR with headers. Network
  lost/late counters0 do NOT rule out native latency discards. Cold04 with
  jitter logging does not reproduce (28.548ms, no discard log), demonstrating
  timing sensitivity. Do not describe its broad20-buffer pass as a1s startup
  gate pass. All PC/Jetson guards restore; no extra owners remain.
- Candidate25 isolates the SIM jitter drain from per-packet Python identity
  callbacks/depay/decoder using a native non-leaky512KiB/100ms-media-time queue.
  Both resident and standalone uplink use the same head; callback moves to
  depay sink with identical original RTP bytes/PTS. No timed wait, altered PTS,
  enlarged jitter allowance, fake readiness, source deadline or authority
  changes. Native queue contract covers30/60Hz bounds and exact bytes/PTS.
  Windows focused regression69pass/4native skips before queue-contract extension;
  native cold A/B and installed mixed-source qualification are pending.
- Evidence: study10, managed24 rollback, native-entrypoint14, cold-input01..04
  and matching guards/renderer logs under host deployments/. External helpers
  are retained outside source. No GitHub push.

### 2026-10-23 - Confirm initial jitter discard; remove sender fragment-walk overhead

- Candidate25/e140e5a tests pass75 on each of PC/Jetson/Pi, including bounded
  native30/60Hz queue backpressure and exact packet bytes/PTS. It is NOT
  installed. Cold05 actual-render test still starts decode1035.984ms after
  first parsed AU. Jitter debug now explicitly records `Queue full, dropping
  old packet` during the initial IDR, while network lost/late counters stay0.
  Receiver task isolation alone is insufficient; do not claim it fixes startup.
  PC/Jetson guarded subprocesses exit0 and previous owners restore.
- Cold03 sender receipt span from first packet to first marker was83.258ms.
  The normal writer mapped and parsed every fragment of a payloader buffer
  list, synchronously in the outgoing task. Its metadata only needs the final
  AU marker. rtph264pay creates each non-aggregating buffer list from one NAL's
  FU-A fragments, with the marker possible only on its tail (upstream
  gstrtph264pay.c `gst_rtp_h264_pay_payload_nal_fragment`). Require that factory
  and aggregate-mode=none, count all packets, inspect only the list tail, and
  copy only12 header bytes instead of mapping/coalescing each packet payload.
  Single-packet NALs still use their actual header; frame IDs/timestamps remain
  native reference metadata, never guessed. No bitrate/GOP/deadline changes.
- Add a native CPU H264 contract test with fragmented random-texture frames
  and an independent all-packet marker oracle, checking exact metadata and
  packet counts. Windows7pass/3native skips; native and cold tests pending.
  This is a specific sender-overhead candidate, not full video acceptance.

### 2026-10-23 - Cold switch passes; find return packet-list flattening

- Candidate26/d8fddad tests78pass on each host, including native fragmented
  sender identity oracle. Cold06/07 first parsed-to-decoded25.635/36.414ms;
  sender initial packet-to-marker span30.215/4.203ms (cold03 was83.258ms).
  No jitter discard logs, all guards restore/native exits0. Sealed cutover
  accepts; installed study11 cold Camera->SIM commit281.025ms, all eight
  Camera/SIM, single/swarm, YOLO/ROI phases pass without owner replacement.
- Full70s delivery still FAILS: PC2088frames/29.829fps/max235.852ms,
  Pi2045/29.214fps/max195.347ms; strict PTS and error deltas0 on both. Median
  decode4.023ms PC/8.269ms Pi. Counter deltas PC7 latency discards/9 requests,
  Pi7/4; network lost/late/duplicates0. Same caveat on aggregated drop messages.
  All-host scoped rollback26 completes, restored-unverified deploy-111.
- Passive wire05 uses only a larger observer socket (no global socket/sysctl
  change), reports455446 packets/0 capture drops and800ns measured local
  realtime-minus-monotonic spread. Project return SSRC has0 sequence gaps and
  all1483 sampled frame markers to each receiver; worst keyframe send109.37ms,
  max marker gap197.285ms. Native encoded max197.315ms. Input SIM wire also has
  one179.537ms gap; do not attribute every pause to receiver/network loss.
- Concrete native CPU reproduction on Jetson: rtph264pay and rtpbin each emit
  six single buffers plus three lists (1439 total packets for three images).
  `identity name=return_wire` flattens these to1439 Python callbacks, even when
  identity work is disabled. A native queue preserves all9 callback batches.
  Candidate27 replaces only that final identity element with a non-leaky
 512KiB/100ms-media-time queue. It observes the same final post-rtpbin bytes/
  SSRC/timestamps, changes no route, payload, bitrate, jitter or readiness gate.
- Add native batch-boundary test that compares every packet byte, PTS, DTS,
  duration and flag before/after the queue. Windows44pass/3native skips; native
  canary and installed qualification pending. Evidence study11 summaries on
  all hosts, wire05/stage-summary.json, cold06/07 and guards, managed26 rollback.
  No hardware activation or GitHub push.

### 2026-10-23 - Exercise the complete return RTP path, including feedback

- Candidate27/57183f3 tests64pass on each host; native canary15 passes62frames,
  30.23fps/max96.24ms, strict PTS/native exit0 and guard restoration. Installed
  study12 all eight source/processing phases pass, but full70s delivery FAILS:
  PC2095frames/29.929fps/max208.644ms, Pi2048/29.257fps/max318.697ms. Strict PTS
  and decoder error deltas0. Scoped rollback27 restores all previous owners;
  manifests remain explicitly restored-unverified, no physical activation.
- Wire06 retains456693 packets/0 observer drops. Sampled return1485 frames
  per receiver,0 sequence gaps/missing markers; max complete-frame send68.109ms
  and marker gap168.118ms; native encoder max108.250ms. SIM input has no gaps
  over100ms (max68.951ms). Sender queue alone is not full delivery acceptance.
- Expanded native reproduction finds another splitter: the production sender
  RTP capsfilter flattens payloader lists BEFORE rtpbin, even with the new final
  queue. The earlier focused queue test omitted this upstream filter, so its
  batch preservation did not establish whole-production-path preservation.
- Factor the complete real payloader/session/wire path into `sender_rtp_path`
  and use that same function in the socket-free native test. Remove the
  redundant sender capsfilter: H264 payloader already supplies media/PT/clock
  caps; PLI capability remains on receiver RTP_CAPS. Verify the actual sender
  still receives a compound RR+PLI through its native RTCP sink and emits the
  upstream GstForceKeyUnit request, besides preserving batch boundaries and
  every packet byte/PTS/DTS/duration/flag. No manual keyframe substitute.
- Exact changed-module isolated test passes on PC and Jetson (artifact source
  IDCS-trials/return-batches-20261023-01); initial Jetson test collection lacked
  unchanged common package dependencies and is not counted. The rerun asserts
  the imported changed module path before execution. Windows25pass/1native skip.
  Candidate28 full native/cutover checks pending. No rate/jitter/watchdog gate
  relaxation, lost evidence deletion or GitHub push.

### 2026-10-23 - Full-path batching fixes PC drops; isolate remaining SIM/Pi gaps

- Candidate28/f4b57a2 tests64pass each host; native canary16 passes61frames,
  30.092fps/max90.798ms, strict PTS/native exit0/guard restore. Sealed cutover
  passes; study13 all eight phases pass, cold SIM commit252.646ms. Complete70s
  delivery FAILS: PC2099frames/29.986fps/max210.658ms, Pi2019/28.843/max212.175ms.
  Both strict PTS/error deltas0. PC receiver latency/network drops and keyframe
  requests0; Pi18 latency drops/8 requests, network lost/late0. Pi decoder
  output2087 frames versus2019 delivered, so display backpressure also remains.
- Wire07 captures446211 packets/0 observer drops. Return1484 sampled frames per
  receiver, no sequence gaps/missing markers; max complete-frame send29.0ms PC/
  33.3ms Pi, down from candidate26's109ms. Max return marker gap209.24ms;
  native encoder208.20ms and SIM input203.84ms locate the worst pause upstream.
  No claim of optical latency or causal all-settings-equivalent A/B.
- Retained software-pose receipts show85/1560 missing mappings. Two consecutive
  qualified mappings are307.37/278.37ms apart at the largest input gaps; renderer
  reports45 stale-clock holds. The hold is correct, not a reason to relax it.
  ClockPoller previously opened a new REQ connection per sample and slept50ms
  AFTER exchange duration. Reuse a thread-owned healthy socket; retire it on
  timeout/invalid reply, preserve four actual timestamps, use fixed-phase
  no-catch-up scheduling. Software-pose publisher explicitly polls20ms; no
  uncertainty, drift, sample-count, freshness or hardware policy is weakened.
- Pi always ran packet identity callbacks despite the sender only publishing
  exact-frame metadata for an ROI selection lease. Remove the native packet
  probe when idle, reattach BEFORE requesting a lease, clear old join state on
  either change, preserve choice on receiver rebuild. Native loss recovery is
  always active. Standalone visual trial keeps its original always-on join.
  No panel/GPIO injection or selection/authority semantics change.
- Local deterministic regression197pass/9native skips; tests cover healthy
  connection reuse, timeout/stale-reply retirement, fail-closed requalification,
  drift latch, idle probe removal/rebuild and ROI bootstrap. Installed29 pending.
  Scoped rollback28 completed all hosts, restored-unverified deploy-111.
  Evidence study13 receiver/stage summaries, wire07/stage-summary.json,
  native-entrypoint16, managed28 rollback; all retained. No GitHub push.

### 2026-10-24 - Return-video gaps traced and reduced (Claude, candidates 30-35)

- Took over from Codex at d649fcc (candidate 29: 70 s gate PC 141 ms / Pi 202 ms).
  Same procedure as Codex (sealed rollback -> stage -> capture -> cutover ->
  study); helper copies in deployments/resident-maintenance-capture-claude-20261024.py.
- Root causes found from the Jetson stage traces:
  1. SIM frames are rendered evenly (decode PTS gaps <=50 ms) but arrive in
     bursts; the resident mux stamps arrival, so the media-time return
     selector skipped pairs (candidate 29: 17 encoded gaps >80 ms, max 118).
     Fix: SIM playout pacer (jetson/deepstream/sim_playout.py), 30 ms
     self-calibrated hold, steps aside during switches (candidates 30-31).
  2. Pi jitterbuffer discarded on-time packets when its receive thread ran late
     (0 network loss, 10 drop-on-latency, 19 PLIs, 369 ms freeze). Fix:
     drop-on-latency=false on return receivers (candidate 33).
  3. Renderer withheld frames ~100 ms after every commit waiting for a
     new-epoch pose. Fix: keep the pose for processing-only switches (34).
  4. Media-time videorate magnified post-switch catch-up bursts. Fix: resident
     return selection by arrival with resync (0.4-period tolerance) (35).
  Also: bounded retired return-route FIFO, independent teardown, malformed
  header = epoch reject, no tracker reset entering ROI, switch step timings
  (native switch itself takes 1-14 ms), stale return_wire test fixed.
- Candidate 35 (04de42d), three 70 s studies: PC 152/103/117 ms, Pi 152/104/118
  ms, fps 29.6-30.0, strict PTS. Steady SIM/Camera now within gate; every
  remaining >100 ms gap is 0.07-0.27 s after a source/processing commit
  (Camera->SIM ~115 ms, YOLO<->ROI ~100 ms at return input). Gate still FAILS.
- Study 25: bridge refused one fake-coordinator permit renewal ("stale,
  uncommitted or inhibited coordinator permit"); coordinator inhibited (safe),
  source check failed at SIM ROI. Same class as Codex's candidate 19 lease
  refusal. Not yet diagnosed. Camera/YOLO restored afterwards.
- Pi disk was full (206 MB free; ~40 resident candidate trees x 550 MB). Removed
  only Claude's rolled-back trees 30-33 on the Pi (rebuildable from tags);
  2.3 GB free. Candidate 35 remains installed (Camera/YOLO, backend disabled).

### 2026-10-24 - Permit lapse fixed; endurance passes (Claude, candidates 36-38)

- Endurance01 (candidate 36, 30.3 min, 41 runs of the installed 8-phase check):
  32 passed; all 9 failures 'permit not allowed for this selection'. A 100 ms
  coordinator permit that expires once latches the software bridge off until
  the next commit (intended, jetson/motion/runtime.py poll()); renewal waits for
  a fresh status from every owner and those reached 85-125 ms.
- Candidate 37: renderer answers commands between render and encode. Endurance02:
  still 9/42 (perception status 125 ms, controller 85 ms, renderer 88 ms).
- Candidate 38 (8ade8ed): simulated-backend permit lease 300 ms
  (common.runtime_ipc.permit_lease_ns); disabled/real stay 100 ms; latch and
  fresh-health rule unchanged. Real motion (P7) will need faster owner status.
- Endurance03 + 04 on candidate 38, same processes, 61 min: 72/72 runs passed;
  288 YOLO/ROI flips, 144 source switches, 72 scene changes; no PID change or
  restart on any host. Memory: first 30 min perception +68 MB (warm-up), second
  30 min flat (1599 -> 1596 MB); all other owners flat. Idle 10 min flat.
- Also: config link exits cleanly when its pool closes first (shutdown traceback
  during rollback); 82 failed transient trial-unit records cleared (lists in
  deployments/resident-failed-transient-records-20261024/; evidence untouched).
- Installed units are exactly the 13 resident roles (Jetson 6 + guarded serial,
  PC 5, Pi 2); legacy units were archived/removed by the cutover. Legacy
  templates stay in the repository: updates go through the deploy-111 baseline
  (13-to-13 update not implemented; see launch_procedure.md).
- Candidate 38 remains installed: Camera/YOLO, backend disabled, motors off.

### 2026-10-25 - PC keyboard menu; in-place resident updates (Claude, not deployed)

- 4d6acd6: the PC video window forwards menu keys to the Pi panel display
  (5583, PC address only, ordered/replay-checked) and shows a copy of what the
  Pi draws (5584). Pi stays the only menu owner. See operator_display.md.
- Updates no longer go through deploy-111. The plan builder accepts an installed
  resident release as the previous state; the lifecycle stops (and on rollback
  restarts) its software controller/bridge only with the candidate-fake proofs:
  recorded release folder and module, real permission absent, real_capable=false
  receipt. Serial/HIL never stopped or started. Rollback returns to the previous
  release; deploy-111 is reached by rolling cohorts back newest-first.
- Read-only snapshot of all three hosts' installed units (resident-38) plans as
  13-to-13 (Jetson: only controller/bridge recognised as fakes, serial inactive).
  New capture helper deployments/resident-maintenance-capture-claude-20261025.py.
- Tests: tests/test_resident_update_in_place.py (28). Full suite 2375 passed;
  the same 6 earlier failures and 1 collection error as on ea8d6ce.
- Not yet used live; resident-38 remains installed.

### 2026-10-25 - Resident-39 installed in place; PC panel window (Claude)

- Resident-39 (827a14d, PC keyboard menu + in-place update): staged (196 tests
  per host), captured with the new helper, activated by the project lead from
  resident-38 directly: accepted first try, no deploy-111 step. 13 owners from
  39, NRestarts 0, serial inactive. Pi listens on 5583/5584; menu copy fresh.
- Study02: PC 162 / Pi 163 ms max (one post-switch gap), study03: PC 113 / Pi
  123 ms, ~29.7-29.9 fps, strict PTS, source check passed. The ~1 Hz 60-100 ms
  SIM-phase gaps also appear in resident-38's study 26 (39 vs 44 such gaps,
  3 >100 ms in both): not new. Study01 did not start: the Pi collector script
  had been archived on 2026-10-24; restored (same SHA-256) and added to the
  cleanup keep-list.
- Endurance05 stopped by Claude after 15 runs: runs 1-11 passed; 12-15 failed
  because the project lead was switching modes from the panel at the same time
  (the endurance cycles source/processing). Full 30 min still to be run.
- PC panel window (not deployed): switches, fire, E-stop and joystick in pc.ui,
  gated on the Pi (rpi.remote_panel): PC E-stop always counts and latches until
  a connected release; switches/joystick only with PC CONTROL on, PC fresh,
  applied backend disabled/simulated and no live motor feedback. Merged in
  rpi.runtime_control (one panel owner); state and lamps returned to the PC.
  New loopback rpi.operator_display.remote_panel_endpoint (5585).
  tests/test_remote_panel.py (14, including the real runtime process with a
  stub I2C module). Full suite 2389 passed; the same 6 earlier failures and
  1 collection error.
- 2026-10-26, from the project lead ("sim or not the two have different
  states for the same control"): PC control is now a handoff in
  RemotePanelMerge. Take only when the PC switches equal the Pi's current
  values, FIRE released and PC stick centred (the window follows the Pi while
  PC CONTROL is off, so this is normally immediate). Give back holds each
  control at the PC's last value until its physical switch matches; off
  counts at once for AUTO TRACK/FIRE SAFETY/FIRE, so a switch left on never
  turns its control on; the stick holds until centred. Pending switches show
  on the Pi (`TAKE BACK: ...`) and the PC window. Tests now 18; full suite
  2393 passed, the same 6 earlier failures.
- 2026-10-26, committed 1a370bf4 and installed in place from resident-39 by
  Claude on the project lead's request. resident-20261026-40: all hosts
  started and verified, then publish/pi refused ("coordinator not confirmed in
  applied Standby": a SIM source was selected at 14:31:50 while the activation
  was still running) and it restored 39 by itself. Its journal forbids a
  forward replay, so the same commit was staged as resident-20261026-41
  (214 tests per host), captured, checked and activated: accepted, 13 owners
  from 41, serial inactive. Activation needs ~2 min with the menu, panel and
  PC windows untouched. Video study and the PC panel bench check still to do.
- 2026-10-26, project lead: "recorder still unconfirmed? i have no indication
  of a started recording". Recording had worked (14:45, Jetson/PC/Pi files
  growing); the menu said unconfirmed because the coordinator only learned the
  recorders' state from a command, and the only sign was a dim `REC` on the Pi.
  Now RuntimeAuxiliary queries both recorders (status only) at start and every
  5 s (1 s while unconfirmed); `● REC` / `REC OFF` / `REC ?` / `REC FAULT` /
  `REC PARTIAL` as its own coloured field on the Pi, faults as alerts, and the
  same indicator copied to the PC video window via the menu view. Tests:
  test_recording_indicator.py (8) and 2 new in test_runtime_auxiliary.py. Full
  suite 2401 passed; the usual 6 failures plus 2 timing tests that failed
  under load and pass alone (gimbal plot, GStreamer queue).
- Resident-20261026-42 (ec7d329d): staged (232 tests per host), captured,
  checked and activated in place from 41 by Claude: accepted. Right after it
  the coordinator reported "recording confirmed off" from both recorders with
  no command; owners from 42, serial inactive.
- 2026-10-26, project lead: "roi failed in sim", "frame identity unavailable,
  but i have not waited 15 second, besides such a limit should not exist".
  Jetson log: lease admitted 15:03:59.66, "ROI lease expired" 15:04:14.66
  (the 15 s absolute selection deadline); the Pi received 449 identity headers
  (15 s at 30 fps) and none after, then refused the lock with "displayed frame
  identity unavailable"; the Pi kept renewing the dead lease (~260 refusals),
  so nothing told the operator. The 15 s count starts when the editor opens
  with Manual on and AUTO off, not when the box is moved. Not new (roi_runtime
  unchanged since 38). Fixes: no absolute deadline (500 ms heartbeat only);
  the Pi opens a new selection ID when its current one is refused/ended
  (once a second at most, notice "ROI selection restarted (...)"); the Single
  aim readout "ERR --" (seen as an error, top left) is now "AIM no track" /
  "AIM ERR x / y".
- Resident-20261026-43 (50dd0c94): PC staged 385 tests; Jetson and Pi staging
  each failed only test_gstreamer_live_queue_insert_remove_and_reopen_without_gpu
  (first time in the staged set): Jetson rerun of the full list 385 passed; on
  the Pi it fails 3/5 runs on installed 42 and 2/5 on 43, so an existing flaky
  test, not this change. Captured, checked, activated in place from 42 by Claude:
  accepted; owners from 43, serial inactive.
- 2026-10-26, project lead: "how do i access menu while it tracks", "the top
  left ui element is clearly overlapping", "so is bottom left, element from
  jetson and from pc or pi". Menu/Back during ROI meant release, so the menu
  was unreachable without ending tracking. Overlap: normal ROI mode reused the
  standalone trial's GPU OSD (live_trial.decorate), which burns "SIM | VPI |
  fps PSR ..." at roi_quality (= simulation_metric, top left) and the ROI label
  "| SIM MOUNT" at mode_badge (= status, bottom left) under the Pi/PC rows.
  Fixes: Menu opens the menu over a pending/tracking lock (Back with it closed
  still releases); Select ROI releases a running lock first; the normal
  pipeline calls decorate(labels=False) (box and crosshair only). ROI quality
  numbers are no longer shown in normal mode.
- Resident-20261026-44 (9c196b5c): staged (406 tests per host), captured,
  checked, activated in place from 43 by Claude: accepted; owners from 44,
  serial inactive, recording confirmed off.

## 2026-10-26 - ROI tracking rate regression found; seed tightening back on

- Stored ROI sessions on the Jetson: SIM tracking took 11-12 ms per frame on
  20-21 Oct (lab), camera 13.5-13.8 ms until 21 Oct 15:07, then 16-19.7 ms after
  the worker/pool rework; release 44 SIM 19.6 ms median / 31 p95, so the worker
  processed ~46 of 60 fps (health: 9604 coalesced of ~60k).
- One cause: `NVMMClonePool` reused its ~30 buffers in rotation, the tracker
  caches 16 CUDA wrappers and clears all when full, so every frame created a
  wrapper and every 16th destroyed 16 (autocorrelation 0.42 at lag 16 and 32;
  that phase 32.0 ms vs 19.8). Fix: reuse the most recently released buffer
  (Python only; native libraries unchanged, so the release keeps their hashes).
- ~6 ms per frame stays unexplained (candidates: per-frame pool copy on the
  video thread, background camera capture in SIM, CPU load ~6-7 on 6 cores).
  Each lock now writes the native stage profile into its evidence folder
  (128 MB budget per source) to split it.
- Seed tightening on by default: three seeds from today aimed 8-22 px off the
  drone; the current policy re-centres each within ~1 px of a contrast-shape
  estimate and leaves a textured pattern unchanged (offline, seed crops only).
- Evidence followed the start source: SIM locks were written under `camera`.
  Now the folder follows `rebind_source`.
- Resident-20261026-45 (7fbe7fc0): staged (461 tests; PC and Jetson pass, Pi
  460/461 on the known flaky GStreamer queue test, 2 of 3 reruns pass),
  captured, checked, activated in place from 44 by Claude: accepted; owners
  from 45, serial inactive, coordinator in Standby, recording off.
- Release 45 SIM lock (session-88c07f89, user-run, ~154 s, profile on): tracked
  48.4 Hz (was 46), per frame p50 18.4 / p95 26.4 ms (was 19.6 / 31-32), wrapper
  0.01 ms (cache hits), every-16th-frame spike gone, 13% coalesced (was 16%).
  Seed 96x72 operator box refined to 43x25 on the drone.
- Native 14.1 ms p50: three LK waits 10.9 ms (~3.8 ms each, 1.4 standalone),
  pyramid+convert 2.2, learn/Harris/other ~1.5. Python around native ~4.3 ms.
  Jetson load ~7 on 6 cores, 25% system CPU; besides perception (180%):
  resident_operator 54%, nvargus 25% (camera keeps capturing in SIM),
  control runtime 22%, motion runtime 17%.

## 2026-10-26 - coordinator CPU: renderer/recording lanes park empty polls

- Coordinator (`jetson.resident_operator`) used ~40% of one core: per-connection
  counts showed the PC renderer lane at ~264 and the recording/score lane at
  ~135 round trips/s (PC agent re-polls every 5 ms, Jetson answered empty polls
  at once); main loop ~8% (pose 55/s, perception 47/s, activity to Pi ~91/s);
  the rest spread over ~15 threads.
- Every lane now parks an empty poll up to 20 ms, woken by a new request (the
  clock lane did this since 2026-10-23). While a PC call is outstanding the
  server answers at once and the PC keeps its 5 ms interval, so receipts stay
  prompt. Bench on the Jetson (one lane, loopback): server 5.4% -> 1.9% of a
  core, client 5.4% -> 1.5%.
- Not the tracker's main cost: the CPU had ~38% idle; LK waits of ~3.8 ms match
  the 2026-10-19 "~4 ms with DeepStream running" (1.4 ms alone).
- Resident-20261026-46 (7d668eb5): staged (481 tests; PC and Jetson pass, Pi
  479/481: flaky GStreamer queue test and lock-five-times timing test under
  load 4.5, file passes 149/149 three reruns), captured, checked, activated in
  place from 45 by Claude: accepted; owners from 46, serial inactive, Standby,
  recording off. Renderer lane 264 -> 45 and recording lane 135 -> 45 packets/s.
- GPU wait bench (separate process, live SIM ROI running): one LK pass + sync
  1.79 ms p50 (flush 1.71, event 1.77, CUDA-wrapped stream 1.89); two passes
  sequential 3.49, on two streams 2.22. The tracker's ~3.8 ms stages hold two
  pieces of GPU work each, so sharing with DeepStream costs ~0.4 ms per pass,
  not ~2.4 as first stated. Parallel streams for adjacent-backward and
  reference-forward would save ~1.3 ms (native change).

## 2026-10-26 - ROI Python path measured; fusion helpers without NumPy wrapper layers

- Offline split on the Jetson (six fixtures, real library, 471 tracked
  frames): fusion `evaluate` 2.34 ms, process wrapper 0.47 (native time outside
  the profiled stages; list->array unpacking is only 0.03 ms, left as is),
  commit wrapper 0.15, snapshot 0.16, frame check 0.01; ~3.1 ms against 4.3 ms
  live, so ~1.2 ms is contention with the process's other Python threads.
- Fusion now calls ufunc reductions directly and uses exact reimplementations
  of NumPy 1.26 median / linear percentile, with column arithmetic in
  `robust_similarity` (cached pair index columns, no repeated row sums).
- Equivalence on the Jetson: all 471 recorded `evaluate` calls give identical
  decisions and lock state (arrays byte-equal), 20,000 random
  `robust_similarity` inputs identical. Recorded-call time 1.60 -> 1.09 ms.
  New PC/Jetson test compares the helpers with plain NumPy forms.
- Resident-20261026-47 (6c8e097d): staged (512 tests; PC and Jetson pass, Pi
  510/512 on two seamless ROI timing tests under load, files pass 180/180 on
  three reruns), captured, checked, activated in place from 46 by Claude:
  accepted; owners from 47, serial inactive, Standby, recording off.
- LK bench repeat in Standby was contaminated: GPU 45% busy (detector appears
  to run on the camera in Standby; ~7% during ROI). Repeat during a ROI lock.

## 2026-10-26 - visual lock: reference chain on its own stream (identical results)

- `tracker.cpp`: the reference chain has its own VPI stream and LK payload, so
  reference forward runs beside adjacent backward; every stream is flushed
  before another is waited on (VPI starts queued work only on sync or flush;
  without the flush the two passes ran one after the other, 3.8 + 3.8 ms).
- Fixture replays on the Jetson (six scenarios, 1191 native outputs and
  decisions, host input, profile on, two alternating runs): bit-identical to
  the unchanged source; propose stages 14.8/14.7 -> 13.4/13.2 ms.
- Trial switch `IDCS_VPI_REFERENCE_START=previous|velocity` (default `dcf`,
  unchanged): reference forward starts from the last committed box or its
  constant-velocity extrapolation, so DCF, adjacent forward and reference
  forward run together and a frame needs two waits. Fixtures: propose 12.2-12.4
  ms, outcomes identical, boxes within 0.0013 px of `dcf`. Not enabled: needs a
  live SIM truth-scored comparison first.
- The unchanged source rebuilds to the installed library byte for byte
  (sha256 c0b7c0c8...). Native tests: the two hand loose-vs-tight seed cases
  fail identically with the old and new library (pre-existing; release 44 code
  also fails the refinement probe case, fixed by tightening in 45).
- 2026-10-27: release resident-20261026-48 (6b822861) staged with the native
  helper: the Jetson built `libidcs_visual_lock.so` from the release sources
  (sha256 41322871...), equal to the reviewed build; live_surface unchanged.
  Tests PC 512/512, Jetson 512/512, Pi 511/512 (known GStreamer queue flake).
  Capture CHECK 0. Activated: all owners run from 48, the perception process
  maps the new library, idcs-serial stays inactive. Live timing still to be
  measured with a SIM ROI lock against 47 (median 16.5-17.3 ms, p95 ~23).
- 2026-10-27: first SIM ROI lock on 48 (130 s tracked): 53.0 Hz (47: 49.4),
  frame work p50 16.5 / p95 22.7 ms, flow stages p50 total 8.6 ms (47 ~11).
  The per-frame gain is understated: every lock profiles every frame, and the
  profiler syncs all VPI streams at each stage, undoing the stream overlap.
  Release 49 profiles every 10th frame only (`IDCS_VPI_PROFILE_EVERY`, set by
  the ROI runtime; unset = every frame, as before). Fixture replay on the
  Jetson: 48 vs 49 unprofiled, 49 every-10 and 49 every-frame all match 1191/1191
  records bit for bit; every-10 wrote 48 profile records against 476.
- 2026-10-27: the first SIM switch after installing 48 was refused: 54 H.264
  access units parsed (a keyframe 0.48 s in) but 0 decoded within the 1 s
  deadline, so the runtime stayed in Standby ("video lost"). The retry worked.
  Same signature as the 2026-10-23 cold SIM start; not related to the tracker.
- 2026-10-27: release resident-20261026-49 (32b863a0) staged with the native
  helper (Jetson build sha256 c1a50818..., equal to the reviewed build), tests
  PC/Jetson/Pi 512/512, capture CHECK 0. Activated: owners on all hosts run
  from 49, perception maps the new library, idcs-serial inactive.
- 2026-10-27 12:51:20: unrequested Jetson-only reset ~108 s after the 49
  install, in steady Camera/YOLO with no lock. Syslog (rsyslog, persistent)
  shows only routine DNS lines up to 12:51:19.78, then the next boot; NUL
  padding in syslog, no shutdown record in wtmp, empty pstore/ramoops (no
  panic), PMC reset_reason SYS_RESET_N (external reset line, not watchdog).
  After boot: VDD_IN 19.1 V / ~0.6 A idle, tj 60 C, soctherm oc3_event_cnt=1.
  PC and Pi did not reset. Points to Jetson input power or the reset line, not
  software. Side effect: PC sim/recorder/UI kept half-open TCP links to the
  old Jetson (PC ESTAB to 5555/5558/5565/25568, Jetson has none), so SIM
  received 0 RTP packets and the switch was refused; PC has no keepalive.
- 2026-10-27: after the reset the Pi also held half-open links (menu display:
  ROI state missing; idcs-manual: 5558/5564/5593). Restarted PC
  idcs-runtime.target and Pi idcs-operator-display + idcs-manual; links match
  on both ends, serial inactive. SIM ROI lock on 49 (147 s tracked, profile
  1/10 frames): 54.0 Hz, frame work p50 16.0 / p95 22.2 ms (48 fully profiled:
  53.0 Hz, 16.5 / 22.7; 47: 49.4 Hz, 16.5-17.3 / ~23). Sampling recovered only
  ~0.5 ms live, against 1.5 ms offline: stream overlap is smaller beside the
  live DeepStream GPU load. Flow stages on profiled frames unchanged (p50
  3.9 + 3.1 + 1.7 ms).
- 2026-10-27: slow ROI frames (49 lock, 1/10 profiled): the slowest 10% are
  slower in every GPU stage together (~1.4x: adjacent 3.95->5.08, interleaved
  3.06->4.66, reference 1.78->2.64 ms), i.e. contention with the video
  pipeline; replenishment/learning add only ~0.7-1.5 ms. The fix is fewer
  GPU waits, not a single stage.
- 2026-10-27: forward/backward pyramidal LK moved from VPI PyrLK to the
  tracker's own CUDA kernels (`native/lk.h`, `lk_kernels.cu`, `lk.cpp`). One
  launch per point set runs forward then backward; a frame now waits twice
  (DCF + adjacent flow, then reference flow from the DCF box). Prototype on
  the Orin under live load: forward+backward of 32 points 0.36 ms vs 4.6 ms
  for VPI's two passes; own Gaussian pyramid equals VPI's bit for bit;
  synthetic shift error 0.080 px vs VPI 0.076, points within 0.024 px of VPI.
  Fixture replay (1191 records): verifier passes with the same outcome in all
  six scenarios (scale centre error p95 0.152 -> 0.105 px); every decision has
  the same state, reason, inliers, acceptance, template update and retained
  points (only box/scale/residual floats differ, box <= 0.07 px); runs are
  repeatable bit for bit, profiled or not; update p50 18.0 -> 7.2 ms (mean
  13.2 -> 5.5). Profiled stages: DCF + adjacent flow 2.3 ms, reference flow
  0.5 ms. Not bit-identical to VPI, so it still needs a live SIM lock. The
  IDCS_VPI_REFERENCE_START trial (B, never enabled) is removed.
- Two build findings: (1) the CUDA runtime beside VPI made NVIDIA's EGL library
  initialise during process exit and double-free (gdb: _dl_fini ->
  libEGL_nvidia -> NvGlEglApiInit -> libnvidia-gpucomp free), static or
  shared; the kernels therefore use the driver API only, in VPI's primary
  context, launched in stream order via vpiSubmitCUDAHostFunction. (2) nvcc
  fatbins differ on every build; an sm_87 cubin is byte for byte stable, so
  the release build reproduces the reviewed hash (sha256 7c92320c...).
- 2026-10-27: release resident-20261026-50 (0c132dec) staged: PC 511/512 (the
  known GStreamer queue flake; 3/3 reruns pass, flaky-rerun.log in the PC
  stage folder; staging stops at the first failing host, so Jetson and Pi ran
  through the same helper with the host list narrowed), Jetson 512/512 with
  the native build equal to the reviewed sha256 7c92320c..., Pi 512/512,
  capture CHECK 0. Activated: owners on all hosts run from 50, perception
  maps the new library, idcs-serial inactive.
- 2026-10-27: SIM ROI lock on 50 (142 s tracked, no loss; profile 1/10):
  frame work p50 7.3 / p95 11.6 ms (49: 16.0 / 22.2; 47: 16.5-17.3 / ~23),
  native p50 7.5 / p95 11.1 ms, tracked 56.1 Hz, 93% consecutive source
  frames. Only 128 of 10798 frames took longer than 16.7 ms and the ROI worker
  dropped 11 of 12338. The remaining gaps are upstream: processed frames are
  >25 ms apart in source time 765 times (source interval p95 32.9 ms,
  receive p95 29 ms), so the SIM source/stream, not the tracker, now limits
  the rate. Next by the user's order: fault detection and display (stale
  links after a Jetson reset), then a SIM target-speed option.
- 2026-10-27: fault detection, phase 1 (user: "fault detection is the true
  reason we had installed the red indicator"; all faults light the lamp for
  now, exclusions later; a single joystick click acknowledges, then the
  system tries to repair). The joystick click is GPIO5, which also toggles
  MANUAL, so the click acknowledges only while the red light fast-blinks
  for a new fault (0.5 s settled), MANUAL is off and no E-stop is engaged
  (user choice). The lamp is fast for unacknowledged, slow for
  acknowledged-but-present or unknown, and off for clear; E-stop stays
  steady. The Pi display owns the board (`rpi.display.faults`,
  `common.faults`). It detects:
  - the coordinator, panel, PC and clock links;
  - video and perception once a source has settled;
  - runtime, config, return-route, recorder and RPC faults, and failed mode
    switches;
  - Jetson restarts, updates and coordinator restarts, from
    `runtime_process_owner`, which persists across display restarts.

  Acknowledgement repairs what the Pi can: it reopens links, reopens a
  failed receiver, and restores the pre-restart software mode
  (source/scene/YOLO-ROI). It never restores a hardware backend. Faults
  are logged to `~/.local/state/idcs/faults.jsonl`.
- ZMTP heartbeats (1 s / 4 s, connect timeout 2 s) on every runtime
  service's context through `common.zmq_keepalive`. The bridge and serial
  code are untouched. Proof (`tests/test_zmq_keepalive.py`): a proxy
  black-holes an established link as a reset host would. The heartbeating
  SUB reconnects in ~4 s, while a plain SUB stays on the dead link. This is
  the transport fix for the stale PC/Pi links after the 12:51 Jetson reset.

## 2026-10-27 — release 51 install (fault detection phase 1, ZMTP heartbeats)

- Tag `resident-20261026-51` (a9a0799c); native library unchanged (7c92320c…).
- Stage: 530 passed on PC, Jetson and Pi (adds test_faults, test_zmq_keepalive).
  Capture CHECK 0; cutover accepted 19:43, hardware_qualified false.
- First run on the Pi had no stored Jetson identity, so it took the running
  coordinator as baseline (`~/.config/idcs/fault-monitor.json`) and raised no
  restart fault; lamp clear. The "JETSON UPDATED" path shows from the next
  Jetson restart or release on.
- Not yet verified live: physical red-light patterns and the joystick
  acknowledge.

## 2026-10-28 — fault detection phase 2: restart helpers and repair ladders

Release 51 test (coordinator restart in standby, 13:0x): the restart was
reported, but so were three PC-link faults from the new coordinator's first
1–2 s, and overnight two 0.23 s return-route RPC deadlines lit the lamp. The
user decided a restart is a response to a fault, not a fault.

- A deliberate restart (new PID, systemd restart count unchanged) and a
  coordinator update are History-only `info` records. A crash (restart count
  grew), a unit that gave up restarting, a Jetson reboot and the mode a
  restart lost (`mode_lost`) are faults.
- Conditions count after 1 s of failing; coordinator-reported conditions are
  ignored for 5 s after the coordinator (re)appears.
- New `tools.resident_repair` (`idcs-repair` on the Jetson and the PC; 13 -> 15
  resident units). It dials the Pi display (port 5587; no inbound PC/Jetson
  control address), reports watched units every 2 s and restarts only units
  in its config list, at most twice per 10 min. Bridge, serial, controller and
  manual are refused in code.
- Each fault has a ladder of fixes (`rpi.display.faults.LADDERS`): one runs on
  acknowledge, the next by itself while the fault persists (10 s after a
  reconnect, 45 s after a restart).
- Correction to the earlier plan: the PC clock link responder is in
  idcs-sim-runtime, not idcs-pc-mode-agent.
- Update in place from a release without the helper adds it
  (`resident_topology.migration_plan`: roles without a legacy origin may be
  missing from the installed inventory).

## 2026-10-28 — release 52 install (fault detection phase 2)

- Tag `resident-20261026-52` (eab9f72e); native library unchanged. Stage 550
  passed per host, capture CHECK 0, cutover accepted 13:37 (first update in
  place that adds units: idcs-repair on the Jetson and the PC).
- Both helpers connected to the Pi hub (5587) within seconds. The update was
  logged as History only ("Jetson updated to resident-20261026-52"); no
  fault raised, lamp clear.
- Follow-up: the Jetson helper runs `sudo -n systemctl show` every 2 s, which
  writes three sudo/pam lines to the journal each time. `show` needs no root;
  only `reset-failed`/`restart` should use sudo.
- Not yet verified live: a ladder fix on a real fault, and the joystick click.

## 2026-10-28 — SIM Fast target scene; helper reads without sudo

- The user asked for a menu option to make the SIM target fast. New scene
  `fast` (menu Simulator > Fast target) = Single + `configs/sim/target_fast.yaml`
  (1.0 m/s, both axes; Single stays 0.25 m/s). Added to every strict scene
  list: RuntimeSelection, RuntimeSceneTelemetry, CamState.sim_scene, HUD pose
  check, operator command parse, runtime menu, operator agent scene list, Pi
  menu filter; `pc.sim_runtime --fast-config`; config readiness validates the
  fast variant like swarm.
- `tools.resident_repair` reads unit state with plain `systemctl` (no sudo
  journal lines every 2 s); sudo only for reset-failed/restart.

## 2026-10-28 — controller HUD stays on during normal ROI tracking

User (SIM single, ROI locked, AUTO on): "the usual tracking ui like
feedforward is not active", and "these tracking overlays belong to the
controller and not yolo". Cause: `OperatorDisplay._draw` dropped the whole Pi
HUD whenever a ROI lock was visible (`roi_return`), a rule from the isolated
ROI trial (2026-10-14) that also matched normal seamless ROI after deploy-109,
although normal ROI's Jetson overlay draws only box + reticle
(`live_trial.decorate(labels=False)`). Now only the trial/visual-lock modes
hand the overlay to the Jetson; normal ROI keeps the Pi HUD minus its centre
reticle (`PiHudRenderer.render(reticle=False)`). PC HUD unchanged (it never
hid; it draws its reticle over the Jetson's).

Separately, feedforward really is off in SIM: `RuntimeMenuActions` sends a
fixed SIM profile (`ResidentControlProfile(source_clock='pc_monotonic',
coast_s=.5, idle_return_s=1.)`: Kp 2.5, FF 0, predict 0) since 2026-10-22;
only Camera reads `controller.*` from config. Not changed; offered as a
config-driven SIM profile.

## 2026-10-28 — SIM mount follows the identified plant; SIM gains from config

User: "we would be using the plant model to simulate movement … that has been
the plan since". I first answered that no usable fit existed; that was wrong
(I had looked only at the 2026-09-08 low-range fit, whose untracked report
lives in the main checkout). The 2026-09-14 PID-range wire fit is qualified on
an independent sweep (yaw omega RMSE 0.024 rad/s, pitch 0.033; tracked in
`artifacts/gimbal_fit/controller_sysid_pid_range_wire_20260914/`), and the
2026-09-27 replays matched hardware tracking within ~1-2 mrad with the
measured F6 model. Decision (user): identified plant is the SIM default.

- `jetson/motion/plant.py`: `IdentifiedPlantBackend` — request -> measured F6
  speed (`common/gimbal/f6_speed.py`, split out of the serial driver, re-exported
  there) never above the cap -> fitted first-order plant; no fitted bias while
  told 0 (stepper holds), as in `tools.replay_hardware_trials`. Fit loaded only
  through its validation report; the motion runtime refuses to start
  otherwise. `controller.simulated_mount.plant: ideal` restores the old
  substitute. Fitted plant: yaw tau 6 ms, pitch 29 ms, gain ~1.0; the
  practical change is the F6 steps (0, 0.224, 0.322, ... rad/s; < 0.112 -> 0).
- SIM controller profile from `controller.sim` (Kp 5.9, FF 0.5, predict 0.5,
  sigma 2.0, coast 0.5 s, idle return 1 s, travel 3 rad); before, a fixed
  Kp 2.5 / FF 0 profile in `RuntimeMenuActions`.
- Closed-loop check (scratch, P 5.9, 100 ms delay, 0.3 rad sine at 0.25 Hz):
  identified 30.3 mrad RMS vs ideal 31.3; no limit cycle from the F6 steps.
- Not modelled: encoder feedback cadence (the 2026-09-27 ~13 Hz / 80 ms lag
  belongs to the old bridge polling; the resident real bridge is unmeasured).
- Plan docs updated (migration plan item 3, controller gate 3, verification
  strategy). The fit is unloaded; re-fit under load after the wiring repair.

## 2026-10-28 — release 53 install (identified SIM mount, SIM gains, Fast target, ROI HUD)

- Tag `resident-20261026-53` (4c1c8bbc); native library unchanged.
- Stage: PC 572 passed. The known GStreamer flake
  (`test_gstreamer_live_queue_insert_remove_and_reopen_without_gpu`) failed
  once on the Jetson and once on the Pi; each rerun passed 572. The failed
  attempts are kept as `deployments/resident-stage-20261026-53-{jetson,pi}-gst-flake-*`
  and `IDCS-releases/resident-20261026-53-gst-flake-1` on those hosts.
- Capture CHECK 0; cutover accepted 14:45.
- After: menu scenes Single / Fast target / Swarm; Jetson helper writes no
  sudo lines. The display reported the install as History, and
  "MODE LOST IN RESTART: was SIM/ROI" (acknowledge restores it). It also
  raised VIDEO LOST / NO PERCEPTION DATA while the cutover quiesced the old
  services: a planned activation should mute the board (follow-up).

## 2026-10-28 — fault detection phase 3: the same faults on the PC

- `menu_view_v1` (Pi -> PC, existing link) carries `faults` (banner, light
  state ack/active/clear, counts); `pc.fault_banner` draws the banner where
  the Pi draws its alert, with a red dot blinking like the panel light, and
  "K TO ACK". PC K sends the new `ack` menu key; the Pi acknowledges with
  source `pc` and starts the same fixes. An older display (no `faults`) or a
  stale link draws nothing. No new socket or port.
- Correction to the release 53 note: the VIDEO LOST / NO PERCEPTION DATA raised
  by the old display during the cutover were never on the new display's board
  (the board is in memory); they are History only, and the old display's lamp
  blinked for ~14 s. Muting during activations would need a cutover change;
  not done.

## 2026-10-28 — relay-friendly fault light and Panel lights: Quiet

User: "the relays can be quite noisy"; the red fault relay had switched at
4 Hz since the 14:45 install (MODE LOST unacknowledged). Acknowledged twice
from the PC through the menu link (Faults > Acknowledge & retry fixes): the
SIM/ROI restore was refused by perception ("incoming resident source not
progressing": SIM RTP 475 pushed, 52 parsed, 0 decoded), which raised
INCOMING SOURCE NOT PROGRESSING; its fix restarted the PC SIM runtime. Both
faults stayed active (slow blink). The SIM decode stall is not yet diagnosed.

- Patterns: unacknowledged 1 s on / 1 s off; acknowledged-present or unknown
  a 0.3 s flash every 5 s (was 4 Hz and 1 Hz).
- New Pi display setting Faults > Panel lights (Normal | Quiet), sent on the
  fault lamp lease (`quiet`); runtime control mutes the red fault pattern and
  the yellow relay output (the yellow state is still reported). E-stop red
  and the shared safety/fire-control lamps are never muted.
- The PC dot blinks with the light while unacknowledged and is steady after.

## 2026-11-01 — release 54 install (PC faults, relay-friendly light, Panel lights: Quiet)

- Tag `resident-20261026-54` (4434f73c); native library unchanged.
- Stage: PC and Jetson 577 passed first time. The Pi needed four attempts:
  the lease-window timing test (`test_five_back_to_back_lease_windows_with_real_retirement[True-3.0]`)
  failed once and the GStreamer flake twice more; the fourth passed 577.
  The failed attempts are kept as
  `deployments/resident-stage-20261026-54-pi-{flake-1,gst-flake-2,gst-flake-3}`
  and the matching `IDCS-releases/resident-20261026-54-*flake*` on the Pi.
  The GStreamer test now fails often on the loaded Pi (1 of 4 alone at load
  3.5); fixing it is a follow-up.
- Capture CHECK 0; cutover accepted.
- After: Faults > Panel lights set to Quiet from the PC over the menu link
  (relays noisy, nobody at the bench). The Pi panel state then showed
  `lamp: ack, quiet: true` with red and yellow outputs off for every sample.
  The board after the restart held only "MODE LOST IN RESTART: was SIM/ROI"
  (unacknowledged). The SIM decode stall (Jetson parses the SIM RTP but
  decodes no frames) is still open, so the Simulator is not restored.

## 2026-11-01 — SIM stall, ROI pad blocks, acknowledge repairs

User: "complete the open items" (hands off throughout).

**SIM decode stall (10-28).** Not reproduced. Standby -> SIM took 70-95 ms
(perception commit) in five warm cycles, 112 ms right after a PC renderer
restart, 196 ms after a Jetson perception restart, 163 ms as the first switch
after the release 54 install. The 10-28 diagnostic: SIM frames first reached
the parser 0.9 s before the 1 s readiness deadline, the first keyframe 0.54 s
later, 52 parsed and 0 decoded; the perception journal has no decoder error
and no record of the refusal. The fault stayed after the ladder restarted the
PC SIM runtime and cleared only when the release 54 install restarted
perception, so the stuck state was in perception. Facts checked: the PC
renders only while SIM is selected (stream starts at the renderer commit); the
sender repeats SPS/PPS every second (`config-interval=1`, GOP 30 at 60 fps).
Changes:
- `source_stalled` ladder: ask for the refused mode again; restart the source
  (SIM runtime or perception); ask again; restart Jetson perception; ask
  again. Only software selections are asked for again (never a hardware
  backend, never Standby). The coordinator status keeps `last_requested`
  after the transition so the display knows what was refused.
- Perception prints the refusal with its input diagnostic
  (`[deepstream.ingest] sim refused: ...`) so the next one is in the journal.

**GStreamer flake = real race.** `RoiPipeline.block()` used an IDLE pad probe
and assumed it keeps blocking. Measured on GStreamer 1.24 (Jetson), 1.26
(Pi), 1.28 (PC): with an IDLE probe installed 30 buffers passed in 0.5 s;
with BLOCK_DOWNSTREAM none. ROI branch insert/remove therefore had no real
barrier: a frame meeting the unlinked tracker pad stopped the source
("not-linked"), which is the Pi staging failure (always the frames-resume wait
after deactivation). The same can stop the Jetson pipeline on ROI entry/exit
under load. Fix: IDLE|BLOCK_DOWNSTREAM (held buffer goes to the relinked
peer). New test variant holds the graph unlinked for 100 ms: fails on the old
code every time, passes now; the test passed 15/15 on the Pi at load 6.4.
`NativeSourceSwitch.switch` uses the same IDLE "barrier"; its admission token
fence drops stale frames, so it is left as is (follow-up: make it a real
block after checking the NvDCF reset path).

**Acknowledge ran fixes for recovered faults.** The PC K acknowledgement
(live check: banner "... - K TO ACK" shown in the PC window, ack source
`pc`) restarted Jetson perception for a `return_route` fault that had
recovered at 16:08, which raised VIDEO LOST / NO PERCEPTION DATA and a SIM
runtime error. Acknowledging now starts fixes only for faults still present.
New test fails on the old code.

**Muting during installs:** the release 54 cutover raised no transient fault
(History notice and MODE LOST only), so this is not built.

## 2026-11-01 — release 55 install

- Tag `resident-20261026-55` (5566954b); native library unchanged.
- Stage: PC, Jetson and Pi 581 passed, first attempt each (the Pi needed
  retries for 53 and 54). Capture CHECK 0. The first activation attempt was
  refused by the Claude Code permission check before any step ran; it was
  re-run on the user's hands-off confirmation and accepted at 16:34.
- After: the display listed only "MODE LOST IN RESTART: was SIM/YOLO".
  Acknowledged from the PC: restore ran ("restoring SIM/YOLO") and the
  fault recovered a second later; SIM running, no runtime error.
- Correction to the entry above: muting during installs *is* needed. This
  cutover raised VIDEO LOST and NO PERCEPTION DATA at 16:34:06 from the old
  display while the services were quiesced (as in release 53).
- User: inputs should be inactive during maintenance, not depend on hands
  off. No maintenance lockout exists yet (see the proposal in the session).

## 2026-11-01 — maintenance lock, detached cutover, source-switch fence

User: "why is it that installation can be interrupted by inputs and i would
need to keep hands off, i would expect no input should be active when you do
your work"; then "proceed".

- **Maintenance lock** (`rpi.display.maintenance`): the cutover writes a
  15-minute lease on the Pi before any service action of activate/rollback and
  removes it at the end. While live, the display ignores menu keys (Pi, panel
  navigation, PC) and acknowledgements (click, K, menu), raises no fault, runs
  no fix, keeps the red fault light off and shows INSTALLING on the Pi and PC.
  After: 10 s link grace, new unit-PID baseline. E-stop/safety/manual stay
  live. Activation refuses without the lease; rollback goes on.
  Effective in full from the install *after* the one that ships it (the Pi
  display reading the lease is replaced during that install).
- **Detached cutover**: `--detach` runs activate/rollback as a transient user
  systemd unit (log and exit file in the cohort artifact) and follows it, so a
  lost session cannot stop it half way. Checked: user units run on the PC
  (Linger=no, so the desktop login must stay).
- **Source switch fence**: `NativeSourceSwitch._admit` drops every buffer while
  `switching` (counted in `switch_dropped`); the IDLE probe only marks that no
  push is mid-admission. A real block was rejected: a held old-source buffer
  would be admitted under the new token after release. New test fails on the
  old code.
- **Perception shutdown tracebacks** (`FileNotFoundError` from
  `SemLock._cleanup`, "13 leaked semaphore objects"): not a code fault. logind
  `RemoveIPC=yes` (default) deletes a user's POSIX semaphores/shared memory
  when the user's last login session ends; idcs on the Jetson does not linger,
  so every SSH logout purges the running perception's semaphores (0 `sem.mp-*`
  in /dev/shm while it ran). Open handles keep working, but anything opened
  by name later would fail. Fix: `sudo loginctl enable-linger idcs` on the
  Jetson (no user units there; the Pi already lingers). The Claude Code
  permission check refused this host change; left for the user.
- Pi journal is volatile (only since the 12:37 boot); persisting it is a host
  change, also left for the user.

## 2026-11-01 — release 56 install; unexplained SIM -> Camera switch

- Tag `resident-20261026-56` (f7f87908). Stage: 600 passed on PC, Jetson and
  Pi, first attempt. Capture CHECK 0. Activated with `--detach` at 17:08:50
  (unit `idcs-cutover-activate-20261101T170850`, log and exit file in the
  cohort artifact): accepted; the Pi lease was set and removed. The old
  (release 55) display, replaced during this install, still raised VIDEO LOST
  and NO PERCEPTION DATA at 17:09:13, as expected.
- After: "MODE LOST IN RESTART: was CAMERA/YOLO". The mode had been SIM since
  the 16:35 restore; at 16:51:26 (PC clock; the Jetson clock is 43 s behind)
  the source switched SIM -> Camera (PC UI log, perception tracker reset, Pi
  fire-control lamp output). Nothing in this session sent it, and no menu
  button is configured. With E-stop engaged the joystick does not navigate.
  The remaining paths are the Pi keyboard input, PC window keys, or another
  coordinator client. None logged requests. Now: the coordinator prints every
  set_mode with its result, and the display logs the input each mode change
  came from (pi keyboard, panel, pc keys, fault fix).
- Jetson: the user ran `sudo loginctl enable-linger idcs`. Confirmed
  `Linger=yes`; perception still active with its semaphores. SSH logouts no
  longer purge them, so the shutdown `FileNotFoundError` and the leaked
  semaphore warnings should stop. Check at the next perception stop.

## 2026-11-01 — release 57 install (first with the input lock in effect)

- The user authorized installs without a per-install "ready". Activated
  `resident-20261026-57` with `--detach` at 18:35:29 (unit
  `idcs-cutover-activate-20261101T183529`): accepted. The lease was removed at
  the end. The fault log shows no VIDEO LOST / NO PERCEPTION DATA during the
  install (release 56 raised both). Only the restart info line and the
  re-raised MODE LOST (was CAMERA/YOLO), still unacknowledged.
- Pi persistent journal: `sudo` on the Pi needs a password. Left for the user
  to run from a terminal with `ssh -t`.

## 2026-11-01 — input hints (release 58)

- Asked: regular indications of what each input does. Only the open menu had
  a footer, worded for the joystick on both screens. Now (`rpi.display.hints`):
  one context from the display (panel state, menu, ROI box, install lock),
  worded for the panel on the Pi and for the keys on the PC (the user: keyboard
  indications stay on the PC). Covers idle, E-stop (how to release; joystick
  menu off), MANUAL, ROI box and lock, confirm pages and the PC value editor.
  PC F1/F2/W A S D are named only while the PC panel is in control.
- Fault banner names what acknowledging starts (`CLICK: RESTORE`,
  `CLICK: RESTART PERCEPTION`; PC `K:`). A fault with no fix to start keeps
  `CLICK TO ACK`. The ROI notice no longer names keyboard keys on the Pi.
- Tests: tests/test_input_hints.py (10). Full suite 2479 passed, the same 7
  known failures and the visual_lock_retention collection error.
- Installed release 58 (`--detach`, 19:07:24, unit
  `idcs-cutover-activate-20261101T190724`): accepted, lease removed, no
  faults during the install. First stage attempt passed the test list
  space-separated (the script wants commas) and stopped on the PC before any
  host change; renamed `*.failed-testlist-1`. Then 610 passed per host,
  CHECK 0. Live view: hints published (E-stop context), banner
  `MODE LOST IN RESTART: was SIM/YOLO - CLICK: RESTORE`, left unacknowledged.
- Release 57's logging answered the mode-change question: at 18:39:42 (Pi
  clock) the display logged `set_mode camera ... from pc keys`, then
  `set_mode sim scene=fast ... from pc keys` 5 s later; the coordinator
  applied both (Jetson 18:38:59 / 18:39:04, its clock 43 s behind). So these
  came through the PC window's menu keys, not a fault fix or the panel. The
  16:51 switch was most likely the same path (not logged then).

## 2026-11-03 — one picture on both screens (release 59)

- The user: Pi errors are cut off, and why are the two screens not identical
  copies; the PC look is better. Before, the PC copied only the Pi's menu,
  boxes, notice and hints; it drew the fault banner itself (compact line with
  a dot) and had no status bar or alerts, while the Pi drew a large red alert
  box that dropped characters at the frame edge.
- Now the display publishes everything it draws (`screen` in the menu view)
  and the PC draws it with `rpi.display.render.render`, worded for keys. Both
  use the PC's compact fault line (moved into the shared renderer) and a
  compact red alert panel; long lines wrap. Fault texts kept to 120 chars.
- The banner on screen at 13:15 was a single bridge permit refusal from
  2026-11-02 17:30:18 (1 in 853,817 renewals, SIM fast ROI, simulated
  backend): "stale, uncommitted or inhibited coordinator permit: permit not
  allowed for this selection". The coordinator stopped controller and bridge
  (software-only recovery). Cause not known: the coordinator does not log
  permit refusals. Acknowledged at the bench 13:15:42; cleared 13:16:00.
- Installed release 59 (`--detach`, 13:34:37, unit
  `idcs-cutover-activate-20261103T133437`): stage 613 passed per host, CHECK
  0, accepted, lease removed, no faults during the install. Live view carries
  `screen` (SAFE, OPERATOR TARGET, REC OFF, E-stop clear); banner
  `MODE LOST IN RESTART: was SIM/ROI - CLICK: RESTORE`, left unacknowledged.
- Before the install, 13:23:09: one "perception RPC deadline" (perception
  status RPC event plus RUNTIME error), while the panel was in MANUAL at the
  bench. Not investigated yet.

## 2026-11-04 — perception RPC deadline and lapsed permits: diagnostics (release 60)

- Since 11-01: four `perception RPC deadline` (11-01 16:19, 11-03 13:23,
  11-04 11:59 and 12:03) and three `bridge refused permit` (11-02 17:30,
  11-03 20:46, 11-04 ~11:58), about 1 in 850,000 health rounds each. Every one
  stops controller and bridge (`RuntimeTransaction.maintain`: no permit without
  all fresh status) until the mode is chosen again; acknowledging has no fix.
  11-04 12:03 left SIM untracked until reselected.
- "permit not allowed for this selection" is a lapse, not a selection
  problem: the bridge clears `permit_allowed` when a permit expires unrenewed
  (SIM lease 300 ms). A round whose perception status takes 300-500 ms passes
  its 0.5 s deadline but renews too late; over 0.5 s it is the deadline. So
  both are most likely one slow perception status reply. That reply comes from
  a Python thread in the perception process, beside the video pipeline and the
  ROI tracker; three of four came minutes after ROI locks.
- The user: catch the culprit, no workaround. Release 60 adds diagnostics only:
  `common.stall_watch.StallWatch` (faulthandler watchdog: every thread's stack
  to the journal when a loop does not come round in 0.25 s; no GIL needed;
  20 dumps per process) on the perception RPC loop, the bridge loop and the
  coordinator loop (0.75 s there, since a round may rightly wait 0.5 s); the
  coordinator logs health rounds over 150 ms with each owner's time and every
  stop with its reason; the bridge logs each lapse and refuses with "previous
  permit lapsed N ms before this renewal".
- Unrelated, found here: `tests/test_resident_owners.py::
  test_two_real_processes_keep_owners_across_profile_transition` now fails on
  the PC (and on release 59 sources): `jetson/control_observation.py:169`
  makes `created_monotonic_ns` from float seconds, which loses 1 ns once
  monotonic time passes ~4.2e15 ns (PC up ~49 days). The Jetson (8 days) is
  not there yet. Open item: carry integer ns through.
- Installed release 60 (`--detach`, 13:26:08, unit
  `idcs-cutover-activate-20261104T132608`): stage 646 passed per host
  (includes the real faulthandler dump test on each host), CHECK 0, accepted,
  lease removed, no faults during the install. After: MODE LOST was SIM/YOLO,
  left for the bench. No stall or slow-round line yet (nothing running).

## 2026-11-04 — ROI fast-target bench; in-order tracking (release 61)

- User: tracking fast SIM targets "loses the target". Evidence: every ROI lock
  on 11-03/04 ended on the tracker's own gates (weak DCF response, DCF/feature
  disagreement, too few features); 3 of today's 4 never got past acquisition.
  The lock records (`/var/lib/idcs/visual-lock/seamless/sim/session-*`) show
  the seed on frame N, catch-up at N+4 and N+6/7 (75 ms steps,
  `bounded_catchup`), then live tracking resuming 4 frames later, and 1 frame
  in 20 missing while tracking (arrival gap 31 ms, tracker work normal).
- The 4-frame resume gap is the resident worker, not a dropped frame:
  `RoiWorker._next_frame_locked` sampled any queued backlog down to 75 ms
  steps once seeded, and acquisition holds the worker ~100 ms.
- New `tools/roi_bench.py` (see visual_lock.md "Fast-target bench"); clips in
  the scratchpad (not kept), reports in `artifacts/roi_bench/20261104/`
  (summary committed). Overshooting-operator clip, 180-frame window:
  release 60 44% acquired / 18% held; every-frame catch-up alone 57/27;
  in order with source gaps 100/33; no gaps 100/63. Held and mount-following
  clips: 92-100% acquired, 70-87% held, unchanged within noise.
- Release 61: acquisition tracks every cached image; the worker tracks queued
  images in order and samples only a backlog over 150 ms
  (`RoiWorker.LAG_BOUND_NS`, the SIM controller's capture-age limit); each
  `frames.jsonl` row records `skipped_before`. Native library unchanged.
- Measured along the way: native tracker creation 28-40 ms per lock (163 ms
  the first), seed 21-31 ms. A pre-created tracker would shorten the backlog.
- Next: whether the remaining 1-in-20 gaps are source drops (read
  `skipped_before` from the next live locks), then search where the target is
  heading (step 3) for the frames that do go missing.
- Installed release 61 (`--detach`, 14:16:11, unit
  `idcs-cutover-activate-20261104T141611`): stage 651 passed per host, CHECK
  0, accepted, lease removed, no faults during the install. MODE LOST was
  SIM/YOLO, left for the bench.

## 2026-11-04 — first perception stall caught; CPU per thread (release 62)

- 14:08:07 (Jetson clock; standby, 1.5 min after the bench's last replay):
  `[deepstream.ingest rpc] loop stalled 1254 ms during poll`, seen on the Pi
  as "RETURN VIDEO ROUTE: perception RPC deadline" (raised 14:08:57, recovered
  a second later). The stack dump, 250 ms in: every Python thread idle (RPC
  thread in zmq poll, ROI worker and mode channel waiting, snapshot transport
  in poll), the main thread at `roi_pipeline.py:568`, a non-blocking recv in
  the GLib ROI poll; four native threads with no Python frame. So no Python
  code was running: either a native thread held the GIL (e.g. a GStreamer
  callback being marshalled) or the whole process was held up in the kernel
  or a driver.
- Release 62: each stall line adds which threads used CPU during it
  (`/proc/self/task`, sampled every 200 ms; 2.4 ms per sample for
  perception's 68 threads), busiest first. A busy holder shows up; a stuck
  process shows almost none.
- Installed release 62 (`--detach`, 14:27:19, unit
  `idcs-cutover-activate-20261104T142719`): stage 653 passed per host, CHECK
  0, accepted, lease removed, no faults during the install. MODE LOST was
  SIM/YOLO, left for the bench. Jetson bench scratch: `/tmp/roi-bench`.

## 2026-11-04 — ROI lock: feature/DCF lead (release 63)

- User: "goal should be that lock is never lost", and the ROI tracker should
  hold a clearly visible target on its own (no YOLO).
- Bench per-frame traces (`tools/roi_bench.py replay --trace`) against truth:
  at every loss the DCF had slid 5-12 px off while all 17-25 FB-checked
  features still followed the target; rejections freeze the box, the next
  frame starts staler, three end the lock. In other cases the reverse: features
  and box drifted ~7 px, the DCF re-found the target and was rejected for
  disagreeing.
- `VisualLock._lead` (`IDCS_VPI_FEATURE_LEAD`, default 30 frames, `off`): a
  tracking lock with a weak or disagreeing DCF follows the side backed by
  seed-image flow when that has enough points and agrees with one side, else
  the side whose step matches the box velocity over normal frames; matching
  neither is rejected. No template learning, size held, DCF re-centred.
  Seed-image flow alone was too often short of points (it never fired in the
  first version) and sometimes backed neither side when one was right.
- Bench (release 61 timing, 1 frame in 20 missing; five clips incl. two new
  operator styles kp 2.5/24 frames and kp 4/12 frames): whole-clip locks 15,
  ~9 min tracked, 0 lost (lead off: 9 of 15 lost on the two hardest);
  3-second locks 180, 1 lost (lead with seed-image veto only: 6). Box error
  p95 2.7-3.8 px, max 13.4 px. Lead limit 60/120 changed nothing. Reports in
  `artifacts/roi_bench/20261104-lead/` (summary committed).
- Not yet: live confirmation; the remaining missing frames (`skipped_before`).
- Installed release 63 (`--detach`, 16:22:02, unit
  `idcs-cutover-activate-20261104T162202`): stage 657 passed per host, CHECK
  0, accepted, lease removed, no faults during the install. MODE LOST was
  SIM/YOLO, left for the bench.

## 2026-11-07 — live SIM ROI lock trial, seed-truth channel (release 64)

- User: the Fast target's course is fixed, so the live ROI tests can run
  without a person. Chosen seed source (asked): the SIM target box, seed only.
- `pc.sim_runtime --seed-truth-bind tcp://127.0.0.1:25573` (XPUB; the box is
  projected, ~0.5 ms, only while a subscriber exists) publishes the target's
  box per rendered frame with its exact identity. `tools/roi_live_trial.py`
  (PC) selects SIM / Fast target, switches tracking to ROI, and runs locks
  seeded with a jittered 96x72 box on an exact return frame, scoring the
  tracked box against the same channel and recording the SIM mount's pose
  (`zmq_gimbal_state`). AGENTS.md records the exception. Release 64 installed
  (`--detach`, stage 672 passed per host, CHECK 0, accepted); PC suite 7 known
  failures + retention collection error, 2502 passed.
- First attempt after the release 63 restart: perception refused SIM
  ("incoming resident source not progressing": 52 parsed, 0 decoded, 0.36 s
  after the first keyframe), exactly as on 10-28 after an install. Its SIM
  decoder had not decoded since the process started; the next selection
  worked. Cold-start decode vs the 1 s readiness deadline, not yet fixed.
- The agent's `sim_scene` read `single` while the runtime selection was
  `fast` (display field lags; not investigated).
- Results (artifacts/roi_live/20261107/): 6 locks of 5-8 s, all acquired,
  none lost, error p95 <= 5.5 px, max 7.5 px. But the SIM mount held at
  pan/tilt 0: controller activity `safety_hold` for every frame (panel
  automatic-tracking gate GPIO12 off, manual on or E-stop; read from the
  panel, never synthesized). So these are held-camera locks; the following
  camera case needs the panel's automatic tracking on.
- Correction: Codex has had lab access since 2026-10-21 (`codex-bridge/RULES.md`);
  the earlier remark that its rules forbid lab hosts was wrong.
- Endurance (held camera, panel automatic tracking off), 22:16-22:38: 10 locks
  x 120 s on Fast target, all acquired, none lost (20 min, ~64,000 scored
  frames). Error p50 0.4-4.8 px per lock, p95 <= 5.1 px, max 5.7 px, no frame
  over 24 px; mount pan/tilt 0 throughout (`safety_hold`). Jetson: no loop
  stall >= 250 ms, no permit lapse; three slow health rounds 150-192 ms
  (perception), under the 0.5 s deadline. Report
  `artifacts/roi_live/20261107/endurance-held-10x120.json`.
- Following camera (user took PC panel control, F4 then F1 AUTO TRACK),
  22:46-22:57: 20 locks x 60 s on Fast target. Mount followed (pan to about
  -29 deg; controller `tracking` ~98% of frames, the rest clock_unavailable /
  capture_age_out_of_bounds / idle_return). All 20 acquired; 8 held 60 s;
  12 lost: 8 within 0.5-1.5 s, then 5.0, 7.3, 41.3 and 48.4 s. Reasons: weak
  DCF response (8), DCF/feature disagreement (2), insufficient
  forward/backward features (2). Every lost lock was on the drone when it
  ended (scored error max 4.2 px, no frame over 24 px): these are false
  losses. Early ones: 'tracking' with the box right, then three rejected
  frames in a row; the feature/DCF lead did not take them (it runs only in
  'tracking', and its motion check limit is ~3-5 px for these 45x21-49x31 px
  refined boxes). The bench did not show this: its mount differs from the
  live controller, which slews hard right after the lock. Held camera: 10/10
  for 120 s. Report `artifacts/roi_live/20261107/endurance-follow-20x60.json`.

## 2026-11-07 — exact live-lock replay (release 65)

- Seed-truth messages carry `scene_frame` and the applied pose;
  `roi_live_trial --traces DIR` saves each lock's truth stream;
  `roi_bench render --from-trace` re-renders those frames (aborts if the
  re-rendered target box differs from the live one by > 1 px) and `replay
  --live-session` runs the lock's seed, catch-up and every frame the Jetson
  processed, reporting the first decision that differs from live.
- First stage: Pi `test_seamless_roi::test_five_back_to_back_lease_windows_
  with_real_retirement[True-0.1]` TimeoutError (passed 5/5 reruns, 40 cases:
  a timing flake under Pi load). Renamed the attempt `*.failed-flaky-1`
  (stage folders and release checkouts on all hosts) and the aborted clone's
  PC folder `*.failed-clone-1`. Restage: 672 passed per host, CHECK 0.
  Installed (`--detach`, 23:21), accepted. The install dropped PC panel
  control (the PC UI restarted with PC CONTROL off).

## 2026-11-08 — ROI lead for a following camera (release 66)

- Traced live run (PC panel control, F4/F1 by the user), 23:33-23:54: 20 x 60 s,
  8 lost, all 0.7-1.1 s after the seed, box <= 7 px from the drone; 12 held
  60 s. Report `artifacts/roi_live/20261107/endurance-follow-traced-20x60.json`.
- Re-rendered 8 locks (7 lost, 1 held) from their traces: target box matched
  the live one exactly (0.0 px); replays end the way the live locks did.
- Cause: the SIM mount slews ~0.85 deg/frame after the lock; its pose reaches
  the renderer unevenly, so the image step skips (1 px) then doubles (11-14 px)
  at 3-7 px/frame. On the jump the DCF lost the target (psr 4-6.7, 11-24 px
  off) while all 22-23 features passed FB with step error <= 0.3 px. The lead
  refused them (velocity tolerance ~3 px; a 50/50 velocity average halved by the
  preceding 1 px step); the frozen box then made the next frames worse.
- Fix (`jetson/visual_lock/fusion.py`): windowed velocity (last 8 accepted
  positions), expected step from the box's own frame, tolerance max(box limit,
  1.5 steps); strong unrivalled features up to max(3 steps, 3/4 box); marginal
  DCF (psr < 9) is no rival for strong features; a confident DCF within
  tolerance wins a tie; lead also while uncertain/re-acquiring once tracking
  was reached. An intermediate version lost a synthetic fast-manual2 short lock
  (features carried a 6 px offset over a psr-10 DCF); the tie rule fixed it.
- Bench: 7/7 live losses now hold (no rejected frame, error <= 3.5 px), the
  held lock unchanged; synthetic clips (`--catchup every`) equal release 63
  (whole-clip 0 lost; one fast-40s short loss in both), fast-manual p95 11.5 ->
  4.0 px. Live confirmation next.
- Installed release 66 (`--detach`), stage 675 passed per host, CHECK 0,
  accepted; PC suite 7 known failures + retention collection error, 2505
  passed.

## 2026-11-08 — release 66 live check; SIM pose holds and catch-up jumps

- Traced live run on release 66 (PC panel control, F4/F1 by the user): 20 x
  60 s, all acquired, 13 held 60 s, 7 lost (1.0, 0.9, 1.4, 1.0, 2.5, 20.0,
  52.1 s), every one on the drone when it ended (scored error max 12.5 px, no
  frame over 24 px). Earlier runs: 12/20 and 8/20 lost. The release 66 lead
  now carries the 11-14 px doubled steps live. Report
  `artifacts/roi_live/20261108/endurance-follow-r66-20x60.json`.
- Exact replays of the 7 (re-render mismatch 0.0 px) end as live. New cause:
  the SIM renderer holds the last received mount pose; pose messages arrive
  unevenly, so the rendered pose stays still for 1-2 frames and then catches
  up 3 steps (0.045 rad) at once: image steps of ~2 px, then 13-30 px in one
  frame, while the mount turns ~0.015 rad/frame. A real gimbal moves
  continuously; this is a SIM delivery artifact. Rendering at the pose
  extrapolated to frame time would remove it, but the resident design says
  "no extrapolation" (docs/resident_runtime_implementation.md); left for the
  user to decide.
- Tracker (`jetson/visual_lock/fusion.py`): strong unrivalled features (now
  >= 80% of tracked features pass FB and the rigid fit, was 90%) may follow a
  coherent jump up to the box's longer side (was 3/4 of the shorter side):
  the whole patch moving together is the camera, not drift. Bench: 5/7 new
  losses hold (006, 008, 009, 017, 019); 005 and 016 jump 24-27 px and the
  LK flow itself fails (no valid points). 019 holds but settles ~9 px off:
  after the jumps the windowed velocity points elsewhere and a psr-9.3 DCF
  9 px off out-ranks exact features. Limiting the confident-DCF tie to the
  normal disagreement limit fixed that but brought back the fast-manual2 short
  loss, so it was kept as is. The 8 release-65 live locks still follow every
  frame; synthetic clips (`--catchup every`) equal release 66.

## 2026-11-09 — SIM renders the mount interpolated at frame time (release 67)

- Why "no extrapolation" (user asked): the old bridge render predictor drew
  the camera from commands assumed executed and nominal F6 speeds (0.019 rad
  mismatch, up to 2x speed error), and a predicting SIM could hide controller
  lag. User chose: interpolate between real samples at a fixed render delay
  (as the pre-resident `MeasuredPoseTimeline`), faster SIM pose, higher SIM
  capture-age limit.
- Measured before (SIM Fast, 30 s): pose 52 Hz (20 ms period), gaps p99 30 ms,
  max 33 ms; Jetson observation age p50 134, p95 148, p99 163 ms against the
  150 ms SIM limit. The renderer held the last pose, so frames were also
  stamped fresher than the pose they showed (0-33 ms).
- Change: `jetson.motion.runtime --pose-period-ms 5`; `pc.resident_sim`
  stamps each sample at receipt - (Jetson publish - sample) (receipt on a
  receiver thread), renders and stamps each frame at now - 12 ms
  interpolated between two samples, holds a frame with no later sample
  (`video_holds['pose not bracketing frame time']`); SIM `max_capture_age_ms`
  150 -> 175.
- Release 67: stage 696 passed per host (adds test_resident_scoring,
  test_runtime_display), CHECK 0, installed (`--detach`), accepted. PC suite:
  7 known failures + retention collection error, 2504 passed. First SIM
  selection after install refused (known cold-start "not progressing", 52
  parsed / 0 decoded); retry fine.
- Measured after: pose 207 Hz, gaps p50 5.0, p99 7.4, max 16.6 ms;
  observation age p50 108, p95 144, p99 156, max 179 ms. One-off verify
  fixtures (`tools/verify_resident_renderer.py`, `resident_pose_fixture.py`,
  ...) still feed 50 Hz poses and would hold more frames at the 12 ms delay.
- Traced live run on release 67 (PC panel control by the user): 20 x 60 s,
  all acquired, **17 held 60 s**, 3 lost (earlier runs 12, 8, 7 of 20).
  Controller `capture_age_out_of_bounds` fell to 0-28 frames per lock (was
  21-355). Report `artifacts/roi_live/20261109/endurance-follow-r67-20x60.json`.
  - Lock 0 (first after the mode switch), 0.5 s: "source frame gap", 151 ms
    of source time between two processed frames (frame ids 8 apart): frames
    rendered but not processed in time on the Jetson (open perception-stall
    item), not a tracker decision.
  - Lock 4, 5.7 s: live feature lead over a DCF that disagreed for many
    frames, box ~18 px off at the end; lock 7, 1.1 s: box kept the 95x71 seed
    size, "insufficient feature spread". Neither reproduces from the trace
    re-render (truth mismatch 0.0 px): both replays follow every live frame
    and the replay DCF never disagrees in lock 4. Likely the live H.264
    encode (bitrate during fast pans) differs from the bench re-encode; an
    exact replay needs the live bitstream recorded.
  - Renderer holds: 1862 of 62736 frames (3%) "pose not bracketing frame
    time", more than the 7.4 ms p99 pose gap explains; probably the ~9 ms
    render holding the GIL so the receiver thread appends late. Processed
    frames per 60 s lock fell from ~3190 to ~2950.

## 2026-11-09 — release 68: 18 ms SIM pose delay, exact uplink capture

- Probe (receiver thread as in sim_runtime, 60 Hz render instants): newest
  pose sample age p50 2.7, p99 9.4-12.7, max 14.9-17.7 ms, idle or with a
  9 ms GIL-holding main thread: Jetson publication is bursty, not the GIL.
  `POSE_DELAY_NS` 12 -> 18 ms; poses are taken again just before render.
- Re-rendered replays no longer reproduce some live losses (release 67 locks
  4 and 7 follow every frame on the bench): the live encoder's state and
  timing differ. `pc.video_writer` gets an optional leaky tee into an
  appsink drained by a writer thread (on in `pc.sim_runtime`); the loopback
  `SimUplinkCapture` command copies the exact sent access units from the next
  keyframe with their frame ids (`--capture-root`, default
  `~/.local/share/idcs/uplink-capture`, 256 MB cap each).
  `tools.roi_live_trial --capture` records each lock (gap first so the clip
  starts at a keyframe before the seed); `roi_bench render --from-trace T
  --capture DIR` builds the replay clip from those bytes.
- First stage attempt given a wrong commit id (47b8e0b9, not 1b1b7033):
  refused at checkout before any test. Kept as
  `IDCS-releases/resident-20261026-68.failed-commit-1` and
  `deployments/resident-stage-20261026-68-pc.failed-commit-1` (PC only; no
  Jetson/Pi folders were created). Restage: 698 passed per host, CHECK 0,
  installed (`--detach`), accepted. PC suite: known 7 + retention error,
  2509 passed.
- Smoke (SIM Fast, 20 s): 1130 frames, 19 held (1.7%, was 3%); a 2 s capture
  wrote 92 access units from a keyframe.

## 2026-11-09 — release 68 live endurance; renderer readback fix

- Live, SIM Fast, follow, 20 x 60 s with `--capture`
  (`artifacts/roi_live/20261109/endurance-follow-r68-20x60.json`): 19/20
  held (r66 13, r67 17), worst error p95 3.5 px, max 7.9, none over 24 px.
  The first lock after the mode switch held this time.
- Lock 6 lost at 0.97 s, "weak DCF response", box within 2.2 px until then.
  Exact replay from the captured bitstream (`roi_bench render --from-trace
  --capture`, then `replay --live-session`) reproduces it: frame 186 has
  66.8 ms of source time after frame 185 (frame ids consecutive), the target
  steps 32 px, flow keeps 1 of 24 features, DCF PSR 5 and lost two frames
  later. Not a tracker decision on normal video; the SIM skipped 3 periods.
- Across all 20 captures: of 54938 frame intervals 16342 were 2 periods
  (33 ms), 210 were 3, 65 were 4 or more; the uplink ran ~46 fps, not 60.
  Pose holds were only 561 (1%): the render loop itself overran. Offline
  profile of `SimCamera.next_frame`: p50 10.4, p95 14.1, max 17.2 ms, half
  of it the readback `frame[:] = img[::-1, :, ::-1]` (numpy byte-wise
  reversed-stride copy, 6.2 ms). `cv2.cvtColor(img[::-1], COLOR_RGB2BGR,
  dst=frame)` gives identical bytes in 0.6 ms: frame step p50 5.2, p95 6.5,
  max 7.7 ms. Test pins the readback orientation and channel order.
- Open: whether the tracker should also ride out a multi-period frame gap
  (real cameras drop frames too); first confirm the SIM at a steady 60 fps.

## 2026-11-09 — release 69 installed; remaining SIM frame gaps traced to the PC's 100 Mbit/s link

- Release 69 (7f579979, readback fix): first stage call passed the test list
  space-separated (the script splits on commas); no tests ran. Kept as
  `IDCS-releases/resident-20261026-69.failed-testlist-1` and
  `deployments/resident-stage-20261026-69-pc.failed-testlist-1` (PC only).
  Restage 698 passed per host, CHECK 0, installed, accepted. PC suite: known
  7 + retention error, 2510 passed.
- Live smoke (SIM Fast, 15 s capture): 57.4 fps, 820/847 intervals on time
  (r68 endurance ~70%); still 14 double and 12 triple-or-longer gaps, spread
  evenly (~1 per second). Renderer: 47 holds "pose not bracketing", max
  render 17.3 ms (one).
- Pose stream on the wire is clean (210 Hz, all axes, max gap 8.1 ms). The
  holds come from poses that carry no clock mapping: running the renderer's
  `pose_age_bounds` on every live pose, ~6% fail "mapping unavailable" in runs
  of 5-18 poses (25-90 ms), ~1.4 runs per second (plus a 0.8 s stale mapping
  right after the mode switch). The Jetson `ClockPoller` resets the watchdog on
  any exchange wider than 15 ms and needs two fresh samples (~40 ms) to
  requalify (deliberate fail-closed policy; not relaxed).
- Exchange width through the relay (Jetson loopback -> operator relay ->
  PC mode-agent long poll): standby p50 2.3, max 8 ms; SIM mode p50 6.1, p95
  14.7, p99 22.2, 44/913 over 15 ms. PC renderer's own responder alone: p99 3.3,
  max 10.3, 0-1 over 15 ms. Relay threads are idle (<3% CPU each). In SIM
  mode plain ping PC<->Jetson reaches 10.5 ms (idle < 1 ms).
- Cause: the PC's LAN adapter `enx00e04c36aba5` is a USB 2.0 RTL8152 (0bda:8152),
  100 Mbit/s only (Jetson 1000). SIM load averages 17.9 Mbit/s in and 6.4 out,
  but 10 ms windows hit 90-107 Mbit/s ~2 times per second each way (video
  keyframe bursts); clock and pose packets queue behind them. The onboard
  `enp4s0` supports 1000baseT but carries the campus network (140.124.39.x).

## 2026-11-10 — release 69 live endurance: 20/20

- Live, SIM Fast, follow, 20 x 60 s with `--capture`
  (`artifacts/roi_live/20261110/endurance-follow-r69-20x60.json`): 20/20
  held the full 60 s (r66 13, r67 17, r68 19), worst error p95 3.5 px, max
  7.3, none over 24 px.
- Uplink frames (all 20 captures, 73551 frames): 98.0% of intervals on time
  (r68 ~70%); 1079 double, 381 triple-or-longer (clock-mapping holds from the
  100 Mbit/s PC link, still present). Mount activity per lock still shows
  84-315 `clock_unavailable` and 8-272 `capture_age_out_of_bounds` ticks.
- Not yet proof that losses are gone: one run of 20 locks. Remaining known
  cause of frame gaps is the PC's RTL8152 link (gigabit adapter, or capped
  keyframe bursts, would remove it).

## 2026-11-10 — release 70: return encoder VBV cap

- PC NIC bursts in SIM (1 ms sampling, release 69): the uplink is fine (max
  46 KB, 3 ms); the return video is not: every 20 Mbps/30 fps return frame
  arrived as a line-rate burst (median 63 KB, 5 ms), keyframes up to 218 KB
  (18 ms).
- Offline sweep on the Jetson (240 SIM frames, return encoder settings,
  decoded and scored on the PC):

  | vbv-size bits | worst frame | at 100 Mbit/s | Y PSNR p50 / p5 | key PSNR |
  |---|---|---|---|---|
  | default 4000000 | 356 KB | 28.5 ms | 49.7 / 45.6 | 53.8 |
  | 2000000 | 228 KB | 18.3 ms | 49.5 / 46.0 | 49.9 |
  | 1000000 | 204 KB | 16.4 ms | 48.7 / 43.7 | 43.2 |
  | 666667 | 117 KB | 9.4 ms | 46.4 / 40.8 | 38.0 |

- `deepstream.return_vbv_bits` (0 = encoder default, else 100k-4M; restart
  tier, registered in `common/config_fields.json`) -> `--return-vbv-bits` ->
  `vbv-size` on `nvv4l2h264enc`; base config 666667. Release 70 (28740494):
  709 passed per host, CHECK 0, installed, accepted. PC suite: known 7 +
  retention error, 2512 passed.
- Live, SIM Fast (release 70 vs 69): return bursts >= 30 KB 43 vs 299 per 10 s,
  max 115 vs 218 KB, longest 10 vs 18 ms; Jetson->PC ping max 6.8 vs 10.5 ms
  (Jetson->Pi max 1.0 ms). Poses without a clock mapping (20 s): 12 runs of
  5-10 poses vs ~28 runs of 5-18. Uplink smoke: 59.2 fps, 874/884 intervals
  on time, 2 triple gaps (r69 smoke 820/847, 12).
- Not fixed: relayed clock exchange widths stay p50 6.0, p95 14.2 ms, 36/926
  over 15 ms (r69 44/913). The network share is now <= ~7 ms; the rest is in
  the relay hops (Jetson operator REP thread -> long-poll channel -> PC
  mode-agent -> receipt poll) under SIM load. Next: timestamp each hop.

## 2026-11-10 — release 70 live endurance: not a pass

- `artifacts/roi_live/20261110/endurance-follow-r70-20x60.json`: 18/20 by the
  trial's count, but invalid. Lock 0 lost at 0.52 s "source frame gap" (the
  first-lock-after-mode-switch stall); lock 4 lost at 52 s "weak DCF
  response". From lock 10 the mount was `inactive` for every tick (pan fixed
  -13.65 deg): agent `bridge/permit` failure "previous permit lapsed 86 ms
  before this renewal" latched the bridge off until the next commit, so
  locks 10-19 ran with a still camera.
- Uplink frames 99.7% on time (r69 98.0%); `clock_unavailable` 291 ticks over
  the run (r69 ~3000).
- Regression: `capture_age_out_of_bounds` 224-951 ticks per tracking lock (r69
  8-272). Observation age, same probe: p50 152.9 / p95 187.0 / p99 205.3 ms
  vs r69 110.8 / 143.4 / 153.0 (limit 175). The only release 70 change is
  the return encoder `vbv-size=666667`; unconfirmed as the cause until A/B.

## 2026-11-10 — release 71: mount-follow trial guard; return VBV A/B

- `tools/roi_live_trial` now records mount activity tick totals and the
  `tracking` + `coasting` fraction for every lock. In default follow mode it
  fails a lock as `mount not tracking` below 0.5 (or with no activity), does
  not count it held, reports the mount-failure count/minimum fraction, and
  stops after two consecutive such failures. This makes release 70 locks 10-19
  fail (0%) while its 77-94% tracking locks pass. Unit coverage adds pass,
  below-threshold, missing-activity and early-stop cases.
- Set `deepstream.return_vbv_bits: 0` (encoder default) for the A/B; the
  plumbing/validation remains. The prior 666667 cap constrained return bursts
  to 9.4 ms but reduced Y PSNR median 49.7 -> 46.4 dB and keyframe PSNR
  53.8 -> 38.0 dB.
- PC suite: expected 7 failures plus the `test_visual_lock_retention.py`
  collection error, 2516 passed, 16 skipped. First native stage: PC/Jetson
  713 passed, Pi 712 passed + the known timing-sensitive seamless-ROI lease
  window failure; preserved all three hosts' release/stage folders as
  `.failed-flaky-1`. Retry: 713 passed per host; capture `pc 0`, `jetson 0`,
  `pi 0`, `CHECK 0`; installed with detached resident cutover, accepted
  (`hardware_qualified: false`).
- SIM Fast observation-age probes (both restored standby): 1797 frames,
  p50/p95/p99/max 114.8/158.0/166.6/173.8 ms; 1813 frames,
  113.9/149.5/163.2/173.0 ms. First post-install SIM selection timed out and
  restored; retry succeeded. Both p95 results are below the 175 ms limit and
  are substantially improved from r70 152.9/187.0/205.3 ms, though p95 remains
  above r69's 143.4 ms.

## 2026-11-10 — Flight-intent model (System 1): offline training, releases 72/73

- Asked: make the learned threat model a real System 1 model with benefits,
  measure performance impact, train and trial. Worktree `IDCS-wt-system1`,
  branch `claude/system1-threat` (on release 71).
- Finding: the deployed policy net (`assets/models/swarm`, 21 snapshot
  features) learns script-assigned labels from single instants and cannot see
  behaviour; its annotation also overwrote the rule threat level (could
  downgrade). Fixed first: the policy model may raise, never lower (afbf3433).
- `common/drone_behaviours.py` (attack direct/dogleg/pop-up/weave, fly-by,
  loiter, decoy; intent from the script), `tools/threat_intent_sim.py`
  (sensor model: range bias 0.5-1.1, correlated range noise, bearing jitter,
  dropouts, size-limited detection; scores the deployed rule classifier
  through `SwarmPlannerRuntime`), `jetson/threat_intent.py` (1.5 s track
  history in the asset frame, rotation/mirror invariant, rate independent;
  numpy MLP 8,963 parameters), `tools/train_threat_intent.py` (domain
  randomised "broad" world; the weaving attack is never trained on).
  Evidence `artifacts/threat_intent/20261110/` (final-*.json, report-final).
- Results (1,400-track test sets, rules OR model at 0.8; the model may only
  escalate): missed attacks nominal 0-2 -> 0-1 of 701, shifted 22-23 -> 1-5
  of 800; median warning +0.2-0.9 s; non-attack false alarms +0.5-1.8 pts.
  Model alone: false alarms 13-16% vs rules 64-71% (nominal) but misses 54-91
  of 800 unseen/shifted attacks, so it must not clear targets.
- Cost (Jetson CPU): model 0.1 ms; Python features ~0.3 ms per track. The
  planner runs in the selector process (outside the video path) at <= 10 Hz;
  with per-track 10 Hz inference, 8 tracks ~2.5 ms per selector run.
- Live path: perception frames carry no mount pose, so the selector worker
  now subscribes to `net.zmq_gimbal_state` (`jetson/deepstream/mount_pose.py`)
  and interpolates pan/tilt at each frame's source time via the clock mapping.
  `swarm_eval.intent_model` (restart tier) escalates at p >= 0.8 and with
  `prioritize` scales damage weights. SIM `planner_eval.behaviours` scripts the
  swarm scene; `tools/swarm_intent_trial.py` scores per-intent outcomes from
  the renderer's loopback status (`swarm_stats`).
- Release 72 (4b25d9a9, arm A: behaviours on, intent off) and 73 (b192220d,
  arm B: intent + prioritise, `[intent]` journal line every 10 s): 730 passed
  per host each, CHECK 0. 72 installed and accepted; trial smoke OK (stats,
  restore), invalid as expected without panel control (`safety_hold`).

## 2026-11-10 — Flight-intent live SIM A/B: no measurable effect

- Arm A, release 72 (rules), 10 min, valid (mount tracking 0.44):
  `artifacts/threat_intent/20261110/live-armA-rules-r72.json` — 114 spawned;
  attacks 11 eliminated / 31 breached (breach 73.8%); non-attacks engaged
  18/73 (24.7%).
- Arm B, release 73 (intent escalation + prioritise), 10 min, valid (0.48):
  `live-armB-intent-r73.json` — 125 spawned; attacks 18 / 36 (breach 66.7%);
  non-attacks engaged 22/72 (30.6%). The model ran live: every selector frame
  had a mount pose (~9.7/s), 383 escalations over the run (`[intent]` journal).
- Neither difference is significant (two-proportion z 0.76 and -0.79); the
  non-attack engagement moved the wrong way. ~50 attacks per arm cannot show
  a few-point change. Engaging a non-attack is also free whenever no attack is
  in view, so the share-engaged metric does not isolate prioritisation; the
  right live measure is the choice when an attack and a non-attack compete.
- Confounds: separate releases and sessions (tracking 0.44 vs 0.48); this
  scene's mount loses most attacks either way (engage dwell 0.35 s, 3 drones).
- Installed: release 73 (intent on, prioritise on). The offline benefit
  (earlier and fewer-missed attack flags) stands; the live engagement benefit
  is unproven.

## 2026-11-10 — Flight-intent offline engagement simulation: no engagement benefit

- `tools/swarm_engagement_sim.py`: paired arms over identical seeded scenes;
  behaviours and sensor model as the intent simulator; the deployed
  SwarmPlannerRuntime (learned policy via the torch checkpoint of the Jetson
  engine, and the search planner) selects at 10 Hz with 0.15 s latency; a
  mount model (P 5.9/s, 0.8 rad/s, 4 rad/s^2) engages after 0.35 s within
  40 px. Scenes: "sim" (the live swarm scene) and "saturated" (spawns every
  0.8-1.6 s, up to 5 alive, 1-2.5 m/s).
- SIM-like scene: drones rarely overlap (93-94% of attacks eliminated); no
  room for ordering to matter. This is why the live A/B could not show it.
- Saturated, 200 scenes x 2 min x 3 arms x 2 policies (~6,900 attacks/arm,
  `engage-saturated.json`): escalation alone changes no engagement (labels do
  not drive selection). First prioritisation (damage-weight scaling) changed
  nothing: the planner's expected damage was 0 for every candidate, and young
  tracks without an estimate kept full weight. Replaced by a margin override
  (switch to a candidate >= 0.3 more threatening; unscored = 0.5): attacker
  chosen in contests 58.8 -> 66.0% (learned) / 51.2 -> 63.0% (planner),
  non-attacks eliminated 6,851 -> 5,520, but breaches per scene +0.07
  (95% CI -0.64..0.78) / -0.23 (-0.87..0.48); ~1 switch/s per scene.
- Variants, 100 scenes (`engage-saturated-variants.json`): override 0.3,
  on-change 0.3/0.5, override 0.5: breach rate 29.3-32.2% vs rules 29.7%,
  every 95% CI includes zero. The planner's breakthrough ranking already uses
  closing speed (the main attack signature here) and switches cost slew and
  dwell.
- Conclusion: the model's measured value is threat flagging (earlier, fewer
  missed attack flags offline); it does not improve engagement outcomes.
  Branch config: escalation on, prioritisation off (`priority_mode`
  on_change kept for later experiments). Installed release 73 still runs the
  first prioritisation (damage-weight scaling).

## 2026-11-10 — Release 74 installed: flight-intent escalation only

- Release 74 (5eec03d6): intent model on, prioritisation off. First stage:
  Pi failed `test_seamless_roi::test_five_back_to_back_lease_windows_with_real_retirement[True-0.1]`
  (the known Pi timing flake, also seen at release 71); all hosts' folders and
  the captured plan kept as `*.failed-flaky-1`. Retry: 731 passed per host,
  capture `pc 0`, `jetson 0`, `pi 0`, CHECK 0; installed, accepted.
- Smoke (SIM Swarm, 1 min): every selector frame had a mount pose, `[intent]`
  reports escalations and no reprioritisation; trial restored the mode.

## 2026-11-10 — SIM demo issues: building cover, NvDCF retention, acting on coasts (releases 75/76)

- Building: the base scene's building (x -5, z -9, 6 m) stood in the swarm
  sector; drones in front of it were dark specks on a textured wall. The
  swarm scene now places it behind the camera (x 5, z 9), out of view for pan
  -60..60 deg (renders in `artifacts/threat_intent/20261110/renders/`).
- Swarm truth now on the PC-loopback scoring channel (sim_seed_truth_v1 with
  drone ids; scoring only). `tools/swarm_track_probe.py` joins it with
  published tracks, selection and mount activity.
- Release 75 (20ff0b42, measurement build: resident perception gate 0.0/51;
  first stage hit the Pi `test_seamless_roi` lease-window flake again, kept as
  `*.failed-flaky-1`, retry 733 per host): 3 min SIM Swarm, 7,537 drone frames,
  YOLO missed 30%. Of the misses: 20% before the drone's first detection, 47%
  bridged by a coasting box (conf >= 0.2), 33% with no NvDCF box at all (42% of
  the misses after first detection). Gate sweep: 0.3/30 bridged 41.3% (ghosts
  4.0%), 0.2/51 47.7% (4.1%), 0.0/51 47.9% (31.9%).
- Release 76 (ad9aa19c): base gate 0.2/51, measurement overlay removed; 733 per
  host, CHECK 0, installed. Live 2 min: 48.7% of YOLO-missed drone frames
  bridged, 0.1% of published coasting boxes off a drone.
- Acting on coasts (release 76, AUTO, 3 min, `coasting-action-r76-auto.json`):
  a coasting selected target stays selected and the mount keeps tracking it
  (tracking 75% of those frames vs 70% when detected; aim error vs truth p50
  68 px vs 71 px). Ghost selections: 16 frames. But no target was selected in
  58% of frames: 737 with drones in view and nothing detected or tracked,
  601 with no drone in view, 365 detected but not yet tracked, and 597 (15% of
  all frames) with tracks present but no selection — open.
- Open: NvDCF loses 42% of post-detection misses (needs a record/replay
  tracker bench); YOLO recall on small drones; the selection gap; the Pi
  lease-window test flake (stages 71, 74, 75).

## 2026-11-10 — Release 77: selection gap closed (21% -> 1% of frames)

- Raw perception snapshots (release 76, 60 s SIM Swarm, `raw76.jsonl.gz`): 544
  of 2,559 frames with tracks had no selection. Most carried tracks rated
  "benign" without range (the rules call an unranged drone benign; the
  planner cannot engage it beyond max_engage_distance).
- Offline replay through the selector code separated the causes: the range
  guard held a coasting range only 0.25 s (coasts now last up to 0.85 s); a
  drone re-detected at a new range was never ranged again (jump check against
  a stale sample); the worker saw ~1 frame in 6, starving its own guard and
  history; and one empty worker decision blanked ~100 ms.
- Fixes (f0972fca): `coast_hold_s` 0.85 s for coasting tracks; requalification
  after 3 detections agreeing in range and box aspect (a partial obstruction
  changes aspect, so it still cannot requalify); the per-frame guard qualifies
  range before submission and the worker uses it (second pass per frame reuses
  the first); the previous planner choice carries 0.5 s while its track is
  present (same session, wanted class, no operator lock).
- Release 77: 758 passed per host, CHECK 0, installed. Live 60 s
  (`raw77.jsonl.gz`): frames with tracks but no selection 544/2,559 (21.3%) ->
  33/3,402 (1.0%); tracks without range 8.7% -> 7.7%.

## 2026-11-10 — NvDCF replay bench; release 78: coasts up to 2 s

- Bench (`tools/nvdcf_replay_bench.py`): `swarm_track_probe capture` saved 116 s
  of the exact SIM Swarm uplink (6,953 AUs, all with truth); replayed on the
  Jetson through the pipeline (release 77 engine/parser via
  `materialize_nvinfer_config`) once per NvDCF variant, shadow gate open,
  scored against truth. File replay publishes only with frame identity, so the
  bench feeds headers (frame_id = clip index); startup-withheld frames shift
  pairing by a constant, recovered from detections (-190..-202).
- Ran beside the resident perception in standby: user-approved exception to
  "do not stack GPU owners" for offline tests only (never during operation).
  Resident perception afterwards: 0 restarts, no CUDA/exception errors.
- Results (gate 0.2/51; YOLO missed 51% in this clip): deployed 42.3% bridged,
  6.0% ghosts; maxShadowTrackingAge 120 45.6% / 6.1%; minTrackerConfidence
  0.1 adds ghosts (7.3%); probationAge 1 45.8% / 10.0%; looser association no
  effect; filterLr 0.15 halves ghosts (2.8%) at equal retention. At gate
  0.2/120: shadow 120 bridges 63.1% with 5.0% ghosts (deployed unchanged at
  42.3%); filterLr on top adds nothing (63.7% / 5.1%).
- Release 78 (59e7ba6c): maxShadowTrackingAge 120, shadow_tracks 0.2/120,
  range guard coast hold 2.0 s (coasting drones stay ranged and selectable).
  760 passed per host, CHECK 0, installed. Live 2 min vs truth: YOLO-missed
  drone frames bridged 48.7% (r76) -> 73.7%, ghosts 0.1%; tracks without a
  selection 0.7%.
- Longer coasts (bench, same clip, each at its own gate 0.2/age): shadow 120
  63.1% bridged / 5.0% ghosts; 300 79.3% / 9.7%; 600 85.7% / 13.4%. Retention
  keeps rising with diminishing gains while ghosts roughly double from 2 s to
  5 s and keep climbing; unlimited coasting would leave a box behind every
  eliminated, breached or departed drone. 120 stays deployed (fewest ghosts).
  Resident perception afterwards: 0 restarts; no bench process left.

## 2026-11-10 — 5 s coast trial (release 79), rollbacks, release 80

- Release 79 (1c02e0bc, trial 5 s coasts) live swarm demo with AUTO, 5 min
  (`demo-r79-coast5s.json`): the controller refused 59% of detected-target
  frames as too old (`capture_age_out_of_bounds`; release 76 run: 13%);
  coasting boxes 61-64% off a drone with the camera moving; selected targets
  coasting 2-5 s were never on a drone.
- Frame age p50/p95 (ms): Fast r79 138/182, r78 112/154 (r71 114/150-158);
  swarm r79 134/197, r78 143/192, r77 154/189. 5 s coasts add ~25 ms of
  Jetson pipeline time (NvDCF keeps processing stale shadow tracks). The swarm
  scene is over the 175 ms limit on every release measured (transit ~106 vs 84
  ms, Jetson ~38 vs 27 ms vs Fast) — open. (A renderer-fps reading of 36 fps
  from the status counter was wrong; frame ids show 57 fps.)
- Rollback 79 -> 78 clean. Rollback 78 -> 77 switched every service to 77
  (verify_previous passed) but stopped at publish_restored/jetson: the hosts'
  manifests were the cohort-79 restore publication, which cohort 78 does not
  own ("preserve external edit"); not forced.
- Release 80 (3cd45415, reverts the trial = release 78 configuration): first
  stage hit the Pi `test_seamless_roi` lease-window flake (4th time), kept as
  `*.failed-flaky-1`; retry 760 per host; capture CHECK 0 from the mismatched
  state; installed, accepted. All manifests `resident-20261026-80`
  software-verified, all hosts run 80, serial inactive. Fast frame age 116/158;
  swarm vs truth 73.6% of YOLO misses bridged, 0.1% ghosts, 0.7% without
  selection; swarm frame age 137/187 (open).

## 2026-11-12 — Release 81: SIM fine-tuned detector + DeepStream NMS, ranging 0.56 m

- Commit 1dfdc77f, tag resident-20261026-81. Engine
  `yolo26s_dataset3_sim_e30_736_grey1280x720.engine` (sha256 862d48be...) in
  ~/idcs-models/yolo with its ONNX/.pt; the previous engine stays in the release
  assets. Staging and capture use 2026-11-12 `-detector` variants of the native
  stage/capture scripts (copy the new engine from the model store; record it in
  external assets by hash). First capture still named the old engine (carried
  forward by path) -> kept as `capture81.failed-oldengine-1.log`; second capture
  CHECK 0. Stage 862 passed per host. Activated, accepted; perception loaded the
  new engine, no errors.
- Live SIM swarm (180 s, `swarm_track_probe record`, raw81.jsonl): YOLO detected
  7,213 of 7,249 drone frames (99.5%), 36 misses.
- Jetson pipeline leg (received -> observed), live swarm, raw snapshots: r81 p50/p95
  53/74 ms at 2.13 tracks/frame vs r77 37/67 ms at 1.64 (raw77). Per track count
  r81 is also ~9 ms slower (1 track 39 vs 30, 2 tracks 52 vs 42 ms), although the
  offline replays show identical stage costs for the two engines (detector
  9.11 vs 9.21 ms, tracker 5.71 vs 5.67 ms). Not yet attributed; needs a
  back-to-back live A/B.
- Ranging not verified live: `tools/detection_truth_compare.py` defaults to
  5574 (now the visual-selection relay) and the SIM seed-truth message carries
  no distance. Needs distance_m in `sim_seed_truth_v1`.

## 2026-11-12 — Opt-in resident frame trace for release-81 latency attribution

- Added disabled-by-default restart-tier `deepstream.frame_trace` capture. The
  resident runtime creates no writer thread or trace-specific callbacks when it
  is off. When enabled it emits bounded JSONL through a non-blocking queue;
  full queues drop/count rather than delay a streaming callback. `tools/frame_trace_analyze.py`
  reports per-boundary overall/by-track p50/p95 and linear ms/track slopes.
- CPU microbenchmark (20,000 synthetic mark/finalize calls): p50/p95 2.36/6.55
  us per callback pair. The deliberately saturated 512-item writer queue dropped
  15,906 records, confirming the no-backpressure policy; this is not Jetson live
  overhead evidence. Focused coverage: 145 passed, 1 skipped. Full pytest is
  blocked at existing collection of `tests/test_visual_lock_retention.py` because
  it imports absent module `test_visual_lock`.

## 2026-11-12 — Release 82 (measurement build): live frame trace, swarm

- Release 82 = 81 + opt-in frame trace (Codex 019f215f; selector reads the trace
  attribute defensively) enabled in `configs/resident/perception.yaml`. Stage 864
  passed per host, capture CHECK 0, activated. 80 s SIM Swarm, planner selection,
  standby mount: 4,081 traced frames, 2.13 detections/frame
  (`artifacts/frame-trace/20261112-r82/frames.jsonl`).
- Per stage, p50 (ms) by published tracks 1 / 2 / 3: nvinfer 11.5 / 11.9 / 12.0;
  nvinfer src -> nvtracker src 28.4 / 34.1 / 34.7 (p95 54-64); metadata probe
  6.1 / 7.3 / 8.2; nvinfer sink -> snapshot publish 48.8 / 55.6 / 57.2.
  Tracker outputs leave every 18.2 ms p50 (p95 32.6), slower than the 16.7 ms
  frame interval, so frames queue in front of the tracker. Offline replays of the
  same engine/tracker show NvDCF ~5.7 ms/frame.
- Layout (pipeline.py): nvinfer -> nvtracker -> [metadata probe, Python: range
  guard, selection, snapshot] -> queue roi_owner (2 buffers, non-leaky) ->
  RGBA convert -> nvdsosd -> NV12 convert -> rate -> leaky queue -> encoder. The
  probe runs on the tracker's streaming thread and the push blocks when the
  2-buffer OSD queue is full, so that thread's cycle is NvDCF + probe + any OSD
  backpressure. Most of the "tracker" latency is this queueing, not NvDCF.
- Jetson GPU 13-94% (mean ~40%) and CPU ~62% (busiest core ~78%) in swarm;
  standby GPU 0%. Not GPU-saturated.
- Trace stays enabled (stops writing at 20,000 frames) until the next release.

## 2026-11-12 — Follow-up 1 partial: return-video backpressure control

- Added disabled-by-default restart-tier `deepstream.return_video_leaky.enabled`.
  When enabled it makes the normal `roi_owner` queue downstream-leaky, and
  applies the same policy to the temporary queue created during seamless ROI,
  so return-video work cannot fill the two-buffer queue and block the tracker
  streaming thread. The normal default remains the exact prior graph.
- Focused CPU-only verification: 300 passed, 1 skipped
  (`test_deepstream_runtime`, `test_seamless_roi`, `test_live_config`,
  `test_frame_trace`, `test_deepstream_target_selection`, `test_resident_roi`).
  No host, GPU, service, serial, or motor action was run.
- The requested metadata-worker handoff is not enabled or claimed complete:
  current synchronous probe owns exact RTP-header admission, resident session
  completion, ROI pause/retirement, current-buffer OSD metadata, and its PUB
  sockets. Moving it needs a complete immutable record plus source/ROI epoch
  fencing and a thread-owned publication design; no safe partial activation
  was made in this change.

## 2026-11-12 — Release 83 (measurement build): leaky return-video queue; correction

- Release 83 = 82 + Codex's opt-in `deepstream.return_video_leaky` (default off;
  enabled in the resident overlay with the trace -> frames-r83.jsonl). Stage 864
  passed per host, capture CHECK 0, activated. Metadata worker hand-off not built
  (Codex: identity admission, ROI bookkeeping, OSD on the exact buffer and PUB
  socket ownership need a full design).
- Same 80 s Swarm window: frames with tracks, nvinfer sink -> snapshot publish
  p50/p95 54.3/76.0 ms (r82 54.1/84.4); YOLO src -> NvDCF src 31.7 ms p50 (r82
  32.9). Leaky queue: p95 -8 ms, median unchanged.
- Correction to the r82 entry: frames ENTER nvinfer every 18.1-18.3 ms p50 (PTS
  spacing 17.8-18.3 ms, ~50 fps in Swarm), so the 18.2 ms tracker output interval
  is the input rate, not a throughput limit; there is no backlog. The ~25 ms extra
  between YOLO output and NvDCF output live (offline replay ~5.7 ms) is still
  unexplained; candidates: resident two-source nvstreammux batching, nvtracker
  pipelining (~1 frame held), resident-only tracker options.

## 2026-11-12 — Codex latency bisection (offline); perception SEGV on release 83

- Codex (e1398821, `tools/nvdcf_resident_latency_bench.py`, scratch release copy,
  standby-gated): nvinfer src -> nvtracker src offline 4.7-6.2 ms p50 for the file
  replay, live-source mux, resident selector/normalize/SIM queue, production
  playout pacer, the exact loopback RTP receive path, and the production detector
  callback (0.38 ms). The live 25-30 ms was not reproduced; untested live-only
  differences: inactive camera branch / native resident session ownership, and
  the swarm planner/selector worker sharing the process and GPU.
- 22:37-22:39 Claude ran three 40 s live windows on r83 (Swarm planner, Swarm
  operator selection, Fast operator). At 22:39:10, ~34 s into the Fast window,
  `idcs-perception` exited SIGSEGV (core dumped; faulthandler: "Timeout 0.25 s",
  one thread in `<string>` line 8 `__init__`); systemd restarted it (NRestarts 1),
  first perception SEGV in the journal since 2026-10-25. Codex's last stacked
  bench replay ended ~22:37. The restart reopened the trace file with "w", so the
  three windows' trace was lost (trace writer flaw: must append or rotate).
- No backtrace: apport ran with core limit 0 and skipped the report because an
  older unseen `/var/crash/_usr_bin_python3.12.1000.crash` exists (apport.log
  22:39:10). The SEGV left no core.
- Release 84 = release 81 code exactly (trace and leaky queue removed; commit
  877c3ff8, code tree identical to tag resident-20261026-81), fix-forward per the
  user's rollback choice. Stage 862 passed per host, capture CHECK 0, activated,
  accepted; perception active from release 84, NRestarts 0, new engine loaded.

## 2026-11-13 — Jetson crash capture re-armed

- With the user's approval (sudo, read/move only): the three unseen apport reports
  of 2026-11-10 12:16 (controller `jetson.control.resident_runtime`, release 69,
  SIGABRT; then systemd-journald and udevadm SIGABRT within 7 s -- a system-wide
  event) were copied to `~/idcs-devtools/evidence/crash-reports-20261110/` and
  moved to `/var/crash/archive-20261113/`. They had blocked apport from writing
  the release-83 perception SEGV report. apport is enabled; its reports embed
  the core even at core limit 0 (the 2026-11-10 report has a CoreDump field), so
  no unit override is needed. gdb is installed for backtraces.

## 2026-11-13 — Release-85 measurement build prepared

- Re-added the opt-in frame trace from release 82 to the release-84 descendant,
  correcting its writer to append a `frame_trace_start` header for every
  perception-process start rather than truncate earlier windows after a restart.
  The measurement overlay is explicitly marked and writes `frames-r85.jsonl`.
- Added resident-only marks for the input-selector output and its active pad,
  nvstreammux output, and actual async planner-job start/end. Late worker
  results append a frame-id/PTS-correlated supplemental JSONL row, preserving
  the parent streaming callback's non-blocking rule. Focused CPU coverage:
  302 passed, 1 skipped.

## 2026-11-13 — Release 85: perception SEGV during first latency window

- Release 85 (`39df3e21`, measurement build) completed sealed stage on PC,
  Jetson, and Pi (866 passed, 1 skipped each), capture `CHECK 0`, and accepted
  activation. Before the first bounded SIM Swarm/planner window, Jetson
  perception had `NRestarts=0` and no current crash report.
- During that window, a new `/var/crash/_usr_bin_python3.12.1000.crash`
  appeared; `idcs-perception` exited `status=11/SEGV` at 10:49:31 and systemd
  restarted it. Standby was restored and all latency work stopped as required.
  Apport/core/GDB evidence and the reading are preserved in the external
  handoff `deployments/handoff/codex-latency-CRASH.md`. The core is corrupt for
  native unwinding, so its `snapshot_transport.publish_runtime` context is not
  a demonstrated cause. No follow-on window, bisection, fix, or final release
  was attempted.

## 2026-11-13 — Release 85 perception SEGV: thread churn finding

- Codex's release 85 (frame-trace measurement build, 866 passed per host, CHECK 0)
  crashed in the first live Swarm window (SIGSEGV 10:47:49, apport report with
  core; journal records the exit at 10:49:31 after the dump). Core truncated: gdb
  gives no symbols (`codex-latency-CRASH.md`, evidence in
  ~/idcs-devtools/evidence/perception-r85-20261113.*). Faulting thread LWP
  1642210, ~24,000 TIDs after the process start (1617852, 2.5 min earlier).
- The perception process creates ~68 threads/s even in standby (newest TID
  +341 in 5 s; ~71 alive). User-approved `sudo py-spy dump` (5 samples): only 7
  Python threads, all long-lived (MainThread, resident-frame-headers,
  live-settings, resident-roi, perception-console-mode, resident-ingest-rpc,
  frame-trace-jsonl). The churn threads are native (named "python3" by
  inheritance) and wait in futex_wait_queue; their library is not yet
  identified. The release-83 crash dump also showed a thread in `__init__`.
- The user chose to keep release 85 installed so the next crash is traced.

## 2026-11-13 — Native perception thread-churn measurement (offline + read-only)

- Cherry-picked the scratch-only replay harness and added
  `tools/deepstream_thread_churn_bench.py` plus an uninstalled
  `pthread_create` tracing shim.  Every serialized Jetson replay was preceded
  by an operator status proof of inhibited Standby (`source=none`, disabled
  shadow backend), had >3.8 GiB MemAvailable, used only
  `/tmp/roi-bench/churn`, and left `idcs-perception` active with `NRestarts=1`
  and `/var/crash` unchanged.
- File decode / +infer / +NvDCF / +OSD / +encoder measured 1.07 / 3.94 / 7.41
  / 7.15 / 7.61 full-window TID-growth/s.  The isolated loopback resident RTP
  receiver/selector/live-source-mux path was burstier (10.32--45.89/s), but
  all 100 ms median rates were zero: it does not reproduce the installed
  process's persistent 72.8--76.8/s Standby churn.  The shim saw only normal
  initialization calls from OpenBLAS, CUDA, GLib, DeepStream infer/tracker and
  NVIDIA video libraries; no sustained interposable `pthread_create` source.
- Read-only live `/proc` shows 71 live threads and maps the inactive Argus
  branch (`libgstnvarguscamerasrc.so`, `libnvargus_socketclient.so`; surviving
  `camera:src`, `argus_thread`, and EGL stream tasks).  This narrows the
  remaining likely source to the live-only Argus/native camera-session branch,
  but does not prove a library/symbol call site.  An Argus bench was skipped
  because the live service owns the camera, and live ptrace is forbidden.
  Full evidence and limitation: `deployments/handoff/codex-thread-churn-report.md`.

## 2026-11-13 — Release 86 camera-off measurement build: sealed stage stopped

- Added an opt-in restart-tier `deepstream.resident.camera_branch_enabled`
  flag, default true.  Its false measurement setting constructs the resident
  SIM/RTP branch without Argus and refuses a Camera selection clearly; frame
  trace remains enabled and appends to `frames-r86-camera-off.jsonl`. Focused
  CPU coverage: 44 passed.
- The release-86 sealed stage stopped at its Jetson pre-test step with
  `ModuleNotFoundError: No module named 'tools'` (the stage log records
  `jetson 1`).  This is neither a perception crash nor a live-window result.
  Per the handoff, there was no retry, activation, or SIM window. The release,
  PC stage directory, bundle, and stage/capture logs were preserved with the
  `.failed-jetson-stage-tools-import-1` suffix. The Pi was unreachable during
  preservation (`No route to host`); no Pi stage directory had been created.
  Jetson remained on release 85, active with `NRestarts=1`, and `/var/crash`
  remained clear apart from the archived prior crash evidence.

## 2026-11-14 — Camera warm-cost baseline: stopped on collector failure

- Started on `codex/latency-r84` at release 90 (`9725f0e4`); inspected the
  unfinished `codex/camera-warm-terra-partial` branch as reference. Installed
  owners/manifests confirmed release 90, warm Argus, inhibited Standby,
  inactive serial, absent real-bus permission, perception `NRestarts=0` and
  no current crash report. Existing evidence and rollback sources preserved.
- Prepared an uncommitted/uninstalled restart-tier selector synchronization
  flag (default true) and explicitly marked r91 measurement overlay (false).
  It changes only `input-selector sync-streams`; camera capture/conversion/
  queues stay unchanged. Complete local stage list plus frame-trace and
  ingest-owner tests: **882 passed, 1 skipped**, one warning, 58.06 s.
- Two release-90 baseline SIM windows completed/restored: Swarm/planner
  (1,549 frames) YOLO-src -> NvDCF-src **43.449/70.788 ms p50/p95**;
  Swarm/operator (1,564) **43.539/65.427 ms**. Bounds are Jetson-monotonic,
  about 30.4 s each. These partial baseline samples do not attribute a cause.
- Third attempt selected Fast correctly in applied runtime state, but the
  collector checked legacy top-level `sim_scene` (`single`) instead of applied
  runtime scene (`fast`) and timed out after 20 s. Standby/operator selection
  restored in `finally`. All three attempts retained identical active owner
  identities/restart counters on all hosts, perception `NRestarts=0`, and
  unchanged `/var/crash`. Final read-only checks confirmed inhibited Standby.
- Stopped under the handoff's failed-test rule; no retry (not the named Pi
  flake), further live window, tag, stage, capture, activation or final release.
  Release 90 remains installed with append-only frame trace enabled. No fix,
  property A/B, switch-time or camera-frame acceptance claim; no physical/HIL
  actions. Failed collector/log/JSON and bounded raw trace preserved externally.
  Report: `deployments/handoff/codex-camera-warm-report.md`.

## 2026-11-14 — Camera warm-cost continuation: baseline complete, r91 prepared

- Read the full handoff and its clarification: collector defects may be fixed
  after unchanged owner/restart/crash receipts and restored Standby; release
  gate failures and crashes still stop work. Corrected the external helper to
  read the applied runtime selection rather than legacy `sim_scene`. Preserved
  the original failed helper and both original baseline windows unchanged.
- Nine further release-90 30 s windows (Swarm planner/operator, Fast operator,
  x3) completed from/restored to Standby. Jetson-monotonic YOLO-src -> NvDCF-src
  p50 ranges: Swarm planner 39.90–42.70 ms, operator 40.15–43.10 ms, Fast
  32.58–36.20 ms; p95 60.29–71.19 ms. This baseline is higher than historical
  r83 (~32 ms); recorded without opening a separate investigation.
- Five baseline cycles each measured Standby->SIM, SIM->Camera, Camera->SIM.
  Applied-status p50/max (ms): 138.56/175.36, 116.18/125.19, 171.01/175.80.
  First new-token perception receive: 167.14/220.14, 128.70/152.55,
  223.55/225.51. These are Jetson-local console-to-receipt measurements, not
  optical latency. Camera's first captures were 0.62–67.14 ms after each
  command, all 12-frame samples had verified identity/increasing IDs, and five
  displayed camera captures showed the actual textured scene, not SIM/black.
- Every baseline window/cycle retained all-host owner identities/restart counts
  and unchanged `/var/crash`; Camera was disabled/shadow only. Standby restored,
  serial inactive and real permission absent. Screenshot tooling needed XWD
  conversion because Pillow's X11 grab failed; this was a local diagnostic
  tooling error, with no service action or failed release gate.
- Unchanged selector-only candidate: restart-tier flag defaults true; r91 sets
  false in an explicit measurement overlay, leaving Argus capture/conversion/
  queues/probes unchanged. Repeated full local stage list plus trace/ingest:
  **882 passed, 1 skipped**, one warning, 50.73 s. No live candidate result yet.
  Evidence is external `deployments/handoff/camera-warm-r90-*-continued.*`,
  `camera-warm-r90-switch*`, and `camera-warm-r91-local-tests-continued.log`.

## 2026-11-14 — Release 91 selector experiment rejected; sealed rollback to 90

- Release 91 (`721f7d4d`) passed the full sealed stage on PC/Jetson/Pi:
  **882 passed, 1 skipped** each (55.45/74.69/161.33 s); capture **CHECK 0**,
  detached activation accepted. No stage retry was needed. Only processing
  setting changed from 90: selector `sync-streams=false`; Argus stayed warm.
- Additional baseline viewer-pixel sampling (existing X11 viewer only, no new
  GPU/receiver owner) covered five cycles. Camera colour appeared 224–271 ms
  after the PC received the Jetson command event; no sampled black pixels and
  no SIM colour after camera onset. Sampling is ~38 Hz and is not an exact
  returned-frame join, optical latency or clock-qualified transit measurement.
  All 12-frame native camera samples retained verified identity and increasing
  frame/capture timestamps. Original five-cycle timing receipts also preserved.
- The first r91 SIM Swarm request failed before measurement bounds. Actual
  perception commit refused after its unchanged 1 s source-readiness deadline:
  53 parsed H.264 AUs, including a nondelta AU, but zero decoded SIM buffers,
  no selected-source handover. This is a runtime startup failure, not the Fast
  helper bug; it supplies no YOLO->NvDCF latency evidence and does not establish
  that selector synchronization causes the warm-camera hold.
- The collector restored inhibited Standby/operator selection with no runtime
  error. Before/after all-host health matched, NRestarts remained zero and
  `/var/crash` unchanged. Preserved window JSON/log, complete candidate trace
  and perception/operator journal. The trace shows return progression stopped
  near the failed source start; no crash occurred and no crash backtrace applies.
- Rejected the candidate and used its exact sealed cohort plan's detached
  rollback. Exit 0, all previous-source verification/publication completed,
  status `restored`: release 90 installed again, zero restart counts, inactive
  serial and absent real permission. All release-91 sources, plans, bundles and
  logs remain at their original referenced paths. No retries or ad-hoc units.
- Under the clarification, this non-crashing live acceptance failure is not a
  failed release gate; continue attribution with selector synchronization back
  to its original true default. Next single-property candidate selects GPU
  (`compute-hw=1`) for the existing camera orientation converter. Installed
  `gst-inspect-1.0 nvvideoconvert` explicitly reports default 0 = VIC on Jetson.
  Argus capture/rate, flip method, queues, memory and inactive probes unchanged.
- Freshly restored release 90 passed its first cold SIM Swarm request and two
  further 5 s Swarm/operator and Fast windows, each restored to Standby with
  unchanged health. Thus the release-91 startup failure was not reproduced in
  that fresh-process control. No separate startup fix or readiness relaxation.
- Release-92 candidate local full stage list: **884 passed, 1 skipped**, one
  warning, 56.59 s. New contract checks require a strict boolean flag, its off
  default, argv propagation, and a graph differing only by camera_flip's GPU
  property (including unchanged non-resident graph). No live GPU-converter
  result yet; candidate measurement overlay remains explicitly marked.

## 2026-11-14 — Release 92 GPU conversion ruled out; next sensor-probe isolation

- Release 92 (`edd21c87`), camera_flip `compute-hw=1` only relative to the r90
  graph, passed full sealed stage: **884 passed, 1 skipped** per host
  (PC 56.45 s, Jetson 74.98 s, Pi 152.52 s), capture **CHECK 0**, accepted
  detached activation. All-host owners/restarts/crash state remained stable
  through nine 30 s Swarm planner/operator and Fast windows, each restored.
- YOLO-src -> NvDCF-src p50 (ms), repetitions 1/2/3: Swarm planner
  **44.20/44.01/45.16**, operator **42.84/43.34/44.66**, Fast
  **35.49/39.33/39.40**. p95 61.47–74.50 ms. This does not reduce the r90
  hold (Swarm ~40–43 ms, Fast ~33–36); no converter fix or switch-time
  acceptance claim. Original VIC conversion is restored in the next candidate.
- Used the exact release-92 sealed plan to roll back to 90: exit 0, status
  `restored`, all previous-source verification/publication completed. No stage,
  capture or activation gate failed and no crash occurred. Rejected release,
  bundle, plan, append-only trace and nine-window evidence remain preserved.
- Next single-property candidate: `camera_metadata_selected_only` (restart,
  default false). During selected SIM only, the existing camera sensor probe
  skips Argus qdata reads/index writes that SIM never consumes. Capture and
  conversion still run at 60 fps; selector sync, VIC, orientation, queues and
  native readiness/admission probes remain original. Standby/Camera still read
  exact sensor identity, and the existing fence withholds an unstamped queued
  image rather than substituting a timestamp. No native thread-churn work.
- Added diagnostic recorded/missing/skipped counters and extended the external
  collector to save read-only native diagnostics around each future window.
  Earlier collector version preserved as `camera_warm_windows.r90-r92.py`.
- Full local stage list plus `test_argus_sensor_meta`: **889 passed, 1 skipped**,
  one warning, 51.85 s. Contracts cover the default old reads, SIM-only skip,
  resumed Camera/Standby identity, no invented stamp/PTS change, strict flag
  validation and argv propagation. No live sensor-probe result yet.

## 2026-11-14 — Release 93 unused metadata reads ruled out; pre-conversion gate prepared

- Release 93 (`f575ac63`) passed sealed stages: **889 passed, 1 skipped** each
  (PC 62.00 s, Jetson 78.58 s, Pi 173.38 s), capture **CHECK 0**, accepted
  activation. Nine 30 s windows completed with unchanged all-host owners,
  zero restarts, unchanged crash directory and restored Standby.
- Metadata skip counters confirmed **59.78–59.99 camera buffers/s**, with
  zero camera qdata/index writes and no metadata errors during the SIM windows.
  The camera and converter remained live. YOLO-src -> NvDCF-src p50 (ms),
  repetitions 1/2/3: Swarm planner **38.90/43.57/42.26**, operator
  **42.45/38.94/42.30**, Fast **29.82/34.46/33.35** (13,830 frames;
  p95 60.71–71.85 ms). This does not remove the warm-camera cost; no cause/fix
  or switch-speed acceptance claim. Exact sealed rollback93 completed exit 0,
  status `restored`, all previous-source verification/publication to release90.
- Next candidate `camera_idle_drop` (restart-tier boolean, default false)
  inserts a native Gst valve immediately after fixed 60 fps Argus caps and
  before orientation conversion. It closes after selecting SIM and opens
  before selecting Camera. Capture remains PLAYING; no Argus rate/caps change
  or source reconstruction. Original VIC, selector and queues remain intact.
- With the gate enabled, the existing camera readiness probe moves to the
  actual Argus capture pad before the gate, retaining the same 250 ms freshness
  watchdog and latched branch faults. Camera sensor metadata is read after the
  valve, so closed-gate images trigger no downstream conversion/metadata work.
  This readiness point is named explicitly in diagnostics; fresh camera buffer
  counters and gate state are exposed for measurement, not control authority.
- Full local stage list: **894 passed, 1 skipped**, one warning, 51.88 s.
  Deterministic contracts cover switch/gate ordering, actual capture freshness,
  quarantine, probe cleanup and missing-readiness-pad refusal. A bounded CPU
  Gst valve fixture confirms identical buffer pointers/PTS/bytes across the
  open valve, preserving the original Argus qdata carrier. No live gate result
  yet. All rejected releases, raw window traces and rollback sources retained.

## 2026-11-14 — Pi stage timing flakes: owner CPU and acknowledged retirement

- On `codex/pi-flakes`, based on clean release-90 commit `9725f0e4`, changed
  tests only. The live-config tick keeps the 0.5 ms budget and every forbidden
  I/O/validation guard, measures owner thread CPU, and retains diagnostic wall
  timings. Injected validation and 2 ms CPU work must be rejected by the same
  guards/measurement on every invocation.
- Repeated ROI windows now drive the production asynchronous timer/lifecycle
  until cleanup and retirement are acknowledged, with a whole-workflow
  watchdog. All five windows, frame counts, lease gaps, thread affinity and
  generation checks remain; backend/worker closure and completed evidence
  reports are also required. A controlled cleanup gate proves the graph stays
  attached until the native owner finishes. Production code is unchanged.
- Pi normal-load qualification: 50/50 tick invocations (1,000 ready swaps),
  maximum thread CPU 0.404241 ms, maximum diagnostic wall 0.438975 ms; both
  negative controls rejected every time. Interleaved ROI coverage: 80/80 cases
  (400 complete windows) and 10/10 cleanup-acknowledgement regressions.
- Matching stage-prefix checks with two owned CPU-load helpers passed twice:
  399 tests each (798 passes), including all 16 repeated-window cases, two
  additional tick checks and two held-cleanup regressions. The same prefix
  before the change passed 398 tests each; the added test accounts for the
  difference.
- Before: 56 natural ROI cases passed; the historical delay was not reproduced
  naturally. With two owned CPU-load helpers and a controlled 2.2 s evidence
  close, the old two-second synchronous service deadline failed 3/3 times;
  the new complete-retirement checks passed 3/3 under the same conditions.
  Archived Pi releases 71/74/75/80/88 name this test; the labelled PC stage
  logs for 65/71/74/75/80 all passed. GC pauses were observed, but historical
  logs cannot establish whether scheduling, GC or filesystem delay caused
  their particular timeouts.
- PC verification: `PYTHONPATH=tests` with the live-config, seamless-ROI,
  managed-visual-lock and retention modules: 314 passed, 1 Windows-only skip.
  The initial collection-only failure without that existing test import path
  was resolved by setting it, without installs or unrelated source edits.
- Pi runs used scratch copies in `/tmp/flakes`, the approved interpreter/deps,
  bounded serial invocations and a fresh no-other-pytest gate before each run.
  Initial attempts deferred to the other release job. No service/unit,
  release, managed manifest, SIM window or hardware/serial/HIL action occurred.
  Full causes, evidence limits, source hashes and retained raw artifact paths:
  `deployments/handoff/codex-pi-flakes-report.md`.

## 2026-11-14 — Camera idle STEP 0: Pi test fixes integrated

- User-directed cherry-pick of e97b306a from codex/pi-flakes onto
  codex/latency-r84. Only conflict was the append-only journal; retained both
  histories. Test changes are unchanged: thread CPU tick budget with forbidden-
  work/negative controls, and timer-driven asynchronous ROI retirement with
  cleanup acknowledgements. No production code change in this step.
- Complete local 51-module stage list (release84 list plus frame trace,
  resident ingest owner and Argus metadata): 895 passed, 1 skipped, existing
  GLib deprecation warning, 60.19 s. Log outside source:
  deployments/handoff/camera-idle-step0-local-tests.log.
- Prior uncommitted deployment/journal/report edits copied intact to external
  camera-idle-step0-preserved before resolving. They remain uncommitted.
  Read-only owner receipt shows restored release90 owners, zero IDCS restarts,
  no current crash reports, serial inactive and real permission absent.
- No sealed release, live source switch, camera access, hardware/HIL action
  or push. Further releases must carry these fixes; no Pi flake retries remain.

## 2026-11-14 — Continuation7 clean Step A release102

- Based on release90; production diff is exactly safe-watchdog6ee85298
  plus trace disabled in resident perception configuration. No option(a),
  measurement graph or latency fix enabled. Required Pi test fixes retained
  (001a3d6c and7f99129b); existing trace/rollback sources preserved.
- Full local stage-list receipt camera-presence-r102-local-receipt.json
  completed exit0 before tag/bundle/staging. Sealed maintenance only;
  no hardware/HIL/serial or real-bus permission.


## 2026-11-14 — Continuation8 Part1: matched native/metadata split preparation

- Start at installed102, inhibited Standby/operator on all3 hosts; no current
  crash report, serial inactive/real permission absent; daemon historical
  PID314264/NRestarts1 unchanged. Main worktree dirty sources/reports preserved
  externally. Isolated branch codex/camera-split-r103 from102 retains safe
  watchdog and mandatory Pi test fixes; no option(a) implementation included.
- Measurement-only restart flag frame_trace.split enables built-in native Gst
  stats (before Python/GIL entry), clock calibration, pre-metadata-lock entry,
  wait/acquire/release with holder callback/native thread/source, and bounded
  H.264 NAL/caps/startup events plus read-only decoder state. Stats/decoder logs
  get unique per-process external paths, and frame JSONL remains append-only.
  No graph/scheduler/reset/readiness/identity or lock-order change. Decoder
  startup data is collected now to preserve natural first-SIM starts for Part2.
- Focused CPU tests29 pass, including actual contended ownership/release and
  header parsing; this does not qualify native NvDCF or Argus. Full54-module
  local/sealed gates are required before capture/activation. P102, warm graph
  then matched camera-absent arm; restore102 at Part1 end. No fix claim.


## 2026-11-14 — Continuation8 stopped: unregistered split flag fails local release gate

- Installed source proofs before/after: all active owners102 on PC/Jetson/Pi,
  unchanged PID/start/NRestarts and daemon314264/NRestarts1, no current crash
  report; inhibited Standby/operator, source none, disabled/shadow backend,
  transition/error null, serial inactive/real permission absent. No live source
  request, install or lifecycle action occurred in this continuation.
- Prepared isolated candidate30d2c42d from102 in IDCS-wt-camera-split,
  codex/camera-split-r103 (planned P102); preserved main dirty edits externally.
  Default-off frame_trace.split adds built-in native stats timestamps, native/
  Python clock calibration, pre-mutex entry and wait/acquire/release with holder
  callback/thread/source/PTS. Bounded H.264 NAL/caps and decoder state/debug
  preparation would retain natural first-SIM starts for Part2. No graph,
  lock-scope/order, readiness, identity, decoder or Argus behavior change.
- Focused CPU tests29 pass3.22s. Camera/GPU-free10-buffer native fixture:
  native-before-Python28.745–57.443us, origin uncertainty18.282us. Instrumentation
  preparation only; no live native NvDCF/metadata-lock or Argus inference.
- Full54-module LOCAL release gate genuinely failed, durable exit1:
  892 passed/2 failed/1 skipped58.36s. Candidate omitted schema registration of
  deepstream.frame_trace.split. test_resident_topology actual resident stacks
  rejects unknown key; test_live_config explicit schema coverage rejects absent
  FIELDS entry. This is my source/config defect, not runner143 or a flake.
  Mandatory stop: no repair/retry/tag103/bundle/stage/capture/activation or live
  trial. Original and failed-unregistered-split-schema-1 logs preserved.
- Part1 has no measured split/cause/fix or matched absent arm. Required order
  prevents Part2 after this gate stop: no decoder-stall reproduction/analysis,
  no natural first-SIM start or forced perception reinstall. Prepared collector
  never run. No new fixes deployed;102 remains installed; no rollback needed.
- Read-only final journal filtered by Jetson-monotonic initial receipt has no
  new rows; all-host owners/crash/daemon/source proofs match. Report appended
  in external/worktree codex-camera-idle-report.md with separate Part1/Part2.
  External camera-presence-cont8-* receipts/provenance/hash inventory and r103
  full local gate retained. Candidate30d2c42d has required Codex trailer; no push.
  Main config/user edits and all old release/evidence paths preserved. Reporting
  edits uncommitted; no ad-hoc units/manifests/native patch or motor/HIL action.


## 2026-11-14 — Continuation9 local repair round1

- Continuation9 supersedes the candidate-local no-retry stop. Registered
  deepstream.frame_trace.split as restart-tier boolean in the explicit schema;
  no tests changed. Original failed gate and dirty journal preserved externally.
- Initial read-only proof: all active owners102, inhibited Standby/operator,
  serial inactive/real permission absent, no current crash report; daemon
  PID314264/NRestarts1 unchanged. Full54-module local rerun precedes staging.
- Repair round1 full local gate:894 passed/1 skipped58.07s, durable exit0;
  unchanged tests. Initial receipt helper needed PYTHONPATH=. before imports;
  corrected locally before any source request, no runtime action/failure.


## 2026-11-15 — Addendum I: provisional queue trial, cold RTP loss

- User approved bounded Argus observation and provisional decoded-queue/pacer
  installation, with120 retained as rollback and unchanged stability gates.
  strace6.8-0ubuntu2 installed from verified Ubuntu package; no NVIDIA SDK,
  firmware or nvargus-daemon restart. Native callback entry/return observed
  during122 sealed cutover; no Hotplug pair reproduced. Daemon314264 unchanged.
-122 rejected: inherited121 measurement overlay was our configuration error;
  strict clean guard rejected logging-profile decoder assertions. Sealed rollback
  restored120.123 removed the overlay and added resolved clean-profile preflight;
  all hosts1022pass/1skip. First SIM then refused at unchanged1s deadline:
  UDP476/jitter475, parser0/decoder0, socket drops0; renderer56frames/headers56,
  identity missing0. Sealed rollback restored120, perception732663/0.
- CPU-only RTP replay (90frames/283packets) isolated packet eviction during
  cold jitter output stalls: drop-on-latency true lost23–56packets for120–300ms
  holds, parser emitted60frames; num-lost remained0. False retained283packets/
  90frames. Faststart-min-packets1 still lost14–50packets. Even one no-hold arm
  lost2packets/1frame. This proves a matching failure mechanism, not yet the
  complete native stack cause of123. Fixture and evidence external handoff
  addendum-i-20261115/rtp_cold_cpu*. No GPU/live-owner changes in replay.
- Next candidate disables packet latency eviction, retains50ms reorder setting
  and existing packet-task boundaries; complete decoded frames remain latest-only
  (approved1buffer/0ms trial). Exact native RTP sequence oracle covers blocked
  output: old policy loses packets while num-lost0; candidate preserves all20
  packet identities. No deadline/identity/error allowance relaxation.
- Rejected123 device source/stage/managed archived with SHA/listing/current-reference
  audits, then exact pruned;120+117+being-staged124 retained, PC keeps sources.
  All installs remain provisional pending nine windows and stability acceptance.


## 2026-11-15 — Addendum I:124 age improvement, native split and125 proposal

-124/2859a5c8 passed1024/1skip on every host, clean preflight/CHECK0 and
  activation. First SIM succeeded; all nine uninstrumented windows passed strict
  owner/journal/native guards. Actual controller age p50s141.9–165.1ms, p95s
  213.6–251.4ms, target-valid samples>175ms22.0–41.6%. All actual intents were
  safety_hold; refusal0 is masked, not proof all ages are admissible.
- Nine minimal native call-site windows (no global packet/pad traps) passed
  operationally. Same mux PTS output joins: detector->tracker p5014.781–16.628ms;
  NvMOT_Process6.055–6.601ms. Six windows still exceed15ms;124 not baseline.
  External acceptance analyzer retained all results and refused the native15ms
  gate. Supervisor completed sealed rollback124->120; perception1127082/0,
  Argus314264/1 unchanged,44GiB free. No cycles/ROI/soak were started on124.
- Additional30s read-only native conversion diagnostic: asyncAPI0.352ms,
  syncwait1.736ms, NvMOT6.302ms. Unique interval association (not exact conversion
  frame-ID join) beforeconversion3.957ms. Installed SDK sources read only.
- First GIL diagnostic hit its8MiB hardcap; cleaned its own tracefs namespace
  and restoredStandby with runtimeguard clear. Original and failed-size-cap-1
  snapshot preserved. Filtered retry on detector worker777931 completed: exactly
  two unlocked PyGILState_Ensure calls/frame; summed wall p502.258ms, p9512.719ms.
  Beforeconversion4.576ms, residual excludingEnsure calls1.165ms. Probe overhead
  and OS scheduling qualify these figures; no callbacks/native writes added.
- Independent CPU-only Jetson3.12 native->Python callback A/B/A/B with controlled
  Python contention:5ms switch interval p505.116/5.100ms versus1ms1.086/1.084ms
  (90samples/arm,60Hz). Process-local original interval restored; no GPU imports.
  Nativecode/compiler/provenance/rawsamples in external addendum-i-20261115.
-125 proposal adds bounded restart-only resident Python switch interval0.5..5ms,
  default5ms, trial overlay1ms. Apply once before video workers start; check and
  resolved-clean preflight remain read-only. No detector/NvDCF algorithm, SDK,
  identity, ROI order, readiness deadline or error allowance changes. Focused
  139pass/1skip22.68s; fullgate/staging remain required before installation.


## 2026-11-15 Addendum O: source pose throughput proposal

Accepted baseline135/ada7b9d0 remains rollback, additionally protected120 until Camera ROI bench verification. Overlap-only136/f60b74f3 passed minimal age but completed/sent fractions were unchanged; reverted through sealed procedure to135 without native error.

Separate passive20s pose capture on135 received4000 messages,168 with no mapping. Those21 gaps span20-76ms, while last qualified mapping is only25-45ms old;5-phase60Hz offline replay makes only97.0-97.5% of18ms frame instants bracketable. Normal pose cadence5ms;>18ms tail arises during mapping requalification. Missing-map pattern is consistent with over-wide clock exchanges clearing valid history, not150ms expiry; attribution will be checked with existing poller counters exposed on status. Evidence: external handoff/addendum-o-20261115/r135-pose-delivery*.json.

Proposal treats over-wide clock exchanges like failed exchanges: reject before observing them, retain the previously qualified mapping at its actual timestamp only until existing150ms expiry. No wide measurement qualifies, refreshes time, widens bounds, clears a latched fault or bypasses two-clean-sample initial warmup. Clean drift contradictions remain checked against retained history and latch. Watchdog direct-observation rejection,15ms exchange-width limit,20ms mapping-uncertainty budget,100ms pose-age bound,18ms interpolation delay, timestamps and no-extrapolation rule remain unchanged. No queue-overlap change included. Source clock counters are returned only with the existing owner status; no additional sampling thread. CPU/live/stability validation pending; nothing promoted. HIL/serial/real-bus remain inactive.


## 2026-11-15 Addendum O: qualified137 baseline and prepared HIL successor

137/735990b0 passed9 minimal age windows(p5099.825ms,2.425%>175), completed59.186-59.856fps, bothSIMROI,30mixed cycles/45freshSIM starts/1800.009s without failure, and finalStandby/native/owner audit. Promoted with CameraROI pendingbench; keep135 immediate sealedrollback and120 additionally protected ondevices. Full evidence: external deployments/handoff/addendum-o-20261115/.

Separate HIL preparation merges f99e428c onto accepted137. Original integration03604a5d untouched. Two additive constructor fields conflicted: retained both source_clock=None and real_capable=False. Journal keeps both histories. HIL enabled defaultsfalse; no hardware/serial/real-bus activation or grants. Full CPU gate pending; no installation. Earlier merge-preview claim of only a journal conflict was incomplete; saved preview also lists this constructor conflict.

### Historical HIL preparation entries retained


## 2026-11-15 Addendum O: prepare HIL integration on accepted r135

Preserved original codex/hil-integration-trial at03604a5d. This separate branch merges it onto ada7b9d0/r135. Source merges cleanly; journal retains both histories. Preparation and CPU tests grant no physical/HIL authority; real-bus permission and serial remain inactive. Pending any throughput successor, rebase/merge this branch again before sealed integration qualification.

### Historical HIL trial entries retained from03604a5d

## 2026-11-14 — Resident HIL design: stopped for fault-policy decision

- Offline work on `codex/resident-hil`, release-102 base
  `794327effa86967d31adb3dded90261fdd85fd9a`. Read the complete task handoff,
  named SOP/guides and journal. No live device operation, sudo, install,
  service action, source/mode change, serial open, GPIO write, physical motor
  command, commit, tag or push; existing evidence/rollback sources preserved.
- Added proposed `docs/resident_hil_mode.md` and deferred SOP insertion draft
  `docs/resident_hil_hardware_checklist.md`. Not an implemented/qualified HIL
  feature. The existing serial startup includes F6 writes, so it is not an
  unchanged read-only first-contact path. Actual travel/pulse/stop bounds need
  the user's later bench qualification; no firmware homing is proposed.
- Stop condition R1: the handoff requests revoke/E-stop -> software-only,
  while the referenced migration contract forbids automatic real/fake fallback
  and requires an unconfirmed stop to stay faulted. Asked the user to approve
  immediate revocation/fencing, a STOP UNCONFIRMED fault when needed, and an
  explicit software-resume action after confirmed stop, or amend the policy
  for automatic software return only after confirmed stop. No executable
  activation/recovery path was added while that safety decision is pending.
- Existing deterministic CPU baseline: `test_serial_runtime_fence`,
  `test_serial_motion_application`, `test_resident_update_in_place` — **64
  passed in 2.82 s**. Fake buses and injected OS/process responses only;
  another job's observed stage process was left untouched. Whitespace/local
  links and `git diff --check` pass. This is existing component/refusal proof,
  not new HIL integration, firmware/mechanical or full-stage acceptance.
- Full local stage list and all new HIL implementation/integration tests remain
  required after the decision. Report/evidence outside source:
  `deployments/handoff/codex-resident-hil-report.md` and
  `deployments/handoff/resident-hil-policy-20261114-01/baseline-tests.log`.
  Deliverables remain incomplete; stopped under the handoff's safety-decision
  rule, with the wiring hold and all physical permissions still inactive.

## 2026-11-14 — Resident HIL R1 offline implementation and fake-bus qualification

- Continued the handoff after the user's R1 approval: fence/revoke and request
  stop on fault; unknown stop latches STOP UNCONFIRMED without simulated
  substitution; confirmed stop remains disabled until explicit software resume.
  No physical or deployment authority was added to this task.
- Added restart-tier `resident_hil.enabled=false` in the existing controller
  base YAML and strict schema. The default path retains software owners/IPC
  refusals. Opt-in owners validate boot/process/panel/source/profile-scoped,
  expiring root-owned bench attestations with explicit physical envelopes;
  no code creates the real-bus marker/grant or starts a service.
- Composed one real adapter and sole serial owner from the existing serial
  queue/fence/wire path and all-address application receipts. Extracted/reused
  F6 encoding and StepAnchor, preserving raw step scaling, encoder anchoring,
  independent sample times/rates, agreement/pitch checks and stop evidence.
  No enable/init/zero/calibration/homing or optional sensor activation. Legacy
  unfenced serial endpoints are absent from the opt-in composition.
- Added explicit Enable SIM HIL / Enable Camera real / Revoke HIL actions,
  ordered source/backend transactions, physical OFF/centred handback and a new
  deliberate panel edge. GPIO12 withdrawal cancels queued automatic work and
  confirms stop; GPIO5 manual remains independent. Pause cannot bypass a
  fault/expired lease. GPIO16 remains indication-only. Applied indication waits
  for actual all-address completion; stale/unknown backend status stays honest.
  Capability-enabled restarts cannot infer stop from an unopened replacement
  serial owner; normal software maintenance refuses real-capable owners even
  while disabled, and scans the new standalone serial module.
- Updated `docs/resident_hil_mode.md`, completed the deferred hardware checklist
  and imported the existing demo SOP draft into this branch with §3a and R1
  recovery rules. Other branches/worktrees were not edited. Physical envelopes,
  first pulse, loaded stop bounds, torque/reference setup and real timing remain
  bench-qualified facts, not values invented from the fake tests.
- Final focused HIL suite: **59 passed in 5.88 s**. Complete current release-102
  local stage list (53 modules from its receipt), plus new HIL and relevant
  serial/codec/panel/controller regressions (61 total): **1102 passed, 1 skipped,
  1 existing GLib deprecation warning in 82.92 s**, exit0. All motor writes used
  an injected fake bus; the actual controller wrapper subprocess used private
  loopback sockets, fixture panel metadata, no source/physical session and a
  bounded natural exit0. No GPU/video/device/service owner was stacked.
- Preserved stage01 (**1082 passed, 2 failed, 1 skipped**) and intermediate
  attempts. Own defects fixed: nested PC validation needed explicit HIL context;
  the historical config baseline could not read a new base filename (default
  moved to existing YAML, explicit default-false allowance retained); wrapper
  panel forwarding/type discriminant, receipt-time sampling and finite serial
  drain were strengthened before final acceptance. Stage02 passed1084/skip1;
  stage03 passed1095/skip1. Explicit SIM-link/clock/stale-axis cases and
  serial-feedback fault propagation were finally accepted by stage04
  (1102/skip1). No failed gate was waived.
- Evidence outside source:
  `deployments/handoff/resident-hil-r1-qualification-20261114/` with stage logs,
  commands/receipts, preserved pre-R1 documents and `source-provenance.json`.
  Final code digest `36eef24e978462d6162fdd8e61373e4d5761e8bfee1ec3df922089100eec9b22`;
  resolved base config digest
  `b0cb004f8ab2cfed6d3ea9a222674daad5c7206441bb4ff71f8ead286477c954`.
  Python3.14.4 on PC; injected contracts use Jetson monotonic time and the
  bounded wrapper uses same-host monotonic receipt time. No learned model ran.
- AST, whitespace and local document links checked. The staged check trimmed
  one blank EOF line in the extracted feedback helper; its AST is identical
  to stage04 and the tested byte hashes are retained separately. Another job's observed
  local stage/live software owners were left untouched. No sudo, install,
  release/tag, service action, live source/mode change, serial open, real bridge
  activation, real permission/grant creation, GPIO write, hardware command,
  push or email transmission. The handoff explicitly authorizes a local commit
  with the required Codex trailer. Report:
  `deployments/handoff/codex-resident-hil-report.md`.

## 2026-11-15 — Read-only first-contact diagnostic, offline qualification

- Followed `deployments/handoff/codex-hil-integration.md` on
  `codex/resident-hil`, starting at `733032b0`. Added isolated
  `tools.rs485_first_contact` and its operating boundary document. No reuse of
  serial-service, controller or RS485Bus startup/shutdown; only payload-free,
  individually addressed F1/31/33 reads can pass the dispatch allowlist.
- Required yaw/pitch-A/pitch-B addresses default to 1/2/3 and are individually
  configurable; missing, duplicated or reserved addresses cannot be dropped
  to pass. Every role needs repeated independent valid stopped-status,
  signed-encoder and signed-step replies. Any corrupt, intermittent, missing,
  stale, mismatched or duplicate reply fails. JSON retains raw request/reply
  chunks, host request/receipt times, per-attempt errors and per-role results;
  human summary and exit status agree. Communications PASS is not hardware
  qualification; physical observation and user confirmations remain required.
- Exclusive ownership uses pre/post-open descriptor scans, device `flock` and
  `TIOCEXCL`; incomplete process visibility fails closed. Bounded nonblocking
  waits, input sizes and total session budget; clean close restores terminal
  settings and releases exclusivity. CLI requires existing separate wiring
  repair/read-only authorizations and never overwrites evidence.
- Tests ran with `nice -n 10`, fake inputs/private PTYs only. First attempt:
  **31 passed, 1 failed**, a wrong-function fixture tried encoding a negative
  unsigned status; corrected the fixture, retained the failed log. Combined
  diagnostic/HIL/runtime-fence/application regressions: **127 passed in 8.03 s**.
  Final diagnostic suite (added real silent-PTY deadline): **33 passed in
  0.55 s**. Exhaustively rejected every non-read function byte at dispatch.
- Evidence: `deployments/handoff/hil-integration-20261115/first-contact-0*.log`.
  PC Python 3.14.4; fake monotonic clock for protocol faults, local monotonic
  time for PTY receipts; no learned model, device or plant under test. Physical
  bus timing and protocol nonce limitations are explicitly unqualified.
- Existing local software owners and another perception job were left alone.
  No SSH, remote command, install, service change, stage/capture/activation,
  real port opening, physical command, push or email transmission. The handoff
  explicitly authorizes commits with the Codex trailer. Trial integration and
  its full local suite follow separately from release-120 provenance.

## 2026-11-15 — HIL trial integration onto release 120, full offline suite

- Created `/home/idcs/Desktop/project/IDCS-wt-hil-integration-trial`, branch
  `codex/hil-integration-trial`, from release-120 provenance commit
  `1cd70dbb1e551b5ac017d7d505cc0dafecfc8dae` in managed
  `resident-20261026-120/cohort-plan.json` (node/cohort/preflight records agree).
  Merged `codex/resident-hil` including diagnostic commit `6716deda`; the only
  conflict was `docs/journal.md`, with both histories retained. Newer release
  perception instrumentation and maintenance logic remain present. No change
  in the protected camera-split worktree/branch or installed release.
- Full local pytest, invoked directly with `nice -n 10`; no stage/capture tool.
  First run failed collection on the release-line retention test's unqualified
  sibling import. Corrected it to `tests.test_visual_lock`. Second full run:
  **2710 passed, 8 failed, 16 skipped, 20 passing subtests in 309.37 s**.
  Every failure and subsequent diagnostic run is retained outside source.
- Fixed trial test contracts without weakening safety/qualification assertions:
  five AST producer cases now receive missing typed locals and actual
  pose/activity contracts; the loopback ROI fixture initializes the newer
  `display_frames` queue and reports transition errors directly. The low-range
  negative-qualification replay now uses frozen byte-identical fit JSON/CSV
  fixtures with original paths and SHA-256s, instead of missing untracked local
  files. Original evidence is untouched; narrow fixture attributes preserve
  the CSV's original CRLF bytes. This remains rejection evidence, not tuning.
- Reproduced plotting's FreeType raster overflow by collecting the complete
  suite and selecting only the plot test; it passed in isolation. The test now
  runs actual offline plotting in a bounded fresh subprocess to isolate process
  font state, retaining all PNG assertions and adding model-comparison output.
  No production plotting/runtime code or dependencies were changed for these
  eight repairs. Targeted rerun after full collection: **16 passed in 20.36 s**.
- Final complete local suite: **2718 passed, 16 skipped, 20 passing subtests,
  1 existing GLib deprecation warning in 297.31 s**, exit0. Skips: Windows
  sharing contract (1), unavailable GstVideo typelib (5), explicitly disabled
  optional native VPI/CUDA/NVMM gates (10). No failing test was skipped or
  waived. All hardware semantics used fake buses/private PTYs; subprocesses
  used private loopback, and graphics used Mesa llvmpipe software rendering.
- Evidence: `deployments/handoff/hil-integration-20261115/` includes full-01/02/03
  logs/receipts, exact commands, staged tree and per-file hashes, plot repro,
  focused attempts, static checks and fake PASS/fault JSON plus human summaries.
  Python 3.14.4 on PC; `nice -n 10` inherited baseline nice5 -> effective nice15.
  Host monotonic and explicitly injected contract clocks; no learned model or
  hardware qualification. Resolved base configuration digest:
  `61e8590df3ef294fa3381bbd8f2837345012e367e4544b827dd202384724df06`.
  All 49 changed Python ASTs, local links and whitespace checks pass.
- The executable/config/test tree is frozen at the final test receipt; only
  this evidence entry is appended afterward. Local merge commit uses the
  required Codex trailer. Preserve the release-120 first parent and separate
  resident-HIL commits for the planned rebase onto the new perception baseline
  around 2026-11-18; no future rebase was performed now.
- No SSH/remote command, install, deployment, service change, serial device,
  real bridge/HIL activation, physical motor command, grant creation, push or
  email transmission. Existing local services and other jobs were left alone;
  wiring and all physical permission holds remain. Completed report:
  `deployments/handoff/codex-hil-integration-report.md`.
## 2026-11-15 - Small issues draft from accepted r137

Authority: external handoff codex-small-issues-20261115.md, including item3 details
appended22:20. Worktree IDCS-wt-small-issues / codex/small-issues-r137 from735990b0.
No deployment, serial/motor activation or physical command. r137 remains baseline
and rollback for the next candidate; r120 remains additionally protected pending
Camera ROI bench verification. Never pushed.

Measured r137 Swarm Planner with the existing PC panel following:180.002 s,
10654 source-window snapshots,85 non-null identity transitions=28.333/min,
median dwell2.0506s,min82.735ms,6 spans<350ms,18 consecutive same-pair top2 reversals.
Of85 transitions64 previous IDs were absent,12 coasting,9 visible: total switch rate
must not be called pure score jitter or proved ID churn. Simulator score delta
56eliminations/2breaches/58spawns; selected coasting434frames. Window restored Standby
and all owner health/restart/crash checks matched. Monitor inventories before/after.
Further paired control-free/following windows include truth for offline identity
attribution, plus existing10s intent logs, and are still running at this draft commit.
FIRE CONTROL was switched off through normal F1 in the exact installed UI PID-owned
Panel window, verified in Pi PanelState. No synthetic panel publisher; original ON
will be restored in disabled Standby through the same handler.

Draft fixes: applied scene label and explicit legacy scene_name; Fast uses the same
qualified AIM ERR as Single;600ms target commitment +150ms persistent challenger,
loss/out-of-range release and imminent materially larger loss escape. Coasting boxes
stay published but do not challenge or add fake range/intent observations. Last
observed history persists while a track coasts. Display ranks describe committed
engagement order; existing10s selector log adds commitment counters without a new
sampler. Normal frame-age, pose/watchdog and backend gates are unchanged.

Panel draft: FIRE CONTROL/SAFETY names consistent across PC/Pi hints and remote
handoff; PC-only area separate; five physical lamp outputs copied from last GPIO
command cache, including quiet-yellow suppression and emergency/fault RED. No GPIO
write or movement permission change. Exact physical arrangement still awaits reference.
Detailed source/data audit and pending all-movement-master plan are external evidence
small-issues-20261115/panel-audit-and-movement-plan.md. Semantic change explicitly NOT
approved/implemented.

CPU evidence so far:242focused tests passed;102 targeted after coasting/rank additions
passed8.98s (later scene/recording contracts and log counters pending full suite).
The broad shared-producer AST inventory had5 pre-existing missing-local fixture failures
on untouched r137; corrected fixture inputs, production producers unchanged.
An initial broad runner wrongly included2 HIL tests before merge; no tests ran. Next
collection exposed r137's old test_visual_lock import; the prepared HIL line already
fixes it. Full combined gate will run after the measurement windows, not concurrently.

Paired offline engagement:30seeded120sSIM-shaped scenes each, torch learned policy,
identical model hashes. r137429attack eliminations/36breaches (465resolved);
draft434/35 (469resolved), nonattack eliminations664->666. Closed-loop cap admissions
can differ. This is limited regression evidence, not native TensorRT/YOLO equivalence
or a statistically established gain. Intent escalation count was0 in both CPU arms;
live attribution remains separate. Raw results, receipts, source dirty state and
model hashes retained externally. Candidate is unqualified until all live gates pass.


### Combined HIL readiness merge

Prepared HIL integration3c0ed623 merged onto the r137 small-issues line. Resolved
journal by retaining both histories, and shared-producer fixture by retaining the
HIL version with per-axis pose stamps; scene_name fixture additions retained.
Clock-poller source_clock and HIL real_capable constructor fields coexist. Resident
HIL stays disabled by default; no grant, serial startup or physical command is
part of this merge. Combined CPU and later sealed/live qualification still pending.


## 2026-11-15 - confirmed FIRE CTRL master and physical panel candidate

The user's22:30 confirmation supersedes the pending semantics/layout draft.
GPIO12 FIRE CTRL now gates all movement, manual included. GPIO5 remains the
latched manual/automatic choice; GPIO16 SAFETY remains fire indication/events.
Controller and default-off resident HIL independently enforce master permission;
fake-bus queued work is cancelled on withdrawal and readability restoration
alone cannot rearm. Legacy ROI leases cannot grant movement. E-stop, lamp-power
unreadability and HIL fault policy remain. Software only; wiring/RS485 hold stays.

The PC replica follows the supplied physical arrangement/names with on-switch
lamps and separate PC ONLY area. Output cache means last commanded GPIO levels,
not electrical readback; missing output/contact validity remains unknown.
GPIO5's configured latch and press-edge behavior are confirmed from code; fault
acknowledgment may consume a press. Updated operations/HUD/ROI/tuning/SOP docs.
Rendered preview visually checked. Combined CPU gate1344passed,1skipped,
7subtests in91.67s, evidence deployments/handoff/small-issues-confirmed-panel-local2.

Installed r137 following anomaly reproduced:60s,0HIT/7BREACH,selectedID0 with no
truth match. Saved actual sent H.264+index, all3720frames decoded; source pixels
move but detections recur at empty-sky coordinates. CPU PyTorch/ONNX replay finds
no targets in those pixels. Investigating transport/decode/inference boundary;
zero switches here is not selection stability. No candidate install/promote yet.
LegalID0 planner history retention is separately corrected and regression-tested.


Following anomaly boundary update: a passive10s capture triggered only after the
fault appeared on r137. Received uplink H.264 decodes to current empty sky; the
existing Jetson return encodes the same sky with stale target rectangles. This
rules out PC send/Jetson input freeze as the explanation in this reproduction;
selected truth matches0/10699,0HIT/16BREACH over180s. No capture workload preceded
the fault; it persisted through capture. Raw packet/index/video evidence stays
outside source. CPU replay of saved pixels does not detect those targets.

First candidate repair hypothesis: old object metadata may survive a pooled
Camera/SIM buffer into full-frame primary inference. Make the primary input
object boundary explicit, preserving timing/user metadata, and count removals
plus already-tracked IDs at detector output. This is not yet a proven root cause.
It changes no model, thresholds, SDK, GPU owner or packet path. The tracker input
keeps this frame's primary objects; ROI bypass and retired epochs stay fenced.
Qualification must demonstrate whether stale-input removals occur and whether
this fixes the recurring outputs; otherwise continue at inference conversion/
output buffers rather than hiding ghost detections in selection.


## 2026-11-16 - r138 rejected by end-frame coherence, repair attempt2

r138(4a5fd00f) staged with1380/1380/1375tests passing onPC/Jetson/Pi
(respective skips1/1/6), plus152controller/recorder contracts. Sealed activation
passed without an old-provider teardown exception. SIM ROI Single/Fast passed,
correct labels and0/0YOLO/NvDCF entries while ROI ran. Nine minimal age windows
passed aggregate: controllerp50101.236ms,p95156.604ms,3.6275%>175ms; unavailable
ages5340/13748ticks reported, not fabricated. One window tail17.701% is retained.
3mincontrol-free switches20->13/min and top-two reversals195->12; healthyfollowing
still56HIT/2BREACH. Raw following ID transitions28.33->31/min include loss/re-ID,
so not a claim that all identity changes fell. Visible-previous switches9->1.

However, live progress/age alone missed the old inference/image mismatch.
First12 frames also miss it: recordedr137 startup7/12matches then corrupts later.
The same subscriber now retains final12 current frames at window boundaries,
with PC-only bounded loopback truth labels for exact offline joins. Its negative
control detectsr137's empty-view detections. r138 short cycles pass liveness but
fail this check (Fasttail2/12matches; Swarmtailnonemptydetections on emptytruth).
No primary input objects were removed over247kframes, and pretracked detector
count0. The metadata carryover hypothesis is refuted for this recurrence. r138
is unaccepted; sealed rollback to137 is required before continuing. No full
stability gate or baseline promotion is claimed. Evidence remains external in
small-issues-20261115; failed synthetic key delivery is marked invalid evidence.

Attempt2 forces source_normalize's NV12 compute transform ontoGPU(compute-hw1), keeping its
one-slot/no-passthrough graph, model, interpolation, resolution,60fps uplink,
SDK and power/clock settings unchanged. This tests the conversion/GPU image
coherency boundary; its exact driver-level cause remains a hypothesis until
same-frame detector evidence and the full gates pass. Keep137 rollback/120protected.

Installed nvvideoconvert property audit: compute-hw=0 defaults to VIC on Jetson; copy-hw already defaults to GPU. Attempt 2 changes the compute transform to GPU, not the copy-hw default. A synchronization/cache fault remains a hypothesis, not an established driver defect.

## 2026-11-16 ? Offline ROI menu recovery with Manual OFF

Based on r139 provenance commit `5c1f0b17389dea7512939bbde4e526898a632130`,
branch `codex/roi-menu-manual-off`. With Manual OFF and FIRE CTRL OFF, the
old display opened a direct-select editor, closed the menu and started its
selection cache. The workflow rejected editing without Manual, but the active
editor still consumed directional navigation; its camera state also ignored
Select. FIRE CTRL ON already refused entry through `control_cmd_enabled`.
Resident ROI additionally kept an unsubmitted editor open after Manual OFF.

Require Manual before entering ROI selection and show
`ROI unavailable: Select ROI needs Manual` while leaving the menu usable.
An unsubmitted editor closes on Manual OFF, including a switch change before
the next panel update. Resident pending/tracking requests keep their existing
Manual-OFF behavior. Readable FIRE CTRL OFF edits, OFF-to-ON locks, initial
ON/unreadable OFF cannot lock. No workflow, lease, identity or motion gate was
relaxed. Updated the operator workflow, including the isolated trial entry text.

Software-only tests on the lab PC with `/home/idcs/Desktop/project/venv/bin/python3`:
new Camera/SIM x PC-key/Pi-stick entry/navigation, E-stop, Manual/FIRE CTRL,
rapid Manual-OFF and pending/tracking lock regressions reproduce the old
capture (first three baseline cases failed), then pass. Final focused suite:
401 passed, 4 skipped, 1 deselected (16.97 s). The deselected pre-existing
`tests/test_operator_display.py::test_status_modes_alerts_and_links` expects
MANUAL with FIRE CTRL OFF, conflicting with r139's SAFE movement-master chip;
it fails identically in untouched r139 (verified separately). Four optional
GstVideo display tests skip in this PC environment. `git diff --check` passed.
No device activity, installs, service changes, deployment or push. Full report:
`/home/idcs/Desktop/project/deployments/handoff/codex-roi-menu-manual-off-report.md`.


### 2026-11-16 evening ? combined ROI menu and late-frame coast candidate

Build requested from139 plus29e6b61b and the preserved late-frame-coast patch.
No PC SIM queue or VIC/r148 changes. Late positive-age frames cannot update
the estimator, redirect steering, refresh the0.5s coast deadline or hide measured
ages. HIL changes are fake-fixture only while physical authority remains held.
Candidate is provisional pending age, ROI, following, stability and Camera ROI
gates;139 remains rollback. Evidence external handoff/evening-20261116.

## 2026-11-16 Queue policy live candidate preparation

User/Claude released offline-only restriction via `deployments/handoff/codex-queue-policy-live-20261116.md`. Candidate is r150 + 8ec9626e + test corrections only: FIRE CTRL without movement permission expects SAFE; loopback runtime fixture supplies its constructed ROI queue. Authority implementation unchanged. Initial three-host owner/Standby/panel audit passed, physical authority remains disabled. Actual bounded UDP 5001 PC <-> 5005 Jetson checks passed without firewall changes. Local 92-file suite: 1561 passed, 5 skipped, 7 subtests; one incomplete fixture corrected, failed check rerun with 13 native queue fixtures: 14 passed. PC excludes unavailable GstVideo operator-menu typelib as before. All artifacts: `/home/idcs/Desktop/project/deployments/handoff/queue-policy-live-20261116/`. Sealed staging/live qualification pending; r150 rollback and r139 retained.

Queue-policy staging fixture correction: unactivated r151 PC stage passed1575/5skip; Jetson1574/5skip plus one fake PadProbeInfo missing `type`, exposed because Jetson has GstVideo. Added BUFFER flag to test fake only. Preserve r151 immutable stages; corrected source gets r152 identity. PC passes and Jetson unaffected passes retained; only failed Jetson check rerun; Pi receives full suite for its first stage. No installed candidate or service changed.

Pi r152 staging:1572 passed/6 skipped/7 subtests; two CPU-fixture failures. Fix harness only: after waiting for feedback, inject one fresh complete IDR before releasing an encoded consumer (idle work correctly expires75ms); construct fixture packets before recording actual native admission, submit a native BufferList instead of Python per-packet calls. Preserve original bytes/PTS, depth/expiry limits and strict16.667ms assertions. Only two failed checks rerun: PC2passed, Jetson1passed/1optional-codecskip, Pi2passed. All prior unaffected results stand. Final immutable identity r153, no installed candidate yet; r150 remains active. Original failures and corrected runners retained in queue-policy-live evidence.

Live r153 sealed cutover accepted on all3 hosts, no owner restart/crash or physical activation. Post-install diagnostic RPC failed: `input_diagnostics()` shadowed its result dictionary with Gst.IteratorResult, causing subscript error. Contained diagnostic-only hotfix renames loop status and adds regression;35 scoped local tests passed. Policy: no rollback for this contained issue; r154 = r153 + minimal fix. Retain all passed staging/control results, repeat affected source/ingest checks and short smoke; candidate nine-window age gate and all other live gates remain unpassed. r150 control3 windows: controller p50 96.046ms/p95 126.999ms/max285.374ms; mapped p50 81.135ms/p95 109.222ms/max266.075ms. r150 rollback requires sealed r154->r153 then r153->r150 if hotfix active; r139 retained.


## 2026-11-16: approved r154 ROI acquisition admission hotfix (r155 preparation)

The r154 live Single ROI failure was a 150.322625 ms source gap after 149.148384 ms of seed/catch-up: the one-frame worker admission discarded the intervening exact pixel clones. The ROI worker now retains ordered clones only during acquisition and its catch-up, with both a 16-image hard bound and 150 ms source-span bound; it returns to depth one after draining. Overflow cancels the lease on the native owner, without reseeding. Native identity/gap preflight and source timestamps remain unchanged.

GStreamer first: native Gst transport and decoder/raw boundaries remain leaky depth one. A Gst queue cannot own this application's exact-frame clone/cache lifetime or distinguish acquisition from catch-up; the existing single native ROI owner therefore retains the narrowly scoped ordered clones. The clone allocation pool remains 34. YOLO, NvDCF, control and authority are unchanged.

Deterministic regression blocks seed work while nine 60 Hz frames arrive: r154 retains one and fails; hotfix retains all nine in exact order and resumes newest admission. Tests cover duplicate/reordered source frames, real 151 ms gaps, time/count overflow and pixel release. Initial live owner audit passed on the accepted exact r150 recovery source; candidate staging/qualification is pending. Evidence: deployments/handoff/roi-hotfix-r154-20261116/.


## 2026-11-16: r155 ROI catch-up hotfix tested; real stall faults; r150 restored

User handoff `codex-roi-hotfix-r154-20261116.md` authorized one minimal hotfix
and remaining queue-policy gates. Candidate r155/`6a2ba2287088039b79c17cbd4d4392cb2029dbf1`
keeps ROI acquisition/catch-up ordered within 16 entries AND 150 ms source span,
then returns to newest-one; overflow cancels the lease. GStreamer leaky decoder
boundaries, clone pool 34, YOLO/NvDCF/control and native library remain unchanged.
The blocked-seed regression fails on r154 and passes here; 299 staged CPU checks
passed on each host. Single/Fast SIM and Camera poster ROI, short affected age,
three-minute planner/operator following, 30 cycles/45 starts, and 30-minute soak
completed on one unchanged installation. Cold Single native seed/catch-up work
was 91.710 + 45.270 = 136.980 ms; high-water eight, no overflow. Affected age had
no ~1 s spikes. Mixed/soak detector extras were counted and classified under
policy #4, not concealed (120 mixed; 138 soak, including 12 >=0.25 confidence).

Native 100/250/1000 ms stalls ran in existing owners after CPU fixtures. Valid
ROI 100 ms retained lock; real 250/1000 ms steady source gaps terminated lock
without reseeding. However, return encoder run 19 emitted a DISTINCT next frame
971.7272 ms behind the raw frame available at release of a 1000.061 ms hold.
Pi display run 22 consumed zero overlay frames for 2.610 s after its 1000.067 ms
hold while decode continued; the next window also had zero display consumption.
Root cause and comparison to r150 remain unproven; encoder evidence alone fails
the newest-frame recovery gate. Under policy #3, rejected r155 and immediately
used its exact sealed rollback to r150 recovery; no promotion or second install.

Rollback returned zero, fresh camera/video verified with no teardown exception.
Independent 22:03:29 CST audit confirmed all 14 owners at recovery commit
`a2e60d1bfb58d9a7cadac67e9d206e0d49deea20`, NRestarts=0, Standby inhibited,
disabled selection, AUTO/recording off, panel released, no manual/emergency/fire,
serial inactive, real permission absent. Manifests remain restored-unverified;
independent checks did not hand-edit or promote them. r139 is retained.

Harness corrections and original artifacts are preserved: wrong-CWD fixtures;
short-age window count; soak blocked before timing by a finishing CPU fixture;
root-owned native client reply socket and broken-pipe cleanup; unique panel
receipts/rescue release; AUTO-off/steady-acquisition ROI preconditions; Standby
before panel actions; restoration audit expecting the wrong manifest status.
Weak-DCF and texture seed rejections before ARM remain explicit unexercised
attempts, followed only by the incomplete stall checks. Acquisition overflow
under an early 250 ms hold is retained separately from steady real-gap loss.
Already completed passing gates were not rerun. Hooks/collectors closed and
candidate processes exited on rollback; restored monitor inventory passed.

All 23 incoming uplink captures decoded cleanly, but ETH_P_IP capture omitted
outgoing return/RTCP, so return codec/resync/IDR remains unqualified. PC display
stall attachment lacked administrator authentication; Pi kernel capture was also
unavailable. Marker disarmed. Native ring loss was zero, but sampled queue depth
and GstBuffer refs do not prove total hardware-pool occupancy. Generic stage
recovery misclassifies a held AU tail and ROI self-comparison; final decision
explicitly supersedes any implied all-pass reading. No Internet, HIL or real
serial/motor activation; no push.

Full report: `deployments/handoff/codex-roi-hotfix-r154-report.md` under project
root. Evidence: `deployments/handoff/roi-hotfix-r154-20261116/`, including native
acquisitions, final stall decision/faults, sealed rollback and restored audit.


## 2026-11-16 ? Week phase 1: paired r150 stall checks

Exactly two 1000 ms SIM stalls on installed r150. Encoder resumes 998.442 ms stale (r155 971.727 ms): pre-existing. Pi resumes 74 distinct frames / 2.586 s (r155 zero / 2.610 s): queue-policy-era regression, mechanism still under investigation. Corrected egress packet capture and all three RTP streams CPU-decode clean in both windows. Final audit safe Standby, same owners, no restarts; hooks removed. See `deployments/handoff/codex-week-1-report.md` and external `week-1-20261116/` evidence. Moving to phase 2; no install or promotion in phase 1.


## 2026-11-16 ? Week phase 2 candidate: return consumer recovery

Based on r155. A native final raw hand-off fence rejects frames more than one return period behind current raw admission, including buffers already held inside conversion/pool/consumer calls; builtin leaky queues cannot revoke those in-flight frames and unsynchronised consumers provide no useful QoS lateness clock. No frame copy/PTS rewrite or extra owner. Pi availability now follows decoder output independently of a blocked display consumer, avoiding fallback switching based solely on consumer silence. PC keeps builtin dropping appsink; CPU production-reader stalls 100/250/1000 ms resume fresh. First affected PC set: 89 passed; added reader cases 3 passed. Pi CPU wiring case awaits target GstVideo typelib. Target checks and sealed live qualification pending; r150 stays rollback.

## 2026-11-16 ? r156 black return video localized; r157 hotfix preparation

r156 is not promoted. CPU-decoded retained packets confirmed black return images on both destinations with textured uplink. A bounded six-cycle read-only surface diagnostic found 112 exact-PTS textured shared-normalizer inputs producing all-zero outputs; decoder inputs were clean. This localizes the fault upstream of mux/OSD/freshness. A specific GPU cache/FD mechanism is not established. Diagnostic mapping is not timing qualification. Both sealed trials rolled back to r150; final 23:11 audit passed all 14 owners, Standby, AUTO/recording off, panel released and hardware authority absent. The detached runners finished and probes closed.

Pending r157 keeps GPU forced copy but gives each warm input its own normalizer/pool before selection and applies fixed-profile RECONFIGURE filtering to SIM. Pi shared v4l2convert is replaced by built-in videoconvert after native stacks exposed a presentation pool/selector wait; live recovery and CPU/age costs remain to be checked. Affected local tests: 81 passed, 8 optional skips. Full affected target checks, black regression, remaining stall matrix and short age/ROI gates are required. Encoder analysis corrected to actual output tag 33: r156 freshness checks passed despite black pixels. Unarmed ROI/Pi holds and unrun encoded-wire windows remain unqualified. See deployments/handoff/codex-week-2-report.md and external week-2 evidence. No hardware/HIL activation.

The r157 affected check set passed 81/8 optional skips on PC. Jetson passed 82/4 skips except the Pi fixture's three holds; Pi passed 88 except its 100 ms fixture. The fixture could block the initial fallback frame before live caps negotiation. Arming only after live availability/output fixes that responsibility boundary: Jetson's three failed durations passed and all four source graphs parsed in NULL state. Corrected Pi-only rerun uses its staged test-dependency path. Immutable candidate source remains 2336da9a; corrected fixture and receipts are external qualification evidence, with the permanent fixture correction committed separately. No media services were changed during these checks.

### 2026-11-16 - r157 black-video regression and stall retry

r156 was rejected and restored to r150 after the user's black-video observation. CPU decoding confirmed both return destinations carried black pixels while the uplink stayed textured. A read-only surface diagnostic found 112 exact-PTS textured-input/zero-output pairs across the shared GPU normalizer. The specific vendor cache mechanism remains unproved. Pi separately froze in its shared V4L2 presentation converter.

Immutable r157 (2336da9a7cedd006ed34eefe600f280cf4f7b9dc) gives each warm input its own GPU forced-copy normalizer, suppresses redundant fixed-profile SIM RECONFIGURE, and uses built-in CPU color conversion on Pi with hardware H.264 decode retained. It is installed through resident-20261026-157-retry-sealed, retaining direct r150 rollback. The first diagnostic audit filename collision caused an unnecessary rollback (harness error); the retry passed six cycles with zero black samples. Native probe cleanup passed.

The initial full-matrix baseline collided with an existing ring filename before any holds. Only that failed check was restarted on unchanged installed r157, with unique IDs 1001-1022. All 22 available-stage windows passed native review, no ring loss, observed raw queues <=1. Encoder 100/250/1000 ms holds resumed fresh output in 61.73/50.77/54.26 ms; Pi resumed in 61.76/69.50/58.51 ms, with 67/61/50 exact decoded-frame matches afterward. ROI 100 ms survived; 250/1000 ms correctly terminated on source-frame gap without reseeding. PC live native attachment remains unavailable under Yama/sudo; real CPU hold fixtures stand. Pi kernel packet timestamps are unavailable; native post-socket stages were captured.

All 66 retained streams (19,405 eligible frames) passed independent CPU decode with no corruption/errors. Thirty sequence gaps resumed only at complete headered IDRs, without interior partial AUs, reorder or duplicate. The separate decoded-pixel gate passed every textured-SIM stream, with zero mean<10 central-luma images. All 14 actual owners stayed on r157, NRestarts=0; cleanup restored inhibited Standby, AUTO/recording off, panel released and physical authority inactive. The short age/ROI gate is now running; no promotion yet. Evidence: external deployments/handoff/week-2-20261116/{r157-black-retry,stalls-r157-retry,smoke-r157}/ and codex-week-2-report.md. No internet, push or physical activation.

### 2026-11-16 - phase 2 accepted, r157 baseline

All affected gates passed on the same r157 install. Three minimal 15-second age windows (Swarm Planner, Swarm Operator, Fast Operator) had controller medians 107.06/107.83/108.61 ms, p95 129.70/142.97/137.44 ms, and >175 ms shares 0/0.77/0.13%, within the established median 140 ms and tail-share 15% limits. Completed unique snapshots were 58.86/58.29/57.48 fps, no duplicate publications, order failures or source gaps >150 ms. These are software ages, not optical display latency.

Single/Fast eight-second one-seed ROI runs passed: 441/429 selected frames, no loss/order failures/gaps >150 ms, maximum source gaps 50.40/110.19 ms, zero YOLO/NvDCF entry while ROI owned the path, and inference resumed afterward. Final audit at 23:42:43 CST verified all 14 actual owners on 2336da9a, unchanged/NRestarts=0, Standby/YOLO inhibited, AUTO/recording off, panel released, no physical authority. Qualification coordinator completed with all steps rc0.

r157 is accepted as the phase-2 software baseline, with direct r150 recovery rollback retained and r139 additional fallback. Evidence: week-2-20261116/baseline-r157-acceptance.json, stalls-r157-retry/qualification-receipt.json, smoke-r157/{r157-age.analysis.json,r157-roi-single.json,r157-roi-fast.json,after-audit.json}. Phase 3 starts with native generic timing/DeepStream component latency; no physical/HIL activation.

### 2026-11-16 - phase 3 native timing experiment, offline gates

Baseline r157 remains installed and accepted, with r150 retained. An isolated codex/week-native-experiments worktree replaces resident generic Python StageClock/FIFO timing with NVIDIA current-buffer component metadata. Standard GStreamer latency/stats remain bounded diagnostics. The legacy replay StageClock is outside this resident experiment. Exact semantic frame identity, source/capture age, epochs and authority are preserved.

The SDK header on the actual Jetson defines a 1384-byte component record and 24-byte frame latency record. A public-API CPU fixture measured the injected 10 ms interval. The generic timestamp helper left frame/source IDs zero even with populated frame metadata: those IDs are not treated as semantic identity. Current-buffer metadata is read instead. Unavailable component values stay unavailable. SDK timestamps are system/realtime elapsed values, never monotonic source age.

Written reason for the small C readout: built-in latency/stats and SDK component metadata do not expose the existing on-demand bounded local cadence/PTS/receive-monotonic health contract. The adapter only reads SDK metadata and aggregates native local receipts; no media mutation, FIFO decode correlation, GPU operation, IO, or Python streaming callback. Streaming observations use try-lock and count discarded observations on contention. Native elapsed time comes from the SDK; source identity/age remains the application contract.

CPU tests: 257 focused PC tests passed, one target-SDK module skip counted once; Jetson three real CPU contracts passed (exact joins with missing/out-of-order metadata, bounded native progress without Python streaming callbacks, and current-buffer SDK elapsed/missing-value readout). Two mock-native flag failures were corrected to require literal True, and only those failed checks were rerun. Initial missing test-path invocation and a fixture compiler indentation warning are retained as harness failures. No device install occurred during those failures.

Jetson native latency/stats fixture emitted 30 component elapsed samples for an injected 10 ms identity sleep, with 91 native buffer-stat records and a bounded 256 KB log. See week-3-20261116/01-native-timing/. Live age, ROI, stale-output and stall checks are still required before adoption.

### 2026-11-17 ? native timing logging correction candidate

The installed r158 trial produced real primary/tracker SDK metadata (2,444 exact local input joins, no dropped readouts), and its 40 s SIM fingerprint check matched all 2,420 received frames to current truth with no repetition suspects. The encoder nevertheless emitted `True Encode Latency` per frame despite NVDS_LATENCY_MEASUREMENT_SILENT=1. Prepare a minimal correction: enable component measurement and SDK silent mode, but remove the broader NVDS_ENABLE_LATENCY_MEASUREMENT switch. This is an unqualified candidate until live component metadata remains available and affected fingerprint/stall/age/ROI gates pass. r158 remains immutable; no runtime mutation or additional media owner.

### 2026-11-17 - phase 3 native timing: r158 gates and r159 print failure

r158 passed all 22 stalls, all 66 packet/pixel streams and short age/ROI gates; final stable safe audit at 00:20 +0800. Controller age p50 111.29/113.39/109.70 ms, p95 135.52/137.96/141.67 ms; tails above 175 ms below 1%. r159 passed 35/38/35 target CPU tests and 2,426 exact fingerprint joins but did not silence encoder output. The installed NVIDIA plugin uses presence checks for the frame, SILENT and PRINT switches; the misleading SILENT switch itself enables encoder diagnostics. r160 clears all three, retaining SDK component measurement. No media/identity/age policy changes. Evidence and failed gate retained in week-3-20261116/01b-component-only; r160 requires target tests and affected live checks before adoption.

### 2026-11-17 - SDK initialization and codec diagnostic settings

r160 removed encoder spam but also left primary/tracker component metadata unavailable; its explicit availability gate stopped qualification, retaining 2,449 exact input joins and no fabricated elapsed values. A CPU-only public-API experiment shows SDK flags initialize on first GstNvDsMeta construction, then persist after environment flags are cleared. r161 primes that SDK initializer on one empty CPU GstBuffer, validates enabled/silent state, clears codec diagnostic flags, then constructs the real pipeline. It neither modifies SDK internals nor filters output. New target CPU test verifies settings remain enabled/silent while all codec presence switches are absent. Full r158 passes stand; r161 still requires affected live checks.


### 2026-11-17 ? r161 staging rejected; r162 SDK type correction

r161 never installed: target CPU compile rejected the nonexistent GstNvDsMeta
typedef. The installed public SDK declares gst_buffer_add_nvds_meta as NvDsMeta*.
r162 corrects that type; all other initialization behavior is unchanged.
r160 remains the installed trial until sealed r162 validation.


### 2026-11-17 ? phase 3 experiment 2, native Pi recorder candidate

Replaced per-segment branches, Python keyframe/PTS probes and fixed finalization
sleeps with splitmuxsink async-finalize and native Matroska offset-to-zero.
Kept the existing native AU mailbox: plain leaky encoded queues cannot fence
lost reference chains or isolate blocked storage. A second h264parse negotiates
Matroska AVC after the mailbox's byte-stream/AU boundary. Configure splitmux
before linking/requesting pads on the installed Gst versions.

Application code retains byte quota, protected active/finalizing paths, global
recording acknowledgements and receiver recovery. EOS/fragment receipts plus
confirmed asynchronous NULL govern retirement. Progress/receipt bounds and a
fault latch prevent accumulating finalizers; bounded exact child ownership
handles late filesink errors without killing the display.

Offline evidence: deployments/handoff/week-3-20261116/02-splitmux. Real CPU Gst
contracts: 8 passed, 1 display-import skip (20 s): sparse IDRs, repeated start,
empty stop, blocked storage, ENOSPC, lost oldest close receipt and retention.
Ten earlier produced fragments independently decoded with Gst avdec_h264, all
first PTS zero/non-delta, complete EOS, encoded/decoded counts equal, no errors,
warnings or corrupt frames. These are CPU contracts, not Pi live acceptance.
Related display suite: 37 passed, 5 skipped, one unchanged baseline failure;
matched untouched source reproduced it. The stale fixture tested display
delivery for decoder availability; corrected callback fixture passed alone.
No product cadence change. Live target qualification remains pending.


## 2026-11-17: phase 3 native timing accepted on r162

r162 (11e4ac40) completes the public NvDsMeta initialization correction.
Installed SDK settings remain enabled/silent after the three codec environment
flags are removed; no per-frame encoder spam. Sealed three-host qualification:
2,450 exact current fingerprints, 2,464 exact input-time joins, zero missing,
one nonblocking readout drop, zero ROI input drops. Nine affected stall windows,
packet/pixel and short age/ROI checks passed; 1000 ms encoder/Pi resumes
37.77/65.81 ms. Age p50/p95: Planner 103.13/126.79, Operator 104.42/128.51,
Fast 103.41/131.95 ms. Safe Standby, unchanged 14 owners, zero restarts; no
physical/HIL permission. Evidence: deployments/handoff/week-3-20261116/
01e-sdk-public-type/acceptance.json. r157 and protected r150 retained.


## 2026-11-17: offline splitmux disk-fault retry correction

The extended real-Gst ENOSPC test found a replacement branch stuck pending
PAUSED: Matroska's header push waited for the filesink preroll to enter PLAYING.
Duration-query logging appeared after forced NULL and was not the wait itself.
Built-in GstBin async-handling now owns dynamic ASYNC_DONE, including when a
previous storage fault leaves the parent state result failed but display live.
A new requested attempt clears its previous fault; zero admitted AUs permit
removing that attempt's header-only placeholder only after confirmed NULL.
No index removal, timestamp rewrite or Python streaming callback is added.
Affected CPU result: 20 passed, 1 import skip; empty-placeholder check initially
failed after real PLAYING was restored, then passed after its cleanup fix.
The new late-attach/first-GOP stop and post-ENOSPC retry contracts pass.
Twelve real native fixture fragments independently decoded (231 frames): each
first AU includes NAL5, starts PTS zero/non-delta, reaches EOS, exact encoded/
decoded counts, no warnings/errors/corruption. Initial playback collection also
included pure quota-test dummy files; that collector failure is retained, then
only actual native fixture directories were collected. A mistyped pytest class
selector ran no tests and was corrected. Evidence: external week-3-20261116/
02-splitmux/cpu-final-async-rerun.log, cpu-empty-async-corrected.log and
cpu-final-native-independent-fragments.json. No recorder deployment yet.


## 2026-11-17 ? Week phase 3 experiment 3: unused SIM pacer

The qualified newest-frame profile has decoded depth 1, playout delay 0 ms and
no pacer buffer probe. r162 activation readouts show zero paced/held/reset frames.
Avoid constructing the unused pacer in that profile; its diagnostics are now
unavailable (None), and transition handling already accepts absence. Keep the
opt-in historical nonzero pacer and native return arrival gate. Adding clocksync
to the zero-delay newest path would add a wait with no active pacer to replace.
No source PTS or identity change. Evidence and adoption gates:
`deployments/handoff/week-3-20261116/03-unused-pacer`.
Validation is pending; this source entry is not an installation claim.


## 2026-11-17 ? Week phase 3 experiment 2 accepted: r163

Installed 3ac0aa69 passed actual Pi splitmux start, two minute-boundary splits,
stop/start and bounded receiver recovery. Five fragments independently decoded
4,457 frames, each first PTS zero and first actual picture NAL5, no corrupt
frames or decode errors. Original user recording quota had <2 GB headroom, so
the harness stopped before recording; resumed only that check in an isolated
same-disk qualification directory, then restored the original owner directory.
No user recording was removed/pruned. Fingerprint/SDK passes stood.
One initial cold ROI canary had a real 150.251898 ms gap after a 147.317056 ms
worker step and correctly lost its lock. Jetson/PC/common match accepted r162;
Single/Fast repeated unchanged passed. This is not called a harness error; retain
the initial failure for the queued endurance investigation. No reseed or relaxed
gap limit. Nine affected stalls, complete-AU packet/pixel review, age and repeated
Single/Fast ROI smoke passed; final safe Standby, same 14 owners and no systemd restarts.
The controlled receiver-recovery generation change was expected and verified.
Evidence: deployments/handoff/week-3-20261116/02a-splitmux-live/acceptance.json.
Direct rollback r162 and protected r150 recovery remain retained. Physical/HIL
permission absent. The next source change (unused pacer) remains pending gates.


## 2026-11-17 ? phase 3 combined gates held; r164 rejected, r163 restored

- Combined r164 age nine windows, 2 x 180 s following, 45 starts/30 cycles,
  30-minute mixed-mode soak and current Camera fixture mechanics passed.
  Old Camera coordinates were unsuitable for the current bench; refusals were
  fixture failures, retained. Single 8 s then lost at 7.299 s on a real
  216.589242 ms source gap after a 174 ms receive pause. Prior unchanged
  successful ROI repeats do not erase that failure.
- Two bounded 15 s native ROI traces held, but the second cleanup caught a
  selection-child SIGABRT: libzmq `_input_stopped`, stream_engine_base.cpp:396.
  Parent PID stayed alive. Preserved full Apport/core; offline Python-frame
  extraction confirms MountPoseHistory.poll in _worker at abort. Hooks closed
  and removed. Sealed rollback 164 attempt2 restored r163 on all three hosts;
  fresh manifests intentionally say restored-unverified. r150 retained.
- On restored r163, six bounded 8 s Single traces held. A 149.503776 ms gen2
  collection after ROI release overlapped 154?168 ms parser/decode/normalizer/
  selector pauses. This establishes a harmful GC boundary, not proof that GC
  caused the earlier uninstrumented source gap. CPU idle/backpressure pose
  fixtures did not reproduce the libzmq abort. Its exact trigger remains open.
- Candidate r165 keeps automatic transient GC enabled but freezes the long-
  lived startup heap before PLAYING; bounded pose reception runs outside the
  ROI GPU gate even when policy is idle; child death clears cached selection
  and reports its exit code without waiting on an abandoned ROI gate. These
  are measured-boundary mitigations, not a claimed vendor root-cause fix.
  Offline affected suite 262 passed; one new stub missed `carried`, corrected
  and only that check rerun: passed. Live/three-host checks pending.
- Evidence: deployments/handoff/week-3-20261116/06-combined-gates and
  07-runtime-pause. Phase 4 remains unstarted. No physical/HIL activation.

## 2026-11-17 — PVA experiments, offline evidence; candidate pending

From installed r166 (bcdbea4d), added opt-in IDCS_VPI_DCF_BACKEND=cuda|pva
(native default CUDA), direct CropScaler planar RGB for PVA DCF, explicit
backend logging and fail-closed error propagation. Harris/LK and ABI/quality/
identity semantics stay unchanged. Candidate unit explicitly selects PVA;
installed units are untouched.

Fast/Single offline process+commit p95: CUDA 21.40/21.25 ms versus PVA
16.98/17.69 ms, no premature losses, similar box error. Both GPU-input
six-fixture matrices passed. CPU contracts: 127 passed. Invalid setting and
injected creation/localization failure suppress selection and latch loss with
no automatic fallback. Two recorded camera seed assertions fail identically
on installed r166, rebuilt CUDA and PVA; retained as baseline limitations.
CUDA/EGL lifetime checks passed after correcting the harness environment key.

Installed DeepStream 9.1 accepts VisualTracker.vpiBackend4DcfTracker=2 and
actual PVA submissions were observed. Exact-frame Swarm replay gives native
YOLO/NvDCF mean 41.645/9.513 ms on CUDA versus 25.342/24.860 ms on PVA; total
p95 54.939/55.117 ms and GPU load do not improve. Persistent ID switches 0/0,
fragmentations 4/4, coasting ghosts 19/19. E2 will remain CUDA.

Report/evidence: deployments/handoff/codex-pva-experiments-report.md and
pva-20261117. E1 is promising for the handoff's one candidate trial; no
candidate installed or live/endurance gates claimed. The user explicitly
approved a local commit with the Codex trailer and deferred installation and
all device gates until further instruction because the system is needed today.
This commit records only the E1 candidate, its documentation and test.
No push, physical authority, serial/HIL, motor command or service override.

## 2026-11-17 — interchangeable PC host candidate; laptop rejected, desktop restored

Prepared host-agnostic PC unit/interpreter/home rendering, sealed endpoint
projection and inactive-PC guard, and a four-physical-host cutover/rollback
wrapper using existing resident safety/file transactions. No commit/push or
physical/serial/HIL activation. Laptop training directories were untouched.

Corrected VA key-int-max and explicit no-B/CBR contract; isolated upstream VA
1.24.4 PLI tests passed (13.06/12.15 ms IDR, SPS/PPS, 7 I/173 P/0 B). Native
Mesa/identity canary and platform contracts passed. Candidate 2 achieved sealed
laptop Standby activation but failed its first live SIM start: 50 rendered
frames, two encoded markers, 2153 ms first-input-to-RTP, zero Jetson SIM packets
within readiness. Rolled back to desktop r166. Private reproduction after 12 s
idle takes 2.12–2.13 s with both upstream VA 1.24.4 and 1.24.13; exact driver or
allocation cause remains unproven. No later acceptance gates were claimed.

Runner ordering/full-tree-hash budget issues were corrected and recorded; a
test SSH-forward bind collision required a scoped desktop renderer restart.
Fresh desktop renderer RPC, Single SIM and return-video progression then passed
and Standby was restored. Added a prepared rollback RPC liveness gate to reject
hung-but-live renderer PIDs; 8 local tests pass, 7 selection/cache tests had
passed on all four hosts. Final monitor audits all clear; desktop/laptop/
Jetson/Pi active software counts 6/0/6/2, sources r166 on restored hosts,
NRestarts 0, fake-only physical-named owners, serial/real permission absent.

Full report and preserved evidence:
`deployments/handoff/codex-two-pc-hosts-report.md` and
`deployments/handoff/two-pc-hosts-20261117/`. Laptop is unqualified; remaining
nine-window/ROI/follow/cycle/soak/black-frame gates await a startup fix.

### 2026-11-17  two-PC laptop resume, Standby encoder warmth (qualification pending)

User requested options in order after correlating 12-second idle with dGPU runtime
suspend. Added 2 Hz private render/encode while resident renderer is parked and a
startup encoder acknowledgement before RPC readiness. Encoded frame-zero warmups
are dropped before capture/resync/RTP; live source IDs/tags remain untouched.
A serialized downstream force-key-unit event requests IDR on the first live raw
frame after warming. No driver power settings or system packages changed.

Isolated laptop test: three 15-second Standby intervals, first live headers
13.29/12.45/13.51 ms; all 360 encoded live frames retained, no missing identity,
no Standby RTP, first AUs SPS/PPS/IDR, dGPU active. Initial test found absent
GstVideo GI; replaced that dependency with the equivalent typed GstForceKeyUnit
event and repeated successfully. 87 affected desktop tests passed. Evidence:
deployments/handoff/two-pc-hosts-20261117/resume/. Candidate3 staging/installed
qualification follows; this entry does not claim acceptance.

Candidate3 staging was retained without activation. Its checks found the existing
renderer canary first-sample fixture issue (same four 1/15 phase warmups reported
previously) and a real SnapshotSource stat-cache collision on Jetson. The canary
now permits only frame_index=0 unpublished warmup. Integrity reuse now excludes
files/directories modified within two seconds, covering coarse ctime ticks;
the regression deterministically holds stat identities fixed while editing.
Candidate4 contains these contained corrections plus the warmup fix.

Candidate4 activated successfully; all nine SIM age windows completed with
healthy owners/identity, but aggregate controller age failed: median147.275 ms,
p95 200.959 ms, >175 ms16.362% (limits140 ms/15%). Mapped subscriber median125.232
ms. Source decode3439 fps vs desktop5556. This is a real age failure, so the
exact four-host rollback restored desktop r166; no ROI/endurance acceptance
was claimed. The next brief option, iGPU VA factory varenderD129h264enc, is being
tested privately. Mesa EGL still names Phoenix even with DRI_PRIME=1; do not
claim a dGPU renderer from that environment setting alone.

iGPU private native contract passed: 180 frames,7I/173P/0B, keyframes at
0/30/47/77/103/133/163, UDP PLI responses10.79/9.62 ms. After12 seconds idle,
first RTP14.09/16.35 ms (capture on/off). The deterministic180-frame quality
fixture produced identical aggregate PSNR and byte counts to dGPU
(11.279059 dB,3214641 bytes; this random-noise fixture is a device-comparison
contract, not a claim of real visual quality). Candidate5 seals the named
varenderD129h264enc choice in host-context.json; NVENC -> VA -> x264 order remains.

Candidate5 iGPU installed nine-window age failed: controller median145.245 ms,
p95 201.598 ms, >175 share17.266%. Exact rollback restored desktop r166.
Claude consulted through a tools-disabled advice-only CLI call as requested;
advised power/control=on cannot help an already runtime-active GPU. No sudo
power/DPM/udev change made. Recommended explicit EGL RX7700S placement.

Installed glcontext confirms device_index and EGL enumeration. Actual order:
renderD129,renderD128,software. Added a sealed render-node selector using
eglQueryDevicesEXT and EGL_DRM_RENDER_NODE_FILE_EXT; finds index at startup,
rejects missing/ambiguous nodes, and never falls back to another EGL device
when selected. Native private RX7700S render+VA encode: Swarm59.94fps,
render p50 3.34ms; Fast59.90fps, render p50 5.32ms. Prior DRI_PRIME alone
was ineffective. Two deterministic reordered/missing-node unit tests passed.
Candidate6 will place both renderer and encoder on RX7700S, with2Hz Standby
warmup; qualified age/endurance remains pending.


## 2026-11-17 external panel interference during candidate6 qualification

At 17:17:11, 17:17:14, 17:17:15 and 17:17:15.6 local time, a person
toggled physical GPIO12 FIRE CTRL. The user explicitly classifies its effects
as bench interference, not a release fault; no rollback for this event. The
detached soak runner remains alive and progressing, with unchanged service
owners and no recorded failure. Retain the whole interval and inspect completed
controller/video evidence before deciding whether an affected check needs a
targeted rerun. Earlier age, ROI and 30-cycle results remain valid.

The 16:40 brief amendment forbids starting any AI CLI to consult Claude. The
earlier advice-only invocation completed at 16:36:49, before that amendment.
No further AI invocation is permitted; any future question goes in handoff
files. No GPU power, udev, DPM or package change was made.


## 2026-11-17 induced-loss harness correction
The default nft iptables backend had no INPUT chain, so rule insertion failed before any packet drop. Owners stayed unchanged and Standby restored. Preserve loss-attempt1-nft; rerun only loss recovery using the installed iptables-legacy backend. No product change or rollback.

Loss harness retry2 completed three packet drops but the 14s passive capture filled its fixed64MiB limit at11.29s, with zero kernel drops. Capture-bound failure, no product fault; shorten to10s and rerun only this gate. Retain loss-attempt2-capture-cap and its remote capture.



## 2026-11-17 ? Offline T1?T4, intended laptop demo host

Authorized handoff: deployments/handoff/codex-tonight-20261117.md. Isolated
branch codex/tonight-20261117 at r167 8b6332c5 imports the entire uncommitted
r166/candidate6 two-PC-host patch and five new files. Only journal append
conflicted; preserved both histories. Original worktrees/releases unchanged.
The intended demo PC is tankman@192.168.0.4. Added a persistent sealed profile
review renderer, PCI fail-closed guard and docs/laptop_demo.md cold-start
checklist. No host application or new four-host acceptance is claimed.

Offline tests: initial affected contracts 371 passed/12 native-only skipped;
CPU SIM/writer/queue/tool affected set 63 passed; added PCI/warm-fence/tool set
13 passed; fully mocked Pi collector fixture passed after correcting its
expected command count 18 -> 17 (harness only; only that fixture rerun).
Sets overlap. No GPU owner, device contact, mode/service/install/reboot action,
AI CLI or push. Final PC read-only audit: same six r167 manifest PIDs, NRestarts=0.

Local installed-loss return capture: both mirrors decode 245/245 complete
frames with zero black/zero/corrupt frames and packet/AU errors. Saved three
uplink-loss trials PLI->IDR 6.750/15.874/14.886 ms, existing gate passed offline.
However all 91 mixed/soak/repeat return capture files are absent on PC and in
the hash-verified laptop archive; missing inventory retained. Full retained-
return gate remains open; no Jetson copy attempted under offline restriction.

CPU counterfactual scoring uses exact joins for 1080 r165 and 120 r167 samples,
and complete saved Swarm/Fast CUDA/PVA histories. N=3 plus young/low-confidence
coast cap=3 removes 11/1/2/1 extra boxes on r165/r167/Swarm CUDA/PVA, zero true
coverage loss and zero saved selection loss. Higher probation is only an
output-delay proxy and loses many true boxes; retain probationAge=2. No tracker
settings or publication policy were enabled. Selection and sparse-history
limits, all options and per-input hashes are in the report and t3-scores.

Standalone tools/pi_boot_diagnosis.py collects and summarizes previous/current
boot journals and system/user/kernel/network/IDCS evidence only after explicit
future collect invocation. Default read-only unprivileged, bounded commands,
raw evidence and missing-permission/retention warnings. Fixture-tested only;
Pi was not contacted. Copy staged in the handoff directory.

Full report: deployments/handoff/codex-tonight-20261117-report.md. Evidence:
deployments/handoff/tonight-20261117/. Pending Claude coordination: laptop sudo
for later cold-start prerequisites, missing retained capture export, fresh
four-host capture/qualification, recorder smoke and existing cold-start faults.

## 2026-11-17 T5 offline coasting candidate

On r167 + b44913ee, added bounded d_N3_cap3 publication gate; probation 2,
ROI bypass, source reset, no truth input. 64 affected tests passed; scorer
reproduced saved predictions and full CUDA/PVA replay state parity. See
docs/coasting_candidate_20261117.md and deployments/handoff/tonight2-20261117.
Initial test command used a nonexistent scorer test path (no tests ran); fixed
the invocation. An inclusive-cap change exposed a legacy boundary assertion;
scoped it to candidate callers and passed affected tests. No deployment or hardware.

## 2026-11-17 T6 MKS stall code, offline only

Added strict unsigned 3E read to first-contact diagnostics; no 3D or write in
that allowlist. Resident HIL polls all stall flags, revokes/controls stop on
stall or absent/stale evidence, and latches FAULT without self-rearm. Envelope
remains primary; runtime never clears stalls or enables limp-release protection.
Added injected-channel, per-step-approved bounded F4 end-stop calibration:
volatile reduced current, F3-disable stop, paired pitch, two endpoints/backoff,
inner-envelope proposal, hard limits, failure latch and no firmware homing.
SOP documents supported load and 88/9D per-axis decision; no bench authority.

Affected scope: 222 unique offline checks passed across retained runs (overlap
not added). Main run had 213 passes and one old finite-read fixture failure;
updated its fourth-read expectation and reran only that failed check plus eight
new partial-pitch/codec cases (9 passes). Final calibration-source tightening
retested its affected 33 tests (all pass); runtime stall tests: 18 pass. Earlier
calibration iteration found a real full-window receive deadline bug, fixed to
bounded exact response plus trailing-byte check. Three fault-fixture assertions
were corrected to the first actual safety failure, with affected reruns.
No hardware, real serial, HIL/mode/service action, deployment, network device
contact, reboot, AI CLI or push. See docs/mks_stall_calibration.md and external
deployments/handoff/tonight2-20261117 evidence. Hardware stop/load/flag behaviour
and wire timing remain unqualified; Pi/laptop unavailable; source-only candidate.

Final T5 integration scope: 224 additional offline selection/accepted-OSD,
resident/seamless ROI and pipeline-split tests passed (10.35 s), in addition to
64 earlier publication/metadata/ingest tests. One existing GLib deprecation
warning; no GPU pipeline or service launched. Source bundle/report prepared
under deployments/handoff/tonight2-20261117. Sealed resident_cutover requires
all explicit hosts and connects all hosts; partial staging is not supported,
so no stage/validate/activate action was invoked with Pi/laptop absent.


## 2026-11-18 ? Pi new-card recovery preparation (incomplete; root handoff)

Restored Pi user config/SSH identity and Python 3.13.5 root-project venv; staged
the exact clean r167 Git worktree. Added explicit Pi participant-rebuild planning
for an empty installed inventory, retaining whole-cohort barriers. 42 focused
planner/migration/cutover tests pass; Pi has 250 passing tests after dependency
repair and failed-check-only reruns. GStreamer 1.26.2 hardware H264 decode, raw
RTP, timestamped splitmux/readback (30 frames), and a bounded Wayland sink canary
passed. Original missing-fixture/no-PTS attempts are retained as harness failures.
The sealed r167 rebuild plan passes unprivileged preflight on all three nodes.
Activation is not run: its Jetson root endpoint is prohibited for Codex by the
current handoff. Exact Claude request/command and all remaining ordered work are
in ../deployments/handoff/codex-pi-laptop-20261118-report.md (project-level path).
No installed Pi display/panel/return qualification, candidate installation, gates,
reboot or promotion. No physical authority, sudo, AI CLI, commit or push. Four
host monitor audits pass; inhibited Standby remains unchanged.


### 2026-11-18 ? authorized sealed Pi restore and laptop candidate (in progress)
User/Claude clarified Jetson sudo -n authorization. Exact r167 restored via r167-pi-rebuild-20261118-v2-sealed; Pi250 tests, installed changing nonblack video, fresh fail-closed panel pass. First source-reuse plan refused before mutation; separate exact clean worktrees preserve lifecycle guard.
Candidate4 whole-host acceptance passes; laptop active, desktop inactive. Trusted Start/Stop/Status Desktop/menu apps pass installed status, full Stop, Start with dGPU/isolated VA/clock/video/Standby checks. Laptop no linger/boot links. Tooling fix uses monotonic elapsed settling when Jetson RTC precedes file timestamps; app Stop explicitly stops all six PC units. Candidate2 health budget caused automatic whole-cohort restore; candidate3 contained Stop issue hotfixed. Source/evidence retained; no commit/push.
91 old laptop captures pass packet+CPU decode+all-frame black gate; six saved coasting sets zero truth loss. Live age/ROI/endurance/soak in progress; harness-only launch failures corrected and preserved. Jetson reboot +15 return loss trials do not reproduce old stall; no claimed stall fix or promotion. Full report deployments/handoff/codex-pi-laptop-20261118-report.md. SIM only.

### Clock-policy interference found at 15:00; request for Claude
The first age transition did not produce SIM frames. A bounded read-only pose/RPC diagnostic proves 1,583 current-token poses reach both Jetson and laptop, but the laptop rejects them as 'pose clock mapping unavailable'. The bridge clock watchdog has latched clock_drift_policy_violated (over 21,000 repeated outcomes); the actual 1500 ppm policy is unchanged and must remain fail-closed. Chrony was installed/restarted externally on the laptop at 14:51:26/14:52:03 and Jetson at 14:52:46/14:52:51, after candidate4 owners started at 14:49?14:50. Both configs omit maxslewrate. Chrony 4.5 defaults to 83333.333 ppm, incompatible with the documented slew-limited 1500 ppm relative bound (https://chrony-project.org/doc/4.5/chrony.conf.html). This is a strong causal hypothesis, not a measured slew trace. Raw four-timestamp exchanges still work, so the app previously reported ready despite the production poller's fault; I am correcting that readiness omission, without resetting or relaxing the watchdog.
Claude: please configure a justified chrony slew limit on both laptop and Jetson (suggest maxslewrate 500, retaining margin within the existing 1500 ppm total policy), check startup time sync before resident owners, and record root changes. Laptop requires your password. Do not silently raise the runtime drift budget. Pi timezone remains your small nonblocking item. Evidence: pose-diagnostic-{jetson,laptop}.json, pose-diagnostic-result.json, chrony-config-{idcs,tankman}.log. No live gate has passed on candidate4; return video/owners remain healthy and cleanup confirmed inhibited Standby. I will use a fresh sealed contained candidate to start new pollers after synchronization settles and rerun the failed gate.

### Candidate5 readiness retry and candidate6
Candidate5 was accepted at all sealed barriers (5ad3304131196a56521abc2716dc8bd452953f4b29f32a8cdc9c82dd30d1f5f2). Production bridge clock readiness now verifies under the existing policy. Its Status and Stop passed; Start encountered a contained app bug: it retained an initial display report before the first frame (empty samples), then indexed that empty baseline on every retry. The actual laptop decoded at 30 fps throughout and Jetson return counts advanced; this was NOT a sender stall. Captured candidate5-return-fault.json and candidate5-ui-fault.log establish that distinction. Candidate6 only waits for a nonempty decoded cadence before taking its readiness baseline; added a regression test. No rollback for this healthy-owner readiness bug; no gates started on candidate5.


### User demo deadline acknowledged 15:11
All device activity ends by 16:10; no device activity 16:10-17:30. Current candidate6 age runner continues; downstream harness is limited to Single/Fast SIM ROI and one 30-second Fast follow, then intentionally exits 75 to block endurance work. This planned harness stop is not a product fault. Soak, 30 cycles/45 starts, installed loss/recorder, Camera ROI, startup-order source changes and reboot/cold verification are deferred until after the demo. Candidate may be left installed for demo only if age+ROI pass; otherwise sealed r167 desktop rollback and live video verification. Full promotion remains withheld. Claude has completed maxslewrate 500, boot-only stepping, bounded chrony-wait and Pi Asia/Taipei timezone; candidate6 starts after these changes.


### Demo final audit: Claude laptop-root metadata question (15:20)
Actual trusted Desktop IDCS Start succeeded. The read-only verifier stopped on four existing laptop package crash reports, timestamped 14:07 before candidate6 activation: /var/crash/linux-headers-generic.0.crash, amdgpu-dkms.0.crash, linux-headers-6.8.0-149-generic.0.crash and linux-generic.0.crash. These match the kernel/DKMS installation failure noted by Claude in the brief; all four have preserved exact stat identities in demo-final/before.json. No current-boot systemd-coredump entries on any host. The tankman user cannot read these root-owned report bodies. Claude: please confirm their ProblemType/Package/ErrorMessage metadata using laptop root; no new root change requested and do not reboot the laptop. For today only these exact preexisting file identities will be treated as a named package-failure baseline, never as absence of crash files. New or changed crash reports still fail the audit. First finalizer attempt and its error remain preserved; resume the failed audit plus remaining video/owner checks without repeating Desktop Start.

Final panel harness correction: the current Pi reports remote_panel.connected/in_control=true after the normal PC Panel Take action used by the age gate. Its logical inputs are therefore the software panel values, not lamp-shared physical GPIO samples. The old cold verifier incorrectly applied the local lamp-off-invalid assertion to this remote-input mode. Check corrected to require a connected remote source in remote mode, retaining the original lamp-shared fail-closed assertion for physical mode. No product change; reuse preserved before/after evidence and rerun only the failed panel check plus remaining screenshots/owner checks. Physical GPIO/I2C validity was separately established during the Pi restore, before software takeover. Both finalizer attempts remain preserved.


### Revised standalone cold test 15:27
The 15:23 inbox revision superseded the laptop-active scenario after its first reboot was issued at 15:23:57. Both new boots returned; the first verifier was deliberately stopped before software smoke. Its short 8-second early display check reported no report progression, but the desktop Status action subsequently passed live video; the report cadence is 10 seconds, so no sender-stall claim is made. Actual first-boot startup timestamps show IDCS owners started before time-sync.target; chrony clients selected Internet fallback sources (Jetson 157.20.68.84, Pi 103.186.118.222), not the preferred laptop. This confirms the startup-order gap remains unresolved and is not a cold-pass claim.
Revised setup: first concurrent IDCS Stop met a still-running Status action lock and safely refused; no services changed. Status completed OK; only that failed Stop was rerun, then succeeded with all six laptop PC-role services inactive. Exact error dialog from that attempt was closed. Laptop chrony was verified inactive; no laptop root command was used. Revised standalone runner launched 15:27:49, with Jetson/Pi second reboot before 15:45, normal owners only, no new fix.
Claude root question: clients have Internet fallback NTP sources, so stopping the laptop server alone may not exercise the requested 90-second no-time-source timeout. Please state whether forced isolation of those fallback sources is intended; that would require your Pi root action. Current test will preserve selected-source and chrony-wait duration/result evidence and will never label an unexercised timeout as passed. The bounded wait must not leave the standalone runtime unhealthy. A fresh inbox check and chrony-active verification gate the later laptop join.


### Standalone reboot observations 15:31
Revised reboots issued at 15:27:53; new Jetson boot 5928a1a2-5e32-48d5-b5e7-b10b7f419a1d and Pi a78740cd-801f-4d7a-92f5-e4e45013ead2. Laptop services/server off. Ordinary Jetson/Pi owners returned with zero restarts, camera and native return/Pi decoded counts advance, Pi auto-login/panel fresh. Jetson chrony-wait timed out after 90.005 s (90 s configured), without blocking runtime; Pi wait succeeded after 11.200 s via Internet NTP, so the Pi no-source timeout was not exercised. Both selected Internet fallback sources while laptop source was unreachable.
System audit stopped on an additional nvpmodel.service failure. Current boot log says Golden image context is already created; reboot required for changing power mode 0; service noninteractive input fails, exit234. Read-only nvpmodel -q confirms current MAXN_SUPER mode0. No runtime restart, serial or power-setting change was made. Claude: please review/fix this boot ordering/power service after the demo; it remains a named failed system service, not a full clean cold-pass claim. Preserve evidence cold-standalone/jetson-system-audit.json. Continue only the failed audit with this exact observed exception and the remaining standalone display/laptop-join checks; no product fix today.
Claude separately reported perception SIGSEGV on shutdown at 15:23:59. Header confirms candidate6 jetson.deepstream.runtime Signal11, 61,944,158 bytes. Full original remains on Jetson and an exact copy is preserved at pi-laptop-20261118/jetson-perception-shutdown-20261118-152359.crash with SHA in jetson-shutdown-preserved.json. Per explicit inbox instruction, defer crash analysis until after demo; never claim it fixed.

Standalone display/regular-owner checks completed at 15:32:25, with named system-audit exceptions retained above. No post-reboot video stall occurred; this observation does not establish a source fix for the earlier stall. Fresh inbox reviewed and laptop join released only after actual chrony-active verification. Claude asked in progress to restart laptop chrony at 15:32. The nvpmodel log establishes an existing golden-image-context/power-mode failure; no claim is made that IDCS caused it.

Laptop chrony restarted by Claude at 15:33; active verified before desktop Start. Start actually completed successfully at 15:33:30 (fresh receipt 1794987210411660928). The launcher harness used capture_output pipes, which a launched app can inherit, and its 10-second communicate wait timed out while readiness continued normally. This is a harness timeout, not a failed app or video stall. Preserve original exception; use the actual successful receipt and resume only remaining SIM/Camera/final Standby checks, without relaunch/restart.


## 2026-11-18 Pi/laptop candidate6 demo final

All-four-host sealed activation accepted; plan SHA256 847c97882730b4b90acedb8fa5a015fb0db606ce0170046b56e11f5fd900887b. Laptop 6 / desktop 0 / Jetson 6 / Pi 2 active services, zero restarts. Nine age windows pass (controller p50 128.395 ms, p95 152.566 ms, >175 ms share 1.0296%). Single/Fast ROI and 30-second Fast follow pass, with no ROI loss, nonmonotonic timestamps or >150 ms gaps; truth initial seed only, then scoring. All 91 retained captures pass decode and every-frame black gate. Saved-output coasting comparison reduces extra boxes without lost truth coverage.

Revised laptop-off reboots issued15:27:53; standalone camera, Pi display/autologin/panel and native return pass. Jetson wait timed out90.005 s; Pi synchronized through Internet after11.200 s, so its no-source path remains untested. Claude restarted laptop chrony; actual Desktop Start returned OK15:33:30. SIM/Camera/Standby and final read-only video/clock/pixels/owner/monitor checks passed. Final15:46:39 proof shows unchanged owners, zero restarts and crash delta, safe inhibited Standby, production clock mapping verified, another9001/9009 laptop/Pi displayed frames, laptop NTP selected on both clients. Jetson residual wall correction126.911 ms and falling under bounded slew; Pi50.530 us. No Codex runners/timers or IDCS error dialogs. No more device work before demo; no activity16:10-17:30.

Named unresolved exceptions: perception teardown SIGSEGV15:23:59 (full61,944,158-byte crash preserved, SHA256 ca61a15a195478904dc2e5a2d5a1bb7ffa853b0a7491628945c715c0b8ec015c), explicitly deferred by user until after demo; Jetson nvpmodel exit234 needs Claude root review; expected chrony-wait failure retained; four preexisting laptop package crash reports exact-stat baselined, root metadata request for Claude. Startup owners-before-time-sync remains unfixed. Old r167 stall unreproduced and no source fix claimed.

Full promotion withheld. Deadline defers endurance, soak, installed loss/recorder, Camera ROI, new live every-frame review. XWD harness corrected via installed FFmpeg; only failed pixels plus remaining read-only checks rerun. GIO pipe timeout was harness-only; actual successful Start receipt reused without relaunch. One descriptive helper label said r167 despite exact candidate6 assertions; label corrected without any service/product change. Source uncommitted; no physical/serial/HIL or real permission. All root requests for Claude in canonical deployments/handoff/codex-pi-laptop-20261118-report.md. Evidence pi-laptop-20261118/cold-standalone/ and qualification-candidate6/.

### 2026-11-18 — standalone Camera and Standby with the PC offline

Combined the sealed candidate6 source with the held GStreamer teardown change.
PC-dependent services publish optional availability outside SIM. The console
greys out SIM while the renderer is offline or joining. The fault monitor
continues to surface applied SIM loss and genuine local faults. Camera and
Standby retain the local recorder, return stream and panel without a PC peer.
The software-only sealed cutover preserves the candidate6 laptop selection
and defers the absent laptop. The handoff report records test and install
evidence in deployments/handoff/codex-pc-absent-20261118-report.md.

Candidate7 reached Jetson readiness but its shared config receipt aged out
while the PC was absent. The sealed runner restored candidate6. Candidate8
requires fresh local config consumers and verifies the durable shared marker
against the current Jetson owner and applied projection. Its standalone
receipt explicitly defers live PC reconciliation. Full-cohort checks retain
the fresh shared-marker requirement.

Candidate8 verified the new marker owner, then refused the intentionally empty
shared bootstrap marker created by the sealed cutover. The runner again
restored candidate6. Candidate9 accepts that exact empty bootstrap shape,
with verified default shared projection and no unresolved transaction,
only for the explicitly deferred laptop plan.

Candidate9 installed on the three available hosts and stopped raising PC faults.
The Pi still raised a cached Camera loss after the planned, parked release
change. Candidate10 treats that exact managed restart as history once fresh
Standby is proved. It also records explicit healthy Standby so a previously
closed Camera or SIM session cannot appear lost. Unexpected restarts of
active modes still raise and retain their fault.
