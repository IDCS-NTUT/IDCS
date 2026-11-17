# Current week baseline update ? 2026-11-17

Installed and accepted software baseline: **resident-20261026-163-sealed**,
source **3ac0aa697002a7f952e71849229c3103e6355c41**. Native timing plus Pi splitmux
recorder gates passed; see week-3 experiment 02a acceptance. Direct sealed
rollback r162; protected r150 recovery and accepted r157 return baseline retained.
SIM/software qualification only; HIL/physical permission remains absent.
The historical entries below retain their original release scope.

# Managed deployment

This document replaces source-path claims in historical handovers. A release
being present, a Git tag being fetched, and a process actually using it are
different states. Repository synchronization is separate from deployment.

## Current checkpoint (2026-11-17, r162 native timing accepted)

PC, Jetson and Pi run immutable `resident-20261026-162`, commit
`11e4ac40ff3faf51adb7c27e618ba8d848d1da7f`, through the sealed
`resident-20261026-162-sealed` plan. Native timing and the SDK startup/codec
flag correction passed fingerprints, nine affected stalls, packet/pixel and
short age/ROI gates at 00:59:59 +0800. Safe Standby, same 14 actual owners,
NRestarts=0, no physical/HIL authority. Evidence: external
`deployments/handoff/week-3-20261116/01e-sdk-public-type/acceptance.json`.
The previous accepted r157 return-video baseline and protected r150 rollback
remain retained. r160 is the direct sealed trial rollback, not an accepted
SDK timing baseline. The Pi recorder experiment is offline until its own
sealed install and gates; source presence is not deployment.

## Previous checkpoint (2026-11-16, r157 software baseline accepted)

PC, Jetson and Pi currently run immutable `resident-20261026-157`, commit
`2336da9a7cedd006ed34eefe600f280cf4f7b9dc`, through the sealed three-host
`resident-20261026-157-retry-sealed` plan. All affected phase-2 checks passed; r157 is the accepted software baseline.
Direct rollback is `resident-20261026-150-recovery1` (`a2e60d1b`), with r139 an
additional retained fallback.

r156 (`f152c723659094df1a71df7c49e17f6e08c74b64`) is rejected. Retained packets
confirm black return pixels, and 112 exact-PTS surface pairs localize textured
input becoming zero-valued output in its shared GPU source normalizer. Its
encoder freshness checks passed, while Pi presentation separately froze.
Two sealed rollbacks restored r150; the last audit at 23:11:09 CST verified
all 14 actual owners, NRestarts=0 and physical authority inactive.

r157 gives each warm source its own GPU forced-copy normalizer and uses
built-in CPU color conversion on Pi, retaining hardware H.264 decoding.
Its focused six-cycle pixel regression passed with 458 decoder samples and
457 samples on each side of the SIM normalizer, all containing image data.
These read-only surface probes perturb timing and do not qualify age.
All probes closed cleanly. The 22-window stall matrix, 66-stream packet/CPU/pixel review, and short
age/ROI smoke passed. Final audit at 23:42:43 CST verified all 14 actual owners,
NRestarts=0 and safe Standby. Earlier r155 passes retain their exercised scope.
A baseline ring-file collision was a harness failure before any holds; the
same installed source passed the retry with unique run IDs.

Reports and receipts: external `deployments/handoff/codex-week-1-report.md`,
`codex-week-2-report.md`, `week-2-20261116/blackdiag-r156/`,
`r157-black-retry/`, and `stalls-r157-retry/`. Query actual owners and host
manifests for later state. Serial/real-bus/HIL authority remains absent.

## Historical installed state (2026-10-24, resident-20261024-38)

Commit `8ade8ed` / tag `resident-20261024-38` is installed on PC, Jetson and Pi
through the sealed resident cutover (`deployments/managed/resident-20261024-38/`):
13 software roles, serial inactive behind its guard, no real permission. Two
30-minute endurance runs passed 72/72 bounded Camera/SIM, YOLO/ROI check cycles
with unchanged owners and flat memory. Return video: steady phases within
28 fps / 100 ms; one <=~150 ms gap is accepted right after a source or
processing commit. Rollback target remains deploy-111 (sealed cohort rollback).
Hardware/HIL qualification (plan P7) is not done.

## Current software checkpoint (2026-10-23, restored deploy-111)

Candidate28/`f4b57a2` passed cold SIM switching and all eight source/processing
phases, but FAILED mixed-source70s delivery: PC29.99fps/max211ms,
Pi28.84fps/max212ms. PTS were strict on both. Earlier candidate24 Camera-only
delivery passed both receivers at30fps, max58ms PC/65ms Pi.
Scoped rollback28 completed on all
hosts. The PC decoder change reduced measured median decode delay from33ms to
4ms; it did not fix upstream delivery gaps.
Manifests deliberately say `restored-unverified`; serial/real permission remain
inactive. This is not full video/consolidation acceptance. Receiver packet-task
isolation and native PTS selection are retained, but residual latency drops
remain. The three-frame packet-task burst bound fixes the controlled168-drop
replay, not every installed drop. Cold actual-OpenGL component tracing finds
initial fragmented-IDR loss and a~1s wait for a later IDR with codec headers;
small CPU fixtures do not reproduce it. Sender fragment-tail inspection fixes
the measured cold case (two fresh component starts and installed cold switch),
but return keyframe transmission remains stretched. Native CPU reproduction
finds the final identity element splitting9 batch callbacks into1439 individual
callbacks. Candidate27's queue alone was insufficient: the sender's redundant
RTP capsfilter also flattens lists before rtpbin. Candidate28 removes it while
retaining receiver PLI capability; native exact-packet and incoming RTCP PLI
recovery tests pass on all three hosts. Installed28 has zero PC receiver drops,
but Pi still drops18 packets internally and SIM input has204ms gaps. Clock
mapping qualification gaps of278/307ms coincide with the largest input pauses.
Candidate29 reuses clock sockets/fixed-phase polling, requests software-pose
clock samples every20ms, and removes idle Pi identity probes outside ROI leases.
Its installed qualification is pending; all timing/acceptance limits remain.
Readiness deadlines and jitter policies are unchanged. Query
manifests/actual owners during maintenance. Evidence and limitations are in the
2026-10-23 journal entries; all rejected candidates remain preserved.

### Earlier restoration after candidate16 (2026-10-22)

Resident candidates15/16 failed installed return-video qualification. Candidate16
was rolled back through its sealed three-host plan; all-host previous-source
verification/publication completed. The restored manifests are deliberately
`restored-unverified`, with fresh owner identities: this is not a renewed claim
of video, panel or physical acceptance. Query actual owners during further
maintenance. No physical role was started. Current evidence:
`managed/resident-20261022-16/post-video-refusal-rollback.log` and host receipts.

### Candidate15 installed checkpoint (superseded by rollback)

Commit `11eedc6` was installed from
`~/Desktop/project/IDCS-releases/resident-20261022-15` on all3 hosts.
Manifests `deployments/managed/{pc,jetson,pi}-current.json` qualify immutable
source, actual owners, Standby/config and bounded health. Subsequent installed
eight-phase Camera/SIM, Single/Swarm, YOLO/ROI smoke passed. The subsequent full
source15 audit confirmed all12 identities unchanged, NRestarts0/no drop-ins.
Jetson6/PC5/Pi2 service fragments are installed with one software runtime target
per host. Serial is inactive and real permission absent.

Ordinary source/scene/tracking changes now use resident transactions, not
systemctl. Source15's latest-only observation subscriber sees SIM54-57Hz versus
Camera60Hz; these are subscriber receipt rates, not native inference counters.
The 70s raw decoded-return gate FAILS: PC28.77fps/max256ms, Pi27.84fps/max462ms.
PTS are ordered and neither decoder rebuilt during that window; SIM has gaps
throughout steady operation, not just source changes. Sustained performance and
endurance are unqualified. Candidate16/54f2969's single-rate-policy experiment
also failed: PC28.34fps/max267ms, Pi27.14fps/max705ms. It is NOT a demonstrated
fix and its policy change is reverted in the next diagnostic candidate.
Do not call this full software or physical acceptance. Current maintenance may
temporarily restore deploy-111: query manifests/actual PIDs rather than treating
this dated checkpoint as live state. Evidence `managed/resident-20261022-15/`,
Jetson `deployments/resident-installed-video-20261022-06/result.json`, and PC/Pi
`deployments/resident-return-samples-20261022-01-{pc,pi}/result.json`.

`scripts/deploy.sh` below manages the LEGACY inventory and deliberately refuses
26-to13 retirement. Resident maintenance uses `tools.resident_cutover` with an
exact sealed three-host plan and explicit maintenance approval. Never apply
legacy mode commands or ad-hoc service overrides to the resident cohort.

## Retained rollback baseline (2026-10-21, deploy-111)

User-approved code commit `d0e9502` / tag `deploy-111` was installed on PC,
Jetson and Pi from `~/Desktop/project/IDCS-releases/deploy-111`.
The release adds a fixed
video path, asynchronous VPI worker, reusable CUDA/NVMM image pool, expanded
sideband receiver limit and explicit Pi tracking-mode menu. Single SIM consumes
Jetson visual V2 directly instead of the existing truth/ROI relay. No YAML or
physical-controller settings change. The main VPI library is unchanged; the
surface helper adds pool copy/CUDA-view functions and must be deployed together.

Managed validation: PC592 passed/6 optional skips (8 subtests), Jetson623 passed,
Pi88 unittest cases passed. Activation Pi -> PC -> Jetson, followed by managed
verification and reference audit on every host. No YAML differences, unmanaged
overrides or automatic service restarts. Asset validation found only CRLF/LF
differences between the Windows trial archive and Git native sources; an
independent normalized diff matched, and recorded binary digests were retained.

Deployed Pi menu acceptance used private simulated panel inputs through the real
joystick/menu/receiver paths, never physical GPIO or motion endpoints. Three
YOLO -> ROI -> YOLO cycles retained one camera session and unchanged Jetson
processes. Return YOLO29.976fps / ROI29.974fps; maximum decoded gap57.95ms;
no receiver rebuilds, zero lost/late RTP packets, one jitter-buffer latency drop.
This test exercises idle ROI mode, not a new textured-camera acquisition claim.
Earlier native and moving software-control acceptance remains scoped as recorded
in the journal (including nonzero worker latency and the dark-camera refusal).

Ordinary Camera -> Simulator/Single -> Camera acceptance also passed. Pi display
PID127141/NRestarts0 survived; source changes rebuilt only its receiver twice.
SIM YOLO/ROI returned30.30fps and retained perception PID231935/session;
Camera restored29.68fps. Processing-mode changes did not rebuild the receiver
or restart services. Current source is Camera/YOLO, shadow controller only.

Authoritative manifests: `deployments/managed/{pc,jetson,pi}-current.json`;
release receipts: `deployments/managed/deploy-111/<role>/`. Live reports/scripts:
`deployments/seamless-roi-fix-20261021/deploy111-{menu,source}-acceptance/`
and the adjacent `deploy111-*` logs. All paths are under `~/Desktop/project`.
All previous releases/trials/evidence remain available for rollback. Physical
motor/HIL services stayed inactive. No GitHub push or hardware acceptance.

## Earlier deployment (2026-10-21, deploy-110)

Code commit `a79a9b9` / tag `deploy-110` is installed on PC, Jetson and Pi from
`~/Desktop/project/IDCS-releases/deploy-110`. It removes restart-based ROI source
choices from the operator menu and adds receiver-only Pi video recovery while
keeping the screen/menu/status process alive. Models/native sources and
version-controlled configuration did not change; reused native libraries have
matching SHA256 hashes. The redundant Jetson live `deepstream.seamless_roi: true`
override was archived and removed through the config agent; the release default
remains true. Every plan reports zero configuration differences.

Managed validation: PC402 passed/6 skipped, Jetson431 passed, Pi86 unittest
cases passed. Activation was Pi -> PC -> Jetson, with unit backups and initial
verification on each host. Repeat post-acceptance verification and reference
audit passed on all hosts. All unit/process sources reference deploy-110, with
no automatic service restarts or unmanaged source overrides.

Live Camera -> Simulator/Single -> Camera acceptance kept Pi display PID122322
and NRestarts0. Receiver rebuild count advanced1 ->2 ->3, recovering the actual
not-linked sender-change faults without restarting the application. Return
video was28.5fps in SIM and30.1fps after returning to Camera. Three subsequent
three-second camera ROI locks/releases all passed with camera PID168302,
tracker session and RTP SSRC unchanged; no additional Pi receiver rebuilds.
The current source is normal Camera. Motor/HIL services remain inactive.

Host manifests and exact logs are authoritative. Rollout and live evidence:
`~/Desktop/project/deployments/managed/deploy-110/<role>/` and
`~/Desktop/project/deployments/seamless-roi-fix-20261021/deploy110-live-acceptance/`.
Old sources, trials, native/model stores and rollback evidence were retained.
This qualifies software rollout/recovery/ROI switching, not physical panel,
motor, detector-quality, endurance or photon/transit timing.

## Earlier deployment (2026-10-21, deploy-109)

PC and Jetson were already running `5c18912` / deploy-109 while Pi still ran
deploy-107. Pi deploy-109 had been staged and validated but never activated.
The follow-up activated Pi deploy-109 after refreshing the stale owner inventory
and validating again (83 tests). The exact reviewed config difference is
`deepstream.seamless_roi: false -> true`, using `IDCS-build/deploy109-policy.json`.
Managed activation/initial verification passed. The Pi display subsequently
restarted once during the one-time source transaction from Camera / Visual lock
back to Camera; repeat strict verification therefore correctly rejects its
nonzero restart count. That evidence was not reset or hidden.

The running source is normal Camera, with DeepStream on deploy-109; the dedicated
VPI camera service and all physical-motion units are inactive. Five subsequent
in-process ROI locks/releases kept camera PID155062, Pi display PID120252,
tracker session and RTP sender unchanged. See `docs/journal.md` and
`~/Desktop/project/deployments/seamless-roi-fix-20261021/` for scoped evidence.
The extra patch removing both managed ROI source choices unconditionally is
tested but uncommitted/undeployed pending explicit commit approval. The subsequent
Pi receiver-only recovery patch has also passed controlled native and full
camera-UI trials but is not part of deploy-109. Do not
mistake this existing-release activation for deployment of that follow-up patch.

## Earlier deployment (2026-10-21, deploy-107)

Commit `c87e023` / tag `deploy-107` is installed on PC, Jetson and Pi. On top
of deploy-105 it carries seamless ROI (YOLO <-> visual lock in the DeepStream
runtime) with `deepstream.seamless_roi: false` (the one reviewed config
addition), the duplicate track-id fix in the snapshot builder, and a
StateDirectory for ROI evidence in both DeepStream units. Tag `deploy-106`
(`b18fc78`) was staged but never activated: Jetson validation failed a
test-only fake (`test_operator_menu`, fixed in 107). Jetson activation first
refused on a stale `NRestarts=1` of `idcs-visual-lock-sim` (SIM trials; cleared
with reset-failed), then needed plan+validate again. That first attempt's
DeepStream restart made the PC `idcs-camera-ui` exit cleanly on return-stream
loss (no restart), so the agent reported mode "mixed" and the Pi HUD
UNAVAILABLE until Camera mode was reselected; the Pi gate then passed.
Validation PC 375/4 skipped, Jetson 398, Pi 82; audit: all units reference
deploy-107. Physical units inactive.

## Earlier deployment (2026-10-20, deploy-104)

Commit `70f2ddb` / tag `deploy-104` is installed on PC, Jetson and Pi. On top
of deploy-102 it fixes the camera visual-lock unit (no PrivateTmp; deploy-103
reached Jetson/PC only, the Pi stayed on 102) and adds Pi return-video
recording (`rpi.operator_display.recording`, reviewed config addition). The
Pi's policy entry had to be keyed on its installed deploy-102 source. Pi
activation needed a second attempt (overlay p95 17.3 ms on the first, likely
menu use during the check). Validation PC 370/4 skipped, Jetson 393, Pi 82;
audit: all units reference deploy-104. Physical units inactive.

## Earlier deployment (2026-10-20, deploy-102)

Commit `db21d48` / tag `deploy-102` is installed on PC, Jetson and Pi from
`~/Desktop/project/IDCS-releases/deploy-102`. On top of deploy-99 it adds the
managed visual-lock source modes (Camera / Visual lock, Simulator / Visual
lock with a single-drone PC stack), box-size presets, release/loss returning
the box, the overlay queue and CUDA input defaults, and the bounded DCF-only
hold (default 12,30). deploy-100 was tagged but never installed; deploy-101
was installed earlier the same day. No config values changed from deploy-101.
Validation PC 369 passed/4 skipped, Jetson 392, Pi 82; activation Jetson ->
Pi -> PC verified; audit clean. Physical bridge/serial/controller/HIL units
remain inactive (hardware hold). Logs: `IDCS-build/deploy102-*.log`.

## Earlier deployment (2026-10-19)

Commit `11cf19e` / tag `deploy-99` is installed on PC, Jetson and Pi from
`~/Desktop/project/IDCS-releases/deploy-99`. It merges live configuration
(panel menu, shared-config rollout) with the camera ROI line (Harris
threshold 0.5, seed diagnostics with tightening off, interleaved LK, fusion
restructuring, registered CUDA visual-lock input). No deployed unit runs the
visual lock, so the camera ROI work ships as code only. Reviewed config
removals passed under `IDCS-build/deploy-99-config-policy.json`. Detector
engine, swarm engine and YOLO26 parser are linked to the same unchanged bytes
as deploy-98. Validation: PC 294 passed/4 skipped, Jetson 317 passed, Pi 82
unittest cases. Sequential activation Jetson -> Pi -> PC, each verified, then
audit. Source mode remains Camera; physical bridge/serial/controller/HIL units
remain inactive (hardware hold). Logs: `IDCS-build/deploy99-*.log`.

## Previous deployment (2026-10-16)

Commit `362b5a1` / tag `deploy-98` is installed on PC, Jetson and Pi from
`~/Desktop/project/IDCS-releases/deploy-98`. The release includes native
GStreamer RTP/RTCP return recovery, UI ownership fixes and exact-frame ROI
acquisition diagnostics. Managed validation, sequential software activation
and initial live verification passed on all three hosts. Source mode remains
Camera; physical bridge/controller/HIL units remain inactive. The full rollout
receipt and repeat verification are recorded in the newest journal entry and
host manifests.

ROI remains an opt-in, bounded, control-free SIM VPI session, not an enabled
ordinary console or real-camera ROI mode. The previous controlled validation
passed three45s explicit locks, deliberate blank refusal and subsequent
corrected selection. Camera sensor metadata already exists, but the camera ROI
seed/cache/return-frame join is not integrated. Deploying this release does not
enable that missing feature or qualify real GPIO/motor operation.

Deploy-97 was staged but never activated: full validation caught two old tests
asserting the former one-way UDP layout. Deploy-98 corrects those assertions
for native AVPF RTP/RTCP. Both the staged candidate and failed evidence are
preserved; no tags or immutable release sources were rewritten.

## Previous deployment (2026-10-14)

Commit `0b597f9` / tag `deploy-96` is installed on Jetson and Pi from
`~/Desktop/project/IDCS-releases/deploy-96`. PC ordinary services remain on
deploy-85; its bounded ROI source uses `IDCS-build/deploy-96`. Managed native
validation passed314 Jetson tests and82 Pi tests. The final software-switch
acceptance passed two exact-frame lock/track/release cycles and Manual-OFF menu
restoration:418 matched Pi outputs, zero unmatched,303 selected display ticks.
Physical switch transitions were not qualified; no motor/HIL units were started.

ROI remains an opt-in, bounded VPI-only viewing session, not a permanent
operational console mode or NvDCF handoff qualification. Its exclusive guards
pause conflicting software owners, retain Pi GPIO, and restore the previous
software services. Native libraries are retained under
`deployments/managed/deploy-90/native-build/`; session evidence is under
`deployments/idcs-roi-acceptance-20261014-08/`. See the newest journal receipt
and host manifests for actual running state and rollback paths.

## Previous deployment (2026-10-13)

Scoped commit `6e93b0c` / tag `deploy-85` is installed on PC and Pi from
`~/Desktop/project/IDCS-releases/deploy-85`; Jetson remains on deploy-84.
The release adds a Pi manual-state mirror and makes the PC software-SIM panel
bridge obey the real panel when configured. The single config addition was
reviewed by exact before/after semantic hashes. Clean managed validation,
sequential Pi then PC software activation, repeat verification and reference
audit passed. A PC read-only canary received live Pi samples; SIM control
entered `manual` when Pi reported manual active. Physical switch-transition
and link-loss acceptance remain untested at the bench. No motor/HIL units were
started. Exact current state and rollback evidence are in each host's current
manifest and `deployments/managed/deploy-85/`; see the newest journal entry.

## Previous deployment (2026-10-11)

Commit `9ae987a` / tag `deploy-84` is installed from immutable
`~/Desktop/project/IDCS-releases/deploy-84` on PC, Jetson and Pi. Managed
stage, host validation, sequential software activation, repeat verification and
reference audit passed. The only configuration-value difference from deploy-83
was `gimbal.parameter_file` changing from the nonexistent implicit path to
`null`, covered by exact semantic review hashes on all three hosts. Jetson's
new release reuses the existing ignored model-store and hash-addressed native
parser-library links; the binary/model bytes were not replaced. Swarm remains
active; physical serial, bridge, controller and HIL units remain inactive.
Post-rollout passive health showed PC tracking with zero invalid messages,
Jetson pipeline/return about 57.7/29.3 fps, and Pi video about 29.6 fps.
This is software-source/health acceptance, not hardware, detector-quality,
timing, or long-duration tracking qualification. R2 and R6 in the
[review](codebase_review_20261011.md) remain open. Exact live source/owner
state is in each host's current manifest, not this dated receipt. See the
newest [journal](deepstream_migration_journal.md) entry for test scope.

## Previous deployment (2026-10-10)

The 2026-10-10 software rollout uses code commit `eedb303`, tag `deploy-83`, at
`~/Desktop/project/IDCS-releases/deploy-83` on PC, Jetson and Pi. Clean-release
validation, sequential activation, passive live verification and reference audit
passed. Running source is **Simulator / Swarm**; Single is inactive. The Pi menu
provides System -> Mode -> Simulator -> Single / Swarm with confirmation and
ordered source/readiness/rollback guards. Jetson visual target-lock identity is
separate from the simulator pose/HUD identity; Pi tapes/control/FF overlays were
visually confirmed. PC and Pi show Swarm HIT/BREACH/LIVE counters or Single raw
yaw/pitch error in a shared compact strip. System -> Clear Swarm score has
Cancel-first confirmation; its live command-path test cleared the score epoch
without restarting owners or changing the SIM session. Single's fresh numeric
error and both receivers were verified, then Swarm restored. Final Pi return
measured29.99fps; Jetson return29.52fps during the deploy-83 canary. This is UI/transport/reset acceptance,
not detector-quality, controller-tuning or swarm-engagement qualification.
Physical menu interaction is deferred. Target IDs are now internal; operational
labels, target picker/status and lock/engagement notices do not expose them.
Native GPU rank badges use an opaque lower-right fill with the numeral inside,
verified on guaranteed multi-target fixtures at1280x720 and640x360. Single,
unranked and unreadably small corners omit rank. Passive live PC screenshots
confirm ID-free labels and Pi screenshots confirm the HUD; a clear compressed
multi-target badge frame was not captured, so that visual gate remains separate.
See the newest journal receipt for evidence and limitations. All installed service templates,
including inactive camera/HIL units, use that source; inactive hardware units
remain inactive. No useful trials, recordings or rollback sources were deleted.

This deploy-83 status was the 2026-10-10 receipt, not the current running
release. The later code review found score-reset and config-drift edge cases;
deploy-84 corrected the file-scan gap, while R2 score-reset behavior remains
open. See [codebase review](codebase_review_20261011.md).

Authoritative live manifests on each host:

```
~/Desktop/project/deployments/managed/pc-current.json
~/Desktop/project/deployments/managed/jetson-current.json
~/Desktop/project/deployments/managed/pi-current.json
```

They record the commit, installed WorkingDirectory, actual `/proc` cwd/command,
PID/restarts, active/inactive state and health. Read only the file for that host.
`IDCS-runtime` is a retained Git object/worktree store, not the running release.
The main development repo on39.68 is not implicitly advanced or reset.

## Explicit phases

Run the coordinator from the PC Linux development checkout (not Windows):

```bash
scripts/deploy.sh stage deploy-N pc,jetson,pi
scripts/deploy.sh validate deploy-N pc,jetson,pi
scripts/deploy.sh activate deploy-N pc       # one host at a time
scripts/deploy.sh verify deploy-N pc
scripts/deploy.sh activate deploy-N jetson
scripts/deploy.sh verify deploy-N jetson
scripts/deploy.sh activate deploy-N pi
scripts/deploy.sh verify deploy-N pi
scripts/deploy.sh audit deploy-N pc,jetson,pi
```

- Stage requires a clean reviewed commit and tag; it creates a detached release
  without moving any development/runtime checkout or starting services. Run
  stage from the tagged checkout so installer templates and product code agree.
- `IDCS_BUNDLE_BASE` optionally supplies a shared ancestor for a smaller Git
  bundle. Receivers verify prerequisites. Model/DeepStream/native assets must be
  prepared before validation; failure does not trigger installation/activation.
- Unit templates use `@RELEASE@`; never copy them directly into systemd.
- Plan inventories *all* installed IDCS units, not just active ones, captures
  originals and overrides, compares configurations and inventories asset links.
  Unknown units/overrides or detected unexplained config drift fail closed.
  The config scan covers the union of old/new `configs/**/*.yaml` and `.yml`;
  new files require explicit review, removed files fail, and `.yml` profiles
  use byte hashes because native syntax need not parse as ordinary YAML.
  Review effective ordered config arguments in each desired-unit text diff;
  arbitrary unit commands are not separately parsed into a stack gate.
- Validate runs platform-appropriate deterministic tests, check-only software
  CLIs and `systemd-analyze verify`; no new video/GPU/GPIO/serial owner is started.
  Motor/HIL CLI execution and hardware qualification are deliberately excluded.
- Activate checks source cleanliness, expected owners and unit bytes, writes
  rollback information first, stops/restarts only previously active software
  units, reloads systemd, and verifies actual source/owner/cadence. Failure
  restores the backed-up units and previous software mode. Physical/HIL units
  block activation; the tool cannot start them.
- PC SIM viewer/session dependencies restart the software session together;
  mode/target identity restarts invalidate old locks by design. Plan maintenance
  pauses for recording/video and fresh GPIO samples after Pi service restart.
- Verify requires stable unique module owners, no unaccounted overrides,
  expected inactive states, clean release code and fresh live health.
  This is not hardware, detector-quality, real-camera or endurance acceptance.

The initial 2026-10-07 migration used reviewed bootstrap tools outside runtime
source. Deployment tools/templates are now committed in product release77;
each release retains its exact installer in `deployments/managed/<release>/installer/`.
The following config review and command describe the historical consolidation,
not a required policy for every later release (release77 had zero config drift).
`deploy/consolidation-20261007-config-review.json` contains one-time complete
before/after semantic hashes for historical config migration; it is not a
permanent wildcard approval. Any value mismatch fails, including gain changes.
Use the direct host command to supply this review file when planning:

```bash
~/Desktop/project/bin/python3 ~/Desktop/project/deployments/deployment.py plan \
  --role jetson --release deploy-76 \
  --templates ~/Desktop/project/deployments/consolidation-20261007/templates/deploy/systemd \
  --config-policy ~/Desktop/project/deployments/consolidation-20261007-config-review.json
```

PC uses `venv/bin/python3`. All receipts/backups/tests live outside source in
`deployments/managed/<release>/<role>/`. The initial read-only code-difference
inventory is retained in `deployments/consolidation-20261007/inventory.json`.

## Rollback and preservation

```bash
scripts/deploy.sh rollback deploy-N pc       # explicitly chosen host
```

Rollback restores exact original unit/override bytes and the prior software
active set. It refuses if an operator changed source mode during the transaction.
The previous verified manifest is archived; the current manifest is explicitly
marked `restored-unverified`, never left claiming the failed release is active.
It never restores by checking out/resetting a dirty development tree. Restored
asset links can remain canonical external paths: the old model store and bytes
are retained; no model data was deleted.

Old trial/release folders, model/native binaries, source diffs, recordings and
test evidence remain intact. The old Jetson nested-box override is removed
ONLY after its contents are backed up and its source choice is folded into the
managed main unit. Its exact bytes remain in rollback.json.

The audit command is read-only and intentionally does not delete trials. No
automatic garbage collection: recorded evidence, rollback plans, symlinks,
native-library/config paths, installed units and running processes must all be
reviewed before a separately authorized deletion. Historical AGENTS content is
preserved in `docs/archive/agents-20261007-before-consolidation.md`.

## Remaining qualification

Motor wiring/RS485, real switch operation, HIL handover/position continuity,
production timing bounds, real-camera ROI, console ROI integration, dynamic
label collisions and representative multi-target identity remain separate gates.
Consolidation must not silently remove these cautions or promote SIM evidence
into hardware acceptance. See the journal, operator display and visual-lock docs.


## Shared overlay reconciliation gate (2026-10-18)

Staging now refuses absent/stale PC/Jetson reconciliation evidence, an unknown
PC shared overlay, a pending prepare/commit, or either host's mismatch/rejection.
It also compares the actual local shared overlay with its reconciled projection.
Evidence is config-shared.json beside live.yaml; Pi staging can receive an
explicit fresh mirror via --shared-status. A folded/discard decision does not
override this gate. The first rollout must supply reviewed reconciliation
evidence; missing evidence is not treated as an empty overlay. No deployment was
performed for this change. See the [design/report](config_cross_host_20261018.md).

Review follow-up (2026-10-19): a host with neither `live.yaml` nor
`config-shared.json` passes as `bootstrap` (first rollout from a release without
live configuration); any existing overlay or shared state still requires fresh
reconciled evidence. Pi staging records the gate as not applicable unless
`--shared-status` is given (the Pi runs no config agent; PC/Jetson stages gate).
A removed config file is accepted only when the policy lists it as
`{"removed": true, "before": <semantic sha256, or byte sha256 for .yml>}`.
`scripts/deploy.sh` passes `IDCS_CONFIG_POLICY` to every host's stage/plan.


## Interchangeable desktop/laptop PC role (2026-11-17)

The PC role can be installed on the desktop or the laptop. The four physical
participants are `desktop`, `laptop`, `jetson`, and `pi`; both PC participants
use the existing logical `pc` service topology. Exactly one is enabled by a
sealed selection in `deploy/active-pc-host.json`, included in the immutable
release content seal. This is never automatic failover.

`common.pc_host` projects PC addresses after the authored/live configuration
layers, so `pc_bind_ip`, return-video destination, clock endpoints, panel menu
peers and any PC-host TCP/UDP endpoints follow that selection. Endpoints owned
by the Jetson/Pi and loopback-only scene/seed/RPC channels retain their owners.
Every PC resident service checks its physical host against the selection before
startup. The inactive PC has no enabled resident target and no running PC
services. Operator configuration cannot change the sealed selection.

The per-host sealed `deploy/host-context.json` supplies the home, interpreter and
physical identity used to render PC units. Desktop uses its project venv;
laptop uses `~/Desktop/project/bin/python3`. Laptop releases live only under
`~/Desktop/project/IDCS-releases`; its `repo`, `datasets`, and `train` directories
are outside deployment scope. PC recorder storage uses the invoking user's home.

The four-host procedure is stage, native/property tests, capture, seal, check,
activate, verify, and qualify. The retained stage/capture driver and all exact
node plans are under `deployments/handoff/two-pc-hosts-20261117/` and
`deployments/managed/two-pc-20261117-candidate6-sealed/`. The wrapper is:

```bash
python -m tools.pc_host_cutover --plan /absolute/path/to/four-host-plan.json --action check
python -m tools.pc_host_cutover --plan /absolute/path/to/four-host-plan.json --action activate
python -m tools.pc_host_cutover --plan /absolute/path/to/four-host-plan.json --action rollback
```

Run from the exact sealed desktop release, with its project venv; changing
source checkouts is not activation. Every phase is a four-host barrier. Jetson
Standby initializes before dependent PC/Pi readiness. The coordinator and node
maintenance locks span all barriers; a Pi maintenance lease fences operator
input during the transaction. An interrupted forward operation cannot replay;
recovery is explicit rollback. Exact file transactions restore fragments,
overlays, boot links, previous software owners and fresh manifest state.
Serial/HIL activation remains unsupported. Inactive-host verification proves
owner absence, rather than creating a second parked renderer or sender.

This operation does not authorize Git commits. These candidate releases use a
content seal tied to the baseline commit plus retained patch, with external
native/model assets explicitly hashed. Integrity checks rehash after any inode,
size, mtime or ctime change, and directory changes recheck source inventory.
A two-second timestamp settling interval also prevents a same-quantum edit on
coarse filesystems from reusing a recent file/directory identity. Only unchanged
verified bytes reuse hashes; health/protocol/OS observations
remain fresh. This keeps source verification outside the realtime health budget.

GStreamer 1.24.2 `vah264enc` uses `key-int-max`, not `keyframe-period`, and has an
upstream force-keyframe defect fixed in 1.24.4. The laptop selects an isolated,
unmodified upstream 1.24.4 VA plugin while retaining its 1.24.2 core; its plugin
and dependent libraries are sealed assets. The encoder chain remains NVENC,
VA, then x264. Native qualification requires CBR 8 Mbit, no B-frames, GOP ≤30,
SPS/PPS on IDR, and actual native/UDP PLI recovery; property existence alone is
not acceptance. See the task report for exact evidence and final qualification.

The laptop candidate6 context selects gl_render_node=/dev/dri/renderD128
and va_encoder_factory=vah264enc. EGL device enumeration matches the sealed
render node dynamically and fails if the node is absent or ambiguous; it never
guesses a device index. Mesa default and DRI_PRIME were measured to select
Phoenix, which missed the installed age gate. Explicit RX7700S rendering with
VA encoding passes that gate. VA factory selection is sealed, with the existing
NVENC/VA/x264 preference retained.

The active renderer opens and acknowledges its encoder before RPC readiness.
In Standby it renders/encodes private frame-zero warmups at 2 Hz to avoid the
roughly 12-second runtime-suspend boundary. Warmups allocate no public source
IDs or headers and are dropped before capture, queues, RTP and RTCP. The first
live frame receives a serialized force-key-unit request. The inactive PC runs
no renderer. GPU power/control remains auto; no udev or DPM change is required.

Retain both hosts' releases, source seals, external plugin/build dependencies,
all four node plans, transaction descriptors, manifest archives, recordings and
failed-attempt evidence. No automatic retention deletion is introduced. Before
any later cleanup, audit installed units/process cwd, current and rollback plans,
manifest archives, config/native/model references, and every participant.


## 2026-11-17 offline integration: intended demo PC is the laptop

The user's demo decision supersedes the desktop-as-demo assumption: use
**tankman@192.168.0.4** as the intended PC role. `docs/laptop_demo.md` records
pending cold-start prerequisites and the offline review-bundle command.
The tonight branch combines r167 (8b6332c5, PVA ROI) with all retained candidate6
host-selection/renderer/warm-encoder/isolated-VA/four-host code. It has not been
installed or activated. The active manifests still name desktop r167.
Never reuse the r166 candidate6 sealed plan for the new commit.
