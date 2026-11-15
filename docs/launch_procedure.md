# Resident operation, status and recovery

Use [deployment status](deployment.md) and each host's
`~/Desktop/project/deployments/managed/{pc,jetson,pi}-current.json`.
A source checkout, old `IDCS-runtime` alias, active target or stored manifest is
not independently proof of a healthy live owner. Compare source, PID/birth,
configuration receipt and current runtime state.

This guide describes the resident cohort. When manifests/actual units show a
restored legacy source, use the [archived deploy-111 guide](archive/launch_procedure_deploy111_20261021.md)
instead; do not assume the13-role resident topology is still installed.

The installed checkpoint is software-only and return-video acceptance is still
incomplete. Serial and real-bus permission must remain inactive. No physical
activation, HIL, homing or motor test is part of this procedure.

## Resident owners

All units use the same immutable release per cohort. PC/Pi units are user
systemd; Jetson units are system systemd. One `idcs-runtime.target` owns each
host's software group. Serial is installed but excluded from software startup.

| Host | Service | Responsibility |
|---|---|---|
| PC | `idcs-pc-mode-agent` | Outbound coordination, renderer commands and clock exchanges |
| PC | `idcs-sim-runtime` | Resident OpenGL renderer, encoder and exact source identities |
| PC | `idcs-ui` | Return decoding and local display/HUD |
| PC | `idcs-hud-relay` | Display-only telemetry relay |
| PC | `idcs-pc-recorder` | Revisioned software recording sessions |
| Jetson | `idcs-operator-agent` | Menu/runtime coordinator and ordered transactions |
| Jetson | `idcs-perception` | Shared Camera/SIM ingest, image processing and encoded return |
| Jetson | `idcs-controller` | Software-only resident computation; no real backend |
| Jetson | `idcs-bridge` | Fake-only substitute/disabled backend and lease enforcement |
| Jetson | `idcs-recorder` | Resident telemetry recording |
| Jetson | `idcs-serial` | Reserved physical role; inactive and not software-started |
| Pi | `idcs-manual` | Physical panel sampling and operator input transport |
| Pi | `idcs-operator-display` | Return decode, local HUD/menu and receiver recovery |

There are13 service fragments and12 active software processes, not13 active
services. The target is grouping/lifecycle, not an ordinary mode-switch action.

## Ordinary source and processing changes

Use the Pi **Operations -> Source & scene** menu for Camera, Simulator ->
Single/Swarm, or Standby. **Targets -> Tracking mode** chooses YOLO/ROI.
The operator coordinator applies source/session/profile transactions to existing
owners. These actions must not call systemctl, rebuild the shared encoder or
restart the software group. Selecting a processing mode alone does not acquire
a region or grant physical authority.

Camera currently uses a disabled/shadow backend; Simulator uses only the stable
software substitute. Scene and processing revisions fence old asynchronous work.
Standby keeps owners resident without asserting an active source. Incoming media
must progress before source application completes. Check switching progress and
errors, not just the requested menu value.

PC identity is not assumed fixed by the outbound coordinator. Return destination
registration and the Pi mirror remain explicit video-routing responsibilities.
See [operator display](operator_display.md) for panel/menu semantics and
[HUD design](hud_design.md) for drawing ownership. A software fixture is not
physical switch/electrical acceptance.

## Read-only checks

PC:

```bash
systemctl --user status idcs-runtime.target idcs-ui idcs-sim-runtime
systemctl --user show idcs-ui idcs-sim-runtime -p MainPID -p NRestarts -p WorkingDirectory
journalctl --user -u idcs-sim-runtime -n 80 --no-pager
```

Jetson:

```bash
systemctl status idcs-runtime.target idcs-perception idcs-operator-agent idcs-serial
systemctl show idcs-perception idcs-serial -p MainPID -p NRestarts -p WorkingDirectory
journalctl -u idcs-perception -n 80 --no-pager
```

Pi:

```bash
systemctl --user status idcs-runtime.target idcs-manual idcs-operator-display
journalctl --user -u idcs-operator-display -n 80 --no-pager
```

Inspect each resolved unit with `systemctl cat` (add `--user` on PC/Pi), actual
process cwd/arguments and boot links. Check existing owners before any test.
Do not stack a native trial with installed perception/Argus/GPU owners.

PC `~/.local/state/idcs/pc-ui.json` and Pi
`~/.local/state/idcs/operator-display.json` contain periodic decode receipts,
PID and local monotonic time. Decode FPS/gaps are not screen presentation or
optical end-to-end latency. Never subtract unrelated hosts' monotonic clocks.
Use native frame counters rather than a latest-only subscriber's receipt rate
to claim image-processing throughput. A stale health/report file is not proof
that its recorded process remains live.

## Maintenance and recovery

Resident maintenance uses `python -m tools.resident_cutover --plan SEALED_PLAN
--action check|activate|rollback` from the exact reviewed immutable source.
Plans bind all three hosts, file/source/assets, approval and restore evidence;
do not manufacture or reuse a stale plan after live state changes. The previous
state is either legacy deploy-111 (26-to-13, exercised) or an installed resident
release (13-to-13 update in place, implemented 2026-10-25; first live use pending).
An existing activation journal cannot be replayed as a fresh forward update.

`scripts/deploy.sh` describes the retained LEGACY inventory; it must not be used
to update resident units. Do not install ad-hoc overrides, point units at a
mutable trial tree, or restore an old manifest as if its PIDs were current.
Retain backups, useful trial fixes, binaries, recordings and failed evidence.
Scoped rollback restores reviewed previous software state, not a Git reset.

A failed or rolled-back update restores the release that was installed before
it. Deploy-111 remains the emergency fallback: roll back each resident cohort in
reverse order (newest first) until the deploy-111 cohort's rollback has run.

### Update procedure (13-to-13, 2026-10-25)

The resident software controller and bridge run under the physical unit names
(`idcs-controller`, `idcs-bridge`). An update stops and, on rollback, restarts
them only when each is the resident software module running from the installed
release's recorded folder, reports `real_capable=false`, and
`/run/idcs/real-bus-authorized` is absent. `idcs-serial` and the HIL units are
never stopped or started. Anything else (real bridge, serial running, an unknown
process) refuses before the first service command.

1. `git bundle` the new tag into `deployments/<release>.bundle`; stage on all
   hosts with `deployments/resident-maintenance-stage-20261024.py <release>
   <previous> <commit> <tests>` (Pi only: `resident-maintenance-stage-pi-20261024.py`);
   it clones the previous release, copies the native build and model assets with
   hash checks, and runs isolated tests per host.
2. Capture and seal plans: `deployments/resident-maintenance-capture-claude-20261025.py
   <release> <previous>` (read-only capture, accepts the installed resident
   release as the previous state, ends with `--action check`).
3. `python -m tools.resident_cutover --plan <new cohort-plan.json> --action activate`
   from the new release; any failed verification rolls back to `<previous>`.
4. Video study (`deployments/resident-video-study-20261023-01.py <release> <label>
   --video-trace`) and endurance (`deployments/resident-endurance-claude-20261024.py
   <release> <label> 30`).

Each staged release keeps a ~550 MB tree per host; the Pi's SD card has room for
only a few. Remove superseded candidate trees before staging when space is short,
but never deploy-111, the installed release, or a release a rollback would
restart: each cohort's rollback restarts its previous release from its own tree,
so the deploy-111 fallback needs every release in the chain back to the last
cohort activated from deploy-111 (resident-20261024-38). Also keep, on each host,
`deployments/managed/`; on the Jetson, `deployments/native-assets/` and
`IDCS-runtime/` (deploy-111 links into both); on the Pi,
`deployments/resident-pi-headless-20261022-74/test-deps` (the stage helper's test
dependencies) and `deployments/resident-return-collector-20261022-01.py` (the video
study's Pi collector; restored from the archive 2026-10-25). Older trials, deployment evidence and Jetson flight sessions were
moved to the PC under `~/archive/<host>-20261024/` on 2026-10-24.

### Return-video acceptance (2026-10-24)

Steady phases: decoded return >=28 fps and no gap >100 ms on PC and Pi. A single
gap of up to ~150 ms within 0.3 s after a source or YOLO/ROI commit is accepted
(project lead's decision): it is the new processing path's first frames, not a
continuous delay. Codex's original 70 s collector applies 100 ms to the whole
window including seven commits and therefore reports those switches as failures.
Preserve the failed candidate and receipts. The [historical deploy-111 guide](archive/launch_procedure_deploy111_20261021.md)
applies only after actual restoration is verified. No rollback may activate a
previously inactive physical role. Real hardware work requires separate bench
authority and verification; this guide contains no motor-start recipe.

If Argus fails, inspect all camera clients and the daemon before considering a
restart. Restarting it disrupts every camera user. Test artifacts belong outside
source, and a bounded test must restore its prior software state on exit.


## FIRE CTRL and panel contract (2026-11-15 candidate)

FIRE CTRL (GPIO12) is the master movement permission: OFF or unreadable blocks
manual slew and automatic tracking/coasting/idle return. With FIRE CTRL ON,
GPIO5's debounced latch chooses manual joystick or automatic tracking. SAFETY
(GPIO16) enables fire-button indication/events only. E-stop remains dominant;
lamp-off makes the powered GPIO12/16 contacts unreadable, not known OFF. The HIL
fault, withdrawal and deliberate-rearm rules remain in force. Software SIM and
fake-bus checks do not authorize physical operation; the wiring hold still applies.

The PC panel uses the physical names/layout and a separate PC ONLY area. Switch
lamps and GREEN/YELLOW/RED show the Pi owner's commanded outputs (unknown when
missing), not electrical readback or requested PC state. See
[operator display](operator_display.md) for exact lamp meanings and layout.
