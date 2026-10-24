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
do not manufacture or reuse a stale plan after live state changes. Initial
26-to13 migration is exercised; general13-to13 updating is not yet qualified.
An existing activation journal cannot be replayed as a fresh forward update.

`scripts/deploy.sh` describes the retained LEGACY inventory; it must not be used
to update resident units. Do not install ad-hoc overrides, point units at a
mutable trial tree, or restore an old manifest as if its PIDs were current.
Retain backups, useful trial fixes, binaries, recordings and failed evidence.
Scoped rollback restores reviewed previous software state, not a Git reset.

Current approved failure recovery is the sealed cohort rollback to deploy-111.

### Update procedure in use (2026-10-24)

Resident-to-resident (13-to-13) updating is not implemented: the service
lifecycle refuses to stop units named like physical owners, and the resident
software bridge/controller reuse those names. Each new release therefore goes
through the deploy-111 baseline, as in every candidate since 2026-10-22:

1. `python -m tools.resident_cutover --plan <current cohort-plan.json> --action rollback`
   from the installed release (restores deploy-111, receipts under
   `deployments/managed/<cohort>/`).
2. `git bundle` the new tag into `deployments/<release>.bundle`; stage on all
   hosts with `deployments/resident-maintenance-stage-20261024.py <release>
   <previous> <commit> <tests>` (Pi only: `resident-maintenance-stage-pi-20261024.py`);
   it clones the previous release, copies the native build and model assets with
   hash checks, and runs isolated tests per host.
3. Capture and seal plans: `deployments/resident-maintenance-capture-claude-20261024.py
   <release> <previous>` (read-only capture, ends with `--action check`).
4. `python -m tools.resident_cutover --plan <new cohort-plan.json> --action activate`
   from the new release; any failed verification rolls the cohort back.
5. Video study (`deployments/resident-video-study-20261023-01.py <release> <label>
   --video-trace`) and endurance (`deployments/resident-endurance-claude-20261024.py
   <release> <label> 30`).

Each staged release keeps a ~550 MB tree per host; the Pi's SD card has room for
only a few. Remove superseded candidate trees (never deploy-111 or the installed
release) before staging when space is short. Also keep, on each host,
`deployments/managed/`; on the Jetson, `deployments/native-assets/` and
`IDCS-runtime/` (deploy-111 links into both); on the Pi,
`deployments/resident-pi-headless-20261022-74/test-deps` (the stage helper's test
dependencies). Older trials, deployment evidence and Jetson flight sessions were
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
