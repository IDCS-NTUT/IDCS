# Configuration architecture

Base architecture cross-checked on 2026-10-17; resident candidate update2026-10-22.

## Resident candidate ownership (not deployed)

`deploy/systemd` remains the installed legacy registry. The separately versioned
`deploy/resident-systemd` candidate has13 roles (Jetson6, PC5, Pi2), selected
explicitly or with `IDCS_RUNTIME_TOPOLOGY=resident`. Unknown topology names are
rejected, not silently treated as legacy. `tools.resident_topology` validates all
26 old service mappings and emits offline fragment/rollback plans; it installs
or activates nothing. The existing deployment installer is not yet a13-role
retirement/cutover implementation.

Resident operator/config agents use their actual modules and topology. Shared
keys derive from those consumers, not retired PC controllers: hardware/PID
controller gains are no longer shared with a removed PC control owner. Both
Single and Swarm renderer stacks are validated and fingerprinted independently.
Mixed-topology peers are refused, and an existing shared-state file cannot be
silently reused across the change; reviewed backup/reconciliation is required.

Resident controller/bridge/renderer/recorders now read the actual startup host
overlay and emit consumer receipts. Unsupported hot changes remain explicitly
restart-pending, not reported applied by a no-op callback. Geometry/profile
reconstruction and cold config restart/cutover parity still need completion.
Physical serial remains release-only, excluded from software target startup;
candidate fake-capable physical-named units still require activation approval.
See [resident implementation evidence](resident_runtime_implementation.md).

## Authoring and layer order

Version-controlled YAML plus explicitly reviewed deployment overlays is the
authoring source. Software runtimes additionally load the host-local live overlay
last and apply validated tiered changes at safe points. They do not run a
peer-to-peer winner-by-mtime configuration handshake. Physical bridge/serial
services retain release-only startup configuration and receive no live updates.

`configs/base` expands into topic files. Ordered overlays follow it.
Mappings merge recursively; lists and scalars replace previous values.
The exact service stacks are in [configs/README.md](../configs/README.md) and the
systemd templates, not old flat filenames from historical trial notes.

`common.config.load_config_bundle` provides required-file and duplicate-key
rejection, JSON-compatible string-keyed values, optional required-section checks,
immutable resolved data and source/resolved SHA-256 provenance. Process-specific
configuration validation is a separate layer.

`common.live_config.runtime_bundle` adds the explicit field schema, host overlay,
fixed policy materialization and existing typed validators for managed software
services. `common.config` remains a generic immutable YAML utility for offline
and native profiles. The [live configuration guide](live_configuration.md)
documents tiers, CLI, atomic writes, journal, receipts, asynchronous worker
digests and the release gate. The [complete key table](live_configuration_keys.md)
is the review contract; [implementation evidence](live_configuration_report_20261017.md)
states the local proof and remaining target checks.

## Migration status, not a blanket guarantee

| Path | Current behavior |
|---|---|
| DeepStream, PC streamer/UI, video controller, operator/mode agents, Pi `runtime_control` | Strict schema + local host overlay; tested consumers use safe-point updates; operator/mode agents coordinate explicitly owned shared PC/Jetson keys through `common.shared_config`, not winner-by-mtime synchronization |
| Physical `gimbal_bridge`, `tools.serial_io_service` | Strict local bundle loading; bridge also validates an explicitly configured parameter file |
| `rpi.manual_control` | Shared GPIO/ADC helpers only; no standalone serial command loop |
| Auxiliary/bench utilities | May retain the local helpers in `common.config_sync`; not all use strict bundle loading |

The historical `common.config_sync` module now contains local snapshot, path,
merge and video-profile helpers only. Network server/client/startup handshakes,
markers, locks and write helpers have been removed. Existing imports and merge
semantics are preserved.

**R1 resolved in the local follow-up:** bridge and serial startup loaders use
`load_config_bundle` and reject missing overlays and duplicate YAML keys.
The bridge's configured parameter file is also checked, and its preflight now
returns before opening sockets. The base parameter-file default is null so
parameter writes require an explicit reviewed overlay. The local snapshot helper
still treats missing files as empty for legacy offline callers; managed runtimes
use strict required-file loading. A passing `--check`
proves configuration parsing, not serial connectivity or motor readiness.

## Checks and deployment provenance

Strict-loader consumers expose config provenance where implemented; it is a
requirement, not a verified universal property of all long-running processes.
A resolved digest is not motor readiness or a clock/calibration qualification.

Managed deployment compares the union of prior/candidate `configs/**/*.yaml`
and `configs/**/*.yml`. New files and changed native `.yml` profiles require
explicit review hashes; removed files fail closed. `*.yaml` review hashes are
semantic, while `.yml` review hashes cover exact bytes. R5's missed-file scan
was fixed locally; review the effective ordered config stack in each changed
unit's desired-text diff, which is not separately parsed into a stack gate.

See [deployment](deployment.md), [review findings](codebase_review_20261011.md)
and [verification strategy](verification_strategy.md). Retained results need
commit/dirty state, resolved config and model digests, host/runtime identity,
clock domains and artifact paths. Runtime artifacts belong outside source.

## Sources after the 2026-10-17 cleanup

`camera.intrinsics` owns aiming calibration. The simulated vertical-FOV override
constructs camera intrinsics directly; it does not overwrite `control` keys.
`control.sign_convention` is live through `pixel_delta` in aiming and planning.
`controller.local_clock` and `controller.source_clock` are also live: they select
clock domains and upstream receipt handling; `controller.clock.*` defines the
mapping policy. They are separate from `operator.modes.*.source_clock`.

Base bridge rate caps are the real 0.8 rad/s values restored by `245d103`; the
tuning output restates them and supplies the controller acceleration cap.
The required base controller rate cap remains duplicated
in that output; removing it would invalidate supported untuned shadow startup or
require changing the parser's required-key contract. See the
[cleanup report](config_dead_removal_20261017.md) for the audited exceptions,
unit-stack diffs, runtime-equivalence evidence and removed-file deployment gate.

Live configuration does not alter those release values. Ranging internals,
laser render policy, indicator timing, motor counts/steps and model normalization
are fixed constants/metadata. Their authored YAML leaves are removed while
runtime effective maps remain identical. A nonempty target-host live overlay
blocks deployment staging without a recorded `--live-overlay folded|discard`
decision. No deployment was performed as part of this implementation.


## Shared live overlays (2026-10-18)

Jetson coordinates shared live keys derived from managed unit stacks and their
consumer table. A dedicated PC-initiated config link validates both candidates
before writes, journals one transaction on both hosts, reconciles offline PC
before readiness, and reports per-host outcomes. Host-local keys remain local.
Rules/Calibration edits require fresh raw fire-control OFF evidence in controller
health, with an explicit no-controller exception. Config restarts and mode jobs
exclude one another, and unit state updates publish one complete snapshot.

Staging on every role requires fresh reconciled PC/Jetson evidence as well as the
existing nonempty-overlay review decision. The wire phases, legacy-overlay CLI
actions, strict-message audit, local timings and reviewer-only checks are in the
[cross-host report](config_cross_host_20261018.md).
