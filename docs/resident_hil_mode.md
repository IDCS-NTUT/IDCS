# Resident HIL mode

Status: **offline implementation, 2026-11-14; hardware and deployment unqualified**.
Branch `codex/resident-hil`, release-102 base. The wiring hold remains in force.
Nothing here authorizes serial opening, motor commands, service operations,
GPIO outputs, permission-file creation, installs or releases. Firmware homing
is prohibited. Integration target 11-19; software freeze 11-20.

## Approved R1 and authority

The user approved R1 on 2026-11-14: revoke/E-stop/fault immediately fences new
motion and requests stop. Unconfirmed stop latches **FAULT / STOP UNCONFIRMED**;
there is no simulated substitution. Confirmed stop remains disabled until an
explicit operator software-source action. E-stop release, unchanged HIGH inputs,
restored networking and status/permit renewal cannot re-arm. This follows
[the migration contract](resident_runtime_migration_plan.md).

`resident_hil.enabled` is a strict boolean **restart-tier** capability, shipped
**false** in `configs/base/controller.yaml`. False keeps existing software
owners, private IPC rejection of real tokens, profiles, unit graph and inactive
serial behavior. It constructs no HIL owner, real adapter or grant reader. The
flag never starts a service, opens serial or creates permission. Enabling it
changes the participating owners to **real_capable=true even while disabled**;
normal sealed software maintenance must therefore refuse them.

A user at the bench, after repaired wiring, individual replies from all required
addresses and qualification, authorizes the physical session. The separately
reviewed bench setup supplies two root-owned volatile files:

- `/run/idcs/real-bus-authorized`: prerequisite marker, never a motion lease.
- `/run/idcs/resident-hil-grant.json`: strict `HilGrant`, regular non-symlink file,
  root-owned mode0600/0640 (readable by the service through the reviewed group;
  no group/world write). No application/UI endpoint writes either file.

`GrantReader` only reads. There is deliberately no grant-generation, sudo,
systemctl or homing helper in this feature. File placement/ownership is a future
bench action, not authorized by this document. Root ownership is the local
administrative trust boundary; the existing console/panel LAN remains trusted,
not cryptographically authenticated. A LAN request cannot manufacture the grant.

The grant binds Linux boot, current coordinator/bridge/serial/panel process
sessions, allowed sources and exact hardware controller profile digests. It
includes calibration and qualification-receipt SHA256s and a fully specified
`HilEnvelope`: individually addressed yaw/pitch motors, direction/feedback
signs, gearing, encoder and step scales, measured zeros, finite travel/rate/
acceleration limits, F6 acceleration byte/timer, independent feedback age and
agreement/divergence thresholds and loaded-stop margin. Travel admission reserves
the quantized timed pulse, age uncertainty at the approved rate cap and that
stop margin. There are **no default physical limits**.
The grant expires within one hour; it is not a persistent configuration overlay.
The grant's real inventory/envelope is authoritative for this adapter, rather
than the legacy serial startup/schedule or unloaded/uncoupled overlay.

Full runtime tokens/backend epochs, serial revisions and batch sequences bind
short permission and dispatch leases. Coordinator/serial leases remain <=100ms;
intent/dispatch leases remain <=50ms. The 300ms software-SIM exception is never
used for real motion. These are rejection bounds, not measured mechanical-stop
bounds. Expired/revoked authority cannot be renewed. Explicit new HIL activation
needs a fresh grant after faults; compatible reauthorization requires a confirmed
stop and a new grant ID. Changed calibration/envelope requires bench maintenance.

## Owners and implementation

| Owner | Implementation and boundary |
|---|---|
| Operator coordinator | `HilRuntimeTransaction` extends the existing ordered transaction; explicit source/backend actions, receipt/owner checks, health and fault latch; no service/device operations |
| Controller | Existing `ResidentController`, BasicPID, feedforward and manual limits; separately digested hardware SIM versus software-SIM profiles; qualified source clock/identity/physical pose required even without a target |
| Bridge | `HilMotionOwner` extends the software owner; one backend, panel edges/authority, grant/permit/intent watchdogs, applied feedback and explicit recovery |
| Real adapter | `RealMotionBackend`; existing F6 encoding, short timed batches, request/quantized-travel limits, measured pose and all-address `SerialMotionApplication` receipts |
| Serial | `HilSerialOwner` composes `ResidentSerialQueue`, `SerialEpochFence` and the actual `tools.serial_io_service._process_command` wire path; sole bus thread |
| Perception | Existing resident ingest/session, opt-in token validation; source/processing epochs retire stale results; never constructs a controller |
| PC renderer | Existing resident renderer; real tokens accepted only with capability; measured, clock-qualified pose only, no independent plant or fallback |
| Pi and PC displays | Explicit HIL operations and mandatory actual-backend/state strip; latest telemetry only, not an exact returned-frame join; no effector |

With the flag enabled, the existing serial entry point selects the new private
serial dispatcher *before* parsing legacy startup/scheduled commands or binding
legacy request/update ports. `tools.resident_hil_serial` also exposes that
composition explicitly. It stays unopened until an explicit grant-ID authorize
request passes. No enable, initialization, parameter, zero, calibration or
homing write is emitted. The mount must already have its separately reviewed
bench torque/reference setup. Actual motor readiness is not inferred from it.

The serial interface is loopback-only (25576). Admit/dispatch both check scope;
old unfenced producers have no operational endpoint. Only individually addressed
F1/encoder/step reads, F7 stops and scoped timed F6 writes are supported. Wire
attempts do not retry a resident timed command. Priority stops cancel pending
motion; an admission ACK is never stop/application proof. F6 completion requires
all configured addresses in the actual serial process and valid replies.

F6 encoding and `StepAnchor` were extracted/re-exported from the existing
implementation; no second motor protocol was added. Real feedback uses actual
query-start bounds, scales step counts into encoder coordinates, anchors only
with stopped evidence, cross-checks step/encoder agreement and both pitch
motors, and retains each axis's original acquisition time. No IMU or other
optional sensor is activated; this adapter's explicitly qualified feedback is
encoder-anchored steps. Measured rates derive from successive actual samples.

## Transitions

| Transition | Required action/evidence |
|---|---|
| Flag-OFF startup | Existing software-only behavior; real IPC refuses |
| Capability-enabled restart | Disabled/STOP UNCONFIRMED until explicit stopped recovery; an unopened replacement serial owner is not proof that old physical motion stopped; no saved grant or simulated substitution |
| Explicit Enable SIM HIL / Enable Camera real | Source named explicitly; current protected grant and exact owner/profile/source scope; physical Manual OFF, readable automatic OFF, centred fresh joystick, fresh E-stop clear, PC panel handback |
| Prepare | Inhibit old real output before physical preparation; confirm stop; query every address and anchor measured feedback; source preparation may wait with serial dispatch still fenced |
| Commit | Bind a new backend epoch and all controller/perception/required-renderer receipts; keep motion inhibited while source/pose/clock readiness is incomplete |
| First permission | Only after all receipts and controller readiness: refresh independent stop evidence and activate <=100ms serial/bridge permission; no movement merely from selecting HIL |
| Movement | New physical automatic/manual action, correct intent reason, fresh readable authority and limits; actual all-address wire completion precedes applied activity |
| Revoke/fault | Withdraw admission first, clear queued/applied activity, cancel motion and request individual F7/F1; confirmed stop -> disabled; unknown -> latched fault |
| Explicit software resume | Source & scene -> Simulator/Camera after revoke; recheck current-session stop proof, then full software transaction/new epoch and independent software origin |
| Unknown stop | Stay faulted; neither software-source selection nor restoring a process can clear uncertain wire; bench recovery and new evidence required |

Authorization and source remain separate. During an authorized SIM-HIL <- ->
Camera-real/processing change, quiesce/fence the old backend and retire old
source locks/history/ROI as the existing transaction requires. A grant can
survive only within its allowed sources/profiles. An out-of-scope request stops
and revokes instead of granting new authority. Standby requests revocation.
Renderer pose comes exclusively from the real backend in HIL: missing/stale
physical pose holds/withholds output, never integrates software motion. The
resident selection derives HIL pose mode; the renderer's legacy SIM overlay is
not a second authority selector. Ordinary source/processing actions create no
new grant and never restart the stack.

## Fault and panel matrix

| Trigger | Behavior |
|---|---|
| E-stop, unreadable/stale E-stop, panel/joystick fault | Revoke and stop; release never re-arms; a stale joystick cannot grant handback/manual movement |
| GPIO12 OFF/unreadable | Cancel all queued movement and priority stop; no manual, tracking, coast or idle-return; readable FIRE CTRL ON and a deliberate edge are required to resume |
| GPIO5 authority change | Stop/cancel the old authority's queued work first; a deliberate manual edge may resume only with readable FIRE CTRL ON, confirmed stop and a still-live grant/lease |
| Ordinary automatic/manual pause | New dispatch blocked, old tickets invalidated, all-address stop proved; resume needs a new deliberate panel action; expiry/fault during pause invokes R1, never a pause-resume shortcut |
| GPIO16/fire | Indication/recording only; never movement permission or an effector |
| PC panel takeover | Refuse/revoke real operation; physical Pi panel only, with PC E-stop still contributing |
| Invalid/stale feedback or encoder/step/pitch disagreement | Revoke/stop; no synthetic physical pose or moving re-anchor |
| Controller/perception/source-clock fault or required network loss | Revoke/stop, invalidate readiness; a missing target does not mask a clock/source fault |
| Coordinator/bridge/serial permit/owner loss | Independent lease/dispatch fences; no owner replacement replay; unknown stop stays faulted |
| PC/media loss during SIM HIL | Required renderer/source health and clock fault stop HIL |
| Optional PC viewer/recorder loss during Camera | Report separately; no new PC dependency for a healthy Camera/physical-panel loop |
| Service/host restart | New identities, no restored grant/enable/replayed command; explicit stopped recovery |

Safety lamp retains fresh **applied** simulated/gimbal tracking and the existing
manual exception; fire-control lamp retains visual-target availability; yellow
requires fresh measured feedback from **all** required motors. E-stop dominates.
Only GPIO12/16 share lamp-contact power. Preserve fresh sampling, unreadable
states, hysteresis, Quiet and watchdog behavior. A manual safety lamp alone is
not physical readiness. No GPIO output logic was changed by HIL metadata.

The mandatory strip distinguishes REAL/SIMULATED/DISABLED, HIL PREPARING/READY/
ACTIVE, DISABLED and FAULT / STOP UNCONFIRMED, with E-stop/fire still foreground.
Requested state stays separate from fresh applied-owner status. Stale bridge
status becomes UNKNOWN, never SOFTWARE or STOPPED. Receiver age/transit and
latest-versus-frame-join limitations remain unchanged.

## Sealed install/rollback

**Refuse normal sealed software maintenance while any owner is HIL-capable,
serial/physical activity or a real permission/session exists, or stop is unknown.**
Disabled real-capable ownership is not a fake. Do not silently revoke, switch
backend, retire a serial owner or use `scripts/deploy.sh` to work around refusal.
A separate reviewed bench maintenance action must revoke, prove stop, retire the
physical session/capability and restore software-only ownership. Then capture a
fresh sealed three-host plan. Rollback never restores a grant or starts a
previously inactive physical owner. Existing file/source/PID/capability gates
remain; unmanaged new serial entry points are also scanned.

## Evidence and remaining gates

`tests/test_resident_hil.py` qualifies the complete coordinator/controller/bridge/
serial dispatcher against an injected deterministic fake bus, including faults,
partial writes, every-address stop, panel pause/manual independence, source
handover, explicit software recovery, restart uncertainty and maintenance
refusal. Existing serial-fence/receipt tests exercise dispatch-time rejection.
The external [handoff report](/home/idcs/Desktop/project/deployments/handoff/codex-resident-hil-report.md)
records final focused and full local stage receipts and retained failures.

No fake-bus pass establishes physical stopping, motor enable/torque safety,
loaded dynamics, real serial/panel/network timing or actual display/video
handover. Follow [the hardware-day checklist](resident_hil_hardware_checklist.md)
and [demo SOP §3a](demo_sop.md) only after separate bench authority. Integrate
through review onto the current release branch; this older worktree is not a
release or a deployment receipt.
