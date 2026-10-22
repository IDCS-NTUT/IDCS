# Serial I/O service: current lifecycle

Cross-checked against `tools/serial_io_service.py` on 2026-10-11.
This describes code, not authorization to start hardware.

## Resident fence candidate (2026-10-22, not installed/selected)

`common.serial_io.runtime_fence` supplies strict real-scope permission/batch
contracts and checks both queue admission and immediately before wire dispatch.
The latter hook is optional in `_process_command` and is exercised only through
an injected fake-bus composition, `jetson.motion.serial_runtime.ResidentSerialQueue`.
There is no new main, public permit RPC or unit flag selecting that component;
the installed serial service still uses its existing legacy IPC. The real MKS
backend/authorized serial composition remains pending. Passing these tests does
not mean the production endpoint already rejects every unscoped legacy producer.

The candidate requires a fresh serial process session, explicit bridge/token
scope and short local leases; activation requires independent F1 stopped-status
samples for every configured motor, queried after actual prior motion writes.
An enqueue or F6 ACK cannot create those samples. In-flight/unknown writes block
handover, expiry/revoke withdraws dispatch permission, and only configured F7
cleanup or limited read queries can bypass motion admission. Timed F6 is required,
with an explicit adapter timer ceiling; that ceiling and the stopped-sample age
policy are not firmware/mechanical-stop qualification or a clock-drift bound.

Scoped tickets cannot run without their fence, obsolete batches are replaced
with terminal receipts, and a revoked/stale/foreign/tampered command never reaches
the injected bus. Each scoped write has one attempt; driver retries cannot replay
motion after its dispatch check. Missing actual write-completion time latches
wire uncertainty rather than borrowing legacy publication time. Versioned
`SerialRuntimeOutcome` on `serial.runtime.<target>` preserves full token/bridge/
serial scope separately from unchanged V1 events. Command IDs include a full
batch-scope digest so coordinator restarts cannot collide at equal counters.

Windows/PC/Jetson106 focused tests passed using fake buses, recorded explicit
status/ACK bytes and deterministic clocks. No serial port, GPIO, parameter,
enable/homing/calibration operation, physical service or firmware probe ran.
Actual reply provenance, timer bounds, real pose anchoring and authorized
real-backend integration remain separate pending gates.

## Ownership

The managed Jetson `idcs-serial.service` is the sole physical RS485 owner,
configured for `/dev/ttyCH341USB0`. `gimbal_bridge` submits serial IPC commands
and consumes replies; the production Pi `rpi.runtime_control` publishes panel
state only. Direct-bus diagnostic tools and legacy command producers still
exist, but must never run alongside managed bus/control owners.

The standing repaired-wiring/all-motors-answer gate in `AGENTS.md` applies.
Installing a unit or passing `--check` does not authorize activation.

## Startup and readiness

The service loads configuration, creates IPC sockets, opens `RS485Bus`, and
queues configured startup commands before recurring work. The checked-in base
startup list is stop/query, not automatic motor enable, calibration or zeroing.
Enable/ACK checks and separately authorized initialization belong to the bridge.

`--check` strictly parses every requested configuration layer, rejects missing
overlays and duplicate keys, lists the startup/schedule entries, then exits
without opening sockets or serial. It neither probes hardware nor confirms
all axes are ready. See the R1 follow-up in the
[review](codebase_review_20261011.md).

A command enqueue acknowledgement proves admission, not port health, a firmware
reply or physical movement. There is no implemented general `serial.health`
publication or successful ping-based motor-readiness contract.

## Runtime and shutdown

One selected command is dispatched per loop iteration. Reads/writes are
blocking, with bounded per-command handling; the loop returns to IPC between
commands. Emergency preemption, latest-wins motion and stale filtering are
described in [scheduling](serial_io_scheduling.md).

On orderly stop, the serial context closes and remaining queued commands receive
cancelled terminal events. **The service does not drain the queue to hardware
or automatically send stop/disable on shutdown.** The bridge owns its stop and
release sequence and must stop while serial IPC is still available. Firmware
timed-command expiry provides another boundary; abrupt crashes must not be
represented as a guaranteed graceful shutdown.

Reply timing, terminal execution events and latest actuation snapshots are
implemented. They distinguish admission, wire transmission and reply outcomes;
none proves mechanically correct movement. See [IPC](serial_io_interface_design.md)
and [inventory](serial_io_inventory.md).
