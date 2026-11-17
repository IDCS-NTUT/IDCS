# MKS stall detection and bounded end-stop calibration

Status: offline source/fake/PTY qualification only (2026-11-17). Wiring hold,
SIM-only restriction and all existing bench gates remain in force. This document
is not permission to open serial, move, change parameters or run HIL.

## Manual and protection decision

Reference: [MKS V1.0.9](MKS%20SERVO42%2657D_RS485%20User%20Manual%20V1.0.9.pdf),
sections 5.2.3 (printed p37), 5.4.1-4 (p47-49), 9.2.2-3 (p75), 11.3.1 (p87).
3E is a payload-free read, response 00 clear / 01 stalled. 3D releases the
latched stall and is a write; it remains forbidden to the first-contact and
resident runtime interfaces. 88 enables overcurrent/locked-rotor protection;
a trip shuts down the driver and releases the shaft. 9D independently enables
position-deviation protection: enable byte, uint16 time (~15 ms units), uint16
error count (28000 = 360 degrees). Either enabled protection can release torque.
9D error counts are not the 16384/rev F4/31 encoder coordinate units.

Decision: **pitch A/B: 88 disabled; 9D disabled until separately qualified**.
Use 3E detection and the existing controlled F7 stop with a latched software
FAULT. Automatic limp release under gravity is unsafe without a mechanical
brake/support. Software envelope and projected stopping margin remain primary.
**Yaw: 88 recommended enabled as secondary protection only after the bench
confirms releasing that assembled load is safe**; it is not a travel limit.
Yaw 9D remains disabled pending an explicit response-window/error/load study.
No code here writes 88 or 9D or changes installed parameters. Inspection,
configuration approval, raw ACK and observed behaviour belong to the bench.
Before any approach, prove 3E reliably asserts with the chosen protections;
the manual's flag description alone is not evidence for this firmware/load.
If it does not assert with pitch protections off, do not approach an end stop:
qualify an independent trip/support strategy first. Never enable a torque-
releasing protection to make this test pass on unsupported pitch.

Firmware noLimit homing uses 90/94/91 and Hm_ma. **Never invoke firmware homing**:
the retained bench finding is an endless 91 search that F7 failed to stop;
only F3 0 stopped it. Hm_ma applies to that firmware mode, not our F4 approach.
The new procedure has no firmware homing/zeroing opcodes. It reduces current
with 83 (uint16 mA followed by 00: volatile, success reply 02), not Hm_ma.

## Read-only diagnostic and resident runtime

First contact now reads only F1, 31, 33, 3E for every required address, independently
in every round. 3E is unsigned, only 00/01 accepted; a 01 is retained as a valid
stall observation but fails readiness and requires bench recovery. 3D, 88, 9D,
all payloads and every other opcode are rejected before channel access. No
startup/shutdown stop, enable, clear or parameter write is added.

Resident HIL remains default-off and separately bench-granted. The sole serial
owner polls 3E with each encoder/step round (nominal 20 ms when the queue drains),
with 10 ms transaction budget and no retry. Query-start time bounds freshness.
All required addresses need fresh zero flags within the existing bench envelope's
feedback_max_age_ns before activation/motion and before serial dispatch ticks.
Missing/malformed/out-of-time/stale flag evidence revokes the grant and queues
all-axis F7 plus independent F1 stop verification. Motion cannot starve the
poll indefinitely: stale flag evidence prevents another dispatch. Actual loaded
round-trip/queue cadence must fit the approved feedback budget at the bench.

A 01 revokes authority, cancels queued motion, stops all axes including both
pitch motors, and latches resident FAULT. Clearing a physical flag, fresh panel
samples or permit renewals never re-arm it. No automatic 3D, F3 disable or
simulated-pose fallback. Fresh explicit stopped recovery/new bench grant is
required under R1; an old revoked grant stays invalid. F7 failure/unknown stop
remains STOP UNCONFIRMED; never claim torque or physical stop from an ACK.
F7 is the existing approved controlled runtime stop for ordinary bounded motion;
the firmware-homing failure is addressed by prohibiting that mode entirely.

## Calibration implementation and gate contract

`common/gimbal/endstop_calibration.py` has no CLI, port opener, bus factory,
resident hook, service action or implicit startup. `CalibrationWire` accepts an
already-exclusive deadline-aware byte channel; fake and private PTY tests exercise
the actual FA/FB checksum codec. A future separately authorized bench owner must
supply that channel and an `authorize(request)` hook, retaining approval identity
and evidence. It must not connect this class to a live owner as readiness work.

`CalibrationAxis` specifies measured coordinate sign, gearing, zero, required
individual address and explicitly reduced/normal current. Encoder units are
16384/rev. Yaw is one motor; pitch MUST be A/B together with measured opposing
signs where applicable. `CalibrationBounds` has no defaults: explicit step,
backoff, inner margin, distance cap, max steps, RPM, acceleration, total deadline,
step deadline, reply deadline, all-member stop budget and pitch-skew limit.
Conservative software ceilings (5 RPM, 256 counts/step, 120 s session, 1 revolution
travel) are ceilings only, **not approved bench values**. Bench limits must be
smaller when needed. Hard deadline includes time spent awaiting user approvals;
expiry after an approval causes abort before another movement command.

Each authorization request contains a sequence number, phase, complete axis
inventory, exact proposed wire commands, session deadline and mandatory supported-
load indication. Only literal True approves. Initial approval preauthorizes
bounded emergency F3 0 for every member; abort never waits for another prompt.
Before each reduced-current write, paired enable, approach step, 3D clear, paired
backoff enable, backoff step and artifact storage, obtain separate user approval.
An approval of a paired step covers its two explicitly listed sequential writes;
the bus cannot make them simultaneous. Check measured pitch skew each poll and
stop both on a partial write, either trip, missing reply or divergence.

Sequence: initial supported F3 0; volatile reduced current; reject an existing
stall; slow small F4 steps in the negative direction; poll 3E and encoder/F1
until stopped or trip. A trip immediately sends bounded F3 0 to the group, then
reads encoder, obtains approval to clear the stall (3D), confirms clear, obtains
backoff enable/step approval, backs off and disables again. Repeat positive end.
Commanded and measured displacement caps, max-step count, per-step/session
hard deadlines and finite poll counts prevent an endless search. Polls accept
F1 moving 2/3/4 while waiting; homing/unknown states abort. There are no retries
of motion, no retry of a failed F3 stop, no success artifact on failure and no
reuse/rearm of the single-use procedure. Every F3 stop attempts both pitch
members even if the first fails. Lost stop is reported as STOP UNCONFIRMED and
requires the independent bench stop/support path.

The complete successful result stores both encoder endpoints, measured transform,
raw codec events/timestamps, requests, bounds, SHA-256 and an envelope at least
margin_counts inside both stops. Backoff must move away; an empty interval or
empty pitch intersection fails. The result never marks hardware qualified.
`with_calibrated_envelope` is a pure builder: requires reviewed yaw and paired-
pitch artifacts, checks digests/coordinate transforms, intersects pitch limits,
and narrows the existing HilEnvelope. It changes no configuration or grant.
Review, qualify and seal that new envelope/calibration digest before granting HIL;
retain the original envelope and artifacts. Reduced current is not automatically
restored; finish disabled and ask the user to authorize any later settings.

The codec validates framing/checksum/address/function/length, reads the exact
bounded response and rejects immediately available trailing bytes. Like the
existing protocol it cannot distinguish a delayed matching duplicate with no
nonce; no retry or assumed freshness repairs that limitation. Wire timing,
physical direction, supported F3 release and true stall assertion must be proven
at the bench. A fake or PTY pass cannot establish these facts.

## Bench SOP additions (each requires explicit user authorization)

1. Gate 0: user confirms repaired wiring, independent supported pitch load,
   reachable effective E-stop, clear travel and all assembled addresses/firmware.
   Do not omit the historically silent address 2. No serial opening tonight.
2. Gate 1: separate read-only approval, exclusive owner, multiple F1/31/33/3E
   replies per motor, no movement, 3E clear. User confirms every motor answers.
   A stalled/missing address fails; never issue 3D from the read-only tool.
3. Gate 2: review protection decision, measured signs/gearing/zero and coupling,
   reduced current, smallest representable F4 step/speed, total/measured distance,
   timeouts, skew allowance, backoff/margin, independent stop and supported F3
   torque release. Independently qualify flag assertion at the chosen protection
   settings and F3 stop effectiveness. No unspecified/TBD field permits approach.
4. Gate 3: user attends every requested phase and approves its exact commands.
   One conservative direction/step at a time. Abort on unexpected direction,
   stress, skew, missing reply, timeout or stop failure. No retry after a fault.
   Verify physical stop and support before approving clear/backoff/re-enable.
5. Gate 4: review both endpoints, backoff observations and inner envelopes;
   user explicitly approves storage. Build/seal the new software envelope and
   qualify envelope refusal, stall FAULT, all-axis stop, loaded stop time/distance,
   dropped/corrupt replies, process/link/panel loss and explicit recovery.
   Measure runtime 3E cadence under loaded serial traffic; no automatic rearm.
   Only later separately granted HIL may use the envelope. Retain all failures.

Record user authorization, host/release/config/model/plant identities (model and
plant N/A for wire-only fixtures), dirty state, addresses/firmware/load/support,
exact bounds, coordinate transforms, monotonic request/reply times, raw bytes,
physical observations, stop evidence, result/digest and artifact paths per gate.
