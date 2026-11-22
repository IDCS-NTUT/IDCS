# Resident HIL hardware-day checklist: demo SOP insertion draft

Referenced by [demo SOP §3a](demo_sop.md).
Status: **hardware qualification pending, 2026-11-14; no hardware work authorized**.
Option A and R1 are approved for offline software implementation; see
[resident HIL design](resident_hil_mode.md). This checklist is not an
activation recipe or evidence of physical qualification.

## Gate 0: user and bench authority

- User physically attends, inspects repaired panel/motor/RS485 wiring, supports
  the load, clears travel and holds a reachable independently effective E-stop.
- Record the explicit wiring-repair confirmation. The present hold still
  prohibits opening serial. Before first contact, obtain a **separate explicit
  user authorization for read-only bus diagnostics**, with motion authority
  disabled; do not interpret this checklist as that authorization or as the
  all-motors-answer confirmation.
- Inventory the actual assembled required addresses; repository defaults are
  yaw 1, pitch A 2, pitch B 3. Address 2 failed after the wiring disturbance.
  Do not drop an address or silently select pitch-A-only to pass the gate.
- Record motor/firmware revisions, load, gearing/signs, mechanical travel and
  current coordinate references. No firmware homing, encoder-zero write,
  calibration movement or persistent parameter write is a readiness action.

## Gate 1: first contact, no motion

- Confirm exclusive ownership: no bridge/controller/HIL/direct-bus client may
  compete with the one explicitly authorized read-only diagnostic owner.
- Use an audited read-only allowlist, individually addressed F1 status plus
  encoder/step reads as appropriate. No enable, stop write, timed motion,
  broadcast/group write or startup parameter sequence is allowed in this gate.
  The current serial service's base startup sends F6 stop writes, so starting
  it is **not** a read-only first-contact procedure. The isolated
  [read-only diagnostic](rs485_first_contact.md) omits those startup writes and
  rejects non-read requests at dispatch; its offline qualification does not
  authorize opening a physical port.
- Record multiple independently received valid replies per required address,
  actual request/reply times, raw status, encoder/step readings and errors.
  No queue ACK or another motor's reply qualifies a silent address.
- Observe no movement and stable plausible feedback from all motors. Missing,
  corrupt, inconsistent or intermittent replies fail the gate. Stop diagnostics
  and return to the user; do not retry by enabling, homing or moving a motor.
- The user confirms **every required motor answers** and separately authorizes
  the next physical qualification stage. Journal both confirmations and evidence.
  Diagnostic permission alone is not movement permission.

## Gate 2: review the smallest safe motion envelope

- Choose explicit user-approved axis, direction, rate/F6 level, acceleration,
  duration, displacement limit, start pose, hard travel margins and total trial
  deadline for the assembled load. These values remain **TBD at the bench**;
  the old unloaded 0.8 rad/s cap is not a safe first-move prescription.
- Check actual speed quantization: a sub-floor request may round to zero or
  the first nonzero F6 level. Compute the worst displacement including timer
  resolution, outstanding wire latency and stopping distance. Refuse if the
  smallest representable pulse exceeds the approved envelope.
- Verify pitch coupling/signs and both pitch replies without independently
  fighting coupled motors. Support the load before enabling; decide whether
  torque release is safe. Establish coordinate alignment from measurements,
  without automatically copying SIM zero or issuing firmware homing.
- Confirm user-approved stop/expiry acceptance bounds and independent stop
  protection. They are unqualified today. No motion test proceeds with an
  unspecified envelope, unknown reference, unsafe release or failed E-stop.

## Gate 3: one bounded move, stop, inspect

- Start disabled with physical Manual OFF, readable automatic gate OFF,
  centred stick and fresh E-stop input. Keep PC panel control unavailable.
- In the separately authorized hardware session, issue only the reviewed
  single smallest bounded pulse. No automatic tracking, idle return, repeated
  sweep, source handover or homing in this first movement test.
- Observe physical direction/travel, independent step/encoder agreement,
  both pitch motors, absence of slip/vibration and actual wire/reply timing.
- Stop and independently confirm every required motor stopped using fresh
  post-write status and physical observation. Test revocation/E-stop and
  firmware timeout only in subsequent individually approved bounded trials.
  A successful F6 ACK does not qualify stop or tracking accuracy.
- Abort immediately with the bench E-stop for unexpected movement/direction,
  envelope exceedance, lost/uncertain reply, encoder/count disagreement,
  pitch divergence, mechanical stress, stale authority, fault or loss of link.
  Unknown stop remains STOP UNCONFIRMED; never declare software fallback safe.
- Retain raw evidence and failed results. No automatic retry or re-arm; the
  user diagnoses and explicitly authorizes recovery.

## Gate 4: later qualification before a demo claim

- Prove loaded timer expiry, independent stop effectiveness/stopping distance,
  every required-address stop, lost permit, controller/bridge/serial crash,
  panel/network loss and restart without motion replay/re-arm.
- Measure the real 100 ms health/serial renewal path and per-axis feedback
  timing under load. Do not substitute the 300 ms software-SIM policy.
- Complete tuning_procedure.md's applicable loaded gates on the frozen release;
  retain the configuration, calibration, plant/model and evidence hashes.
- Then qualify manual/automatic authority, GPIO12 OFF/unreadable, GPIO5 manual,
  GPIO16 indication-only, E-stop dominance and lamps at the physical panel.
- Finally exercise explicit software <-> HIL and SIM-HIL <-> Camera transitions
  with confirmed stops, measured-pose continuity, no synthetic physical feedback,
  no source-driven arming and explicit new authorization after faults/restarts.
- Verify update/rollback refusal during HIL, successful software-only handback,
  then full demo path checks and soak. Unpassed paths are omitted from the demo.

For each gate retain date, user grant, exact release/dirty state, resolved
configuration, addresses/firmware/load/envelope, clock domains, raw command/
reply/encoder records, observations, stop result, pass/fail and artifact path.


## Stall / end-stop supplement (offline implementation, gates still pending)

Follow [MKS stall and calibration SOP](mks_stall_calibration.md). Include 3E in
Gate 1, require clear flags and retain 01/unknown/missing replies as failures.
3D is maintenance and never a read-only readiness action. Review 88/9D torque
release per axis: pitch prefers detect-and-controlled-stop; independent support
is mandatory for any F3-disable calibration stop. Firmware homing 91 is forbidden.
Bound every approach/backoff and approve each exact paired pitch step; prove
F3 stop and stall assertion before any approach. Store both ends only after
successful backoff and review; seal a software envelope a margin inside. Gate 4
must prove stall -> all-axis stop + latched FAULT, missing/stale flag fail-closed,
failed stop -> STOP UNCONFIRMED, and no automatic rearm or physical fallback.

## F5 lead-target actuation supplement (offline implementation, gates still pending)

`HilEnvelope.actuation: f5_lead` (the default since 2026-11-22; `f6_timed` remains) streams MKS F5H absolute-by-axis
targets: target = measured axis position + rate x `runtime_ms`, clamped inside travel minus
the stop/feedback-age margin; zero rate holds position; each activation starts with a 150 ms
null move that faults on any motion (commit 18f73e29, fake-bus tests only). Run only after
Gates 0-2, with the same envelope, one axis at a time, E-stop in hand:

1. **Frame check, no motion (Gate 1 extension):** after power-on, read 0x31 on every axis twice;
   values stable. Record them. The F5 zero must equal the 0x31 frame: the null move proves it.
2. **Null move (Gate 3 extension):** activate in `f5_lead`, rate 0 for >= 1 s. No axis may move
   more than 10 counts; otherwise stop, record, stay on F6.
3. **Update blending:** constant small rate on one axis for 2 s, then a step to a second rate.
   Log 0x31 at >= 50 Hz. Pass: no stop-go (velocity never drops near zero between updates);
   record command-to-motion latency and any jerk at each update.
4. **Self-stop on lost commands:** at a small rate, stop sending (no F7). The axis must stop
   within rate x `runtime_ms` + the measured deceleration distance; record the distance.
5. **Limit approach:** command toward a travel limit; the axis must stop at limit - margin
   without overshoot beyond the recorded stop distance.
6. Decide F5 vs F6 for tuning from 3-5; tuning stages run on the chosen actuation only.
