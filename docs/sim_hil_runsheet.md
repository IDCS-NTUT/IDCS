# HIL bench run sheet: camera first, then SIM (tuned gains, single-motor pitch)

## Session order (user, 2026-11-23)

1. **Manual movement** (Camera real HIL): manual on (GPIO5), FIRE CTRL on, joystick slews (<= 0.5 rad/s,
   2 rad/s^2). Check both axes move the right way and stop when the stick centres or FIRE CTRL goes off.
2. **ROI lock on a stationary target**: Menu -> Select ROI -> box -> lock (SOP). Automatic, FIRE CTRL on.
   Switch to manual, slew the gimbal a little off the target with the joystick, switch manual off (motion
   pauses), then re-arm automatic with FIRE CTRL off -> on, joystick centred, and watch it return: the step
   response on the real camera.
3. **ROI on a slowly moving target**: the gimbal follows. No distance estimation: an ROI target has no
   class size, so the controller aims the camera centre at it (no laser parallax).
4. **SIM HIL** (Single, Fast, Swarm) as below, if time allows.

The grant's sources must include `camera` (and `sim` for step 4): `--sources camera,sim`.

Purpose: validate the 2026-11-23 gains (Kp 2.5, feedforward 1.0 / predict 0.5 / sigma 8, 1 rad/s, 2 rad/s^2)
with SIM targets driving the real gimbal. Needs the user **at the panel** for the whole run: movement
permission comes only from the physical FIRE CTRL / manual switches (a LAN message cannot grant it).
Release: candidate13 or later (the motion owner must report `panel_session`; candidate12 does not).

## Before (Claude, announced)

1. Pause the PC training (the SIM renders on this PC): `systemctl --user stop yolo26n-1280-resume`
   (it saves every epoch; resume with `systemctl --user start` afterwards).
2. Motors: all three answer; pitch level by the inclinometer; B/A mirror error small.
3. A out of the hold (the grant drives yaw 1 + B 3 only): `jetson/tools/pitch_hold_share.py off`.

## Enable HIL capability (bench step, restart tier)

4. Overlay `resident_hil.enabled: true`, restart the participating owners (controller, bridge, operator agent,
   Pi panel runtime). Check the motion owner status: `real_capable: true`, `hil_state` disabled, stopped.
5. Start the serial service (`idcs-serial`); verify its config (115200, addresses 1 and 3 reachable) and that
   its status answers with a `serial_session`.
6. Real-bus marker: root-owned regular file, mode 0640: `/run/idcs/real-bus-authorized`.

## Grant (user attests, Claude assembles)

7. `python3 tools/hil_grant_draft.py --sources camera,sim --calibration-evidence <levelling record>
   --qualification-evidence <gains runs.jsonl> --attest-wiring-repaired --attest-every-motor-answers
   --attest-loaded-stop-qualified --out /tmp/hil-grant.json` (only after the user confirms each attestation).
   It refuses and lists what is missing until every session exists. Review the printed grant together.
8. Install: root-owned, group idcs, mode 0640 at `/run/idcs/resident-hil-grant.json`. Expires within the hour.

## Run (user at the panel; panel and menu otherwise untouched)

9. FIRE CTRL OFF, joystick centred, manual off. Menu: Enable Camera real (steps 1-3) or Enable SIM HIL
   (step 4), confirm. Then FIRE CTRL ON
   (the deliberate edge) in automatic.
10. Simulator scenarios, ~3 min each: Single, Fast, Swarm. Claude logs controller telemetry (bearing error,
    on-target, commands), frame age, HIL state and slip warnings; the operator watches the gimbal.
11. Stop at once (FIRE CTRL OFF / E-stop) on: unexpected motion, a guard or fault, a slip warning, noise.

## Pass criteria

- No fault, revoke or guard trip during the three scenarios; no slip warning.
- Frame age at decision p95 within the 175 ms gate.
- Tracking at least as good as the software SIM baseline on the same scenarios (bearing error p50/p95,
  following HIT/BREACH counts), with no oscillation at stops.

## After

12. Menu: Revoke HIL; FIRE CTRL OFF. Remove the grant and the marker; stop `idcs-serial`; overlay
    `resident_hil.enabled: false` and restart the owners; check the system is back in standby.
13. A back in the hold: `jetson/tools/pitch_hold_share.py on`. Resume the PC training.
14. Archive the logs and telemetry with a manifest (keep all hardware test data).
