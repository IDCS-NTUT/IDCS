# Bench tools (agent-side; written on the 2026-11-22..24 bench sessions)

Not part of the runtime. They drive and measure the system the way an operator would, for verification and
analysis. Run PC-side tools from an installed release tree with `PYTHONPATH=.` (or `PYTHONPATH=.:tools/bench`),
using `/home/idcs/Desktop/project/venv/bin/python3`. Jetson-side tools are copied to
`/home/idcs/gate1/bench-tools/` and run with `/home/idcs/Desktop/project/bin/python3`.
Announce every run that moves the motors before starting it (they are real motors; FIRE CTRL / E-stop rules apply).

## Scripted operator (PC; panel + menu exactly as the operator uses them)
- `op.py` - library: `Op()` sends PC-panel states continuously (control, estop, manual, auto = FIRE CTRL,
  joystick), presses menu keys (`m`, `up`/`down`, `enter`, `esc`, `ack`), reads the Pi's menu view back
  (`o.menu()`, `o.view()`), `o.goto('Operations','Enable SIM HIL')`, `o.confirm()`, `run_panel_check(o)`
  (follows the guided startup check), `manual_moves(o, tag)`, `slew_to(o, yaw, pitch)`, `pose()`,
  `roi_snapshot()`. The PC UI service also sends panel input: stop it (`systemctl --user stop idcs-ui`) or swap
  it with `ui_rec.sh start` while scripting.
- `ui_rec.sh start [tag] | stop` - swap in a --no-panel UI and screen-record it (evidence video).
- `grab.py out.png` - capture the UI's video area as a 1280x720 frame.

## Verification
- `sim_check.py --hil on|off [--scenes single,fast,swarm]` - per scene: tracking fraction, yaw/pitch error
  p50/p95 (mrad), frame age, swarm score, HIL state, safety; arms FIRE CTRL from the PC panel.
- `camera_lock_test.py --targets-json t.json [--sweep]` - camera ROI auto-lock test (seed, FIRE CTRL, hold,
  release) with per-frame tracked-box error; `--sweep` = open-loop joystick sweep with the lock held.
- `pick_targets.py out.json pitch_rad [box]` - pick textured ROI candidates from the current view (HUD masked).
- `interrupts.sh <release>` - restarts/link drop/E-stop/re-arm recovery test (small yaw moves).
- `measure.py <s> <tag>` - perception fps, receive->observe, controller frame age; `percfps.py` (perception only).
- `intent_lat.py <s>` (Jetson) - controller intent delivery latency and remaining lifetime.
- `yaw_sign_check.py`, `pitch_sweep.py`, `goto_pose.py yaw pitch out.jsonl` - joystick moves via the PC panel.
- `imu_record.py out.jsonl <s>` (Jetson) + `smooth_imu.py` - pitch-stage IMU recording and ripple analysis.

## Direct bus (Jetson; stop idcs-serial first, restart it after)
- `motor_enable.py <addr> on|off`, `pitch_to.py <counts>`, `pitch_direct.py` - single F3/F5 moves with reads.

## Release / dev-tree workflow (PC; see docs/operations_runbook.md)
- `release.sh PREV_N PREV_REL N REL` - stage the next sealed release from the previous stage script, activate on
  all hosts, apply the HIL session (Pi, PC, then Jetson). `devsync.sh REL units...` / `devoff.sh` /
  `teardown.sh REL` - Jetson dev-tree drop-ins for quick iteration.
- `hilop.py enable|status|revoke|paneltest` (Jetson) - operator-agent commands without the menu (diagnostics).
