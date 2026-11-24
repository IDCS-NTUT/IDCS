# IDCS operations runbook (operator + agent)

Status at writing: release `f5-simhil-20261124-candidate49` (+ dev-tree fixes, to be sealed as candidate50).
Verified 2026-11-24 end to end with scripted panel controls from power-up: guided check, Camera real manual,
SIM HIL Swarm automatic (17 eliminated / 1 breached in 60 s), SIM manual. Camera ROI lock needs light (open).
History and evidence: `docs/journal.md` on branch `claude/system1-threat`. Data: `/home/idcs/Desktop/project/DATA/README.md`.

## 1. System map
| Host | Address | Units | Role |
|---|---|---|---|
| PC (desktop, active now) | 192.168.0.1 | user: idcs-ui, idcs-pc-mode-agent, idcs-sim-runtime, idcs-hud-relay, idcs-pc-recorder, idcs-repair | UI + PC panel window, SIM renderer, recording |
| PC (laptop) | 192.168.0.4 | same | second PC host (deferred in current plans) |
| Jetson Orin | 192.168.0.5 | system: idcs-perception, idcs-controller, idcs-bridge, idcs-serial, idcs-operator-agent, idcs-recorder, idcs-repair | perception, control, motion, RS485 |
| Pi | 192.168.0.3 | user: idcs-manual (panel), idcs-operator-display (menu/HUD) | physical panel + display |
All under `idcs-runtime.target`. ssh: `ssh -i ~/.ssh/id_ed25519_lan idcs@<host>`; Jetson has passwordless sudo.
Releases: `/home/idcs/Desktop/project/IDCS-releases/<release>` on every host (Jetson/Pi keep installed + rollback only).

Motors (RS485 `/dev/ttyCH341USB0`, 256000 baud, MKS SERVO42/57D, F5 position mode):
- yaw = address 1 (57D). Envelope yaw sign -1 (motor +counts turn the camera left). Yaw has ~4 deg lost motion at
  every reversal (hardware, pending adjustment) -> yaw Kp kept at 1.2.
- pitch = address 3 (B) drives alone; address 2 (A) is disabled (shaft free) automatically by the serial owner.
  Pitch travel -10..45 deg; yaw free. Pitch Kp 7.0 (tuned 2026-11-24).
- Never: firmware homing (91H), raising motor current, acceleration byte 0 on pitch. 92H re-zero only on request.

## 2. Safety model (user decisions 2026-11-24, "soft mode")
- The guided panel check at the first HIL enable after power-up is the grant, valid until power-down.
- Kept: E-stop + panel-link freshness (the E-stop is a digital state over the network), the FIRE CTRL arming
  gesture, one command dead-man (50 ms intents), per-axis travel. Everything else warns and holds; nothing latches:
  one Enable (or the next command) recovers. After an E-stop the arming gesture is always required again.
- FIRE CTRL (GPIO12) gates every movement incl. manual; MANUAL (GPIO5) selects manual/automatic.

## 3. Normal operation (panel and menu only)
1. Power on everything. Services start by themselves (1-2 min). A banner "MODE LOST IN RESTART" appears:
   acknowledge it (Pi ack / PC: K or joystick click). Real-motor modes are never restored automatically.
2. Source (software, no motors): Menu -> Operations -> Source & scene -> Camera, or Simulator -> Single /
   Fast target / Swarm -> Confirm.
3. Real motors: Menu -> Operations -> Enable Camera real / Enable SIM HIL -> Confirm. First time after
   power-up the guided check runs: Press E-STOP, Release E-STOP, FIRE CTRL OFF, ON, OFF, Manual ON, OFF,
   centre the joystick (each held 0.3 s, 30 s per step) -> "HIL READY".
4. Manual: MANUAL on, FIRE CTRL on, joystick (rate control).
5. Automatic: MANUAL off, joystick centred, FIRE CTRL off -> on (the edge arms). The gimbal follows the selected
   target. With no target it returns to the pose where the session started (can be a large swing).
6. Camera ROI: Targets -> Tracking mode (toggles YOLO <-> ROI), Box size (Large helps), Select ROI. MANUAL on,
   FIRE CTRL off = selecting (joystick moves the box) -> FIRE CTRL on = lock -> MANUAL off with FIRE CTRL on =
   automatic follow. Release ROI ends it. Needs light and texture (>= 8 features in the box).
7. Stop: FIRE CTRL off (motors hold), E-stop, or Menu -> Operations -> Revoke HIL.

## 4. Situations and fixes
| Symptom | Cause | Fix |
|---|---|---|
| Enable refused "panel test not passed since power-up" | Jetson rebooted (grant lives in /dev/shm) | Run the enable from the menu: the guided check follows |
| SIM HIL enable hangs, later "prior PC acknowledgement still pending" | PC not HIL-capable (session drop-ins missing on this PC) | On the PC: `cd IDCS-releases/<rel> && venv/bin/python3 tools/hil_session.py enable --role pc`, then on the Jetson `sudo systemctl restart idcs-perception` (see next row) |
| "input branch quarantined: sim" / SIM shows no video | the PC SIM renderer restarted; perception quarantines its SIM input until restart | Jetson: `sudo systemctl restart idcs-perception`, then choose the source again |
| SIM HIL tracks nothing (idle_return) | gimbal far from yaw 0 (SIM world is fixed to the gimbal zero) | Manual slew to yaw ~0, pitch ~0, then automatic |
| Swarm/SIM tracks nothing, HUD "VISUAL LOCK" | Tracking mode still ROI from a camera session | Targets -> Tracking mode -> YOLO |
| ROI "seed lacks texture" / "insufficient feature spread" | dark or plain scene | lights on, Large box, aim at printed/edged objects |
| HIL dropped / motors hold unexpectedly | stall, late permit, link glitch | Enable again (soft mode re-arms); check logs (section 5) |
| Frame age high (> 175 ms p95), perception < 55 fps | CPU contention or long perception uptime | check core split (section 5); restart idcs-perception |
| Yaw swings past targets / oscillates | yaw lost motion (hardware) | keep yaw Kp 1.2 until fixed; re-run yaw sysid after |
| Pitch drifts up on every enable (old) | fixed 2026-11-24 (hold reuses last target) | - |

## 5. Agent checks (read-only unless stated)
- Status: Jetson `bin/python3 /home/idcs/gate1/bench-tools/hilop.py status` or PC `tools/bench/opcmd.py status`.
- Logs: `sudo journalctl -u idcs-bridge -u idcs-serial -u idcs-operator-agent -u idcs-controller --since -5min`;
  `[soft-check]` lines = warnings that used to be faults; `[activity]` (bridge, every 5 s) = applied-command
  evidence (`inactive_expired` should be small while tracking).
- Core split: `taskset -cp $(systemctl show -p MainPID --value idcs-perception)` -> 0-2; bridge, controller,
  serial, operator-agent -> 3-5 (set by the HIL session drop-ins).
- Performance: `tools/bench/measure.py 15 tag` (perception fps, frame age); SIM metrics `tools/bench/sim_check.py`.
- Anything that moves motors: announce first; scripted runs use tools/bench/op.py with the PC UI swapped out
  (`tools/bench/ui_rec.sh start|stop`).

## 6. Releases, install, rollback
- Code: worktree `IDCS-wt-candidate11-20261122` (branch candidate11-f5-baud-20261122). Journal: worktree
  `IDCS-wt-system1` (branch claude/system1-threat). Never push. Commits end with the Co-Authored-By trailer.
- Sealing: `tools/bench/release.sh PREV_N PREV_REL N REL` (stage from the previous stage script in
  `deployments/handoff/candidateN-YYYYMMDD/`, seal `deployments/managed/<REL>-sealed/four-host-plan.json`,
  `tools/pc_host_cutover.py --plan ... --action check|activate`, then HIL session drop-ins Pi -> PC -> Jetson).
  Then `tools/bench/interrupts.sh <REL>` and `sim_check.py` on the sealed release.
- Rollback: activate the previous sealed plan (`--action rollback` or activate the older plan); the Jetson/Pi keep
  the installed release and one rollback target; the PC keeps all.
- Dev tree (Jetson, fast iteration): `tools/bench/devsync.sh <REL> <units>`; `devoff.sh` / `teardown.sh` remove it.

## 7. Laptop (second PC host) — returning 2026-11-25
- Current sealed plans have `deferred_pc: laptop` (desktop active since candidate28). Bringing the laptop back
  needs a full four-host plan with both PCs (the stage script with the laptop present) and the selection of the
  active PC; the Pi accepts the PC panel/UI only from the selected active host.
- On the laptop after install: `tools/hil_session.py enable --role pc` (SIM HIL needs it), then restart
  idcs-perception on the Jetson once (renderer restart quarantine).
- The laptop's Claude session does not share this PC's memory: CLAUDE.md in the repo and this runbook are the
  hand-over; data stays on the desktop (`/home/idcs/Desktop/project/DATA`, reachable over ssh).
