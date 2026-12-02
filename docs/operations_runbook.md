# IDCS operations runbook (operator + agent)

Status 2026-12-02: installed release `f5-final-20261202-candidate71` (rollback `f5-final-20261130-candidate70`), **desktop is
the active PC host** (laptop off/deferred, still on candidate70). Details of each release: the journal.
Scope: university research/study 2-axis camera-gimbal platform; the two RS485 stepper motors are the only actuators, no
effector exists. `FIRE CTRL` (GPIO12) is the master movement permission for manual and automatic gimbal motion; the
`FIRE` button only logs an `engage` record. Older terms are kept as-is (see CLAUDE.md, Project scope).
History and evidence: `/home/idcs/Desktop/project/JOURNAL/journal.md` (single journal). Data: `/home/idcs/Desktop/project/DATA/README.md`.

## 1. System map
| Host | Address | Units | Role |
|---|---|---|---|
| PC (desktop, ACTIVE again since candidate66) | 192.168.0.1 | user: idcs-ui, idcs-pc-mode-agent, idcs-sim-runtime, idcs-hud-relay, idcs-pc-recorder, idcs-repair | UI + PC panel window, SIM renderer, recording |
| PC (laptop, inactive) | 192.168.0.4 | same (user tankman, ~/Desktop/project) | staged as a disabled PC host; must be ON for a four-host install |
| Jetson Orin | 192.168.0.5 | system: idcs-perception, idcs-controller, idcs-bridge, idcs-serial, idcs-operator-agent, idcs-recorder, idcs-repair | perception, control, motion, RS485 |
| Pi | 192.168.0.3 | user: idcs-manual (panel), idcs-operator-display (menu/HUD) | physical panel + display |
All under `idcs-runtime.target`. ssh: `ssh -i ~/.ssh/id_ed25519_lan idcs@<host>`; Jetson has passwordless sudo.
Releases: `/home/idcs/Desktop/project/IDCS-releases/<release>` on every host (Jetson/Pi keep installed + rollback only).

Motors (RS485 `/dev/ttyCH341USB0`, 256000 baud, MKS SERVO42/57D, F5 position mode):
- **128 microsteps on yaw (1) and pitch B (3)** since candidate67 (envelope envelope-yaw-b-20261129-ms128.json,
  steps_per_rev 25600; F5 speed field unit 1/8 RPM). After ANY microstep change (84H) the driver must be re-zeroed
  (92H): its position bookkeeping is in pulses and is not rescaled. Tool: `tools/bench/set_microsteps.py state|set N
  [--home-first]` (serial owner stopped; never touches pitch A). The envelope and the drivers must agree.
- yaw = address 1 (57D). Envelope yaw sign -1. Yaw stage stick-slip (laptop 2026-11-29: the motor winds up 40-75 mrad
  before the stage jumps; the stage does not follow motor swings above ~2 Hz). Design limit (user): worked around in
  software -- backlash compensation ships OFF (resident_hil.tuning.yaw_backlash_mrad, ~100 mrad to test); work mode
  SR_vFOC under test (`tools/bench/yaw_work_mode.py state|set vfoc|close`, yaw only).
  **Yaw travel +-pi (+-180 deg)** in the envelope AND gimbal.yaw_{min,max}_rad (live): Jetson Ethernet is now a direct
  cable (slip ring failed). Zero = pose at driver power-up.
- pitch = address 3 (B) drives alone; address 2 (A) must be disabled: the serial owner disables it at bus open, but A
  powers up ENABLED after a driver power cycle. Pitch B signs -1 since 2026-11-25 (stage reversed by the rework;
  envelope-yaw-b-20261125.json). Pitch travel -10..45 deg from the power-up zero, or from level after Operations > Pitch level (IMU)
  (candidate69; per power-up, no 92H). Pitch Kp 7.0 is a SIM-tuned value: too high for the camera loop (section 4).
- Nothing re-enables a driver automatically: after a manual F3 disable, re-enable with
  `tools/bench/motor_enable.py <addr> on` (serial owner stopped) and verify 3A=01.
- Never: firmware homing (91H), raising motor current, acceleration byte 0 on pitch. 92H re-zero only on request.

- Camera: measured 1.25 mrad/px on both axes = fov 77.3 x 48.5 deg at 1280x720 (base camera.intrinsics since
  candidate67). The SIM renderer has its own camera (sim.camera 135 x 73); SIM sessions map pixels with it.
- Pitch coupling: the stage turns ~0.83x the motor when tight (0.70 loose). A warn-only alert (Pi status bar
  `SLIP: pitch coupling loose|creep`, bridge log `COUPLING`) fires when the median stage/motor swing ratio drops below 0.70 or the offset creeps > 2 deg at one
  place (resident_hil.tuning.coupling_*). It never stops motion.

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
   automatic follow. **Release ROI only drops the lock and stays in selection (joystick still moves the box). To leave
   ROI: Targets -> Tracking mode -> YOLO** (or pick a source again). Needs light and texture (>= 6 corner features since candidate67;
   the drawn box is grown 1.5x about its centre before seeding: deepstream.roi_min_points / roi_seed_box_scale).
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
| Status bar mode **RE-ARM** (switches say ARMED/MANUAL, nothing moves) | the bridge withdrew arming (FIRE CTRL unreadable/changed, MANUAL toggled, restart) | MANUAL off, joystick centred, FIRE CTRL OFF then ON (candidate54) |
| HIL revoked: "yaw stage not following the motor" | yaw coupling slipping or stage blocked: the motor turns, the stage (IMU) does not | stop; check coupling/obstruction; Enable to retry only after fixing (candidate54) |
| Restarted one control unit, now UI ARMED but no motion (before candidate54) | partial restart: the bridge kept the old coordinator session | revoke, then restart idcs-serial, idcs-bridge, idcs-controller, idcs-operator-agent TOGETHER (candidate54 units restart together by themselves) |
| Frame age high (> 175 ms p95), perception < 55 fps | CPU contention or long perception uptime | check core split (section 5); restart idcs-perception |
| Yaw swings past targets / oscillates | yaw stick-slip (hardware) | camera yaw Kp 2 (base since candidate67; Settings > Gains, applied at the next Enable); lower it there |
| Pitch drifts up on every enable (old) | fixed 2026-11-24 (hold reuses last target) | - |
| ROI lock drops to SAFE at MANUAL off (FIRE CTRL on) | FIRE CTRL contact is powered by its lamp; lamp was only requested in Manual | fixed on the Pi dev tree (3ceb8626), goes into candidate54 |
| Camera ROI oscillates (pitch ~0.55 Hz +-15 deg, yaw drifts) | pitch Kp 7 (SIM-tuned) too high for the real stage; feedforward reads own motion as target rate | camera gains open: test pitch Kp 3/5 and feedforward_scale <1 (both live keys); SIM keeps its own |
| Motors move pose but nothing turns | driver disabled (F3) | re-enable: `motor_enable.py <addr> on`, check 3A |
| RS485 timeouts on all drivers, 'failed to set dtr/rts' in dmesg | CH340 USB adapter fault | replug the adapter; candidate54: Enable again (the serial owner reopens the present adapter); before: stop idcs-bridge idcs-serial, rebind/replug so it is ttyCH341USB0 again, start serial then bridge; keep a spare |
| Pi video 0 fps, idcs-perception failed, nvgpu 'ACR bootstrap failed' | Jetson GPU boot failure after a hard reset | cold power cycle of the Jetson |
| Joystick creeps (pitch drifts at rest) | joystick rest offset at the deadzone edge (20 counts) | candidate56: MANUAL off, let go ~1 s, MANUAL on (the rest point is adopted as centre) |
| HIL stops: "F5 position frame differs from the encoder (yaw ... counts on hold) ... fix: Operations > Yaw home" | yaw driver's position frame apart from its encoder (shaft turned while de-energized, coupling repair, stall); HIL would drive yaw away | Operations > Yaw home > 1. Release yaw, turn the camera by hand to home (cable-neutral), > 2. Set yaw home here; then Enable (candidate58) |
| After a yaw coupling repair | the old home no longer matches the stage | Operations > Yaw home (both steps), then Enable (candidate58) |
| HIL stops: "yaw position jumped -3.47 rad in 13 ms, more than any stage can move: motors stopped, black box saved" (candidate72) | the published yaw/pitch moved more than 0.30 rad + 1.5 rad/s x dt between two readings: a driver/bus/contact event, not motion (2026-11-30 12:23 and the demo spins). Motors are stopped; evidence is saved | Do NOT just retry: note the time, then `ls -t /var/log/idcs/blackbox/` on the Jetson (`*-serial.json`: raw RS485 frames + readings of the last 5 s; `*-bridge.json`: commanded F5 speed/target + stage IMU gyro). One Enable recovers; if the stage really turned, Enable reports 'F5 position frame differs from the encoder' and Operations > Yaw home applies. Check supply and A/B connectors at every unit before running again |
| Jetson logs gone after a reboot / power-cycle (before candidate72) | the Jetson journal was RAM only | Persistent since 2026-12-02 (`/etc/systemd/journald.conf.d/50-idcs-persistent.conf`, 400 MB, 2 weeks; copy in deploy/resident-systemd/jetson/journald-persistent.conf); `journalctl -b -1` shows the previous boot. The flight recorder (`/var/log/idcs/resident-flight`, 10 GB quota) now starts with the service, so every boot records without anyone pressing Record |
| Pitch 0 is not level (HUD pitch vs the room; the stage IMU disagrees with the pitch reading; after a restart or a motor power cycle the pitch zero is the power-up pose) | pitch zero = the driver's power-up pose; the coupling may have slipped | Keep the camera still within 15 deg of level: Operations > Pitch level (IMU) > Set pitch level from IMU, then Enable. Nothing moves; travel then counts from level (per power-up) |
| A stop does not stop a moving axis / an axis runs to its travel limit after HIL stops (before candidate69) | soft mode counted a running F1 status (0x04) as stopped and skipped F7 | Fixed in candidate69: only 0x01 is stopped, F7 is re-sent while a motor reports moving. Warnings 'f1_moving' / 'stop_unconfirmed' name the axis |
| Forced re-arm every few seconds, 'HIL hold: physical pose unavailable', many 'RS485 command failed' on one address | that driver's RS485 link loses replies (11-30: pitch B 15-20 % after the 12:23 event; its terminal/wiring) | Re-seat that driver's A/B/GND; tools/bench/bus_probe.py (serial owner stopped) shows the per-driver loss; a lost feedback read is retried once since candidate69 |
| Status bar "SLIP: pitch coupling loose" / "... creep" | the pitch coupling between shaft and stage is slipping | tighten the pitch coupling; motion continues meanwhile (warn only) |
| Operations > Power on the Pi or laptop does nothing (log: "challenge") | logind needs a polkit grant for the service user | once per host with sudo: `deployments/handoff/power-polkit-20261129/install.sh` (CanPowerOff must say yes) |
| Status "PC host connecting -- SIM unavailable" for minutes; pc_online false | a live-config writer lock left by a power loss (~/.config/idcs/live.lock on the Jetson, no owner) refuses every config handshake | candidate69+: moved aside automatically (live.lock.stale-*), PC log "config reconciliation not ready: ..." names any other cause; before: check the lock has no holder (fuser), move it aside |
| Jetson services started at 1970-01-01 after a power loss | the Jetson RTC lost its time | candidate69+: units wait for time sync (at most 90 s without internet); fix: RTC backup battery; else restart the IDCS services once the clock is right |
| Pi display frozen after a Jetson restart (no menu views, video stuck, last log "return receiver recovering") | receiver stop blocked the display loop | candidate69+: stopped asynchronously; before: `systemctl --user restart idcs-operator-display` on the Pi |
| F5 moves 8x too slow / positions offset after a driver change | release envelope and driver microsteps disagree, or no re-zero after 84H | `set_microsteps.py state`; set to the release's value (128 since candidate67) with --home-first |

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
- Code: `IDCS/` (branch `main`; simplified from the old `candidate54` worktree on 2026-12-02). Journal: the single
  `/home/idcs/Desktop/project/JOURNAL/journal.md` (outside git). Never push. Commits end with the Co-Authored-By trailer.
- Older releases not referenced by recent sealed plans are packed in `/home/idcs/archive/IDCS-releases-archive/<release>.tar.zst`
  (2026-11-29, moved outside workspace 2026-12-02; `tar -I zstd -xf` into IDCS-releases/ to restore one, see the MANIFEST there).
- Sealing: `tools/bench/release.sh PREV_N PREV_REL N REL` (stage from the previous stage script in
  `deployments/handoff/candidateN-YYYYMMDD/`, seal `deployments/managed/<REL>-sealed/four-host-plan.json`,
  `tools/pc_host_cutover.py --plan ... --action check|activate`, then HIL session drop-ins Pi -> PC -> Jetson).
  Then `tools/bench/interrupts.sh <REL>` and `sim_check.py` on the sealed release.
- Rollback: activate the previous sealed plan (`--action rollback` or activate the older plan); the Jetson/Pi keep
  the installed release and one rollback target; the PC keeps all.
- Dev tree (Jetson, fast iteration): `tools/bench/devsync.sh <REL> <units>`; `devoff.sh` / `teardown.sh` remove it.

## 7. Laptop as active PC host (since candidate51, 2026-11-25)
- Laptop start after a reboot: log in, click IDCS Start (shortcuts renewed per release with tools/install_laptop_app.py).
- Releases with the laptop as host (run on the desktop): do NOT run teardown.sh (it starts idcs-ui on the inactive
  desktop -> 'baseline owner changed'); turn the laptop PC HIL session off locally instead. Keep the desktop
  ~/.config/idcs/live.yaml equal to the laptop's (the stage script gives the laptop the desktop overlay). Shared live
  keys (e.g. gimbal.yaw_*) make the cutover re-reconcile race the Jetson verify: unset them for the install, re-apply
  after (HIL off). clean_failed_release.sh now covers the laptop and the Jetson's root-owned manifest archives.
- After install: HIL sessions Pi -> laptop PC -> Jetson; install_laptop_app.py; laptop_app status must say Ready.
- Moving the host back to the desktop = a new four-host release with active_pc_host desktop (not done).
- The laptop Claude session keeps its own notes; this runbook, CLAUDE.md and the journal are the hand-over.
