# Demo SOP: SIM, HIL and camera ROI tracking (Friday 2026-11-27)

Status: **DRAFT (2026-11-14)**. Sections marked *TBD* are filled in from the
results of control tuning and path verification; nothing here is accepted until
its verification row below is recorded as passed in `docs/journal.md`.

Related procedures: [launch_procedure.md](launch_procedure.md) (resident owners,
status, recovery), [operator_display.md](operator_display.md) (panel and menu),
[tuning_procedure.md](tuning_procedure.md) (control tuning stages),
[visual_lock.md](visual_lock.md) (ROI tracking), [deployment.md](deployment.md).

## 1. Schedule

| Date | Work | Exit criterion |
|---|---|---|
| until Fri 11-20 | Perception job (latency, source transitions, stability); HIL activation path prepared in software (§3) | One release passes the perception acceptance list; HIL path tested against the fake bus |
| **Fri 11-20** | **Software freeze**: demo release chosen and installed | Release number recorded in §8 |
| week of 11-16 | Hardware delivered and assembled | — |
| on arrival | Wiring check by the user (§2) | Every RS485 motor answers; wiring hold lifted in writing |
| 11-23 to 11-25 | Control tuning on hardware (§4) | Tuning stages pass their gates; tuned config emitted |
| 11-25 to 11-26 | Path verification (§5) | Every row in §5 passed |
| Thu 11-26 | Full dress rehearsal using this SOP end to end | Completed without improvisation; SOP corrected |
| **Fri 11-27** | **Demo** | — |

If a step slips, cut scope rather than skip verification: a path that is not
verified is not shown.

## 2. Hardware gate (user, at the bench)

The standing wiring hold (AGENTS.md) forbids motor/HIL commands, real
bridge/serial activation, homing, steps and sweeps until **both** hold:

1. Panel and motor wiring repaired and inspected.
2. Every RS485 motor answers (pitch address 2 stopped answering on 2026-09-29).

The user confirms both explicitly; the confirmation is recorded in the journal
with the date. Until then all work is software-only. Firmware homing is unsafe
(see the hardware findings): never home through firmware.

## 3. HIL activation path (critical path, starts now)

The resident runtime has no qualified physical activation: the update procedure
requires `real_capable=false`, `/run/idcs/real-bus-authorized` absent and
`idcs-serial` inactive. The only documented hardware path is the older
`idcs-hil.target` stack used by the tuning procedure. Before the demo one of
these must be chosen and qualified:

- **A. Resident HIL mode**: a controlled transition of the resident owners to a
  real bridge and serial owner, with an explicit authorization step, a defined
  rollback to software-only, and panel indication. Most demo-friendly (switch
  between SIM, HIL and camera without stopping the stack). Largest build.
- **B. Separate HIL session**: stop the resident software group, start
  `idcs-hil.target`, run HIL, then return to resident. Smaller build; switching
  in and out of HIL takes a service restart (seconds) and must be scripted.

Decision: **A, resident HIL mode** (user, 2026-11-14). Built and tested against
the fake bus before hardware arrives (Codex, branch `codex/resident-hil`, ready
for integration by Thu 11-19), then qualified on hardware after §2.

## 3a. Resident HIL qualification and recovery

R1 (user, 2026-11-14): revoke/E-stop/fault fences new motion and requests
stop. Unknown stop latches **FAULT / STOP UNCONFIRMED**, with no simulated
substitution. Confirmed stop remains disabled until an explicit operator
software-source action. E-stop release, HIGH switches and link restoration
never re-arm.

Complete [the hardware-day checklist](resident_hil_hardware_checklist.md) in
order: repaired-wiring authority; separately authorized read-only first contact
and replies from **every** actual address; reviewed smallest representable timed
pulse; independent stop evidence; then loaded tuning/fault/transition acceptance.
No firmware homing. Physical envelope and first-pulse values remain TBD at the
bench. A fake-bus pass does not lift §2 or qualify mechanical stopping.

The [resident HIL design](resident_hil_mode.md) defines the default-OFF restart
flag, protected bench grant, owner/session/profile/calibration scopes, explicit
**Enable SIM HIL / Enable Camera real / Revoke HIL** actions and maintenance
refusal. Selecting a source grants no new physical permission. After revoke and
confirmed stop, use **Source & scene -> Simulator or Camera** to explicitly
resume software. Capability-enabled restarts remain inhibited until stopped
recovery is explicitly proved. Unknown stop requires bench recovery.

No service or permission-file command here is an activation recipe. The frozen
release still needs reviewed integration, separately authorized physical session
setup and every qualification row below before a demo claim.

## 4. Control tuning (after §2, on the frozen release)

Follow [tuning_procedure.md](tuning_procedure.md) stages in order: latency,
sysid, fit, limits, sim, hardware, agreement, emit, live_ab. Use a run
directory outside the release tree. Record per stage: date, gate result,
report path. Tuned values and their source run: *TBD*.

Tuning must run on the frozen demo release: a later perception change alters
frame age and invalidates the latency and gain results.

## 5. Path verification (pass criteria)

Each row is run from Standby and returns to Standby. Record pass/fail, date and
evidence path.

| Path | Procedure | Pass criterion | Result |
|---|---|---|---|
| SIM Single/Fast | Source & scene -> Simulator; YOLO tracking | Target acquired and tracked; frame age within limit | *TBD* |
| SIM Swarm | Simulator -> Swarm; planner selection on and off | Targets ranked and engaged; no stall | *TBD* |
| Source switching | Standby/SIM/Camera, every direction, 10 cycles | Applied <= 300 ms p50, first frame <= 400 ms p50, max <= 1 s; video never freezes | *TBD* |
| Camera YOLO | Source -> Camera | Real detections on screen, return video live | *TBD* |
| Camera ROI tracking | Tracking mode -> ROI; Select ROI; move target; Release ROI | Lock held on a moving real target; release returns cleanly; reselect works | *TBD* |
| HIL tracking | Per §3 decision; SIM imagery driving the real mount | Mount tracks the SIM target within the tuned error; lamps correct | *TBD* |
| HIL manual | After hardware authorization: fresh readable FIRE CTRL ON, GPIO5 manual, joystick slew (FIRE CTRL ON required; its lamp lights in manual even with no target, so the contact is readable -- 2026-11-22) | Rate-limited slew within travel envelope; FIRE CTRL OFF/unreadable blocks it | *TBD* |
| Safety | E-stop; FIRE CTRL OFF/unreadable in both manual and automatic mode (SIM/fake bus until hardware authorized) | Every movement command stops; E-STOP / SAFE shown; existing deliberate rearm/fault recovery applies; SAFETY affects FIRE only | *TBD* |
| Soak | 30 min mixed use on the demo release | No crash report, no unexpected restart | *TBD* |

## 6. Demo-day procedure

**Before power-on (T-60 min)**
- Wiring, power, network (PC, Jetson 192.168.0.5, Pi 192.168.0.3) connected.
- E-stop reachable and tested released/pressed.

**Start-up and checks (T-45 min)**
- All hosts up; resident owners running the demo release (§8):
  `systemctl status idcs-runtime.target idcs-perception idcs-operator-agent`
  on the Jetson; panel shows Standby.
- No crash reports: `ls /var/crash/*.crash` on the Jetson is empty.
- Disk: at least 8 GB free on the Jetson (`df -h /`).
- Return video on the Pi and PC screens; video counters advancing.
- If HIL capability is enabled and startup is inhibited, complete §3a
  stopped recovery first; software-source selection cannot bypass unknown stop.
- One warm-up cycle: SIM -> Camera -> Standby after the applicable stop gate.

**Demo script** *TBD after verification*: order of SIM, camera ROI and HIL
segments, what to say, and the fallback for each segment (skip to the next).

**Shut-down**: Standby; HIL off per §3; E-stop pressed; power down.

## 7. Fault recovery (during the demo)

| Symptom | Action |
|---|---|
| Source switch refused or video frozen | Select Standby, wait for video, retry once; if still frozen, recover perception per launch_procedure.md *(exact command TBD)* |
| SIM target not appearing | Standby, then Simulator again |
| ROI lock lost | Release ROI, select again |
| HIL motion wrong or unexpected | E-stop first. Motion is revoked and a stop requested; if the stop cannot be confirmed the system latches FAULT / STOP UNCONFIRMED. Releasing E-stop never re-arms: after a confirmed stop, resume software with Source & scene -> Simulator/Camera (fault policy approved 2026-11-14) |
| Perception crash/restart | In HIL, revoke/stop under R1 first; unknown stop stays faulted. After confirmed stop, explicitly resume software. A fresh bench grant and HIL action are required to re-enable real motion. Software-only recovery follows launch_procedure.md |
| Anything else | Revoke HIL if applicable; unknown stop stays faulted. After confirmed stop, explicitly select a verified software path |

## 8. Frozen demo release

Release: *TBD on 11-20*. Rollback target: *TBD*. Tuned configuration: *TBD*.
