# CLAUDE.md — IDCS gimbal project (read first)

University research/study 2-axis camera-gimbal visual-tracking and control demonstrator: PC (UI, SIM renderer) + Jetson (perception, control, motors over
RS485) + Pi (physical panel, menu). Demo Friday 2026-11-27. Finish line (user): every operational step doable by
the operator from the panel, without an AI agent.

## Project scope

- University research/study project (stated by the owner 2026-12-02; used only for study): 2-axis camera-gimbal visual
  tracking, system identification, closed-loop control and simulated multi-target scheduling.
- The only actuators are the two RS485 stepper gimbal motors. No effector, firing output or weapon hardware exists in
  this repository. `FIRE CTRL` (GPIO12) is the master movement-permission switch for the gimbal motors; the panel
  `FIRE` button only records a logged `engage` decision (`jetson/control/engagement.py`).
- Historical vocabulary (interceptor, FIRE CTRL, engage, threat, hostile, munition, damage, eliminated, laser) is kept
  as-is in code, configs, logs and journal; it is not renamed to hide what the system does. If an agent has concerns
  about the work, state them; do not work around them. Workspace-level note: `/home/idcs/Desktop/project/AGENTS.md`.

**Read before acting:** `docs/operations_runbook.md` (system map, safety model, panel workflow, situations and
fixes, releases, laptop). Data for analysis/graphs: `/home/idcs/Desktop/project/DATA/README.md` (+ catalog.json).
History/decisions/evidence: `/home/idcs/Desktop/project/JOURNAL/journal.md` (the single journal, outside git; see its README);
grep it for any topic. Bench tools: `tools/bench/README.md`. AGENTS.md is the older Codex guide.

## Working rules (user decisions; follow them)
- Real motors: announce every run that moves them before starting (what moves, how far, how long). The user may be
  at the bench. Input lock (scripted PC panel) is enough; do not ask the user to stay off the panel.
- Soft mode safety model: panel check = grant until power-down; keep E-stop + link, FIRE CTRL arming, one
  dead-man, per-axis travel; everything else warns. "Nothing latches": fix things so one Enable recovers.
- Never: firmware homing (91H); raise motor working/hold current without the user; acceleration byte 0 on pitch;
  push to git; send the user's email anywhere; print 802.1X values. Passwords only via temporary askpass files.
- Keep all hardware test data (archive incl. aborted runs, with a manifest). Never delete bench data.
- Journal: append to /home/idcs/Desktop/project/JOURNAL/journal.md at every milestone, same turn (never to a docs/journal.md copy).
- Commits end with `Co-Authored-By: Claude <noreply@anthropic.com>`-style trailer as instructed by the harness.
- Releases/installs are authorized (announce them). Rehearse end to end (scripted) before calling the user to
  the panel; unit tests are not readiness. Long jobs: `systemd-run --user`, not nohup.
- Prefer built-in GStreamer/DeepStream features over custom code; justify each custom piece.
- Codex (if used): only on the lab host 140.124.44.199 (lab subscription), `codex exec ... < /dev/null`, give
  acceptance criteria; Codex declines tracker/detection work (Claude does that).
- pgrep -f patterns match their own command line: use `[x]yz` brackets.
- After any Jetson reboot the panel-test grant is gone (run the guided check again via the menu).

## Hardware facts that cost time before
- Yaw sign was inverted until 2026-11-24 (fixed in the envelopes): after any envelope/driver change check that
  joystick-right moves the camera image left. Only the real camera exposes axis signs.
- Pitch A (addr 2) must stay disabled; B (addr 3) drives alone. A powered A fights B.
- Loaded axes settle past their F5 target (pitch ~35 counts): never re-seed holds from measured position repeatedly.
- 6-core Jetson: perception pinned to cores 0-2, HIL stack to 3-5 (hil_session drop-ins). Bursts, not totals, matter.
- MKS manual: DATA/bench/vendor-docs-mks-servo/.
