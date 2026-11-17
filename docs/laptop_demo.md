# Laptop demo PC host ? prepared 2026-11-17

The intended demo PC is **tankman@192.168.0.4**, replacing the desktop PC
192.168.0.1. The offline integration starts at r167
8b6332c591afa6942c6bdfdd0f924700752f105c and imports the retained candidate6
two-host changes from the r166 worktree. The running desktop remains r167;
this document and the review bundle are not an activation or cold-boot pass.

## Prepared source and review files

`tools.prepare_laptop_demo` creates, with no host contact or service action:

- a content-sealed `active-pc-host.json` selecting laptop;
- `host-context.json` for /home/tankman, its existing project/bin/python3,
  explicit RX7700S renderD128/PCI 0000:03:00.0, vah264enc, and the retained
  isolated VA plugin path and registry;
- all six rendered PC services and the user runtime target.

Example, from this checkout on the lab PC:

```sh
../venv/bin/python3 -m tools.prepare_laptop_demo --output /absolute/new/review-directory
```

Output directories must be new. Files are review/staging inputs: do not copy
these fragments directly over installed units, or reuse the candidate6 plan.
Fresh per-host source/asset seals, inventories, package digests, overlay review,
manifest archives and rollback snapshots must be captured for the merged commit.
Use the existing four-host `tools.pc_host_cutover` barriers only after all four
hosts are available and a later instruction authorizes applying the change.
The original stage_candidate6.py is historical and hard-codes r166 and an
initial empty laptop inventory; do not rerun it as an r167 upgrade script.

## Unattended cold-start checklist ? verify/apply when laptop returns

- [ ] **Privilege coordination:** ask Claude for the laptop sudo password via
  the normal user channel when needed. Never guess, save it in source, invoke
  an AI CLI, or infer tonight's offline instruction authorizes future activation.
  Root changes below are pending, not performed.
- [ ] **Account and display:** tankman, its existing project/bin/python3 and
  needed user groups/device permissions exist. Keep repo/, datasets/ and train/
  untouched; stage only under IDCS-releases and scoped deployments paths.
- [ ] **Boot ownership:** the laptop user target is boot enabled through
  `~/.config/systemd/user/default.target.wants/idcs-runtime.target`, with all
  six intended resident services. The desktop has no IDCS boot links or active
  PC-role owners. The same sealed laptop selection is installed on all four
  participants; inactive desktop fragments retain the explicit role fence.
- [ ] **Session startup:** enable tankman linger for an early user manager
  and configure a real unattended graphical session for the UI. Linger alone
  does not create DISPLAY/Wayland or an authenticated desktop. GDM auto-login
  is the planned display solution. Back up and merge the following keys into
  `/etc/gdm3/custom.conf` rather than replacing unrelated configuration:

  ```ini
  [daemon]
  AutomaticLoginEnable=True
  AutomaticLogin=tankman
  ```

  Confirm the actual GDM/display-manager arrangement on return before applying.
  Verify the user manager receives the correct DISPLAY, XAUTHORITY or
  WAYLAND_DISPLAY/XDG_RUNTIME_DIR for that session. `After=graphical-session.target`
  only orders units; it does not create a graphical session. Do not guess :0.
- [ ] **Persistent dGPU selection:** source-seal the host context with
  gl_render_node=/dev/dri/renderD128 and gl_render_pci_address=0000:03:00.0.
  EGL maps that node to its current device index dynamically and fails on an
  absent/ambiguous device. The added PCI guard refuses a node which has changed
  physical GPUs after boot. Confirm RX7700S/NAVI33 with GL_RENDERER and the
  encoder's actual device after cold boot. If node numbering changes, recapture
  and reseal the correct node; never silently select Phoenix or use DRI_PRIME
  as proof. No power/control=on rule is proposed or installed.
- [ ] **Warm renderer and encoder:** before readiness, the merged runtime opens
  the encoder and confirms a private frame; Standby keeps it warm at 2 Hz.
  Frame-zero output is fenced before capture/RTP/source headers and the first
  live frame requests SPS/PPS/IDR. Recheck cold start and a >15 s idle resume
  on the laptop, with no warmup RTP leakage or competing sender.
- [ ] **Isolated VA plugin:** retain the user-approved upstream 1.24.4 deviation
  from Ubuntu GStreamer 1.24.2. The actual service environment must contain
  `GST_PLUGIN_PATH=/home/tankman/Desktop/project/deployments/two-pc-hosts-20261117/va-upstream/build6/sys/va`
  and `GST_REGISTRY=/home/tankman/Desktop/project/deployments/two-pc-hosts-20261117/va-upstream/registry-1.24.4.bin`.
  Seal the plugin and its private VA/codecs/parser libraries as external assets;
  inspect dynamic-library resolution and writable registry access. A shell's
  GST_PLUGIN_PATH does not configure systemd. Verify factory availability and
  properties: CBR 8 Mbit/s, b-frames=0, key-int-max=30, force-key-unit and headers.
  Preserve NVENC -> selected VA -> x264 fallback; report the factory actually used.
- [ ] **Network persistence:** USB NIC enx9cbf0d00c71c must return with unique
  192.168.0.4/24, link up, expected 1 Gbit link, persistent connection autostart,
  and routes to Jetson .5 and Pi .3. Confirm interface/MAC on return; no .1
  address takeover is required. Boot must bring the NIC up before address-bound
  owners start; the user network-online.target alone does not prove the system
  connection is ready. Test delayed-link startup against the current five-start
  limit; if it exhausts, add a reviewed bounded address-readiness dependency
  before accepting unattended boot. Do not leave a manual service restart as
  part of the unattended procedure.
- [ ] **Endpoints and firewall:** project every PC-role endpoint/return route
  to .4 while leaving Jetson .5, Pi .3 and loopback-only IPC unchanged. Review
  effective listening sockets and the sealed resolved config, not only this
  inventory. Permit LAN-scoped laptop inbound UDP 5001 (uplink PLI), 5002
  (return RTP), 5004 (return sender reports), and TCP 5575 (source clock).
  Permit corresponding outbound UDP 5000/5005 to Jetson, 5003 return feedback,
  source headers TCP 5555, required Jetson 5558/5565/25568/5590/5592/5593/5595/5596/5598
  telemetry/control/config links and Pi 5583/5584 menu links. Retain required
  pose/scene listeners from the resolved profile. Do not expose loopback
  25562/25570/25572/25573 IPC. Remove only exact-owned loss-test rules through
  the reviewed procedure; no broad firewall flush. No firewall changes tonight.
- [ ] **Recorder/home:** expand `~/.local/share/idcs/resident-flight` under tankman's home,
  confirm free space and an actual bounded write/readback smoke through the
  normal recorder. This previously unrun qualification item stays open.
- [ ] **Four-host start and safety:** fresh sealed four-host preflight and
  cutover, active laptop / inactive desktop / Jetson / Pi, no serial or real-bus
  permission, stable inhibited Standby. Keep rollback snapshots and every
  failed candidate. Do not bypass a missing participant with an ad-hoc edit.
- [ ] **Acceptance:** perform laptop Python 3.12/GStreamer property checks,
  native renderer/VA canary, affected timing/age gate, source-switch/idle resume,
  actual cold boot, return-video liveness and outstanding recorder/retained-
  capture gates. Prior unchanged candidate6 passes remain historical evidence;
  they do not qualify this merged timing/video build. The known r167 Jetson
  post-reboot return stall and Pi non-return must be resolved before whole-
  system unattended cold start is accepted.

Suggested future ordered test: laptop first (90 s planning allowance), Jetson
next (120 s), Pi last (90 s), then inspect untouched startup evidence before
any mode command. These are unmeasured allowances. Arbitrary power order and
simultaneous startup remain unqualified. The laptop still needs its sudo
coordination and a later authorized application window.
