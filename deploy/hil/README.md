# HIL envelope drafts

`envelope-yaw-b-20261123.json` is the reviewed **envelope** part of a `HilGrant` for single-motor pitch
(user decision 2026-11-23). The grant itself binds the live boot/process sessions and expires within an
hour, so it is assembled at the bench at activation (docs/resident_hil_mode.md: no generator by design).

| field | value | source |
|---|---|---|
| axes | yaw (1), pitch B (3) only | A shares parked holds only (`jetson/tools/pitch_hold_share.py off` before HIL) |
| signs | +1 / +1 | yaw +counts = CCW = +angle; B +counts = pitch up (bench 2026-11-22/23) |
| zero_rad | 0.0 | 92H at level (inclinometer); re-measure at activation |
| yaw travel | -90..+90 deg | sysid travel cap; cable not checked beyond this |
| pitch travel | -10..+45 deg | user |
| rate_limit | 1.0 rad/s | user wants >= 1 rad/s (field max 1.0) |
| acceleration_limit | 2.5 rad/s^2 | controller limited to 2.0 (yaw overshoots stops ~5 deg at 4); 0.5 margin for dt jitter |
| accel_byte | 50 | 50/100/150/250 indistinguishable once software limits acceleration; gentle for pitch |
| runtime_ms | 100 | F5 lead 0.1 s (sysid) |
| agreement_rad | 0.04 | encoder vs step count under load: stops up to ~1.4 deg |
| pitch_divergence_rad | 0.5 deg | unused with one pitch axis (schema requires it) |
| stop_margin_rad | 0.035 | loaded stop overshoot up to ~1.4 deg at 2 rad/s^2 |

## 2026-11-25: `envelope-yaw-b-20261125.json` (active)

Same as `envelope-yaw-b-20261124-open.json` except: pitch B (address 3) `motor_sign`/`feedback_sign` -1 -- after the
yaw/pitch mechanical rework the pitch stage turned opposite to B's counts (IMU: pose -9.25 deg while the stage tilted
+11.9 deg; no driver setting can cause this: MKS 86H Dir is pulse-interface only); yaw travel +-pi (the Ethernet slip
ring failed, Jetson cabled directly; user limit +-180 deg). Selected by `controller.envelope_file`.
