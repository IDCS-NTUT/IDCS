#!/bin/bash
# Pi: screenshot the operator display every ~0.3 s for $2 seconds into $1/<wall>.png (read-only; grim).
# usage: pi_shots.sh /tmp/shots 60
d=$1; dur=$2; mkdir -p "$d"; end=$(( $(date +%s) + dur ))
export WAYLAND_DISPLAY=wayland-0 XDG_RUNTIME_DIR=/run/user/1000
while [ "$(date +%s)" -lt "$end" ]; do grim -l 1 "$d/$(date +%s.%N).png"; sleep 0.15; done
ls "$d" | wc -l
