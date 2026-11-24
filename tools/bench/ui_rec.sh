#!/bin/bash
# ui_rec.sh start [tag] | stop
# Swap the PC UI service for the same UI with --no-panel (so a scripted PC panel, tools/bench/op.py, has sole
# control) and screen-record its "Detections" window (camera/SIM video + HUD + menu + ROI box) with NVENC.
# `stop` ends the recording and restores the normal UI service. Release and arguments are read from the installed
# idcs-ui unit, so this works on any release and on either PC host. Output: deployments/bench-video-YYYYMMDD/.
OUT=/home/idcs/Desktop/project/deployments/bench-video-$(date +%Y%m%d); mkdir -p "$OUT"
case $1 in
start)
  WD=$(systemctl --user show idcs-ui -p WorkingDirectory --value)
  EXEC=$(systemctl --user show idcs-ui -p ExecStart --value | grep -o 'argv\[\]=[^;]*' | sed 's/argv\[\]=//')
  systemctl --user stop idcs-ui
  systemd-run --user --unit=idcs-ui-norec-panel -p WorkingDirectory="$WD" -E PYTHONPATH="$WD" -E PYTHONUNBUFFERED=1 \
    -E IDCS_RUNTIME_TOPOLOGY=resident -E DISPLAY=:0 -E XAUTHORITY="$XAUTHORITY" -E WAYLAND_DISPLAY=wayland-0 \
    $EXEC --no-panel >/dev/null
  for i in $(seq 1 40); do
    W=$(DISPLAY=:0 xwininfo -root -tree | grep -o '0x[0-9a-f]* "Detections": ()' | cut -d' ' -f1); [ -n "$W" ] && break; sleep 0.5
  done
  [ -z "$W" ] && { echo "no Detections window"; exit 1; }
  sleep 4; F=$OUT/$(date +%Y%m%dT%H%M%S)-${2:-bench}.mkv
  systemd-run --user --unit=idcs-screenrec -E DISPLAY=:0 -E XAUTHORITY="$XAUTHORITY" gst-launch-1.0 -e \
    ximagesrc xid=$W use-damage=false ! video/x-raw,framerate=30/1 ! videoconvert ! nvh264enc bitrate=8000 ! \
    h264parse ! matroskamux ! filesink location="$F" >/dev/null
  echo "recording $F (window $W)";;
stop)
  systemctl --user kill -s INT idcs-screenrec 2>/dev/null; sleep 3; systemctl --user stop idcs-screenrec 2>/dev/null
  systemctl --user stop idcs-ui-norec-panel 2>/dev/null; systemctl --user start idcs-ui
  ls -la --time-style=+%H:%M:%S "$OUT" | tail -3;;
*) echo "usage: $0 start [tag] | stop"; exit 2;;
esac
