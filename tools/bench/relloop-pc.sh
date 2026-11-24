#!/bin/bash
# PC-panel rehearsal on the installed sealed release (no dev drop-ins); simulated serial owner; this PC is the PC panel.
set -u
K="ssh -i $HOME/.ssh/id_ed25519_lan -o BatchMode=yes"
P=/home/idcs/Desktop/project; R=$P/IDCS-releases/$1; shift; W=/home/idcs/Desktop/project/IDCS-wt-candidate11-20261122
G=/home/idcs/gate1/session-20261123/rehearsal-relpc-$(date +%H%M%S); echo $G > $D/rehearsal-dir
$K idcs@192.168.0.3 "cd $R && rm -f ~/.config/systemd/user/idcs-manual.service.d/50-hil-session.conf; systemctl --user daemon-reload; PYTHONPATH=. timeout 120 $P/bin/python3 tools/hil_session.py enable --role pi >/dev/null 2>&1; systemctl --user is-active idcs-manual" < /dev/null
$K idcs@192.168.0.5 "set -u; mkdir -p $G
$P/bin/python3 -c \"
import zmq,json
c=zmq.Context(); s=c.socket(zmq.REQ); s.setsockopt(zmq.LINGER,0); s.setsockopt(zmq.RCVTIMEO,3000); s.connect('tcp://127.0.0.1:5590')
s.send_string(json.dumps(dict(type='OperatorCommand',command='hil_revoke'))); s.recv_string()\" >/dev/null 2>&1; sleep 2  # revoke while the old serial owner still answers (else the bridge exits)
systemctl --user stop idcs-hil-rehearsal-serial 2>/dev/null; systemctl --user reset-failed idcs-hil-rehearsal-serial 2>/dev/null
sudo -n systemctl stop idcs-serial; sudo -n rm -f /run/idcs/resident-hil-grant.json
cd $R && sudo -n env PYTHONPATH=. timeout 300 $P/bin/python3 tools/hil_session.py disable --role jetson > $G/session-disable.log 2>&1
sudo -n env PYTHONPATH=. timeout 300 $P/bin/python3 tools/hil_session.py enable --role jetson > $G/session-enable.log 2>&1
sudo -n systemctl stop idcs-serial
sudo -n install -d -m 0755 /run/idcs && sudo -n install -o root -g idcs -m 0640 /dev/null /run/idcs/real-bus-authorized
systemd-run --user --unit=idcs-hil-rehearsal-serial --working-directory=$R --setenv=PYTHONPATH=$R -p StandardOutput=file:$G/sim-serial.out -p StandardError=file:$G/sim-serial.err $P/bin/python3 tools/hil_rehearsal.py serial --log $G/sim-wire.jsonl >/dev/null" < /dev/null
(cd $R && PYTHONPATH=. timeout 200 $P/venv/bin/python3 tools/hil_session.py enable --role pc >/dev/null 2>&1)
sleep 25
cd $W && PYTHONPATH=. timeout 240 $P/venv/bin/python3 tools/hil_rehearsal.py pc-run --script /home/idcs/gate1/bench-tools/hil_rehearsal.py --release $R --report-dir $G --calibration /home/idcs/gate1/session-20261123/level-112015.json --qualification /home/idcs/gate1/session-20261123/qualification-gains-123920.jsonl "$@" 2>&1 | grep '^{"ok"' | cut -c1-200
