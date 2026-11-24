#!/bin/bash
$D/devoff.sh >/dev/null 2>&1  # dev-tree drop-ins never reach staging
# Return all hosts to the sealed baseline after rehearsals: revoke, stop the simulated serial owner, session off.
P=/home/idcs/Desktop/project; R=$P/IDCS-releases/$1; K="ssh -i $HOME/.ssh/id_ed25519_lan -o BatchMode=yes"
$K idcs@192.168.0.5 "$P/bin/python3 -c \"
import zmq,json
c=zmq.Context(); s=c.socket(zmq.REQ); s.setsockopt(zmq.LINGER,0); s.setsockopt(zmq.RCVTIMEO,3000); s.connect('tcp://127.0.0.1:5590')
s.send_string(json.dumps(dict(type='OperatorCommand',command='hil_revoke'))); s.recv_string()\" >/dev/null 2>&1; sleep 2
systemctl --user stop idcs-hil-rehearsal-serial 2>/dev/null; systemctl --user reset-failed idcs-hil-rehearsal-serial 2>/dev/null
sudo -n systemctl stop idcs-serial; sudo -n rm -f /run/idcs/resident-hil-grant.json /run/idcs/real-bus-authorized
cd $R && for i in 1 2 3; do sudo -n env PYTHONPATH=. timeout 300 $P/bin/python3 tools/hil_session.py disable --role jetson >/dev/null 2>&1 && break; sleep 5; done
echo jetson overrides \$(ls /etc/systemd/system/*.d/50-hil-session.conf 2>/dev/null | wc -l)" < /dev/null
$K idcs@192.168.0.3 "cd $R && PYTHONPATH=. timeout 120 $P/bin/python3 tools/hil_session.py disable --role pi >/dev/null 2>&1; echo pi overrides \$(ls ~/.config/systemd/user/*.d/50-hil-session.conf 2>/dev/null | wc -l)" < /dev/null
(cd $R && PYTHONPATH=. timeout 200 $P/venv/bin/python3 tools/hil_session.py disable --role pc >/dev/null 2>&1); echo pc overrides $(ls ~/.config/systemd/user/*.d/50-hil-session.conf 2>/dev/null | wc -l)
systemctl --user start idcs-ui
