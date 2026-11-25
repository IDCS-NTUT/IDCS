#!/bin/bash
# interrupts.sh REL : each interruption, then a small yaw drive that must move (no agent recovery between).
D=$(cd "$(dirname "$0")" && pwd); P=/home/idcs/Desktop/project; R=$P/IDCS-releases/$1; K="ssh -i $HOME/.ssh/id_ed25519_lan -o BatchMode=yes idcs@192.168.0.5"
systemctl --user stop idcs-ui; cd $R
check() { $P/venv/bin/python3 -c "
import json; rows=[json.loads(l) for l in open('$D/int-$1.jsonl')]
ends=[r for r in rows if 'step_end' in r and r['step_end'].startswith('yaw')]
moved=[round(abs(r['yaw_to']-r['yaw_from']),3) for r in ends]
en=[r['enable'].split(chr(10))[0][:120] for r in rows if 'enable' in r]
print('$1', 'MOVED' if moved and max(moved)>0.1 else 'NO MOTION', moved, '|', en[-1].replace(chr(10),' ') if en else '')"; }
# AXIS=pitch: same sequences with the joystick on pitch (step names keep 'yaw' so check() is unchanged).
seq() { if [ "$AXIS" = pitch ]; then $P/venv/bin/python3 -c "
import json; s=json.load(open('$D/$1'))
for st in s:
    if isinstance(st[1],dict) and 'joystick' in st[1]: x,y=st[1]['joystick']; st[1]['joystick']=[y,x]
json.dump(s,open('$D/pitch-$1','w'))"; echo $D/pitch-$1; else echo $D/$1; fi; }
run() { PYTHONPATH=. AXIS=$AXIS timeout 90 $P/venv/bin/python3 $D/pcseq.py $D/int-$1.jsonl $(seq $2) >/dev/null 2>&1; check $1; }
run baseline seq-small.json
$K "sudo -n systemctl restart idcs-serial" < /dev/null; sleep 6; run after-serial-restart seq-small.json
$K "sudo -n systemctl restart idcs-bridge" < /dev/null; sleep 8; run after-bridge-restart seq-small.json
$K "sudo -n systemctl restart idcs-controller" < /dev/null; sleep 8; run after-controller-restart seq-small.json
run link-drop seq-drop.json; run after-link-drop seq-small.json
run estop seq-estop.json; run after-estop seq-small.json
run rearm seq-rearm.json
run idle-rearm seq-idle.json
systemctl --user start idcs-ui
