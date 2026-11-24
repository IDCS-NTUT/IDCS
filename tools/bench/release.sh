#!/bin/bash
# release.sh PREV_N PREV_REL N REL : teardown PREV, stage N from PREV's stage script, activate, rehearse, session on.
set -u; PN=$1; PREL=$2; N=$3; REL=$4; D=$(cd "$(dirname "$0")" && pwd); P=/home/idcs/Desktop/project; H=$P/deployments/handoff
PSTAGE=$(ls $H/candidate$PN-*/stage_candidate$PN.py); PDIR=$(basename $(dirname $PSTAGE)); NDIR=candidate$N-20261124
PSTAGE_TAG=$(echo $PREL | sed 's/-candidate[0-9]*$//'); NSTAGE_TAG=$(echo $REL | sed 's/-candidate[0-9]*$//')
$D/teardown.sh $PREL >/dev/null
mkdir -p $H/$NDIR && sed -e "s#$PDIR/stage$PN#$NDIR/stage$N#g; s#$PREL#$REL#g; s#candidate$PN-tracked.patch#candidate$N-tracked.patch#g; s#candidate$PN-source.tar.gz#candidate$N-source.tar.gz#g; s#$PSTAGE_TAG-stage$PN-source#$NSTAGE_TAG-stage$N-source#g" $PSTAGE > $H/$NDIR/stage_candidate$N.py
cd $P && timeout 900 venv/bin/python3 $H/$NDIR/stage_candidate$N.py 2>&1 | grep -E "SEALED|Error|Traceback|capture 1|stage 1" | cut -c1-120
R=$P/IDCS-releases/$REL; PLAN=$P/deployments/managed/$REL-sealed/four-host-plan.json; L=$H/$NDIR/activate.log
if [ ! -f "$PLAN" ]; then
  # Staging failed (2026-11-24: a pruned baseline release): put the previous release's HIL sessions back so the
  # running system is whole again, and stop. Never continue into activation without a sealed plan.
  echo "STAGING FAILED: no sealed plan $PLAN; restoring HIL sessions of $PREL"
  PR=$P/IDCS-releases/$PREL
  ssh -i ~/.ssh/id_ed25519_lan -o BatchMode=yes idcs@192.168.0.3 "cd $PR && PYTHONPATH=. timeout 120 $P/bin/python3 tools/hil_session.py enable --role pi >/dev/null 2>&1" < /dev/null
  (cd $PR && PYTHONPATH=. timeout 120 $P/venv/bin/python3 tools/hil_session.py enable --role pc >/dev/null 2>&1)
  ssh -i ~/.ssh/id_ed25519_lan -o BatchMode=yes idcs@192.168.0.5 "cd $PR && sudo -n env PYTHONPATH=. timeout 300 $P/bin/python3 tools/hil_session.py enable --role jetson >/dev/null 2>&1" < /dev/null
  systemctl --user start idcs-ui; exit 1
fi
cd $R && PYTHONPATH=. timeout 600 $P/venv/bin/python3 tools/pc_host_cutover.py --plan $PLAN --action check 2>&1 | tail -1 | cut -c1-100
systemd-run --user --unit=idcs-candidate$N-activate --working-directory=$R --setenv=PYTHONPATH=$R -p StandardOutput=file:$L -p StandardError=file:$L.err $P/venv/bin/python3 tools/pc_host_cutover.py --plan $PLAN --action activate >/dev/null 2>&1
until ! systemctl --user is-active -q idcs-candidate$N-activate; do sleep 5; done
echo "activate: $(systemctl --user show idcs-candidate$N-activate -p Result --value) $(tail -1 $L.err | cut -c1-160)"
systemctl --user stop idcs-ui; $D/relloop-pc.sh $REL 2>&1 | grep -o '"ok": [a-z]*' | sed 's/^/camera rehearsal /'; $D/teardown.sh $REL >/dev/null
ssh -i ~/.ssh/id_ed25519_lan -o BatchMode=yes idcs@192.168.0.3 "cd $R && PYTHONPATH=. timeout 120 $P/bin/python3 tools/hil_session.py enable --role pi >/dev/null 2>&1" < /dev/null
# PC too (missing until 2026-11-24: SIM HIL hung on 'PC acknowledgement pending'). Before the Jetson: the PC step
# restarts the SIM renderer, which quarantines perception's SIM input; the Jetson step then restarts perception.
(cd $R && PYTHONPATH=. timeout 120 $P/venv/bin/python3 tools/hil_session.py enable --role pc >/dev/null 2>&1; echo "pc hil session: $?")
ssh -i ~/.ssh/id_ed25519_lan -o BatchMode=yes idcs@192.168.0.5 "cd $R && sudo -n env PYTHONPATH=. timeout 300 $P/bin/python3 tools/hil_session.py enable --role jetson >/dev/null 2>&1; sleep 12; echo serial \$(systemctl is-active idcs-serial)" < /dev/null
systemctl --user start idcs-ui
