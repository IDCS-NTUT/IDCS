#!/bin/bash
# devsync.sh REL unit... : run the named units from a dev copy of the worktree (rest stays on the release).
# Jetson units: idcs-bridge idcs-controller idcs-operator-agent idcs-serial idcs-perception (system units)
# Pi units: idcs-manual idcs-operator-display (user units, prefix pi:)   e.g. devsync.sh REL idcs-bridge pi:idcs-manual
set -u; REL=$1; shift; P=/home/idcs/Desktop/project; R=$P/IDCS-releases/$REL; W=$P/IDCS-wt-candidate11-20261122; DT=/home/idcs/gate1/devtree
K="ssh -i $HOME/.ssh/id_ed25519_lan -o BatchMode=yes"; RS="rsync -a --delete --exclude .git --exclude __pycache__ --exclude assets --exclude artifacts -e ssh\ -i\ $HOME/.ssh/id_ed25519_lan"
J=(); PI=()
for u in "$@"; do case $u in pi:*) PI+=("${u#pi:}");; *) J+=("$u");; esac; done
dropin() { printf '[Service]\n# dev tree (devsync.sh); devoff.sh removes it\nWorkingDirectory=%s\nEnvironment=PYTHONPATH=%s\n' "$DT" "$DT"; }
if [ ${#J[@]} -gt 0 ]; then
  rsync -a --delete --exclude .git --exclude __pycache__ --exclude assets --exclude artifacts -e "ssh -i $HOME/.ssh/id_ed25519_lan" $W/ idcs@192.168.0.5:$DT/
  T=$(dropin); $K idcs@192.168.0.5 "ln -sfn $R/assets $DT/assets; ln -sfn $R/artifacts $DT/artifacts 2>/dev/null
    for u in ${J[*]}; do sudo -n mkdir -p /etc/systemd/system/\$u.service.d; printf '%s\n' '$T' | sudo -n tee /etc/systemd/system/\$u.service.d/60-dev-tree.conf >/dev/null; done
    sudo -n systemctl daemon-reload; for u in ${J[*]}; do sudo -n systemctl try-restart \$u; done; sleep 3
    for u in ${J[*]}; do echo \"jetson \$u \$(systemctl is-active \$u) \$(systemctl show \$u -p WorkingDirectory --value)\"; done" < /dev/null
fi
if [ ${#PI[@]} -gt 0 ]; then
  rsync -a --delete --exclude .git --exclude __pycache__ --exclude assets --exclude artifacts -e "ssh -i $HOME/.ssh/id_ed25519_lan" $W/ idcs@192.168.0.3:$DT/
  T=$(dropin); $K idcs@192.168.0.3 "ln -sfn $R/assets $DT/assets
    for u in ${PI[*]}; do mkdir -p ~/.config/systemd/user/\$u.service.d; printf '%s\n' '$T' > ~/.config/systemd/user/\$u.service.d/60-dev-tree.conf; done
    systemctl --user daemon-reload; for u in ${PI[*]}; do systemctl --user try-restart \$u; done; sleep 3
    for u in ${PI[*]}; do echo \"pi \$u \$(systemctl --user is-active \$u) \$(systemctl --user show \$u -p WorkingDirectory --value)\"; done" < /dev/null
fi
