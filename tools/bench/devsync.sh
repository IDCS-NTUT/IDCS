#!/bin/bash
# devsync.sh REL unit... : run the named units from IDCS/ (main) without a full release seal.
# Jetson units: idcs-bridge idcs-controller idcs-operator-agent idcs-serial (system units; idcs-perception refused by default)
# Pi units: idcs-manual idcs-operator-display (prefix pi:)
# Desktop PC units: idcs-ui idcs-sim-runtime idcs-pc-mode-agent idcs-hud-relay (prefix pc:)
set -euo pipefail
REL=$1; shift
P=/home/idcs/Desktop/project; R=$P/IDCS-releases/$REL; W=$P/IDCS; DT=/home/idcs/gate1/devtree
K="ssh -F /dev/null -i $HOME/.ssh/id_ed25519_lan -o BatchMode=yes"
RSYNC_EXCL=(--exclude .git --exclude .claude --exclude __pycache__ --exclude assets --exclude artifacts)
J=(); PI=(); PC=()
for u in "$@"; do
  case $u in
    pi:*) PI+=("${u#pi:}");;
    pc:*) PC+=("${u#pc:}");;
    idcs-perception)
      echo "REFUSED: never run idcs-perception from an uncompiled git checkout (missing DeepStream .so libs; caused clk_prepare_lock deadlock 2026-12-02)." >&2
      exit 2;;
    *) J+=("$u");;
  esac
done
dropin() { printf '[Service]\n# dev tree (devsync.sh); devoff.sh removes it\nWorkingDirectory=%s\nEnvironment=PYTHONPATH=%s\n' "$1" "$1"; }
if [ ${#J[@]} -gt 0 ]; then
  rsync -a --delete "${RSYNC_EXCL[@]}" -e "ssh -F /dev/null -i $HOME/.ssh/id_ed25519_lan" "$W/" "idcs@192.168.0.5:$DT/"
  T=$(dropin "$DT")
  $K idcs@192.168.0.5 "ln -sfn $R/assets $DT/assets; ln -sfn $R/artifacts $DT/artifacts 2>/dev/null || true
    for u in ${J[*]}; do sudo -n mkdir -p /etc/systemd/system/\$u.service.d; printf '%s\n' '$T' | sudo -n tee /etc/systemd/system/\$u.service.d/60-dev-tree.conf >/dev/null; done
    sudo -n systemctl daemon-reload; for u in ${J[*]}; do sudo -n systemctl try-restart \$u; done; sleep 3
    for u in ${J[*]}; do echo \"jetson \$u \$(systemctl is-active \$u) \$(systemctl show \$u -p WorkingDirectory --value)\"; done" < /dev/null
fi
if [ ${#PI[@]} -gt 0 ]; then
  rsync -a --delete "${RSYNC_EXCL[@]}" -e "ssh -F /dev/null -i $HOME/.ssh/id_ed25519_lan" "$W/" "idcs@192.168.0.3:$DT/"
  T=$(dropin "$DT")
  $K idcs@192.168.0.3 "ln -sfn $R/assets $DT/assets
    for u in ${PI[*]}; do mkdir -p ~/.config/systemd/user/\$u.service.d; printf '%s\n' '$T' > ~/.config/systemd/user/\$u.service.d/60-dev-tree.conf; done
    systemctl --user daemon-reload; for u in ${PI[*]}; do systemctl --user try-restart \$u; done; sleep 3
    for u in ${PI[*]}; do echo \"pi \$u \$(systemctl --user is-active \$u) \$(systemctl --user show \$u -p WorkingDirectory --value)\"; done" < /dev/null
fi
if [ ${#PC[@]} -gt 0 ]; then
  T=$(dropin "$W")
  for u in "${PC[@]}"; do
    mkdir -p "$HOME/.config/systemd/user/$u.service.d"
    printf '%s\n' "$T" > "$HOME/.config/systemd/user/$u.service.d/60-dev-tree.conf"
  done
  systemctl --user daemon-reload
  for u in "${PC[@]}"; do systemctl --user try-restart "$u"; done
  sleep 2
  for u in "${PC[@]}"; do echo "pc $u $(systemctl --user is-active "$u") $(systemctl --user show "$u" -p WorkingDirectory --value)"; done
fi
