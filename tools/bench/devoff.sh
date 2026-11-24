#!/bin/bash
# devoff.sh : remove every dev-tree drop-in (Jetson + Pi) and restart those units on the release.
K="ssh -i $HOME/.ssh/id_ed25519_lan -o BatchMode=yes"
$K idcs@192.168.0.5 'U=$(ls -d /etc/systemd/system/*.service.d/60-dev-tree.conf 2>/dev/null | sed "s#/etc/systemd/system/##;s#.service.d/60-dev-tree.conf##"); [ -n "$U" ] && { sudo -n rm -f /etc/systemd/system/*.service.d/60-dev-tree.conf; sudo -n systemctl daemon-reload; for u in $U; do sudo -n systemctl try-restart $u; done; }; echo "jetson dev drop-ins removed: ${U:-none}"' < /dev/null
$K idcs@192.168.0.3 'U=$(ls -d ~/.config/systemd/user/*.service.d/60-dev-tree.conf 2>/dev/null | sed "s#.*/user/##;s#.service.d/60-dev-tree.conf##"); [ -n "$U" ] && { rm -f ~/.config/systemd/user/*.service.d/60-dev-tree.conf; systemctl --user daemon-reload; for u in $U; do systemctl --user try-restart $u; done; }; echo "pi dev drop-ins removed: ${U:-none}"' < /dev/null
