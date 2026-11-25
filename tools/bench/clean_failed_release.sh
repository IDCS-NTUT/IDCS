#!/bin/bash
# clean_failed_release.sh REL N : move every leftover of a failed staging/activation of release REL (candidate N)
# aside on PC, Jetson and Pi (never deletes): handoff stage dir, managed dirs, release trees; reset its activate unit.
set -u; REL=$1; N=$2; P=/home/idcs/Desktop/project; ts=$(date +%m%d-%H%M%S); F=$P/deployments/failed-staging
for d in $P/deployments/handoff/candidate$N-*; do [ -e "$d" ] && mv "$d" "$F/$(basename $d)-$ts"; done
for d in $REL $REL-sealed; do [ -e "$P/deployments/managed/$d" ] && mv "$P/deployments/managed/$d" "$F/managed-$d-$ts"; done
# Manifest archives carry the staging's package hashes; a re-staged cohort must not reuse them (candidate50).
[ -e "$P/deployments/resident-manifest-archives/$REL-sealed" ] && mv "$P/deployments/resident-manifest-archives/$REL-sealed" "$F/manifest-archive-$REL-sealed-$ts"
[ -e "$P/IDCS-releases/$REL" ] && mv "$P/IDCS-releases/$REL" "$F/release-$REL-$ts"
for h in 192.168.0.5 192.168.0.3; do
  ssh -i ~/.ssh/id_ed25519_lan -o BatchMode=yes idcs@$h "mkdir -p $P/failed-staging-partial; for d in $P/deployments/managed/$REL $P/deployments/managed/$REL-sealed $P/deployments/resident-manifest-archives/$REL-sealed $P/IDCS-releases/$REL; do [ -e \$d ] && (mv \$d $P/failed-staging-partial/\$(basename \$d)-$ts 2>/dev/null || sudo -n mv \$d $P/failed-staging-partial/\$(basename \$d)-$ts); done; echo \"$h leftovers: \$(ls -d $P/deployments/managed/$REL* $P/deployments/resident-manifest-archives/$REL-sealed $P/IDCS-releases/$REL 2>/dev/null | wc -l)\"" < /dev/null
done
systemctl --user reset-failed "idcs-candidate$N-activate" 2>/dev/null
echo "PC leftovers: $(ls -d $P/deployments/handoff/candidate$N-* $P/deployments/managed/$REL* $P/IDCS-releases/$REL 2>/dev/null | wc -l)"
