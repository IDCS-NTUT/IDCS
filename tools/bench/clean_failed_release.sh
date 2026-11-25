#!/bin/bash
# clean_failed_release.sh REL N : move every leftover of a failed staging/activation of release REL (candidate N)
# aside on the desktop, laptop, Jetson and Pi (never deletes): handoff stage dir, managed dirs, manifest archives,
# release trees; reset its activate unit. Run on the desktop.
set -u; REL=$1; N=$2; P=/home/idcs/Desktop/project; ts=$(date +%m%d-%H%M%S); F=$P/deployments/failed-staging
for d in $P/deployments/handoff/candidate$N-*; do [ -e "$d" ] && mv "$d" "$F/$(basename $d)-$ts"; done
for d in $REL $REL-sealed; do [ -e "$P/deployments/managed/$d" ] && mv "$P/deployments/managed/$d" "$F/managed-$d-$ts"; done
# Manifest archives carry the staging's package hashes; a re-staged cohort must not reuse them (candidate50).
[ -e "$P/deployments/resident-manifest-archives/$REL-sealed" ] && mv "$P/deployments/resident-manifest-archives/$REL-sealed" "$F/manifest-archive-$REL-sealed-$ts"
[ -e "$P/IDCS-releases/$REL" ] && mv "$P/IDCS-releases/$REL" "$F/release-$REL-$ts"
# Remote hosts (user@host:project). The Jetson's archives are root-owned inside a root-only directory: a plain
# [ -e ] cannot see them (candidate53, 2026-11-25), so existence and moves fall back to sudo -n. The laptop is a
# PC host since 2026-11-25 and gets its own release tree, managed dirs and archives.
for t in idcs@192.168.0.5:/home/idcs/Desktop/project idcs@192.168.0.3:/home/idcs/Desktop/project \
         tankman@192.168.0.4:/home/tankman/Desktop/project; do
  h=${t%%:*}; R=${t#*:}
  ssh -i ~/.ssh/id_ed25519_lan -o BatchMode=yes -o ConnectTimeout=8 $h "mkdir -p $R/failed-staging-partial 2>/dev/null || sudo -n mkdir -p $R/failed-staging-partial
    for d in $R/deployments/managed/$REL $R/deployments/managed/$REL-sealed $R/deployments/resident-manifest-archives/$REL-sealed $R/IDCS-releases/$REL; do
      if [ -e \$d ] || sudo -n test -e \$d 2>/dev/null; then
        mv \$d $R/failed-staging-partial/\$(basename \$d)-$ts 2>/dev/null || sudo -n mv \$d $R/failed-staging-partial/\$(basename \$d)-$ts
      fi
    done
    n=0; for d in $R/deployments/managed/$REL $R/deployments/managed/$REL-sealed $R/deployments/resident-manifest-archives/$REL-sealed $R/IDCS-releases/$REL; do
      { [ -e \$d ] || sudo -n test -e \$d 2>/dev/null; } && n=\$((n+1)); done
    echo \"$h leftovers: \$n\"" < /dev/null || echo "$h unreachable"
done
systemctl --user reset-failed "idcs-candidate$N-activate" 2>/dev/null
echo "PC leftovers: $(ls -d $P/deployments/handoff/candidate$N-* $P/deployments/managed/$REL* $P/deployments/resident-manifest-archives/$REL-sealed $P/IDCS-releases/$REL 2>/dev/null | wc -l)"
