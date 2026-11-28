#!/usr/bin/env bash
# Static validation only: no activation, installation, PAM, or camera access.
set -euo pipefail

die() { echo "verify-stage: $*" >&2; exit 1; }
[[ $# == 2 ]] || die 'usage: verify-stage.sh <staged root> <debug|release>'
root=$(realpath -e "$1")
[[ $root != / && -d $root/usr ]] || die 'expected a scratch root'
[[ $2 == debug || $2 == release ]] || die 'expected debug or release profile'
here=$(dirname "$(realpath "$0")")
usr=$root/usr
lib=$usr/lib/omafaze
share=$usr/share/omafaze
units=$usr/lib/systemd/system

[[ -z $(find "$root" ! -type f ! -type d -print -quit) ]] || die 'unexpected special file or symlink'
[[ -z $(find "$root" -mindepth 1 \( -perm /6000 -o -perm /0022 \) -print -quit) ]] ||
    die 'set-ID or group/world-writable entry'
[[ -z $(find "$root" -mindepth 1 -maxdepth 1 ! -name usr -print -quit) ]] ||
    die 'package must contain no active /etc or runtime state'
[[ ! -e $usr/share/libalpm && ! -e $units/sockets.target.wants ]] ||
    die 'package must contain no transaction hook or enabled unit'
while IFS= read -r entry; do
    case "$entry" in
        usr/bin/omafaze|usr/lib/omafaze/omafaze-engine|usr/lib/omafaze/omafaze-pam|usr/share/omafaze/hooks/post-update) ;;
        *) die "unexpected executable: $entry" ;;
    esac
done < <(find "$root" -type f -perm /0111 -printf '%P\n')

for binary in "$usr/bin/omafaze" "$lib/omafaze-engine" "$lib/omafaze-pam"; do
    [[ -x $binary ]] || die "missing executable: $binary"
    readelf -h "$binary" >/dev/null
    if readelf -W -d "$binary" | grep -E 'NEEDED.*(libpython|libopencv)'; then
        die "legacy runtime dependency in $binary"
    fi
done
readelf -h "$lib/pam_omafaze.so" >/dev/null
readelf -W --dyn-syms "$lib/pam_omafaze.so" |
    awk '$7 != "UND" && $8 == "pam_sm_authenticate" { auth=1 }
         $7 != "UND" && $8 == "pam_sm_setcred" { cred=1 }
         END { exit !(auth && cred) }'
if LC_ALL=C grep -aEq 'FACEID_STATE_DIR|enroll-image' "$lib/omafaze-engine"; then
    die 'test-only hooks found in the engine'
fi
if [[ $2 == release ]] && LC_ALL=C grep -aFq 'rust/parity/reference.sh' "$usr/bin/omafaze"; then
    die 'legacy runner found in release CLI'
fi

for manifest in SHA256SUMS SHA256SUMS.pad SHA256SUMS.attention SHA256SUMS.candidate; do
    cmp "$here/models/$manifest" "$share/models/$manifest"
    (cd "$share/models" && sha256sum --strict -c "$manifest")
done
licenses=$usr/share/licenses/omafaze
cmp "$here/models/SOURCES" "$licenses/MODELS"
cmp "$here/models/YUNET-LICENSE" "$licenses/YUNET-LICENSE"
cmp "$here/models/GAZE-LICENSE" "$licenses/GAZE-LICENSE"
cmp "$here/models/APACHE-2.0" "$licenses/APACHE-2.0"
cmp "$here/THIRD-PARTY-RUST" "$licenses/THIRD-PARTY-RUST"
[[ -s $share/config && -s $share/plugin/Settings.qml && -s $share/plugin/manifest.json ]]
for pam in omafaze-lock polkit-1.auth sddm.auth sudo.auth; do
    [[ -s $share/pam/$pam ]] || die "missing PAM template: $pam"
done
[[ -s $usr/share/sddm/themes/omafaze/Main.qml && -s $usr/share/icons/hicolor/scalable/apps/omafaze.svg ]]
[[ -x $share/hooks/post-update ]]
sh -n "$share/hooks/post-update"
grep -Fxq 'exec /usr/bin/omafaze doctor --after-update' "$share/hooks/post-update"
desktop-file-validate "$usr/share/applications/omafaze.desktop"
[[ $(xmllint --nonet --xpath \
    'string(/policyconfig/action[@id="local.omafaze.manage"]/annotate[@key="org.freedesktop.policykit.exec.path"])' \
    "$usr/share/polkit-1/actions/local.omafaze.policy") == /usr/bin/omafaze ]]

systemd-analyze verify --root="$root" --man=no --generators=no --recursive-errors=no \
    omafaze.socket omafaze@.service omafaze-scan.socket omafaze-scan@.service
systemd-sysusers --root="$root" --dry-run omafaze.conf
systemd-tmpfiles --root="$root" --dry-run --create omafaze.conf
grep -Fxq 'SocketMode=0600' "$units/omafaze-scan.socket"
grep -Fxq 'User=omafaze-scan' "$units/omafaze-scan@.service"
grep -Fxq 'DeviceAllow=char-video4linux rw' "$units/omafaze-scan@.service"
grep -Fxq 'RuntimeMaxSec=150' "$units/omafaze-scan@.service"
! grep -Eq '^[[:space:]]*LimitCPU[[:space:]]*=' "$units/omafaze-scan@.service" ||
    die 'scanner must not have a cumulative CPU limit that can cut enrollment short'
grep -Fxq 'CPUQuota=400%' "$units/omafaze-scan@.service"
grep -Fxq 'ReadWritePaths=/run/omafaze /var/lib/omafaze' "$units/omafaze@.service"
echo 'Static stage verification passed'
