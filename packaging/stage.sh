#!/usr/bin/env bash
# Offline build and staging only. Nothing in this script installs files on the host.
set -euo pipefail

die() { echo "stage: $*" >&2; exit 1; }
(( EUID != 0 )) || die 'run as an unprivileged user'
[[ $# == 3 ]] || die 'usage: stage.sh <debug|release> <scratch directory> <model directory>'
profile=$1
case "$profile" in
    debug)  flags=() ;;
    release) flags=(--release) ;;
    *) die "unknown profile: $profile" ;;
esac

here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/..")
models=$(realpath -e "$3")
work=$(realpath -e "$2")
[[ -d $models ]] || die 'model input is not a directory'
[[ -d $work && -O $work && -w $work ]] || die 'scratch directory must be writable and yours'
[[ $work != "$repo" && $work != "$repo/"* && $work != "$models" && $work != "$models/"* ]] ||
    die 'scratch directory must be outside the source and model trees'
[[ -z $(find "$work" -mindepth 1 -maxdepth 1 ! -name target -print -quit) ]] ||
    die 'scratch directory may contain only a Cargo target directory'
[[ ! -L $work/target && ( ! -e $work/target || ( -d $work/target && -O $work/target ) ) ]] ||
    die 'unsafe Cargo target directory'

pins=$here/models
manifests=(SHA256SUMS SHA256SUMS.pad SHA256SUMS.attention SHA256SUMS.candidate)
for manifest in "${manifests[@]}"; do
    (cd "$models" && sha256sum --strict -c "$pins/$manifest")
done

stage=$work/root
usr=$stage/usr
share=$usr/share/omafaze
lib=$usr/lib/omafaze
system=$repo/integration/system
assets=$repo/integration/assets

export RUSTFLAGS="--remap-path-prefix=$repo=omafaze --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo${RUSTFLAGS:+ $RUSTFLAGS}"
cargo=("${CARGO:-cargo}" build --offline --locked --target-dir "$work/target")
"${cargo[@]}" "${flags[@]}" --manifest-path "$repo/crates/omafaze/Cargo.toml" --bin omafaze
if [[ $profile == release ]] &&
    LC_ALL=C grep -aFq 'rust/parity/reference.sh' "$work/target/$profile/omafaze"; then
    die 'release requires the standalone CLI; the legacy reference runner is still compiled in'
fi
"${cargo[@]}" "${flags[@]}" --manifest-path "$repo/crates/omafaze-pam/Cargo.toml" --bin omafaze-pam
"${cargo[@]}" "${flags[@]}" --manifest-path "$repo/crates/runtime/Cargo.toml" \
    -p faceid-engine --no-default-features --features candidate-scanner
# This must unwind even on release builds: a PAM module panic must not kill sudo.
"${cargo[@]}" --manifest-path "$repo/crates/runtime/Cargo.toml" \
    --profile pam -p faceid-pam-module --no-default-features --features omafaze-compat

install -Dm0755 "$work/target/$profile/omafaze" "$usr/bin/omafaze"
install -Dm0755 "$work/target/$profile/faceid-engine" "$lib/omafaze-engine"
install -Dm0755 "$work/target/$profile/omafaze-pam" "$lib/omafaze-pam"
install -Dm0644 "$work/target/pam/libpam_faceid.so" "$lib/pam_omafaze.so"

install -d -m0755 "$share/models"
for manifest in "${manifests[@]}"; do
    install -m0644 "$pins/$manifest" "$share/models"
    while read -r _ name; do
        install -m0644 "$models/$name" "$share/models/"
    done <"$pins/$manifest"
    (cd "$share/models" && sha256sum --strict -c "$manifest")
done

install -Dm0644 "$system/config" "$share/config"
install -Dm0644 "$assets"/plugin/*.qml "$assets/plugin/manifest.json" -t "$share/plugin"
install -Dm0644 "$repo/integration"/pam/* -t "$share/pam"
install -Dm0644 "$assets"/sddm/* -t "$usr/share/sddm/themes/omafaze"
install -Dm0644 "$assets/desktop/omafaze.desktop" "$usr/share/applications/omafaze.desktop"
install -Dm0644 "$assets/desktop/omafaze.svg" "$usr/share/icons/hicolor/scalable/apps/omafaze.svg"
install -Dm0644 "$system/omafaze.policy" "$usr/share/polkit-1/actions/local.omafaze.policy"
install -Dm0644 "$system/omafaze.tmpfiles" "$usr/lib/tmpfiles.d/omafaze.conf"
install -Dm0644 "$system/omafaze.sysusers" "$usr/lib/sysusers.d/omafaze.conf"
install -Dm0644 "$system/omafaze.socket" "$system/omafaze-scan.socket" -t "$usr/lib/systemd/system"

render() {
    install -Dm"$1" /dev/null "$3"
    sed 's|@PREFIX@|/usr|g' "$2" >"$3"
}
render 0644 "$system/omafaze@.service" "$usr/lib/systemd/system/omafaze@.service"
render 0644 "$system/omafaze-scan@.service" "$usr/lib/systemd/system/omafaze-scan@.service"
render 0755 "$system/post-update" "$share/hooks/post-update"

licenses=$usr/share/licenses/omafaze
install -Dm0644 "$repo/LICENSE" "$repo/NOTICE" -t "$licenses"
install -Dm0644 "$pins/SOURCES" "$licenses/MODELS"
install -Dm0644 "$pins/YUNET-LICENSE" "$pins/GAZE-LICENSE" "$pins/APACHE-2.0" -t "$licenses"
install -Dm0644 "$here/THIRD-PARTY-RUST" "$licenses/THIRD-PARTY-RUST"
install -Dm0644 "$repo/docs/provenance.md" "$licenses/PORT-NOTICE"
install -Dm0644 "$repo/crates/runtime/LICENSE" "$licenses/RUNTIME-LICENSE"
install -Dm0644 "$repo/crates/runtime/NOTICE" "$licenses/RUNTIME-NOTICE"

bash "$here/verify-stage.sh" "$stage" "$profile"
echo "Staged $profile files in $stage"
