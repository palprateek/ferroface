#!/usr/bin/env bash
# Run only help and generated-input inference in a hardware-less sandbox.
set -euo pipefail
(( EUID != 0 )) || { echo 'run unprivileged' >&2; exit 1; }
[[ $# == 3 ]] || { echo 'usage: smoke-test.sh <staged root> <signed onnxruntime-cpu archive> <signed cpuinfo archive>' >&2; exit 1; }
root=$(realpath -e "$1")
ort=$(realpath -e "$2")
cpuinfo=$(realpath -e "$3")
pacman-key --verify "$ort.sig" "$ort"
pacman-key --verify "$cpuinfo.sig" "$cpuinfo"

scratch=$(mktemp -d "${TMPDIR:-/tmp}/omaface-native-smoke.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
bsdtar -xf "$ort" -C "$scratch" 'usr/lib/libonnxruntime*.so*'
bsdtar -xf "$cpuinfo" -C "$scratch" usr/lib/libcpuinfo.so
libs=()
for library in "$scratch/usr/lib/"*.so*; do
    libs+=(--ro-bind "$(realpath -e "$library")" "/usr/lib/${library##*/}")
done
cpus=$(awk '$1 == "Cpus_allowed_list:" {split($2, parts, /[,-]/); print parts[1]}' /proc/self/status)
sandbox=(taskset -c "$cpus" bwrap --unshare-all --die-with-parent --new-session --clearenv
    --chdir / --proc /proc --dev /dev
    --ro-bind /usr/lib /hostlib --symlink hostlib /lib --symlink hostlib /lib64
    --setenv LD_LIBRARY_PATH /usr/lib:/hostlib
    --ro-bind "$root/usr/bin/omaface" /usr/bin/omaface
    --ro-bind "$root/usr/lib/omaface" /usr/lib/omaface
    --ro-bind "$root/usr/share/omaface" /usr/share/omaface
    "${libs[@]}")

"${sandbox[@]}" /usr/bin/omaface --help
[[ $("${sandbox[@]}" /usr/lib/omaface/omaface-engine backend-id) == omaface-rust-v1 ]]
"${sandbox[@]}" /usr/lib/omaface/omaface-engine selftest
