#!/usr/bin/env bash
# Populate the model cache used by the offline package builder.
set -euo pipefail
manifests=(SHA256SUMS SHA256SUMS.pad SHA256SUMS.attention)
if [[ ${1-} == --candidate ]]; then
    manifests+=(SHA256SUMS.candidate)
    shift
fi
(( $# <= 1 )) || { echo 'usage: fetch-models.sh [--candidate] [model directory]' >&2; exit 2; }
here=$(dirname "$(realpath "$0")")
pins=$here/models
cache=${1:-${XDG_CACHE_HOME:-$HOME/.cache}/omaface-rust/models}
mkdir -p -- "$cache"
scratch=$(mktemp -d "$cache/.download.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

for manifest in "${manifests[@]}"; do
    while read -r digest model; do
        if [[ -f $cache/$model ]] &&
            (cd "$cache" && printf '%s  %s\n' "$digest" "$model" | sha256sum --status -c -); then
            continue
        fi
        url=$(awk -F / -v name="$model" '$NF == name {print}' "$pins/URLS")
        [[ $url == https://* && $url != *$'\n'* ]] || { echo "Missing or ambiguous URL for $model" >&2; exit 1; }
        curl --proto '=https' --proto-redir '=https' --fail --location --silent --show-error \
            --retry 2 --output "$scratch/$model" "$url"
        (cd "$scratch" && printf '%s  %s\n' "$digest" "$model" | sha256sum --strict -c -)
        mv -fT -- "$scratch/$model" "$cache/$model"
    done <"$pins/$manifest"
    (cd "$cache" && sha256sum --strict -c "$pins/$manifest")
done
