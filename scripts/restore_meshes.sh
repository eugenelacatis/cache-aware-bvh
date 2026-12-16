#!/usr/bin/env bash
# Restore the exact OBJ inputs without overwriting an existing local mesh.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p meshes
tmp=$(mktemp -d meshes/.restore.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
while read -r hash path; do
    name=${path##*/}
    if [[ ! -e $path ]]; then
        xz -dc "data/meshes/$name.xz" > "$tmp/$name"
        printf '%s  %s\n' "$hash" "$tmp/$name" | sha256sum --check --status
        mv -n "$tmp/$name" "$path"
    fi
done < data/meshes/SHA256SUMS
sha256sum --check data/meshes/SHA256SUMS
