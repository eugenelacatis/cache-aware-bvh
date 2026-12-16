#!/usr/bin/env bash
# Run the RTX 5070 heavy tier with the same traversal flags and ray seeds as Turing.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${BUILD_DIR:-}" && -x "${SCRIPT_DIR}/../build-rtx5070/bvhtrace" ]]; then
    export BUILD_DIR="${SCRIPT_DIR}/../build-rtx5070"
fi

export HEAVY_5070=1
exec "${SCRIPT_DIR}/run_2070s_method.sh" "${1:-rtx5070}"
