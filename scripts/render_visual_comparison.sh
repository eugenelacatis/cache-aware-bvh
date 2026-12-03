#!/usr/bin/env bash
# Render Stock MSAH4 vs. Compact + Sibling Prepared on Dragon and Sponza,
# verify zero pixel error, and emit both report and web showcase comparison PNGs.
#
# Usage:
#   ./scripts/render_visual_comparison.sh [build_dir]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-${ROOT_DIR}/build}"
WORK_DIR="${BUILD_DIR}/render_compare"
WIDTH="${WIDTH:-960}"
HEIGHT="${HEIGHT:-600}"
OUT_FIG="${OUT_FIG:-${ROOT_DIR}/docs/plots/plot5_visual_quality_comparison.png}"
WEB_DIR="${WEB_DIR:-${ROOT_DIR}/web/public/comparisons}"

for bin in bvhbuild bvhrender; do
    if [[ ! -x "${BUILD_DIR}/${bin}" ]]; then
        echo "error: missing ${BUILD_DIR}/${bin} (build first)" >&2
        exit 1
    fi
done

mkdir -p "${WORK_DIR}"
PAIRS=()

render_scene() {
    local name="$1"
    local label="$2"
    local obj="$3"
    local cam_flag="$4"

    if [[ ! -f "${obj}" ]]; then
        echo "error: missing required ${obj} for scene ${name}" >&2
        exit 1
    fi

    local sah2="${WORK_DIR}/${name}_sah2.bvh"
    local msah4="${WORK_DIR}/${name}_msah4.bvh"
    local stock_ppm="${WORK_DIR}/${name}_stock.ppm"
    local sibling_ppm="${WORK_DIR}/${name}_sibling.ppm"

    [[ -f "${sah2}" ]] || "${BUILD_DIR}/bvhbuild" "${obj}" "${sah2}" --kind sah2
    [[ -f "${msah4}" ]] || "${BUILD_DIR}/bvhbuild" "${sah2}" "${msah4}" --kind msah4

    # shellcheck disable=SC2086
    "${BUILD_DIR}/bvhrender" "${msah4}" "${stock_ppm}" --width "${WIDTH}" --height "${HEIGHT}" --layout stock ${cam_flag}
    # shellcheck disable=SC2086
    "${BUILD_DIR}/bvhrender" "${msah4}" "${sibling_ppm}" --width "${WIDTH}" --height "${HEIGHT}" --layout sibling ${cam_flag}
    PAIRS+=(--pair "${label}:${stock_ppm}:${sibling_ppm}")
}

render_scene "dragon" "Stanford Dragon (871K tris)" "${ROOT_DIR}/meshes/dragon.obj" ""
render_scene "sponza" "Crytek Sponza (262K tris)" "${ROOT_DIR}/meshes/sponza.obj" "--interior"
render_scene "bistro" "Amazon Lumberyard Bistro" "${ROOT_DIR}/meshes/bistro.obj" "--interior"

if [[ "${#PAIRS[@]}" -eq 0 ]]; then
    echo "error: neither meshes/dragon.obj nor meshes/sponza.obj found" >&2
    exit 1
fi

python3 "${ROOT_DIR}/tools/compare_renders.py" \
    "${PAIRS[@]}" \
    --out "${OUT_FIG}" \
    --web-dir "${WEB_DIR}" \
    --require-lossless
