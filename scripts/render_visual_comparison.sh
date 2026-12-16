#!/usr/bin/env bash
# Render matched views, check exact RGB equality, and publish the figure and web assets.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-${ROOT_DIR}/build}"
WORK_DIR="${BUILD_DIR}/render_compare"
MESH_DIR="${MESH_DIR:-${ROOT_DIR}/meshes}"
WIDTH="${WIDTH:-1920}"
HEIGHT="${HEIGHT:-1080}"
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
    local name="$1" mesh="$2"
    shift 2
    local obj="${MESH_DIR}/${mesh}.obj"
    local sah2="${WORK_DIR}/${mesh}_sah2.bvh"
    local msah4="${WORK_DIR}/${mesh}_msah4.bvh"
    local prefix="${WORK_DIR}/${name}"
    if [[ ! -f "${obj}" ]]; then
        echo "error: missing required ${obj}" >&2
        exit 1
    fi

    # Rebuild from the selected mesh so a cached tree cannot mask a changed input.
    "${BUILD_DIR}/bvhbuild" "${obj}" "${sah2}" --kind sah2
    "${BUILD_DIR}/bvhbuild" "${sah2}" "${msah4}" --kind msah4
    local layout
    for layout in stock prepared; do
        "${BUILD_DIR}/bvhrender" "${msah4}" "${prefix}_${layout}.ppm" \
            --width "${WIDTH}" --height "${HEIGHT}" --layout "${layout}" \
            --stats "${prefix}_${layout}.json" "$@"
    done
    PAIRS+=(--pair "${name^}:${prefix}_stock.ppm:${prefix}_prepared.ppm")
}

bistro=bistro
if [[ -f "${MESH_DIR}/bistro_exterior.obj" ]]; then
    bistro=bistro_exterior
elif [[ ! -f "${MESH_DIR}/bistro.obj" ]]; then
    echo "error: expected bistro_exterior.obj or bistro.obj in ${MESH_DIR}" >&2
    exit 1
fi

render_scene dragon dragon
render_scene sponza sponza --interior
render_scene bistro "${bistro}" --orbit 270 32

python3 "${ROOT_DIR}/tools/compare_renders.py" \
    "${PAIRS[@]}" --render-stats --out "${OUT_FIG}" --web-dir "${WEB_DIR}" --require-lossless
