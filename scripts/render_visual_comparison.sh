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
HEAT_FIG="${HEAT_FIG:-${ROOT_DIR}/docs/plots/plot7_memory_per_pixel.png}"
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
    local export_flags=()
    if [[ "${GPU_CHECK:-0}" == 1 ]]; then
        export_flags=(--export-rays "${prefix}.rays")
    fi
    for layout in stock prepared; do
        "${BUILD_DIR}/bvhrender" "${msah4}" "${prefix}_${layout}.ppm" \
            --width "${WIDTH}" --height "${HEIGHT}" --layout "${layout}" \
            --stats "${prefix}_${layout}.json" "${export_flags[@]}" "$@"
        export_flags=()
    done
    if [[ "${GPU_CHECK:-0}" == 1 ]]; then
        local flags=()
        for layout in stock prepared direct; do
            flags=()
            if [[ "${layout}" != stock ]]; then
                flags=(--compact-nodes --grouped-dense-triangles --sibling-vertex-reuse
                       --sibling-max-leaves 4 --sibling-fill-tails --sibling-prepared-decode)
            fi
            if [[ "${layout}" == direct ]]; then
                flags+=(--sibling-direct-child-order)
            fi
            local gpu="${prefix}_gpu_${layout}"
            "${BUILD_DIR}/bvhtrace" "${msah4}" "${prefix}.rays" --warmup 1 --iters 1 \
                --lazy-stack --camera-ids "${gpu}.ids" "${flags[@]}"
            "${BUILD_DIR}/bvhrender" "${msah4}" "${gpu}.ppm" --width "${WIDTH}" --height "${HEIGHT}" \
                --shade-ids "${gpu}.ids" "$@"
            cmp "${prefix}_stock.ppm" "${gpu}.ppm"
            echo "GPU ${name} ${layout} matches the CPU stock render"
        done
    fi
    PAIRS+=(--pair "${name^}:${prefix}_stock.ppm:${prefix}_prepared.ppm")
}

bistro=bistro
if [[ -f "${MESH_DIR}/bistro_exterior.obj" ]]; then
    bistro=bistro_exterior
elif [[ ! -f "${MESH_DIR}/bistro.obj" ]]; then
    echo "error: expected bistro_exterior.obj or bistro.obj in ${MESH_DIR}" >&2
    exit 1
fi

# Sector heatmaps for the website's memory view, drawn with the same camera as each website render.
HEAT=()
render_heat() {
    local label="$1" tree="$2"
    shift 2
    local prefix="${WORK_DIR}/${label,,}_sectors"
    local layout
    for layout in stock prepared; do
        "${BUILD_DIR}/bvhrender" "${tree}" "${prefix}_${layout}.ppm" --mode sectors \
            --width "${WIDTH}" --height "${HEIGHT}" --layout "${layout}" --stats "${prefix}_${layout}.json" "$@"
    done
    HEAT+=(--heat "${label}:${prefix}_stock.ppm:${prefix}_prepared.ppm")
}

render_scene dragon dragon
# The dragon covers a small part of the frame, so a lower color scale keeps it readable.
render_heat Dragon "${WORK_DIR}/dragon_msah4.bvh" --scale-max 128
render_scene sponza sponza --interior
render_heat Sponza "${WORK_DIR}/sponza_msah4.bvh" --interior
WEB_PAIRS=("${PAIRS[@]}")
render_scene bistro "${bistro}" --orbit 270 32

# The website shows Bistro from street level so its fine geometry is visible; the figure keeps the overview.
street="${WORK_DIR}/bistro_street"
street_camera=(--eye 0.256 0.2 0.452 --target 0.742 0.235 0.666)
for layout in stock prepared; do
    "${BUILD_DIR}/bvhrender" "${WORK_DIR}/${bistro}_msah4.bvh" "${street}_${layout}.ppm" \
        --width "${WIDTH}" --height "${HEIGHT}" --layout "${layout}" --stats "${street}_${layout}.json" \
        "${street_camera[@]}"
done
WEB_PAIRS+=(--pair "Bistro:${street}_stock.ppm:${street}_prepared.ppm")
render_heat Bistro "${WORK_DIR}/${bistro}_msah4.bvh" "${street_camera[@]}"

python3 "${ROOT_DIR}/tools/compare_renders.py" \
    "${PAIRS[@]}" --render-stats --out "${OUT_FIG}" --require-lossless
python3 "${ROOT_DIR}/tools/compare_renders.py" \
    "${WEB_PAIRS[@]}" "${HEAT[@]}" --render-stats --out "${WORK_DIR}/web_comparison.png" --web-dir "${WEB_DIR}" \
    --heat-figure "Sponza:${HEAT_FIG}" --require-lossless
