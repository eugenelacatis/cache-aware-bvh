#!/usr/bin/env bash
# End-to-end Ubuntu GPU benchmark runner for RTX 2070 Super (sm_75) and RTX 5070 (sm_120).
# Builds 2-wide SAH, 4-wide SAH collapse, 4-wide MSAH-cost collapse, and 4-wide
# memory-aware collapse across a tau sweep (with SA and measured P), then runs
# bvhtrace timing + counters and optional Nsight Compute DRAM profiling.
#
# Usage:
#   ./scripts/run_benchmarks.sh [gpu_tag]
# Environment overrides:
#   BUILD_DIR=build   RAY_COUNT=1000000   RUN_NCU=1   LARGE_GRID=3,3,2

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
BISTRO_OBJ="${ROOT_DIR}/meshes/bistro_exterior.obj"
if [[ ! -f "${BISTRO_OBJ}" ]]; then
    BISTRO_OBJ="${ROOT_DIR}/meshes/bistro.obj"
fi
RAY_COUNT="${RAY_COUNT:-1000000}"
MEAS_RAYS="${MEAS_RAYS:-32768}"
RUN_NCU="${RUN_NCU:-1}"
TAUS=(0.1 0.03 0.01 0.003 0.001 0.0003)

if [[ $# -ge 1 ]]; then
    GPU_TAG="$1"
elif command -v nvidia-smi >/dev/null 2>&1; then
    GPU_RAW="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr '[:upper:] ' '[:lower:]_')"
    GPU_TAG="${GPU_RAW//[^a-z0-9_]/}"
else
    GPU_TAG="gpu"
fi

OUT_DIR="${ROOT_DIR}/results/${GPU_TAG}"
WORK_DIR="${BUILD_DIR}/bench_work"
TREE_CSV="${OUT_DIR}/tree_metrics.csv"
TIMING_CSV="${OUT_DIR}/gpu_timing.csv"
NCU_CSV="${OUT_DIR}/ncu_metrics.csv"

for bin in bvhbuild raygen tracedump bvhtrace bruteforce; do
    if [[ ! -x "${BUILD_DIR}/${bin}" ]]; then
        echo "error: missing ${BUILD_DIR}/${bin} (build first with: cmake -S . -B build && cmake --build build -j)" >&2
        exit 1
    fi
done

HAS_NCU=0
NCU_FAILURES=0
if [[ "${RUN_NCU}" == "1" ]] && command -v ncu >/dev/null 2>&1; then
    # Nsight can return success while reporting a query error in its output.
    if ! NCU_AVAILABLE="$(ncu --query-metrics --devices 0 --query-metrics-mode all 2>&1)" \
        || [[ "${NCU_AVAILABLE}" == *"==ERROR=="* || "${NCU_AVAILABLE}" == *"ERR_NVGPUCTRPERM"* ]]; then
        printf '%s\n' "${NCU_AVAILABLE}" >&2
        if [[ "${NCU_AVAILABLE}" == *"ERR_NVGPUCTRPERM"* ]]; then
            echo "error: Nsight Compute needs access to GPU performance counters. Use authorized profiling access or set RUN_NCU=0 for CUDA timing only." >&2
        else
            echo "error: could not query Nsight Compute metrics for CUDA device 0" >&2
        fi
        exit 1
    fi
    NCU_METRICS="$(python3 "${ROOT_DIR}/scripts/ncu_metrics.py" select <<< "${NCU_AVAILABLE}")" || exit 1
    unset NCU_AVAILABLE
    echo "Nsight Compute counters: ${NCU_METRICS}"
    HAS_NCU=1
else
    echo "note: skipping ncu profiling (RUN_NCU=${RUN_NCU}, ncu in PATH=$(command -v ncu || echo no))"
fi

mkdir -p "${OUT_DIR}" "${WORK_DIR}"
declare -A checkpoint=()
if [[ ${2:-} == --resume ]]; then
    [[ $HAS_NCU == 1 && $RAY_COUNT == 1000000 ]] || exit 2
    saved=$(python3 "$ROOT_DIR/scripts/track1_checkpoint.py" "$OUT_DIR" "$WORK_DIR")
    while read -r state key; do checkpoint[$key]=$state; done <<< "$saved"
else
    rm -f "${TREE_CSV}" "${TIMING_CSV}" "${NCU_CSV}"
    echo "scene,tree_tag,ray_kind,mode,metric_name,metric_unit,metric_value" > "${NCU_CSV}"
fi

profile_one() {
    local scene="$1"
    local tree_tag="$2"
    local tree_bvh="$3"
    local ray_kind="$4"
    local ray_file="$5"
    local mode="$6"
    local verify_flag="$7"

    local key="$scene/$tree_tag/$ray_kind/$mode"
    if [[ ${checkpoint[$key]:-} == profiled ]]; then return 0; fi
    if [[ ${checkpoint[$key]:-} != timed ]]; then
        "${BUILD_DIR}/bvhtrace" "${tree_bvh}" "${ray_file}" \
            --mode "${mode}" --warmup 2 --iters 5 --stats ${verify_flag} \
            --scene "${scene}" --csv "${TIMING_CSV}"
    fi

    if [[ "${HAS_NCU}" == "1" ]]; then
        local raw_profile profile_rows
        echo "Profiling $key"
        if raw_profile="$(ncu --cache-control none --clock-control base \
            -k regex:bvhTraceKernel --launch-skip 1 --launch-count 1 \
            --csv --print-metric-name name --print-units base --metrics "${NCU_METRICS}" \
            "${BUILD_DIR}/bvhtrace" "${tree_bvh}" "${ray_file}" --mode "${mode}" --warmup 1 --iters 1)" \
            && profile_rows="$(python3 "${ROOT_DIR}/scripts/ncu_metrics.py" format \
                "${scene}" "${tree_tag}" "${ray_kind}" "${mode}" "${NCU_METRICS}" <<< "${raw_profile}")"; then
            printf '%s\n' "${profile_rows}" >> "${NCU_CSV}"
        else
            printf '%s\n' "${raw_profile}" >&2
            echo "warning: Nsight Compute failed on ${scene}/${tree_tag}/${ray_kind}/${mode}" >&2
            NCU_FAILURES=$((NCU_FAILURES + 1))
        fi
    fi
}

run_scene() {
    local scene="$1"
    local input_spec="$2"
    local extra_build_flags="$3"
    local cam_flags="$4"

    echo "=== Scene: ${scene} ==="
    local sah2="${WORK_DIR}/${scene}_sah2.bvh"
    local sah4="${WORK_DIR}/${scene}_sah4.bvh"
    local msah4="${WORK_DIR}/${scene}_msah4.bvh"
    local iso_rays="${WORK_DIR}/${scene}_isotropic.rays"
    local cam_rays="${WORK_DIR}/${scene}_camera.rays"
    local bnc_rays="${WORK_DIR}/${scene}_bounce.rays"
    if [[ ${checkpoint[$scene]:-} != built ]]; then
        # shellcheck disable=SC2086
        "${BUILD_DIR}/bvhbuild" ${input_spec} "${sah2}" --kind sah2 ${extra_build_flags} --scene "${scene}" --stats-csv "${TREE_CSV}"

        "${BUILD_DIR}/bvhbuild" "${sah2}" "${sah4}" --kind sah4 --scene "${scene}" --stats-csv "${TREE_CSV}"
        "${BUILD_DIR}/bvhbuild" "${sah2}" "${msah4}" --kind msah4 --scene "${scene}" --stats-csv "${TREE_CSV}"

        for tau in "${TAUS[@]}"; do
            local mem_bvh="${WORK_DIR}/${scene}_mem4_${tau}.bvh"
            "${BUILD_DIR}/bvhbuild" "${sah2}" "${mem_bvh}" --kind mem4 --tau "${tau}" --scene "${scene}" --stats-csv "${TREE_CSV}"
        done

        "${BUILD_DIR}/raygen" "${sah2}" "${iso_rays}" "${RAY_COUNT}" 1 --kind isotropic
        # shellcheck disable=SC2086
        "${BUILD_DIR}/raygen" "${sah2}" "${cam_rays}" "${RAY_COUNT}" 2 --kind camera ${cam_flags}
        "${BUILD_DIR}/raygen" "${sah2}" "${bnc_rays}" "${RAY_COUNT}" 3 --kind bounce

        # Low-resolution bounce trace pass for measured-P memory-aware trees.
        local meas_rays="${WORK_DIR}/${scene}_meas_bounce.rays"
        local meas_trace="${WORK_DIR}/${scene}_meas_bounce.trace"
        "${BUILD_DIR}/raygen" "${sah2}" "${meas_rays}" "${MEAS_RAYS}" 99 --kind bounce
        "${BUILD_DIR}/tracedump" "${sah2}" "${meas_rays}" "${meas_trace}" closest
        for tau in 0.01 0.003 0.001; do
            local mtree="${WORK_DIR}/${scene}_mem4_meas_${tau}.bvh"
            "${BUILD_DIR}/bvhbuild" "${sah2}" "${mtree}" --kind mem4 --tau "${tau}" --p-trace "${meas_trace}" --scene "${scene}" --stats-csv "${TREE_CSV}"
        done

    fi
    local trees=("sah2:${sah2}" "sah4:${sah4}" "msah4:${msah4}")
    for tau in "${TAUS[@]}"; do
        trees+=("mem4_sa_${tau}:${WORK_DIR}/${scene}_mem4_${tau}.bvh")
    done
    for tau in 0.01 0.003 0.001; do
        trees+=("mem4_meas_${tau}:${WORK_DIR}/${scene}_mem4_meas_${tau}.bvh")
    done

    local first=1
    for entry in "${trees[@]}"; do
        local tag="${entry%%:*}"
        local bvh="${entry#*:}"
        local vflag=""
        if [[ "${first}" == "1" ]]; then
            vflag="--verify"
            first=0
        fi
        # Step 1 of model-fidelity ladder: isotropic random lines with all-hit kernel.
        profile_one "${scene}" "${tag}" "${bvh}" "isotropic" "${iso_rays}" "all" "${vflag}"
        # Closest-hit workloads: isotropic, bounce, and camera.
        profile_one "${scene}" "${tag}" "${bvh}" "isotropic" "${iso_rays}" "closest" ""
        profile_one "${scene}" "${tag}" "${bvh}" "bounce" "${bnc_rays}" "closest" ""
        profile_one "${scene}" "${tag}" "${bvh}" "camera" "${cam_rays}" "closest" ""
    done
}

# 1. Always run synthetic T8 scenes (fast sanity + strict E_mem theorem test).
run_scene "t8_small" "--t8" "--t8-gadgets 32 --t8-tris 20" ""
run_scene "t8_large" "--t8" "--t8-gadgets 512 --t8-tris 24" ""

# Hypothesis 1 sanity check: brute force vs 2-wide BVH on t8_large (16K rays).
BF_RAYS="${WORK_DIR}/t8_bf.rays"
if [[ ${2:-} != --resume || ! -s $OUT_DIR/bruteforce_vs_bvh.txt ]]; then
    "${BUILD_DIR}/raygen" "${WORK_DIR}/t8_large_sah2.bvh" "${BF_RAYS}" 16384 7
    "${BUILD_DIR}/bruteforce" "${WORK_DIR}/t8_large_sah2.bvh" "${BF_RAYS}" | tee "${OUT_DIR}/bruteforce_vs_bvh.txt"
    "${BUILD_DIR}/bvhtrace" "${WORK_DIR}/t8_large_sah2.bvh" "${BF_RAYS}" --warmup 1 --iters 5 | tee -a "${OUT_DIR}/bruteforce_vs_bvh.txt"
fi

# 2. Stanford Dragon (if meshes/dragon.obj exists).
if [[ -f "${ROOT_DIR}/meshes/dragon.obj" ]]; then
    run_scene "dragon" "${ROOT_DIR}/meshes/dragon.obj" "" ""
    run_scene "dragon_2x2x2" "${ROOT_DIR}/meshes/dragon.obj" "--grid 2,2,2" ""
fi

# 3. Crytek Sponza + tiled copies to spill both 4 MB (2070S) and 48 MB (5070) L2 caches.
if [[ -f "${ROOT_DIR}/meshes/sponza.obj" ]]; then
    run_scene "sponza" "${ROOT_DIR}/meshes/sponza.obj" "" "--interior"
    run_scene "sponza_2x2x1" "${ROOT_DIR}/meshes/sponza.obj" "--grid 2,2,1" "--interior"
    run_scene "sponza_large" "${ROOT_DIR}/meshes/sponza.obj" "--grid ${LARGE_GRID:-3,3,2}" "--interior"
fi

# 4. Amazon Lumberyard Bistro (required multi-million-triangle architectural scene).
if [[ ! -f "${BISTRO_OBJ}" ]]; then
    echo "error: missing required ${BISTRO_OBJ} (download Amazon Lumberyard Bistro from https://casual-effects.com/data/ and save as meshes/bistro.obj)" >&2
    exit 1
fi
run_scene "bistro" "${BISTRO_OBJ}" "" "--interior"

if (( NCU_FAILURES > 0 )); then
    echo "error: ${NCU_FAILURES} Nsight Compute captures failed. Partial results are in ${OUT_DIR}/" >&2
    exit 1
fi
if command -v python3 >/dev/null 2>&1; then
    printf '\n'
    python3 "${ROOT_DIR}/tools/summarize_benchmarks.py" --results-dir "${OUT_DIR}" \
        || echo "warning: could not display benchmark summary" >&2
fi
echo "Done. CSV results written to ${OUT_DIR}/"
