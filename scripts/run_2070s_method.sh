#!/usr/bin/env bash
# Portable 4-wide BVH method comparison (Turing sm_75 / Blackwell sm_120, WSL2 or native Ubuntu).
# Benchmarks Harsha's portable representation + traversal optimizations (omitting sm_80+ L2 persistence)
# against stock_msah4 on closest-hit diffuse bounce rays.
#
# Usage:
#   ./scripts/run_2070s_method.sh [gpu_tag]
# Environment overrides:
#   BUILD_DIR=build   RAY_COUNT=1000000   RUN_NCU=1   NCU_CLOCK_CONTROL=base
#   HEAVY_5070=0      SCENES="dragon sponza sponza_2x2x1"   NCU_SUDO=0
#   PAIR_ONLY=1 skips sibling layouts. COMPACT_FIRST=1 swaps the first two layouts.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
BISTRO_OBJ="${ROOT_DIR}/meshes/bistro_exterior.obj"
if [[ ! -f "${BISTRO_OBJ}" ]]; then
    BISTRO_OBJ="${ROOT_DIR}/meshes/bistro.obj"
fi
RAY_COUNT="${RAY_COUNT:-1000000}"
VERIFY_RAYS="${VERIFY_RAYS:-32768}"
RUN_NCU="${RUN_NCU:-1}"
NCU_CLOCK_CONTROL="${NCU_CLOCK_CONTROL:-base}"
HEAVY_5070="${HEAVY_5070:-0}"
if [[ "${HEAVY_5070}" == "1" ]]; then
    GPU_TAG="${1:-rtx5070}"
    DEFAULT_SCENES="dragon sponza sponza_2x2x1 dragon_2x2x2 sponza_4x4x2 dragon_3x3x2"
    if [[ -f "${BISTRO_OBJ}" ]]; then
        DEFAULT_SCENES+=" bistro"
    fi
else
    GPU_TAG="${1:-rtx2070s_wsl}"
    DEFAULT_SCENES="dragon sponza sponza_2x2x1 bistro"
fi
SCENES="${SCENES:-${DEFAULT_SCENES}}"

OUT_DIR="${ROOT_DIR}/results/${GPU_TAG}"
WORK_DIR="${BUILD_DIR}/method_work"

for bin in bvhbuild raygen bvhtrace; do
    if [[ ! -x "${BUILD_DIR}/${bin}" ]]; then
        echo "error: missing ${BUILD_DIR}/${bin} (build first)" >&2
        exit 1
    fi
done

HAS_NCU=0
if [[ "${RUN_NCU}" == "1" ]] && command -v ncu >/dev/null 2>&1; then
    NCU=("$(command -v ncu)")
    if [[ "${NCU_SUDO:-0}" == "1" ]]; then
        NCU=(sudo -- "${NCU[@]}")
    fi
    if ! NCU_AVAILABLE="$("${NCU[@]}" --query-metrics --devices 0 --query-metrics-mode all 2>&1)" \
        || [[ "${NCU_AVAILABLE}" == *"==ERROR=="* || "${NCU_AVAILABLE}" == *"ERR_NVGPUCTRPERM"* ]]; then
        printf '%s\n' "${NCU_AVAILABLE}" >&2
        echo "warning: could not query Nsight Compute counters" >&2
    else
        NCU_METRICS="$(python3 "${ROOT_DIR}/scripts/ncu_metrics.py" select <<< "${NCU_AVAILABLE}")"
        unset NCU_AVAILABLE
        echo "Nsight Compute counters: ${NCU_METRICS} (clock-control=${NCU_CLOCK_CONTROL})"
        HAS_NCU=1
    fi
fi
if [[ "${HAS_NCU}" == "0" && "${RUN_NCU}" == "1" && "${HEAVY_5070}" == "1" ]]; then
    echo "error: heavy profiling requires Nsight Compute counter access. For timings only, set RUN_NCU=0." >&2
    exit 1
elif [[ "${HAS_NCU}" == "0" ]]; then
    echo "note: skipping ncu profiling (RUN_NCU=${RUN_NCU})"
fi

mkdir -p "${OUT_DIR}" "${WORK_DIR}"
# Keep the last completed pair intact if verification or profiling fails.
exec 9<"${OUT_DIR}"
flock -n 9 || { echo "error: another benchmark is writing ${OUT_DIR}" >&2; exit 1; }
RUN_DIR="$(mktemp -d "${OUT_DIR}/.method.XXXXXX")"
TIMING_CSV="${RUN_DIR}/harsha_method_timing.csv"
NCU_CSV="${RUN_DIR}/harsha_method_ncu.csv"
trap 'rm -f "${TIMING_CSV}" "${NCU_CSV}"; rmdir "${RUN_DIR}"' EXIT
echo "scene,tree_tag,ray_kind,mode,metric_name,metric_unit,metric_value" > "${NCU_CSV}"

run_arm() {
    local scene="$1"
    local arm="$2"
    local tree_bvh="$3"
    local ray_file="$4"
    local verify_file="$5"
    shift 5
    local flags=("$@")

    echo "  [${scene}] ${arm}: verifying (${VERIFY_RAYS} rays)..."
    "${BUILD_DIR}/bvhtrace" "${tree_bvh}" "${verify_file}" \
        --mode closest --warmup 0 --iters 1 --verify "${flags[@]}"

    echo "  [${scene}] ${arm}: timing (${RAY_COUNT} rays)..."
    "${BUILD_DIR}/bvhtrace" "${tree_bvh}" "${ray_file}" \
        --mode closest --warmup 5 --iters 20 --stats \
        --scene "${scene}:${arm}" --csv "${TIMING_CSV}" "${flags[@]}"

    if [[ "${HAS_NCU}" == "1" ]]; then
        local raw_profile profile_rows
        if raw_profile="$("${NCU[@]}" --cache-control none --clock-control "${NCU_CLOCK_CONTROL}" \
            -k regex:bvhTraceKernel --launch-skip 1 --launch-count 1 \
            --csv --print-metric-name name --print-units base --metrics "${NCU_METRICS}" \
            "${BUILD_DIR}/bvhtrace" "${tree_bvh}" "${ray_file}" --mode closest --warmup 1 --iters 1 "${flags[@]}" 2>&1)" \
            && profile_rows="$(python3 "${ROOT_DIR}/scripts/ncu_metrics.py" format \
                "${scene}" "${arm}" "bounce" "closest" "${NCU_METRICS}" <<< "${raw_profile}")"; then
            printf '%s\n' "${profile_rows}" >> "${NCU_CSV}"
        else
            printf '%s\n' "${raw_profile}" >&2
            echo "error: Nsight Compute failed on ${scene}/${arm}" >&2
            return 1
        fi
    fi
}

run_scene() {
    local scene="$1"
    local mesh=""
    local grid_flags=()
    local run_sibling=1
    case "${scene}" in
        dragon)
            mesh="${ROOT_DIR}/meshes/dragon.obj"
            ;;
        dragon_2x1x1|dragon_2x2x1|dragon_3x2x1|dragon_2x2x2)
            mesh="${ROOT_DIR}/meshes/dragon.obj"
            grid_flags=(--grid "${scene#dragon_}")
            ;;
        dragon_3x2x2|dragon_3x3x2)
            # Both exceed the 256 MiB limit on sibling leaf offsets.
            mesh="${ROOT_DIR}/meshes/dragon.obj"
            grid_flags=(--grid "${scene#dragon_}")
            run_sibling=0
            ;;
        sponza)
            mesh="${ROOT_DIR}/meshes/sponza.obj"
            ;;
        sponza_2x1x1|sponza_3x1x1|sponza_2x2x1|sponza_4x4x2)
            mesh="${ROOT_DIR}/meshes/sponza.obj"
            grid_flags=(--grid "${scene#sponza_}")
            ;;
        bistro)
            mesh="${BISTRO_OBJ}"
            ;;
        *)
            echo "error: unknown scene '${scene}'" >&2
            exit 1
            ;;
    esac
    if [[ "${PAIR_ONLY:-0}" == "1" ]]; then
        run_sibling=0
    fi
    if [[ ! -f "${mesh}" ]]; then
        echo "error: missing required ${mesh} for scene ${scene}" >&2
        exit 1
    fi

    echo "=== Scene: ${scene} ==="
    local sah2="${WORK_DIR}/${scene}_sah2.bvh"
    local stock="${WORK_DIR}/${scene}_stock_msah4.bvh"
    local tuned_raw="${WORK_DIR}/${scene}_tuned_msah4_raw.bvh"
    local tuned="${WORK_DIR}/${scene}_tuned_msah4_bfs.bvh"
    local mem_raw="${WORK_DIR}/${scene}_tuned_mem4_raw.bvh"
    local mem="${WORK_DIR}/${scene}_tuned_mem4_bfs.bvh"
    local rays="${WORK_DIR}/${scene}_bounce_${RAY_COUNT}.rays"
    local vrays="${WORK_DIR}/${scene}_verify_${VERIFY_RAYS}.rays"

    if [[ ! -f "${sah2}" ]]; then
        "${BUILD_DIR}/bvhbuild" "${mesh}" "${sah2}" --kind sah2 "${grid_flags[@]}"
    fi
    if [[ ! -f "${stock}" ]]; then
        "${BUILD_DIR}/bvhbuild" "${sah2}" "${stock}" --kind msah4 --max-leaf 8
    fi
    if [[ ! -f "${tuned}" ]]; then
        "${BUILD_DIR}/bvhbuild" "${sah2}" "${tuned_raw}" --kind msah4 --max-leaf 8 \
            --compact-node-cost --packed-triangle-cost --box-test-cost 0.25
        python3 "${ROOT_DIR}/tools/reorder_bvh4.py" "${tuned_raw}" "${tuned}"
        rm -f "${tuned_raw}"
    fi
    if [[ "${run_sibling}" == "1" && ! -f "${mem}" ]]; then
        "${BUILD_DIR}/bvhbuild" "${sah2}" "${mem_raw}" --kind mem4 --tau 0.1 --node-reuse-only --max-leaf 8 \
            --compact-node-cost --packed-triangle-cost --box-test-cost 0.25
        python3 "${ROOT_DIR}/tools/reorder_bvh4.py" "${mem_raw}" "${mem}"
        rm -f "${mem_raw}"
    fi
    if [[ ! -f "${rays}" ]]; then
        "${BUILD_DIR}/raygen" "${sah2}" "${rays}" "${RAY_COUNT}" 104789 --kind bounce
    fi
    if [[ ! -f "${vrays}" ]]; then
        "${BUILD_DIR}/raygen" "${sah2}" "${vrays}" "${VERIFY_RAYS}" 104790 --kind bounce
    fi

    local stock_args=("${scene}" stock_msah4 "${stock}" "${rays}" "${vrays}")
    local compact_args=("${scene}" compact_grouped "${tuned}" "${rays}" "${vrays}"
        --compact-nodes --grouped-dense-triangles --lazy-stack)
    if [[ "${COMPACT_FIRST:-0}" == "1" ]]; then
        run_arm "${compact_args[@]}"
        run_arm "${stock_args[@]}"
    else
        run_arm "${stock_args[@]}"
        run_arm "${compact_args[@]}"
    fi
    if [[ "${run_sibling}" == "1" ]]; then
        run_arm "${scene}" "sibling_prepared" "${tuned}" "${rays}" "${vrays}" \
            --compact-nodes --grouped-dense-triangles --lazy-stack \
            --sibling-vertex-reuse --sibling-max-leaves 4 --sibling-fill-tails \
            --sibling-prepared-decode
        run_arm "${scene}" "harsha_sibling_direct" "${tuned}" "${rays}" "${vrays}" \
            --compact-nodes --grouped-dense-triangles --lazy-stack \
            --sibling-vertex-reuse --sibling-max-leaves 4 --sibling-fill-tails \
            --sibling-prepared-decode --sibling-direct-child-order
        run_arm "${scene}" "mem4_sibling_direct" "${mem}" "${rays}" "${vrays}" \
            --compact-nodes --grouped-dense-triangles --lazy-stack \
            --sibling-vertex-reuse --sibling-max-leaves 4 --sibling-fill-tails \
            --sibling-prepared-decode --sibling-direct-child-order
    elif [[ "${PAIR_ONLY:-0}" != "1" ]]; then
        echo "  [${scene}] skipping sibling arms (exceeds 256 MiB 25-bit sibling leaf offset limit)"
    fi
}

for sc in ${SCENES}; do
    run_scene "${sc}"
done

python3 - "${TIMING_CSV}" "${NCU_CSV}" <<'PY'
import csv, sys
from pathlib import Path

timing_path, ncu_path = Path(sys.argv[1]), Path(sys.argv[2])
ncu = {}
if ncu_path.exists():
    with ncu_path.open() as f:
        for r in csv.DictReader(f):
            ncu[(r["scene"], r["tree_tag"], r["metric_name"])] = float(r["metric_value"])

rows = {}
order = []
with timing_path.open() as f:
    for r in csv.DictReader(f):
        scene, arm = r["scene"].split(":", 1)
        if scene not in order:
            order.append(scene)
        rays = int(r["rays"])
        dram = ncu.get((scene, arm, "dram__bytes_read.sum"))
        rows[(scene, arm)] = {
            "ms": float(r["mean_ms"]),
            "mrays": float(r["mrays_per_s"]),
            "bytes_mib": int(r["tree_bytes"]) / (1024 * 1024),
            "dram_bpr": None if dram is None else dram / rays,
            "l2_hit": ncu.get((scene, arm, "lts__t_sector_hit_rate.pct")),
            "boxes": float(r["boxes_per_ray"]),
            "tris": float(r["tris_tested_per_ray"]),
        }

arms = ("stock_msah4", "compact_grouped", "sibling_prepared", "harsha_sibling_direct", "mem4_sibling_direct")
print("\n=== SUMMARY (bounce, closest-hit) ===")
for scene in order:
    print(f"\nScene: {scene}")
    print(f"{'Arm':<24} {'BVH MiB':>8} {'DRAM B/ray':>11} {'vs stock':>9} {'vs cmpct':>9} {'Time ms':>9} {'vs stock':>9} {'vs cmpct':>9} {'L2 hit%':>8}")
    base = rows[(scene, "stock_msah4")]
    cmpct = rows[(scene, "compact_grouped")]
    for arm in arms:
        if (scene, arm) not in rows:
            continue
        d = rows[(scene, arm)]
        dram_s = "--" if d["dram_bpr"] is None else f"{d['dram_bpr']:.1f}"
        ds = "--" if (d["dram_bpr"] is None or base["dram_bpr"] is None) else f"{(d['dram_bpr']/base['dram_bpr']-1)*100:+.2f}%"
        dc = "--" if (d["dram_bpr"] is None or cmpct["dram_bpr"] is None) else f"{(d['dram_bpr']/cmpct['dram_bpr']-1)*100:+.2f}%"
        ts = f"{(d['ms']/base['ms']-1)*100:+.2f}%"
        tc = f"{(d['ms']/cmpct['ms']-1)*100:+.2f}%"
        l2 = "--" if d["l2_hit"] is None else f"{d['l2_hit']:.1f}%"
        print(f"{arm:<24} {d['bytes_mib']:>8.1f} {dram_s:>11} {ds:>9} {dc:>9} {d['ms']:>9.3f} {ts:>9} {tc:>9} {l2:>8}")
PY

mv "${TIMING_CSV}" "${NCU_CSV}" "${OUT_DIR}/"
