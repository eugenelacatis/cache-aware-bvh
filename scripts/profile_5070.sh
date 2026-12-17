#!/usr/bin/env bash
# Collect a separate, timestamped full run. Only ncu and its child process need counter access.
set -euo pipefail
cd "$(dirname "$0")/.."
export BUILD_DIR=$(realpath "${BUILD_DIR:-build-rtx5070}")
tag="rtx5070-profiled-$(date -u +%Y%m%d-%H%M%S)"
phase=all
if [[ $# != 0 ]]; then
    if [[ ($# != 2 && ! ($# == 3 && ${3:-} == --track1-only)) || $1 != --resume || ! $2 =~ ^rtx5070-profiled-[0-9]{8}-[0-9]{6}$ ]]; then
        echo "Usage: $0 [--resume rtx5070-profiled-YYYYMMDD-HHMMSS [--track1-only]]" >&2
        exit 2
    fi
    tag=$2
    phase=resume-track1
    if [[ ${3:-} == --track1-only ]]; then phase=resume-track1-only; fi
fi
root="results/$tag"
exec 7<"$0"
flock -n 7 || { echo 'Another profile run is active.' >&2; exit 1; }
if [[ -f results/refresh5070/status ]] && ! grep -q '^Passed overlap$' results/refresh5070/status; then
    echo 'Wait for the active timing sweep to finish before running Nsight.' >&2
    exit 1
fi
if ! sha256sum --check meshes/SHA256SUMS; then
    echo 'Check the raw benchmark OBJ files in meshes/ before profiling.' >&2
    exit 1
fi
tools=(ncu nvidia-smi python3)
if [[ $phase != resume-track1-only ]]; then tools+=(jq cmake); fi
for tool in "${tools[@]}"; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
if [[ $phase != resume-track1-only ]]; then
    for input in rtx5070-bvh4-leaf-sector-4096 rtx5070-bvh4-treelet-regroup-calibration rtx5070-bvh4-grouped-tau-confirm-105269; do
        if [[ ! -f results/$input/run.json && ! -f "$BUILD_DIR/calibration/$input/run.json" ]]; then
            echo "Missing calibration archive: $input" >&2
            exit 1
        fi
    done
fi
export RUN_NCU=1 NCU_SUDO=0 CUDA_LEAF_CURRENT_TRACER=1
ncu_path=$(command -v ncu)
temp=$(mktemp -d)
trap 'rm -f -- "$temp/ncu" "$temp/metrics"; rmdir "$temp"' EXIT
query() {
    ncu --query-metrics --devices 0 --query-metrics-mode all >"$temp/metrics" 2>&1 &&
        ! grep -qE '==ERROR==|ERR_NVGPUCTRPERM' "$temp/metrics"
}
if ! query; then
    if ! grep -q ERR_NVGPUCTRPERM "$temp/metrics"; then
        tail "$temp/metrics" >&2
        exit 1
    fi
    echo "Nsight requires administrator access. Only ncu and its profiling targets will use sudo."
    sudo -v
    printf '#!/usr/bin/env bash\nexec sudo -- %q "$@"\n' "$ncu_path" > "$temp/ncu"
    chmod 700 "$temp/ncu"
    export PATH="$temp:$PATH"
    query || { tail "$temp/metrics" >&2; exit 1; }
fi
python3 scripts/ncu_metrics.py select < "$temp/metrics"
if [[ $phase == all ]]; then
    cmake --build "$BUILD_DIR" -j 6
    ./scripts/run_tests.sh
fi
echo "Saving measurements and per-suite logs in $root"
./scripts/run_5070_refresh.sh "$tag" "$phase"
if [[ $phase == resume-track1-only ]]; then
    echo "Finished Track 1 including Bistro. Results saved in $root/track1/"
    exit 0
fi
python3 scripts/report_5070_refresh.py --archive "$root" --data "$root/public" --out "$root/plots"
echo "Finished. See $root/plots/README.md and $root/public/"
