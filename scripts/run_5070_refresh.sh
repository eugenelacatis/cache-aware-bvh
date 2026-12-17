#!/usr/bin/env bash
# One fresh directory per run. Keep all GPU jobs serial, including verification.
set -euo pipefail
cd "$(dirname "$0")/.."
tag=${1:?Usage: scripts/run_5070_refresh.sh NEW_TAG [core|experiments|all]}
phase=${2:-all}
[[ $tag =~ ^[A-Za-z0-9_-]+$ && $phase =~ ^(core|experiments|all|resume-track1|resume-track1-only)$ ]] || exit 2
export RUN_NCU=${RUN_NCU:-0} STUDY_TAG="$tag/study"
[[ $RUN_NCU == 0 || $RUN_NCU == 1 ]] || exit 2
root="results/$tag"
bin=$(realpath "${BUILD_DIR:-build-rtx5070}")
export BUILD_DIR="$bin/$tag"
run_suite() {
    local name=$1
    shift
    echo "Starting $name" | tee -a "$root/status"
    if python3 scripts/benchmark_progress.py "$root" --run "$name" "$@"; then
        echo "Passed $name" | tee -a "$root/status"
    else
        echo "Failed $name" | tee -a "$root/status" >&2
        tail -15 "$root/$name.log" >&2
        failed=1
    fi
}
failed=0
if [[ $phase != experiments ]]; then
    if [[ $phase == resume-track1 || $phase == resume-track1-only ]]; then
        if [[ $RUN_NCU != 1 || ! -d $BUILD_DIR/bench_work || ! -f $root/status ]] ||
           ! grep -qx 'Starting track1' "$root/status" ||
           grep -qvE '^(Starting|Failed) track1$' "$root/status"; then
            echo 'Resume requires a profiled run interrupted during Track 1.' >&2
            exit 2
        fi
        backup=$(mktemp -d "$root/before-resume.XXXXXX")
        cp -r "$root"/{status,track1.log,track1} "$backup/"
        echo "Saved original checkpoint in $backup"
        run_suite track1 scripts/run_benchmarks.sh "$tag/track1" --resume
        if (( failed )); then exit 1; fi
        if [[ $phase == resume-track1-only ]]; then
            touch "$root/track1-only.complete"
            exit 0
        fi
    else
        mkdir -p results
        mkdir "$root" "$BUILD_DIR"
        for name in bvhbuild bvhtrace bruteforce raygen tracedump bvhrender; do
            ln -s "$bin/$name" "$BUILD_DIR/$name"
        done
        run_suite track1 scripts/run_benchmarks.sh "$tag/track1"
    fi
    run_suite method scripts/run_5070_method.sh "$tag/method"
    run_suite sizes scripts/run_5070_study.sh
    run_suite siblings scripts/run_5070_study.sh --siblings
    {
        echo 'category,file,sha256'
        checksum() {
            local hash
            hash=$(sha256sum "$2")
            printf '%s,%s,%s\n' "$1" "${2##*/}" "${hash%% *}"
        }
        for name in bvhbuild bvhtrace bvhrepartition bvhrefine bvhrender raygen tracedump bruteforce; do
            checksum executable "$bin/$name"
        done
        for f in "$BUILD_DIR"/bench_work/*.rays; do checksum track1 "$f"; done
        for f in "$BUILD_DIR"/method_work/*.rays; do checksum method "$f"; done
    } > "$root/checksums.csv"
    nvidia-smi --query-gpu=name,driver_version --format=csv | sed 's/, /,/g' > "$root/device.csv"
    run_suite compression python3 scripts/study_compression.py --build "$bin" --output "$root/compression"
    if [[ $RUN_NCU == 1 ]]; then
        run_suite counters python3 scripts/study_compression.py --build "$bin" --output "$root/compression" --profile
    fi
fi
if [[ $phase != core ]]; then
    [[ -d $root/track1 && ! -e $root/matched ]] || exit 2
    export GPU_CHECK=1 OUT_FIG="$root/comparison.png" HEAT_FIG="$root/memory_per_pixel.png" WEB_DIR="$root/web"
    run_suite images scripts/render_visual_comparison.sh "$BUILD_DIR"
    matched=()
    grouping=()
    if [[ $RUN_NCU == 0 ]]; then
        matched=(--profile-rounds 0)
        grouping=(--timing-only)
    fi
    for scene in t8_small t8_large bistro; do
        matched+=(--scene "$scene=$BUILD_DIR/bench_work/${scene}_sah2.bvh")
    done
    run_suite matched python3 scripts/run_matched_bvh4.py --bin "$bin" --verify \
        --output "$root/matched" --work-dir "$BUILD_DIR/matched" "${matched[@]}"
    run_suite repartition bash scripts/run_cuda_leaf_repartition.sh "$bin" "$root/$tag-leaves" 64 full
    for experiment in shared shared-next branches overlap; do
        flags=()
        case "$experiment" in
            shared) flags+=(--include-selective-siblings) ;;
            shared-next)
                for change in persist larger-groups decoder tails combined-layout combined-decoder combined-persist; do
                    flags+=(--shared-change "$change")
                done ;;
        esac
        if [[ -f "$root/$experiment/prepared" ]]; then
            flags+=(--profile-only)
        fi
        run_suite "$experiment" python3 scripts/run_triangle_grouping.py "$experiment" --bin "$bin" \
            --output "$root/$experiment" "${grouping[@]}" "${flags[@]}"
    done
fi
exit "$failed"
