#!/usr/bin/env bash
# Calibrate CUDA repartitioning and shared-sector placement on the archived RTX 5070 inputs.
set -euo pipefail

if (( $# < 2 || $# > 4 )); then
    printf 'Usage: %s BUILD_DIR OUTPUT_DIR [REUSE_GROUPS] [quick|layout-first|layout-first-full|full]\n' "$0" >&2
    exit 2
fi

build=$(realpath "$1")
out=$(realpath -m "$2")
reuse=${3:-64}
mode=${4:-full}
vary_counts=${CUDA_LEAF_VARY_COUNTS:-false}
passes=${CUDA_LEAF_PASSES:-1}
cross_passes=${CUDA_LEAF_CROSS_PASSES:-0}
score_neighbors=${CUDA_LEAF_SCORE_NEIGHBORS:-false}
[[ $passes =~ ^[1-9][0-9]*$ ]]
[[ $cross_passes =~ ^(0|[1-9][0-9]*)$ ]]
search_flags=(--passes "$passes" --cross-parent-passes "$cross_passes")
case $vary_counts in
    true) search_flags+=(--vary-leaf-counts) ;;
    false) ;;
    *) printf 'CUDA_LEAF_VARY_COUNTS must be true or false\n' >&2; exit 2 ;;
esac
case $score_neighbors in
    true) [[ $vary_counts == false && $mode == layout-first* ]] ;;
    false) ;;
    *) printf 'CUDA_LEAF_SCORE_NEIGHBORS must be true or false\n' >&2; exit 2 ;;
esac
[[ $reuse =~ ^[1-9][0-9]*$ ]]
cd "$(dirname "$0")/.."
reference=results/rtx5070-bvh4-leaf-sector-4096
trace_bin=build/bvh4-spill-refine
layout=tools/group_bvh4_leaf_sectors.py
flags=(--compact-nodes --grouped-dense-triangles --lazy-stack)
scenes=(t8_small t8_large bistro_exterior)
arms=(msah msah_sector repartition repartition_sector cold_sector)
metric=dram__bytes_op_read.sum
rounds=3 warmups=5 launches=20 ray_count=1000000 profile_warmups=1
case $mode in
    quick|layout-first)
        scenes=(bistro_exterior)
        rounds=3 warmups=4 launches=8 ray_count=262144 profile_warmups=4
        ;;
    layout-first-full) scenes=(bistro_exterior) ;;
    full) ;;
    *) printf 'Unknown benchmark mode %s\n' "$mode" >&2; exit 2 ;;
esac
if [[ $mode == layout-first ]]; then
    arms=(msah msah_sector sector_repartition sector_cold)
    if [[ $score_neighbors == true ]]; then arms=(msah msah_sector sector_cold sector_neighbors); fi
elif [[ $mode == layout-first-full ]]; then
    full_arm=${CUDA_LEAF_FULL_ARM:-sector_cold}
    case $full_arm in
        sector_repartition|sector_cold) ;;
        sector_neighbors) [[ $score_neighbors == true ]] ;;
        *) printf 'Unknown layout-first arm %s\n' "$full_arm" >&2; exit 2 ;;
    esac
    arms=(msah msah_sector "$full_arm")
fi
source_work=$(jq -r .work_dir "$reference/run.json")
work="$build/matched-work/$(basename "$out")"

digest() { sha256sum "$1" | cut -d ' ' -f 1; }
check_digest() { printf '%s  %s\n' "$2" "$1" | sha256sum --check --status; }

gpu=$(nvidia-smi --id=0 --query-gpu=name,driver_version --format=csv,noheader)
if [[ $gpu != 'NVIDIA GeForce RTX 5070,'* ]]; then
    printf 'Expected an RTX 5070 at device 0, found %s\n' "$gpu" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=0
check_digest "$trace_bin/bvhtrace" "$(jq -r .bvhtrace_sha256 "$reference/run.json")"
mkdir -p "$work"
mkdir "$out"
jq -n \
    --arg revision "$(git rev-parse HEAD)" --arg gpu "$gpu" --arg metric "$metric" \
    --arg work_dir "$work" --arg source "$reference" --arg reuse_groups "$reuse" \
    --arg repartitioner "$(digest "$build/bvhrepartition")" --arg trace_binary "$(digest "$trace_bin/bvhtrace")" \
    --arg layout_tool "$(digest "$layout")" --arg layout_optimizer "$(digest tools/leaf_sector_order.py)" \
    --argjson rounds "$rounds" --argjson profile_rays "$ray_count" --arg mode "$mode" --argjson vary_counts "$vary_counts" \
    --argjson warmups "$warmups" --argjson launches "$launches" --argjson profile_warmups "$profile_warmups" \
    --argjson passes "$passes" --argjson cross_passes "$cross_passes" --arg arm "${full_arm:-}" \
    --argjson score_neighbors "$score_neighbors" \
    '{revision:$revision,gpu:$gpu,metric:$metric,work_dir:$work_dir,reference:$source,rounds:$rounds,
      mode:$mode,profile_rays:$profile_rays,timing_warmups:$warmups,timed_launches:$launches,
      profile_warmups:$profile_warmups,vary_leaf_counts:$vary_counts,repartition_passes:$passes,
      cross_parent_passes:$cross_passes,score_packed_neighbors:$score_neighbors,full_arm:$arm,
      reuse_groups:($reuse_groups|tonumber),bvhrepartition_sha256:$repartitioner,bvhtrace_sha256:$trace_binary,
      layout_tool_sha256:$layout_tool,layout_optimizer_sha256:$layout_optimizer,
      traversal_flags:["--compact-nodes","--grouped-dense-triangles","--lazy-stack"]}' >"$out/run.json"

printf 'scene,round,variant,dram_read_bytes,mean_ms,tree_bytes,boxes_per_ray,tris_tested_per_ray,timing_order,profile_order\n' >"$out/matched.csv"

for scene_index in "${!scenes[@]}"; do
    scene=${scenes[scene_index]}
    input="$reference/$scene/inputs.json"
    source="$source_work/$scene"
    job="$work/$scene"
    report="$out/$scene"
    mkdir "$job" "$report"
    ranking=$(jq -r .leaf_order_inputs.mem_grouped_sector4096.ranking_rays_path "$input")
    selection=$(jq -r .leaf_order_inputs.mem_grouped_sector4096.selection_rays_path "$input")
    rays="$source/calibration.rays"
    tree="$source/msah_grouped_bfs.bvh"
    sector_tree="$source/mem_grouped_sector4096.bvh"
    check_digest "$ranking" "$(jq -r .leaf_order_inputs.mem_grouped_sector4096.ranking_rays_sha256 "$input")"
    check_digest "$selection" "$(jq -r .leaf_order_inputs.mem_grouped_sector4096.selection_rays_sha256 "$input")"
    check_digest "$rays" "$(jq -r .profile_rays_sha256 "$input")"
    check_digest "$tree" "$(jq -r .trees_sha256.msah_grouped_bfs "$input")"
    check_digest "$sector_tree" "$(jq -r .trees_sha256.mem_grouped_sector4096 "$input")"
    check_digest "$trace_bin/tracedump" "$(jq -r .leaf_order_inputs.mem_grouped_sector4096.tracedump_sha256 "$input")"
    if (( ray_count != 1000000 )); then
        rays="$job/quick.rays"
        "$trace_bin/raygen" "$(jq -r .base_tree "$input")" "$rays" "$ray_count" "$(jq -r .profile_seed "$input")" \
            --kind bounce >"$job/raygen.log"
    fi
    ln -s "$tree" "$job/msah.bvh"
    ln -s "$sector_tree" "$job/msah_sector.bvh"

    search_tree=$tree
    searches=(repartition cold)
    if [[ $mode == layout-first* ]]; then
        search_tree=$sector_tree
        searches=(sector_repartition sector_cold)
        if [[ $score_neighbors == true ]]; then searches=(sector_cold sector_neighbors); fi
        if [[ $mode == layout-first-full ]]; then searches=("$full_arm"); fi
    fi
    for variant in "${searches[@]}"; do
        groups=$reuse
        options=("${search_flags[@]}")
        case $variant in
            cold|sector_cold) groups=0 ;;
            sector_neighbors) groups=0; options+=(--score-packed-neighbors) ;;
        esac
        "$build/bvhrepartition" "$search_tree" "$ranking" "$selection" "$job/$variant.bvh" --reuse-groups "$groups" \
            "${options[@]}" \
            | tee "$report/$variant.log"
        if [[ $mode == layout-first* ]]; then continue; fi
        "$trace_bin/tracedump" "$job/$variant.bvh" "$ranking" "$job/$variant-ranking.trace" closest >"$job/$variant-trace.log"
        "$trace_bin/tracedump" "$job/$variant.bvh" "$selection" "$job/$variant-selection.trace" closest >>"$job/$variant-trace.log"
        python3 "$layout" "$job/$variant.bvh" "$job/$variant-ranking.trace" "$job/${variant}_sector.bvh" \
            --selection-trace "$job/$variant-selection.trace" --tile-leaves 4096 >"$report/$variant-sector-score.json"
    done

    trees=()
    for arm in "${arms[@]}"; do trees+=("$job/$arm.bvh"); done
    sha256sum "$ranking" "$selection" "$rays" "${trees[@]}" >"$report/inputs.sha256"
    python3 tools/validate_bvh4_study.py "$(jq -r .base_tree "$input")" "${trees[@]}" >"$report/geometry-validation.log"
    for arm in "${arms[@]}"; do
        printf '\n%s\n' "$arm" >>"$report/verification.log"
        "$trace_bin/bvhtrace" "$job/$arm.bvh" "$source/verify.rays" --verify "${flags[@]}" >>"$report/verification.log"
        "$trace_bin/bruteforce" "$job/$arm.bvh" "$source/bruteforce.rays" >>"$report/verification.log"
    done

    declare -A times bytes order
    for (( round=1; round<=rounds; ++round )); do
        for (( i=0; i<${#arms[@]}; ++i )); do
            arm=${arms[(scene_index + round + i) % ${#arms[@]}]}
            "$trace_bin/bvhtrace" "$job/$arm.bvh" "$rays" "${flags[@]}" --warmup "$warmups" --iters "$launches" --stats \
                --scene "$scene" --csv "$job/$arm-timing.csv" >"$job/$arm-timing.log"
            times[$arm]=$(tail -1 "$job/$arm-timing.csv" | awk -F, '{print $17 "," $11 "," $21 "," $22}')
            order[$arm]=$((i + 1))
        done
        for (( i=0; i<${#arms[@]}; ++i )); do
            arm=${arms[(scene_index + 2*round + ${#arms[@]} - i) % ${#arms[@]}]}
            ncu --cache-control none --clock-control base -k regex:bvhTraceKernel \
                --launch-skip "$profile_warmups" --launch-count 1 \
                --csv --print-metric-name name --print-units base --metrics "$metric" \
                "$trace_bin/bvhtrace" "$job/$arm.bvh" "$rays" "${flags[@]}" --warmup "$profile_warmups" --iters 1 \
                >"$job/$arm-ncu-$round.log"
            bytes[$arm]=$(awk -F '","' -v metric="$metric" '$13 == metric && $14 == "byte" {
                result = $15; gsub(/[",]/, "", result); count++
            } END { if (count != 1 || result !~ /^[0-9]+$/ || result <= 0) exit 1; print result }' "$job/$arm-ncu-$round.log")
            printf '%s,%s,%s,%s,%s,%s,%s\n' "$scene" "$round" "$arm" "${bytes[$arm]}" "${times[$arm]}" \
                "${order[$arm]}" "$((i + 1))" >>"$out/matched.csv"
        done
        printf '%s paired round %s/%s\n' "$scene" "$round" "$rounds"
    done
done
