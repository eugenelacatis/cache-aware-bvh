#!/usr/bin/env bash
# Compare CUDA repartitioning and shared-sector placement on pinned RTX 5070 inputs.
set -euo pipefail

if (( $# < 2 || $# > 4 )); then
    printf 'Usage: %s BUILD_DIR OUTPUT_DIR [REUSE_GROUPS] [quick|layout-first|layout-first-full|primary-quick|primary-full|full]\n' "$0" >&2
    exit 2
fi

build=$(realpath "$1")
out=$(realpath -m "$2")
reuse=${3:-64}
mode=${4:-full}
vary_counts=${CUDA_LEAF_VARY_COUNTS:-false}
passes=${CUDA_LEAF_PASSES:-1}
cross_passes=${CUDA_LEAF_CROSS_PASSES:-0}
treelet_passes=${CUDA_LEAF_TREELET_PASSES:-0}
merge_passes=${CUDA_LEAF_MERGE_PASSES:-0}
split_passes=${CUDA_LEAF_SPLIT_PASSES:-0}
merge_boxes_per_triangle=${CUDA_LEAF_MERGE_BOXES_PER_TRIANGLE:-4}
placement_passes=${CUDA_LEAF_PLACEMENT_PASSES:-0}
placement_reuse=${CUDA_LEAF_PLACEMENT_REUSE_GROUPS:-4}
placement_tile=${CUDA_LEAF_PLACEMENT_TILE_LEAVES:-64}
hot_pack=${CUDA_LEAF_HOT_PACK:-false}
persist_kib=${CUDA_LEAF_PERSIST_KIB:-0}
vertex_tracer=${CUDA_LEAF_VERTEX_TRACER:-}
vertex_window_kib=${CUDA_LEAF_VERTEX_WINDOW_KIB:-8192}
vertex_windows=${CUDA_LEAF_VERTEX_WINDOWS:-false}
vertex_swap_passes=${CUDA_LEAF_VERTEX_SWAP_PASSES:-0}
indexed_cost=${CUDA_LEAF_INDEXED_COST:-false}
joint_node_kib=${CUDA_LEAF_JOINT_NODE_KIB:-0}
joint_node_window=${CUDA_LEAF_JOINT_NODE_WINDOW_NODES:-64}
joint_node_reuse=${CUDA_LEAF_JOINT_NODE_REUSE_GROUPS:-$placement_reuse}
score_neighbors=${CUDA_LEAF_SCORE_NEIGHBORS:-false}
indexed_neighbor_min_visits=${CUDA_LEAF_INDEXED_NEIGHBOR_MIN_VISITS:-2}
indexed_neighbor_group_warps=${CUDA_LEAF_INDEXED_NEIGHBOR_GROUP_WARPS:-1}
run_ncu=${RUN_NCU:-1}
[[ $run_ncu == 0 || $run_ncu == 1 ]] || { echo "RUN_NCU must be 0 or 1" >&2; exit 2; }
profile_mode=${CUDA_LEAF_PROFILE_MODE:-kernel}
profile_launches=${CUDA_LEAF_PROFILE_LAUNCHES:-1}
layout_first=false
if [[ $mode == layout-first* || $mode == primary-* ]]; then layout_first=true; fi
[[ $passes =~ ^[1-9][0-9]*$ ]]
[[ $cross_passes =~ ^(0|[1-9][0-9]*)$ ]]
[[ $treelet_passes =~ ^(0|[1-9][0-9]*)$ ]]
[[ $merge_passes =~ ^(0|[1-9][0-9]*)$ ]]
[[ $split_passes =~ ^(0|[1-9][0-9]*)$ ]]
[[ $merge_boxes_per_triangle =~ ^[1-9][0-9]*$ ]]
[[ $placement_passes =~ ^(0|[1-9][0-9]*)$ ]]
[[ $placement_reuse =~ ^(0|[1-9][0-9]*)$ ]]
[[ $placement_tile =~ ^[1-9][0-9]*$ ]]
[[ $persist_kib =~ ^(0|[1-9][0-9]*)$ ]]
[[ $joint_node_kib =~ ^(0|[1-9][0-9]*)$ ]]
[[ $joint_node_window =~ ^(2|4|8|16|32|64)$ ]]
[[ $joint_node_reuse =~ ^(0|[1-9][0-9]*)$ ]]
[[ $indexed_neighbor_min_visits =~ ^[1-9][0-9]*$ ]]
[[ $indexed_neighbor_group_warps =~ ^[1-9][0-9]*$ ]]
case $profile_mode in
    kernel) [[ $profile_launches =~ ^([1-9][0-9]*)?[13579]$ ]] ;;
    range) [[ $profile_launches =~ ^[1-9][0-9]*$ ]] ;;
    *) printf 'CUDA_LEAF_PROFILE_MODE must be kernel or range\n' >&2; exit 2 ;;
esac
if (( merge_passes > 0 || split_passes > 0 || placement_passes > 0 || treelet_passes > 0 || persist_kib > 0 )) && [[ $layout_first != true ]]; then
    printf 'Merge, split, placement, persistence, and treelet arms require a layout-first or primary benchmark mode\n' >&2
    exit 2
fi
if (( joint_node_kib > 0 )); then indexed_cost=true; fi
case $indexed_cost in
    true) vertex_windows=true ;;
    false) ;;
    *) printf 'CUDA_LEAF_INDEXED_COST must be true or false\n' >&2; exit 2 ;;
esac
case $vertex_windows in
    true)
        [[ $vertex_swap_passes =~ ^(0|[1-9][0-9]*)$ ]]
        vertex_tracer="$build/bvhtrace"
        ;;
    false) ;;
    *) printf 'CUDA_LEAF_VERTEX_WINDOWS must be true or false\n' >&2; exit 2 ;;
esac
if [[ -n $vertex_tracer && ( $layout_first != true || $persist_kib != 0 ) ]]; then
    printf 'Vertex runs require layout-first or primary mode. Use CUDA_LEAF_JOINT_NODE_KIB for joint node and leaf persistence\n' >&2
    exit 2
fi
search_flags=(--passes "$passes" --cross-parent-passes "$cross_passes")
placement_flags=(--sector-placement-passes "$placement_passes" --placement-reuse-groups "$placement_reuse"
    --placement-tile-leaves "$placement_tile")
case $vary_counts in
    true) search_flags+=(--vary-leaf-counts) ;;
    false) ;;
    *) printf 'CUDA_LEAF_VARY_COUNTS must be true or false\n' >&2; exit 2 ;;
esac
case $score_neighbors in
    true) [[ $layout_first == true && ( $vary_counts == false || $indexed_cost == true ) ]] ;;
    false) ;;
    *) printf 'CUDA_LEAF_SCORE_NEIGHBORS must be true or false\n' >&2; exit 2 ;;
esac
case $hot_pack in
    true) [[ $layout_first == true ]] ;;
    false) ;;
    *) printf 'CUDA_LEAF_HOT_PACK must be true or false\n' >&2; exit 2 ;;
esac
[[ $reuse =~ ^[1-9][0-9]*$ ]]
cd "$(dirname "$0")/.."
reference=${CUDA_LEAF_REFERENCE:-results/rtx5070-bvh4-leaf-sector-4096}
if [[ -z ${CUDA_LEAF_REFERENCE:-} && ! -d $reference ]]; then
    reference="$build/calibration/rtx5070-bvh4-leaf-sector-4096"
fi
trace_bin=build/bvh4-spill-refine
tracer="$trace_bin/bvhtrace"
if [[ $persist_kib != 0 || $profile_mode == range || $run_ncu == 0 || ${CUDA_LEAF_CURRENT_TRACER:-0} == 1 ]]; then tracer="$build/bvhtrace"; fi
if [[ -n $vertex_tracer ]]; then
    [[ $vertex_window_kib =~ ^[1-9][0-9]*$ ]]
    vertex_tracer=$(realpath "$vertex_tracer")
    tracer=$vertex_tracer
    [[ -x $tracer ]]
fi
layout=tools/group_bvh4_leaf_sectors.py
flags=(--compact-nodes --grouped-dense-triangles --lazy-stack)
scenes=(t8_small t8_large bistro_exterior)
arms=(msah msah_sector repartition repartition_sector cold_sector)
metric=dram__bytes_op_read.sum
rounds=3 warmups=5 launches=20 ray_count=1000000 profile_warmups=1
tree_name=msah_grouped_bfs sector_name=mem_grouped_sector4096
case $mode in
    quick|layout-first)
        scenes=(bistro_exterior)
        rounds=3 warmups=4 launches=8 ray_count=262144 profile_warmups=4
        ;;
    layout-first-full) scenes=(bistro_exterior) ;;
    primary-quick|primary-full)
        reference=$(realpath -m "${CUDA_LEAF_REFERENCE:?primary modes require a prepared run in CUDA_LEAF_REFERENCE}")
        scenes=(dragon sponza_2x2x1)
        if [[ $mode == primary-quick ]]; then
            warmups=4 launches=8 ray_count=262144 profile_warmups=4
        fi
        tree_name=tuned_msah4 sector_name=msah_sector
        ;;
    full) ;;
    *) printf 'Unknown benchmark mode %s\n' "$mode" >&2; exit 2 ;;
esac
profile_warmups=${CUDA_LEAF_PROFILE_WARMUPS:-$profile_warmups}
warmups=${CUDA_LEAF_TIMING_WARMUPS:-$warmups}
launches=${CUDA_LEAF_TIMING_LAUNCHES:-$launches}
ray_count=${CUDA_LEAF_PROFILE_RAYS:-$ray_count}
[[ $profile_warmups =~ ^(0|[1-9][0-9]*)$ ]]
[[ $warmups =~ ^(0|[1-9][0-9]*)$ ]]
[[ $launches =~ ^[1-9][0-9]*$ ]]
[[ $ray_count =~ ^[1-9][0-9]*$ ]]
ncu_flags=(--cache-control none --clock-control base --csv --print-metric-name name --print-units base --metrics "$metric")
profile_flags=(--warmup "$profile_warmups")
case $profile_mode in
    kernel)
        ncu_flags+=(-k regex:bvhTraceKernel --launch-skip "$profile_warmups" --launch-count "$profile_launches")
        profile_flags+=(--iters "$profile_launches")
        profile_rows=$profile_launches
        ;;
    range)
        ncu_flags+=(--replay-mode app-range --launch-count 1)
        profile_flags+=(--profile-range "$profile_launches" --iters 1)
        profile_rows=1
        ;;
esac
if [[ ! -r $reference/run.json ]]; then
    printf 'Missing benchmark archive %s/run.json. Set CUDA_LEAF_REFERENCE to a prepared local run.\n' "$reference" >&2
    exit 1
fi
ray_input=full_reference
if [[ -n ${CUDA_LEAF_PROFILE_RAYS:-} ]]; then ray_input=reference_prefix; fi
case $mode in
    quick|layout-first) ray_input=reference_prefix ;;
    primary-quick|primary-full)
        prepared_rays=$(jq -r '.rays' "$reference/run.json")
        [[ $prepared_rays =~ ^[1-9][0-9]*$ ]]
        (( prepared_rays >= ray_count ))
        ray_input=prepared_sample
        if (( prepared_rays > ray_count )); then ray_input=reference_prefix; fi
        ;;
esac
if (( joint_node_kib > 0 )); then
    arms=(msah msah_vertex sector_cost_vertex msah_joint_persist_vertex sector_cost_persist_vertex sector_joint_persist_vertex)
    if [[ $score_neighbors == true ]]; then arms+=(sector_indexed_neighbors_persist_vertex); fi
elif [[ -n $vertex_tracer ]]; then
    arms=(msah msah_vertex sector_cold_vertex sector_window_vertex)
    if [[ $vertex_windows == true ]]; then
        arms+=(sector_encoded_vertex)
        if (( vertex_swap_passes > 0 )); then arms+=(sector_shared_vertex); fi
        if [[ $indexed_cost == true ]]; then
            arms+=(sector_cost_vertex)
            if [[ $score_neighbors == true ]]; then arms+=(sector_indexed_neighbors_vertex); fi
        fi
    fi
elif (( persist_kib > 0 )); then
    arms=(msah msah_persist sector_cold sector_cold_persist sector_persist sector_window_order)
elif [[ $mode == layout-first ]]; then
    experiments=()
    if [[ $score_neighbors == true ]]; then experiments+=(sector_neighbors); fi
    if (( merge_passes > 0 )); then experiments+=(sector_merged); fi
    if (( split_passes > 0 )); then experiments+=(sector_regroup sector_split); fi
    if (( placement_passes > 0 )); then experiments+=(sector_placed); fi
    if (( treelet_passes > 0 )); then experiments+=(sector_treelet); fi
    if [[ $hot_pack == true ]]; then experiments+=(sector_hot); fi
    if (( ${#experiments[@]} > 0 )); then
        arms=(msah msah_sector sector_cold "${experiments[@]}")
    else
        arms=(msah msah_sector sector_repartition sector_cold)
    fi
elif [[ $layout_first == true ]]; then
    full_arm=${CUDA_LEAF_FULL_ARM:-sector_cold}
    case $full_arm in
        sector_repartition|sector_cold|sector_regroup) ;;
        sector_neighbors) [[ $score_neighbors == true ]] ;;
        sector_merged) (( merge_passes > 0 )) ;;
        sector_split) (( split_passes > 0 )) ;;
        sector_placed) (( placement_passes > 0 )) ;;
        sector_treelet) (( treelet_passes > 0 )) ;;
        sector_hot) [[ $hot_pack == true ]] ;;
        *) printf 'Unknown layout-first arm %s\n' "$full_arm" >&2; exit 2 ;;
    esac
    arms=(msah msah_sector)
    case $full_arm in
        sector_split) arms+=(sector_cold sector_regroup) ;;
        sector_regroup|sector_placed|sector_treelet|sector_hot) arms+=(sector_cold) ;;
    esac
    arms+=("$full_arm")
fi
source_work=$(jq -r .work_dir "$reference/run.json")
work="$build/matched-work/$(basename "$out")"

digest() { sha256sum "$1" | cut -d ' ' -f 1; }
check_digest() { printf '%s  %s\n' "$2" "$1" | sha256sum --check --status; }
trace_flags_for() {
    trace_flags=("${flags[@]}")
    case $1 in
        *_persist_vertex)
            trace_flags+=(--vertex-reuse --persist-node-kib "$joint_node_kib" --persist-leaf-kib "$vertex_window_kib")
            ;;
        *_persist) trace_flags+=(--persist-leaf-kib "$persist_kib") ;;
        *_vertex) trace_flags+=(--vertex-reuse) ;;
    esac
}

gpu=$(nvidia-smi --id=0 --query-gpu=name,driver_version --format=csv,noheader)
if [[ $gpu != 'NVIDIA GeForce RTX 5070,'* ]]; then
    printf 'Expected an RTX 5070 at device 0, found %s\n' "$gpu" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=0
check_digest "$trace_bin/bvhtrace" "$(jq -r .bvhtrace_sha256 "$reference/run.json")"
if [[ $run_ncu == 0 ]]; then
    metric=""
    profile_mode=disabled
    profile_launches=0
fi
mkdir -p "$work"
mkdir "$out"
jq -n \
    --arg revision "$(git rev-parse HEAD)" --arg gpu "$gpu" --arg metric "$metric" \
    --arg work_dir "$work" --arg source "$reference" --arg reuse_groups "$reuse" \
    --arg repartitioner "$(digest "$build/bvhrepartition")" --arg trace_binary "$(digest "$tracer")" \
    --arg layout_tool "$(digest "$layout")" --arg layout_optimizer "$(digest tools/leaf_sector_order.py)" \
    --argjson rounds "$rounds" --argjson profile_rays "$ray_count" --arg mode "$mode" --argjson vary_counts "$vary_counts" \
    --arg ray_input "$ray_input" \
    --argjson warmups "$warmups" --argjson launches "$launches" --argjson profile_warmups "$profile_warmups" \
    --arg profile_mode "$profile_mode" --argjson profile_launches "$profile_launches" \
    --argjson passes "$passes" --argjson cross_passes "$cross_passes" --argjson merge_passes "$merge_passes" \
    --argjson treelet_passes "$treelet_passes" --argjson split_passes "$split_passes" \
    --argjson merge_boxes_per_triangle "$merge_boxes_per_triangle" \
    --argjson placement_passes "$placement_passes" --argjson placement_reuse "$placement_reuse" \
    --argjson placement_tile "$placement_tile" \
    --argjson hot_pack "$hot_pack" \
    --argjson persist_kib "$persist_kib" \
    --arg vertex_tracer "$vertex_tracer" --argjson vertex_window_kib "$vertex_window_kib" \
    --argjson vertex_windows "$vertex_windows" --argjson vertex_swap_passes "$vertex_swap_passes" \
    --argjson indexed_cost "$indexed_cost" \
    --argjson joint_node_kib "$joint_node_kib" \
    --argjson joint_node_window "$joint_node_window" --argjson joint_node_reuse "$joint_node_reuse" \
    --arg arm "${full_arm:-}" \
    --argjson score_neighbors "$score_neighbors" \
    --argjson indexed_neighbor_min_visits "$indexed_neighbor_min_visits" \
    --argjson indexed_neighbor_group_warps "$indexed_neighbor_group_warps" \
    '{revision:$revision,gpu:$gpu,metric:$metric,work_dir:$work_dir,reference:$source,rounds:$rounds,
      mode:$mode,profile_rays:$profile_rays,ray_input:$ray_input,timing_warmups:$warmups,timed_launches:$launches,
      profile_mode:$profile_mode,profile_warmups:$profile_warmups,profile_launches:$profile_launches,
      vary_leaf_counts:$vary_counts,repartition_passes:$passes,
      cross_parent_passes:$cross_passes,merge_passes:$merge_passes,merge_boxes_per_triangle:$merge_boxes_per_triangle,
      treelet_passes:$treelet_passes,split_passes:$split_passes,
      placement_passes:$placement_passes,placement_reuse_groups:$placement_reuse,placement_tile_leaves:$placement_tile,
      hot_pack:$hot_pack,persist_leaf_kib:$persist_kib,
      vertex_tracer:($vertex_tracer | select(length > 0) // null),
      vertex_window_kib:(if ($vertex_tracer | length) > 0 then $vertex_window_kib else null end),
      vertex_windows:$vertex_windows,
      vertex_swap_passes:$vertex_swap_passes,
      indexed_vertex_cost:$indexed_cost,
      joint_node_persist_kib:$joint_node_kib,joint_node_window_nodes:$joint_node_window,joint_node_reuse_groups:$joint_node_reuse,
      score_packed_neighbors:$score_neighbors,indexed_neighbor_min_visits:$indexed_neighbor_min_visits,
      indexed_neighbor_group_warps:$indexed_neighbor_group_warps,full_arm:$arm,
      reuse_groups:($reuse_groups|tonumber),bvhrepartition_sha256:$repartitioner,bvhtrace_sha256:$trace_binary,
      layout_tool_sha256:$layout_tool,layout_optimizer_sha256:$layout_optimizer,
      traversal_flags:["--compact-nodes","--grouped-dense-triangles","--lazy-stack"]}' >"$out/run.json"

printf 'scene,round,variant,dram_read_bytes,mean_ms,tree_bytes,boxes_per_ray,tris_tested_per_ray,timing_order,profile_order\n' >"$out/matched.csv"
if [[ $profile_mode == range ]]; then
    printf 'scene,round,variant,launches,total_dram_read_bytes\n' >"$out/profile-ranges.csv"
elif (( profile_launches > 1 )); then
    printf 'scene,round,variant,launch,dram_read_bytes\n' >"$out/profile-launches.csv"
fi
if [[ $mode == primary-* ]]; then cp "$reference/run.json" "$out/reference.json"; fi

for scene_index in "${!scenes[@]}"; do
    scene=${scenes[scene_index]}
    input="$reference/$scene/inputs.json"
    source="$source_work/$scene"
    job="$work/$scene"
    report="$out/$scene"
    mkdir "$job" "$report"
    rank_path=".leaf_order_inputs.$sector_name"
    ranking=$(jq -r "$rank_path.ranking_rays_path" "$input")
    selection=$(jq -r "$rank_path.selection_rays_path" "$input")
    rays="$source/calibration.rays"
    tree="$source/$tree_name.bvh"
    sector_tree="$source/$sector_name.bvh"
    check_digest "$ranking" "$(jq -r "$rank_path.ranking_rays_sha256" "$input")"
    check_digest "$selection" "$(jq -r "$rank_path.selection_rays_sha256" "$input")"
    check_digest "$rays" "$(jq -r .profile_rays_sha256 "$input")"
    check_digest "$tree" "$(jq -r ".trees_sha256.$tree_name" "$input")"
    check_digest "$sector_tree" "$(jq -r ".trees_sha256.$sector_name" "$input")"
    check_digest "$trace_bin/tracedump" "$(jq -r "$rank_path.tracedump_sha256" "$input")"
    if [[ $mode == primary-* ]]; then
        check_digest "$(jq -r .base_tree "$input")" "$(jq -r .base_sha256 "$input")"
        check_digest "$source/verify.rays" "$(jq -r .verification_rays_sha256 "$input")"
        check_digest "$source/bruteforce.rays" "$(jq -r .brute_force_rays_sha256 "$input")"
        cp "$input" "$report/reference-inputs.json"
    fi
    if [[ $ray_input == reference_prefix ]]; then
        # Preserve the mix and ordering of bounce rays in the pinned full sample.
        PYTHONPATH=tools python3 - "$rays" "$job/quick.rays" "$ray_count" <<'PY'
import sys

from cabvh import read_rays

source, target, count_arg = sys.argv[1:]
sample = read_rays(source)
count = int(count_arg)
if not 0 < count <= len(sample.rays):
    raise ValueError(f"cannot take {count} rays from {source}")
header = sample.header.copy()
header["rayCount"] = count
with open(target, "xb") as output:
    output.write(header.tobytes())
    output.write(sample.rays[:count].tobytes())
PY
        rays="$job/quick.rays"
    fi
    ln -s "$tree" "$job/msah.bvh"
    ln -s "$sector_tree" "$job/msah_sector.bvh"
    if (( persist_kib > 0 )); then ln -s "$tree" "$job/msah_persist.bvh"; fi
    if [[ -n $vertex_tracer ]]; then ln -s "$tree" "$job/msah_vertex.bvh"; fi

    search_tree=$tree
    searches=(repartition cold)
    if [[ $layout_first == true ]]; then
        search_tree=$sector_tree
        searches=("${arms[@]:2}")
    fi
    for variant in "${searches[@]}"; do
        groups=$reuse
        search_input=$search_tree
        edited_tree="$job/$variant.bvh"
        ordered_tree="$job/${variant}_sector.bvh"
        options=("${search_flags[@]}")
        case $variant in
            cold|sector_cold|sector_cold_vertex) groups=0 ;;
            sector_window_vertex)
                groups=0
                search_input="$job/sector_cold_vertex.bvh"
                options=(--passes 0 --pack-persistent-kib "$vertex_window_kib" --placement-reuse-groups "$placement_reuse")
                ;;
            sector_encoded_vertex)
                groups=0
                search_input="$job/sector_cold_vertex.bvh"
                options=(--passes 0 --pack-vertex-windows-kib "$vertex_window_kib" --placement-reuse-groups "$placement_reuse")
                ;;
            sector_shared_vertex)
                groups=0
                search_input="$job/sector_cold_vertex.bvh"
                options=(--passes 0 --vertex-placement-passes "$vertex_swap_passes" --placement-tile-leaves "$placement_tile"
                         --pack-vertex-windows-kib "$vertex_window_kib" --placement-reuse-groups "$placement_reuse")
                ;;
            sector_cost_vertex)
                groups=0
                options+=(--indexed-vertex-payload-cost --pack-vertex-windows-kib "$vertex_window_kib"
                          --placement-reuse-groups "$placement_reuse")
                ;;
            sector_indexed_neighbors_vertex|sector_indexed_neighbors_persist_vertex)
                groups=0
                search_input="$job/sector_cold_vertex.bvh"
                if [[ $variant == sector_indexed_neighbors_persist_vertex ]]; then
                    search_input="$job/sector_joint_persist_vertex.bvh"
                fi
                options+=(--score-packed-neighbors --indexed-vertex-payload-cost --min-visits "$indexed_neighbor_min_visits"
                          --neighbor-group-warps "$indexed_neighbor_group_warps")
                ;;
            msah_joint_persist_vertex)
                ln -s "$tree" "$edited_tree"
                continue
                ;;
            sector_cost_persist_vertex)
                ln -s "$job/sector_cost_vertex.bvh" "$edited_tree"
                continue
                ;;
            sector_joint_persist_vertex)
                search_input="$job/sector_cost_vertex.bvh"
                options=(--passes 0 --pack-node-windows-kib "$joint_node_kib" --node-window-nodes "$joint_node_window"
                         --placement-reuse-groups "$joint_node_reuse")
                ;;
            sector_cold_persist)
                ln -s "$job/sector_cold.bvh" "$edited_tree"
                continue
                ;;
            sector_window_order)
                ln -s "$job/sector_persist.bvh" "$edited_tree"
                continue
                ;;
            sector_persist)
                groups=0
                search_input="$job/sector_cold.bvh"
                options=(--passes 0 --pack-persistent-kib "$persist_kib" --placement-reuse-groups "$placement_reuse")
                ;;
            sector_neighbors) groups=0; options+=(--score-packed-neighbors) ;;
            sector_merged)
                groups=0
                options+=(--merge-passes "$merge_passes" --merge-boxes-per-triangle "$merge_boxes_per_triangle")
                ;;
            sector_split)
                groups=0
                search_input="$job/sector_cold.bvh"
                options=(--passes 0 --split-passes "$split_passes")
                ;;
            sector_placed)
                groups=0
                options+=("${placement_flags[@]}")
                ;;
            sector_treelet) groups=0; options+=(--treelet-passes "$treelet_passes") ;;
            sector_hot) groups=0; options+=(--pack-hot-leaves "${placement_flags[@]}") ;;
        esac
        if [[ $variant == sector_merged || $variant == sector_split ]]; then
            edited_tree="$job/$variant-unordered.bvh"
            ordered_tree="$job/$variant.bvh"
        fi
        if [[ $variant == sector_regroup ]]; then
            edited_tree="$job/sector_cold.bvh"
            ordered_tree="$job/$variant.bvh"
        else
            "$build/bvhrepartition" "$search_input" "$ranking" "$selection" "$edited_tree" --reuse-groups "$groups" "${options[@]}" \
                | tee "$report/$variant.log"
            if [[ $layout_first == true && $edited_tree == "$job/$variant.bvh" ]]; then continue; fi
        fi
        if [[ $variant == sector_split ]] && cmp -s "$edited_tree" "$job/sector_cold.bvh"; then
            ln -s "$job/sector_regroup.bvh" "$ordered_tree"
            continue
        fi
        "$trace_bin/tracedump" "$edited_tree" "$ranking" "$job/$variant-ranking.trace" closest >"$job/$variant-trace.log"
        "$trace_bin/tracedump" "$edited_tree" "$selection" "$job/$variant-selection.trace" closest >>"$job/$variant-trace.log"
        python3 "$layout" "$edited_tree" "$job/$variant-ranking.trace" "$ordered_tree" \
            --selection-trace "$job/$variant-selection.trace" --tile-leaves 4096 >"$report/$variant-sector-score.json"
    done

    trees=()
    for arm in "${arms[@]}"; do trees+=("$job/$arm.bvh"); done
    sha256sum "$ranking" "$selection" "$rays" "${trees[@]}" >"$report/inputs.sha256"
    python3 tools/validate_bvh4_study.py "$(jq -r .base_tree "$input")" "${trees[@]}" >"$report/geometry-validation.log"
    for arm in "${arms[@]}"; do
        printf '\n%s\n' "$arm" >>"$report/verification.log"
        trace_flags_for "$arm"
        "$tracer" "$job/$arm.bvh" "$source/verify.rays" --verify "${trace_flags[@]}" >>"$report/verification.log" 2>&1
        "$trace_bin/bruteforce" "$job/$arm.bvh" "$source/bruteforce.rays" >>"$report/verification.log"
    done

    declare -A times bytes order
    for (( round=1; round<=rounds; ++round )); do
        for (( i=0; i<${#arms[@]}; ++i )); do
            arm=${arms[(scene_index + round + i) % ${#arms[@]}]}
            trace_flags_for "$arm"
            "$tracer" "$job/$arm.bvh" "$rays" "${trace_flags[@]}" --warmup "$warmups" --iters "$launches" --stats \
                --scene "$scene" --csv "$job/$arm-timing.csv" >"$job/$arm-timing.log" 2>&1
            times[$arm]=$(tail -1 "$job/$arm-timing.csv" | awk -F, '{print $17 "," $11 "," $21 "," $22}')
            order[$arm]=$((i + 1))
        done
        for (( i=0; i<${#arms[@]}; ++i )); do
            arm=${arms[(scene_index + 2*round + ${#arms[@]} - i) % ${#arms[@]}]}
            trace_flags_for "$arm"
            if [[ $run_ncu == 0 ]]; then
                printf '%s,%s,%s,,%s,%s,\n' "$scene" "$round" "$arm" "${times[$arm]}" "${order[$arm]}" >>"$out/matched.csv"
                continue
            fi
            ncu "${ncu_flags[@]}" "$tracer" "$job/$arm.bvh" "$rays" "${trace_flags[@]}" "${profile_flags[@]}" \
                >"$job/$arm-ncu-$round.log" 2>&1
            samples=$(awk -F '","' -v metric="$metric" -v expected="$profile_rows" \
                'NF >= 3 && $(NF-2) == metric && $(NF-1) == "byte" {
                result = $NF; gsub(/[",]/, "", result)
                if (result !~ /^[0-9]+$/ || result <= 0) exit 1
                count++
                print result
            } END { if (count != expected) exit 1 }' "$job/$arm-ncu-$round.log")
            if [[ $profile_mode == range ]]; then
                bytes[$arm]=$((samples / profile_launches))
                printf '%s,%d,%s,%d,%s\n' "$scene" "$round" "$arm" "$profile_launches" "$samples" >>"$out/profile-ranges.csv"
            else
                bytes[$arm]=$(sort -n <<<"$samples" | sed -n "$(((profile_launches + 1) / 2))p")
                if (( profile_launches > 1 )); then
                    awk -v prefix="$scene,$round,$arm" '{print prefix "," NR "," $1}' <<<"$samples" >>"$out/profile-launches.csv"
                fi
            fi
            printf '%s,%s,%s,%s,%s,%s,%s\n' "$scene" "$round" "$arm" "${bytes[$arm]}" "${times[$arm]}" \
                "${order[$arm]}" "$((i + 1))" >>"$out/matched.csv"
        done
        printf '%s paired round %s/%s\n' "$scene" "$round" "$rounds"
    done
done
