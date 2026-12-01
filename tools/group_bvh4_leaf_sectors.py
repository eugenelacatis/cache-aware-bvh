"""Reorder BVH4 leaves to increase reuse of their actual shared sectors."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from cabvh import SECTOR, leaf_count, read_trace, read_tree
from group_bvh4_leaves import (check_tile_size, leaf_blocks, order_by_keys, trace_leaf_groups, write_leaf_order)
from leaf_sector_order import optimize_sector_order, sector_adjacency


def ray_group_sample(tree, trace_path, starts, sizes):
    trace = read_trace(trace_path)
    leaves, groups = trace_leaf_groups(tree, trace, trace_path, starts, sizes)
    visits = np.bincount(leaves, minlength=len(starts))
    # A leaf contributes at most one request in each 32-ray group.
    keys = np.unique((leaves.astype(np.uint64) << 32) | groups)
    group_sets = [0] * len(starts)
    for key in keys.tolist():
        group_sets[key >> 32] |= 1 << (key & 0xffffffff)
    return int(trace.header["rayCount"]), visits, group_sets


def overlap_count(group_sets, order, left, right):
    return sum((group_sets[a] & group_sets[b]).bit_count() for a, b in zip(order[left], order[right]))


def sector_demand(rays, group_sets, counts, spatial_overlap, frequency_overlap, optimized_overlap):
    aligned_sectors = (40 * counts.astype(np.int64) + SECTOR - 1) // SECTOR
    independent = sum(int(sectors) * groups.bit_count() for sectors, groups in zip(aligned_sectors, group_sets))
    return {
        "ray_count": rays,
        "independent_leaf_requests": independent,
        "shared_requests": {
            "spatial": spatial_overlap,
            "frequency": frequency_overlap,
            "optimized": optimized_overlap,
        },
    }


def reorder_shared_sectors(source, trace_path, selection_trace, destination, tile_leaves):
    if os.path.lexists(destination):
        raise FileExistsError(f"{destination}: destination already exists")
    check_tile_size(tile_leaves)
    tree = read_tree(source)
    refs, starts, sizes = leaf_blocks(tree, source)
    counts = leaf_count(refs)
    residues = counts % 4
    spatial = np.arange(len(refs))
    rays, visits, group_sets = ray_group_sample(tree, trace_path, starts, sizes)
    frequency = order_by_keys(residues, (spatial, -visits), spatial, tile_leaves)
    # The 64-leaf frequency input may reorder residues within a window.
    left, right = sector_adjacency(residues[frequency])
    spatial_left, spatial_right = sector_adjacency(residues)
    optimized, initial_overlap, final_overlap = optimize_sector_order(residues, group_sets, frequency, tile_leaves)
    selection_rays, _, selection_sets = ray_group_sample(tree, selection_trace, starts, sizes)
    ranking = sector_demand(rays, group_sets, counts,
                            overlap_count(group_sets, spatial, spatial_left, spatial_right),
                            initial_overlap, final_overlap)
    selection = sector_demand(selection_rays, selection_sets, counts,
                              overlap_count(selection_sets, spatial, spatial_left, spatial_right),
                              overlap_count(selection_sets, frequency, left, right),
                              overlap_count(selection_sets, optimized, left, right))
    write_leaf_order(tree, source, destination, starts, sizes, optimized)
    return {
        "leaf_count": len(refs),
        "slots_changed_from_frequency": int(np.count_nonzero(optimized != frequency)),
        "ranking": ranking,
        "selection": selection,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--selection-trace", type=Path, required=True)
    parser.add_argument("--tile-leaves", type=int, required=True)
    args = parser.parse_args()
    try:
        result = reorder_shared_sectors(args.source, args.trace, args.selection_trace, args.destination, args.tile_leaves)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
