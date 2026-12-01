"""Reorder BVH4 leaf blocks while preserving 64-leaf packing histograms."""

import argparse
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

import numpy as np

from cabvh import (MAX_LEAF_SECTOR, NODE, SECTOR, TREE_HEADER, TRI_BLOCK, leaf_count, leaf_sector, leaf_sectors,
                   read_trace, read_tree)
from validate_bvh4_study import check_hierarchy, require


WINDOW = 64  # Same window size as groupedDenseOffsets in packed_triangles.h.
WARP = 32
UNOBSERVED = np.iinfo(np.uint32).max


def trace_leaf_groups(tree, trace, trace_path, starts, sizes):
    header, events = trace.header, trace.events
    require(int(header["width"]) == 4 and int(header["mode"]) == 0 and int(header["rayCount"]) > 0,
            trace_path, "expected a nonempty closest-hit BVH4 trace")
    require(np.all(events["ray"] < header["rayCount"]), trace_path, "trace contains an invalid ray index")
    is_node = events["kind"] == NODE
    require(np.all(is_node | (events["kind"] == TRI_BLOCK)), trace_path, "unknown trace event type")

    node_start = int(tree.header["nodeOffset"]) // SECTOR
    node_sectors = int(tree.header["nodeBytes"]) // SECTOR
    nodes = events[is_node]
    node_offsets = nodes["firstSector"].astype(np.int64) - node_start
    require(np.all((node_offsets >= 0) & (node_offsets < len(tree.nodes) * node_sectors) &
                   (node_offsets % node_sectors == 0) & (nodes["sectorCount"] == node_sectors)),
            trace_path, "trace node sectors do not match the input tree")

    leaves = events[~is_node]
    leaf_offsets = leaves["firstSector"].astype(np.int64) - int(tree.header["triOffset"]) // SECTOR
    indices = np.searchsorted(starts, leaf_offsets)
    require(np.all(indices < len(starts)) and np.array_equal(starts[indices], leaf_offsets) and
            np.array_equal(sizes[indices], leaves["sectorCount"]), trace_path,
            "trace leaf sectors do not match the input tree")
    return indices, leaves["ray"] // WARP


def visit_keys(tree, trace, trace_path, starts, sizes):
    indices, warp = trace_leaf_groups(tree, trace, trace_path, starts, sizes)
    visits = np.bincount(indices, minlength=len(starts))

    # One deterministic MinHash over warp IDs. Leaves seen in the same warps
    # can share a signature even when their total visit counts differ.
    signature = np.full(len(starts), UNOBSERVED, dtype=np.uint32)
    hashed = (warp ^ np.uint32(0x9E3779B9)) * np.uint32(0x85EBCA6B)
    hashed ^= hashed >> 16
    hashed *= np.uint32(0xC2B2AE35)
    hashed ^= hashed >> 16
    np.minimum.at(signature, indices, hashed)
    return visits, signature


def check_tile_size(tile_leaves):
    if not WINDOW <= tile_leaves <= 4096 or tile_leaves % WINDOW:
        raise ValueError(f"tile size must be a multiple of {WINDOW} between {WINDOW} and 4096")


def leaf_blocks(tree, source):
    node_offset = int(tree.header["nodeOffset"])
    tri_offset = int(tree.header["triOffset"])
    require(tree.width == 4 and node_offset >= TREE_HEADER.itemsize and node_offset % 128 == 0 and
            tri_offset % 128 == 0, source, "expected aligned v1 BVH4 sections")
    check_hierarchy(tree, source)

    _, _, refs = tree.leaves()
    unique_refs = np.unique(refs)
    leaf_refs = unique_refs[np.argsort(leaf_sector(unique_refs))]
    starts = leaf_sector(leaf_refs).astype(np.int64)
    sizes = leaf_sectors(leaf_count(leaf_refs)).astype(np.int64)
    require(len(starts) > 0 and np.array_equal(starts, sizes.cumsum() - sizes) and
            int(sizes.sum()) * SECTOR == tree.tri_section.nbytes, source,
            "expected a contiguous partition of padded leaf blocks")
    return leaf_refs, starts, sizes


def order_by_keys(residue, keys, ordinal, tile_leaves):
    tile = ordinal // tile_leaves
    if tile_leaves == WINDOW:
        return np.lexsort((*keys, tile))
    # Equal residues preserve each packing window's histogram and padding.
    slots_by_residue = np.lexsort((ordinal, residue, tile))
    permutation = np.empty_like(ordinal)
    permutation[slots_by_residue] = np.lexsort((*keys, residue, tile))
    return permutation


def write_leaf_order(tree, source, destination, starts, sizes, permutation):
    node_offset = int(tree.header["nodeOffset"])
    tri_offset = int(tree.header["triOffset"])
    parents, slots, refs = tree.leaves()
    destinations = np.empty_like(starts)
    ordered_sizes = sizes[permutation]
    destinations[permutation] = ordered_sizes.cumsum() - ordered_sizes
    require(np.all(destinations <= MAX_LEAF_SECTOR), destination, "a leaf offset would exceed the format limit")
    ref_slots = np.searchsorted(starts, leaf_sector(refs))
    nodes = tree.nodes.copy()
    nodes["child"][parents, slots] = (refs & ~np.uint32(MAX_LEAF_SECTOR)) | destinations[ref_slots].astype(np.uint32)

    with source.open("rb") as original, NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.") as temp:
        temp.write(original.read(node_offset))
        temp.write(memoryview(nodes).cast("B"))
        node_end = node_offset + nodes.nbytes
        original.seek(node_end)
        temp.write(original.read(tri_offset - node_end))
        for index in permutation:
            first = int(starts[index]) * SECTOR
            end = first + int(sizes[index]) * SECTOR
            temp.write(memoryview(tree.tri_section[first:end]))
        original.seek(tri_offset + tree.tri_section.nbytes)
        copyfileobj(original, temp)
        temp.flush()
        os.link(temp.name, destination)


def reorder_leaves(source, trace_path, destination, order, tile_leaves=WINDOW):
    """Preserve tree shape, leaf contents and per-window residue counts."""
    source, trace_path, destination = map(Path, (source, trace_path, destination))
    if os.path.lexists(destination):
        raise FileExistsError(f"{destination}: destination already exists")
    check_tile_size(tile_leaves)
    tree = read_tree(source)
    leaf_refs, starts, sizes = leaf_blocks(tree, source)
    visits, signature = visit_keys(tree, read_trace(trace_path), trace_path, starts, sizes)
    ordinal = np.arange(len(starts))
    if order == "frequency":
        keys = (ordinal, -visits)
    elif order == "phase":
        keys = (ordinal, -visits, signature, visits == 0)
    else:
        raise ValueError(f"unknown leaf ordering {order!r}")
    permutation = order_by_keys(leaf_count(leaf_refs) % 4, keys, ordinal, tile_leaves)
    write_leaf_order(tree, source, destination, starts, sizes, permutation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--order", choices=("frequency", "phase"), required=True)
    parser.add_argument("--tile-leaves", type=int, default=WINDOW)
    args = parser.parse_args()
    try:
        reorder_leaves(args.source, args.trace, args.destination, args.order, args.tile_leaves)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
