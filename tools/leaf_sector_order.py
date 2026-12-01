"""Assign BVH4 leaves to shared packed sectors using sampled ray co-access."""

from collections import defaultdict, deque

import numpy as np


PACKING_WINDOW = 64
# The order and members of the sector-aligned chains in groupedDenseOffsets.
CHAINS = (
    ((2, 2), ((2, 2),)),
    ((3, 1), ((3, 1), (1, 1))),
    ((2, 1, 1), ((2, 1), (1, 2))),
    ((1, 1, 1, 1), ((1, 4),)),
)


def sector_adjacency(residues):
    """Return parallel arrays of slot positions, one pair per shared sector.

    Each leaf occupies at least 40 bytes, so the boundaries on the two
    sides of a leaf always belong to different 32-byte sectors.
    """
    left, right = [], []
    for start in range(0, len(residues), PACKING_WINDOW):
        slots = [deque() for _ in range(4)]
        for position, residue in enumerate(residues[start:start + PACKING_WINDOW], start):
            slots[residue].append(position)
        for chain, required in CHAINS:
            while all(len(slots[residue]) >= count for residue, count in required):
                members = [slots[residue].popleft() for residue in chain]
                left.extend(members[:-1])
                right.extend(members[1:])
    return np.asarray(left, dtype=np.intp), np.asarray(right, dtype=np.intp)


def _groups(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _slot_gain(neighbors, old, new, skip, order, masks):
    gain = 0
    for neighbor in neighbors:
        if neighbor != skip:
            adjacent = masks[order[neighbor]]
            gain += (new & adjacent).bit_count() - (old & adjacent).bit_count()
    return gain


def _improve_tile(order, residues, masks, neighbors):
    positions = [0] * len(order)
    for position, leaf in enumerate(order):
        positions[leaf] = position
    by_group = [defaultdict(list) for _ in range(4)]
    for leaf, mask in enumerate(masks):
        residue = residues[leaf]
        if residue:
            for group in _groups(mask):
                by_group[residue][group].append(leaf)

    total_gain = 0
    for _ in range(2):
        pass_gain = 0
        for position, adjacent in enumerate(neighbors):
            if not adjacent:
                continue
            group_mask = 0
            for neighbor in adjacent:
                group_mask |= masks[order[neighbor]]
            if not group_mask:
                continue
            leaf = order[position]
            eligible = set()
            index = by_group[residues[leaf]]
            for group in _groups(group_mask):
                eligible.update(index.get(group, ()))

            old = masks[leaf]
            best_gain = 0
            best_position = len(order)
            for other in eligible:
                if other == leaf:
                    continue
                target = positions[other]
                new = masks[other]
                # The edge between two swapped slots, if present, keeps its score.
                gain = _slot_gain(adjacent, old, new, target, order, masks)
                # A profitable swap improves at least one endpoint. Search
                # from the improving endpoint and charge both changes.
                if gain <= 0:
                    continue
                gain += _slot_gain(neighbors[target], new, old, position, order, masks)
                if gain > best_gain or (gain == best_gain and gain > 0 and target < best_position):
                    best_gain = gain
                    best_position = target
            if best_gain:
                other = order[best_position]
                order[position], order[best_position] = other, leaf
                positions[leaf], positions[other] = best_position, position
                pass_gain += best_gain
        total_gain += pass_gain
        if not pass_gain:
            break
    return total_gain


def optimize_sector_order(residues, warp_sets, initial, tile_leaves):
    """Improve a slot-to-leaf permutation with residue-preserving local swaps.

    ``residues`` and the integer bitsets in ``warp_sets`` use original leaf
    order. ``initial`` maps each physical slot to its original leaf index.
    Swaps preserve the initial residue in every slot. Return the new
    permutation and the initial and final overlap scores.
    """
    residues = np.asarray(residues)
    permutation = np.array(initial, dtype=np.intp, copy=True)
    count = len(residues)
    if tile_leaves < PACKING_WINDOW or tile_leaves % PACKING_WINDOW:
        raise ValueError(f"tile size must be a positive multiple of {PACKING_WINDOW}")
    if residues.shape != (count,) or np.any((residues < 0) | (residues > 3)):
        raise ValueError("expected one triangle-count residue per leaf")
    slots = np.arange(count, dtype=np.intp)
    if len(warp_sets) != count or not np.array_equal(np.sort(permutation), slots):
        raise ValueError("expected a permutation and one visit bitset per leaf")
    if not np.array_equal(permutation // tile_leaves, slots // tile_leaves):
        raise ValueError("the initial permutation must preserve tiles")

    left, right = sector_adjacency(residues[permutation])
    initial_overlap = sum((warp_sets[permutation[a]] & warp_sets[permutation[b]]).bit_count()
                          for a, b in zip(left, right, strict=True))
    tile_count = (count + tile_leaves - 1) // tile_leaves
    boundaries = np.searchsorted(left // tile_leaves, np.arange(tile_count + 1))
    total_gain = 0
    for tile in range(tile_count):
        first, last = boundaries[tile:tile + 2]
        if first == last:
            continue
        start = tile * tile_leaves
        end = min(start + tile_leaves, count)
        neighbors = [[] for _ in range(end - start)]
        for a, b in zip(left[first:last] - start, right[first:last] - start, strict=True):
            neighbors[a].append(int(b))
            neighbors[b].append(int(a))
        order = (permutation[start:end] - start).tolist()
        total_gain += _improve_tile(order, residues[start:end].tolist(), warp_sets[start:end], neighbors)
        permutation[start:end] = np.asarray(order, dtype=np.intp) + start
    return permutation, initial_overlap, initial_overlap + total_gain
