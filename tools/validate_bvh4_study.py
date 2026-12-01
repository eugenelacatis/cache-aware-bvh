"""Check matched BVH4 inputs for exact primitive coverage and conservative bounds."""

import argparse
from pathlib import Path

import numpy as np

from cabvh import SECTOR, TRIANGLE, is_empty, is_leaf, leaf_count, leaf_sector, read_tree


LEAVES_PER_BATCH = 16384
TRIANGLE_WORDS = TRIANGLE.itemsize // 4
VERTEX_WORDS = np.arange(9, dtype=np.int64)


def require(condition, path, detail):
    if not condition:
        raise ValueError(f"{path}: {detail}")


def check_hierarchy(tree, path):
    boxes = tree.nodes["box"]
    children = tree.nodes["child"]
    used = ~is_empty(children)
    require(len(children) > 0 and np.all(used[:, 0]), path, "tree contains an empty node")
    require(np.all(used[:, :-1] | ~used[:, 1:]), path, "a used child follows an empty slot")
    require(np.all(np.isfinite(boxes).all(axis=(2, 3)) | ~used), path, "non-finite child bounds")
    require(np.all((boxes[:, :, 0] <= boxes[:, :, 1]).all(axis=2) | ~used), path, "inverted child bounds")

    internal = ~is_leaf(children)
    indices = children[internal]
    require(np.all((indices > 0) & (indices < len(children))), path, "invalid internal child reference")
    parents = np.bincount(indices.astype(np.intp), minlength=len(children))
    require(np.all(parents[1:] == 1), path, "an internal node does not have exactly one parent")

    lower = np.min(boxes[:, :, 0], axis=1, where=used[:, :, None], initial=np.inf)
    upper = np.max(boxes[:, :, 1], axis=1, where=used[:, :, None], initial=-np.inf)
    scene_box = tree.header["sceneBox"]
    require(np.all(np.isfinite(scene_box)) and np.all(scene_box[0] <= lower[0]) and
            np.all(scene_box[1] >= upper[0]), path, "scene bounds do not contain the root")
    require(np.all(boxes[:, :, 0][internal] <= lower[indices]) and
            np.all(boxes[:, :, 1][internal] >= upper[indices]), path, "parent bounds do not contain a child node")

    level = np.array([0], dtype=np.intp)
    depth = reached = 0
    while level.size:
        depth += 1
        require(depth * (tree.width - 1) + 1 <= 64, path, "tree exceeds the traversal stack limit")
        reached += level.size
        refs = children[level].ravel()
        level = refs[~is_leaf(refs)]
    require(reached == len(children), path, "some internal nodes are unreachable from the root")


def leaf_batches(tree, path):
    nodes, slots, refs = tree.leaves()
    words = tree.tri_section.view("<u4")
    for first in range(0, len(refs), LEAVES_PER_BATCH):
        batch = slice(first, first + LEAVES_PER_BATCH)
        counts = leaf_count(refs[batch]).astype(np.int64)
        starts = leaf_sector(refs[batch]).astype(np.int64) * (SECTOR // 4)
        require(np.all(starts + counts * TRIANGLE_WORDS <= len(words)), path,
                "a leaf extends beyond the triangle section")

        cumulative = counts.cumsum()
        positions = np.arange(cumulative[-1], dtype=np.int64) - np.repeat(cumulative - counts, counts)
        triangle_offsets = np.repeat(starts, counts) + positions * TRIANGLE_WORDS
        ids = words[triangle_offsets + len(VERTEX_WORDS)]
        vertex_bits = words[triangle_offsets[:, None] + VERTEX_WORDS]
        vertices = vertex_bits.view("<f4").reshape(-1, 3, 3)
        leaf_bounds = np.repeat(tree.nodes["box"][nodes[batch], slots[batch]], counts, axis=0)
        contained = np.all(leaf_bounds[:, 0] <= np.min(vertices, axis=1), axis=1)
        contained &= np.all(leaf_bounds[:, 1] >= np.max(vertices, axis=1), axis=1)
        if not contained.all():
            invalid_id = int(ids[np.flatnonzero(~contained)[0]])
            raise ValueError(f"{path}: leaf bounds do not contain triangle {invalid_id}")
        yield ids, vertex_bits


def check_tree(path, expected_width, expected_vertices=None):
    tree = read_tree(path)
    require(tree.width == expected_width, path, f"expected a {expected_width}-wide tree")
    count = int(tree.header["triCount"])
    require(count > 0, path, "tree declares no primitives")
    check_hierarchy(tree, path)

    is_base = expected_vertices is None
    if is_base:
        expected_vertices = np.empty((count, len(VERTEX_WORDS)), dtype="<u4")
    else:
        require(count == len(expected_vertices), path, "primitive count differs from the binary base")

    seen = np.zeros(count, dtype=bool)
    for ids, vertex_bits in leaf_batches(tree, path):
        require(np.all(ids < count), path, "primitive ID falls outside the source index range")
        require(not seen[ids].any() and len(np.unique(ids)) == len(ids), path, "repeated primitive ID")
        seen[ids] = True
        if is_base:
            expected_vertices[ids] = vertex_bits
        else:
            identical = np.all(expected_vertices[ids] == vertex_bits, axis=1)
            if not identical.all():
                changed_id = int(ids[np.flatnonzero(~identical)[0]])
                raise ValueError(f"{path}: vertex bits for triangle {changed_id} differ from the binary base")
    require(seen.all(), path, f"missing {count - np.count_nonzero(seen)} primitives")
    return expected_vertices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary_base", type=Path)
    parser.add_argument("candidate", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        expected_vertices = check_tree(args.binary_base, 2)
        for path in args.candidate:
            check_tree(path, 4, expected_vertices)
            print(f"{path}: {len(expected_vertices)} unique primitives match the binary base and fit their bounds")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
