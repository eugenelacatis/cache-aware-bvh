#!/usr/bin/env python3
"""Validate .bvh trees for the conditions C++ validateTree leaves to Python.

    python3 tools/validate_tree.py <tree.bvh> [<tree2.bvh> ...]

Checks (docs/FORMATS.md, "What validateTree checks"):

  triangles  every id in 0 .. triCount-1 appears exactly once across all
             leaves, and the leaves hold exactly triCount triangles.
  boxes      header sceneBox contains the used child boxes of node 0; each
             internal child slot box contains the used child boxes of that
             child node; each leaf slot box contains every vertex of the
             leaf's triangles (absolute tolerance 1e-5).
  T3         for every used child slot of node i, p[slot] <= parent_p + 1e-6,
             where parent_p is header rootP for node 0 and the incoming slot
             p for every other node.

Prints one PASS/FAIL block per file, naming the first failing triangle, node
and slot of each failed check. Exits 0 if every file passes, 1 otherwise.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cabvh  # noqa: E402

BOX_TOL = 1e-5
P_TOL = 1e-6


# ---- Structure helpers ------------------------------------------------------

def internal_edges(tree):
    """(parent node, parent slot, child node) arrays of every internal child.

    Also returns failure strings for child indices outside 1 .. nodeCount-1;
    those edges are dropped so later checks can index safely.
    """
    child = tree.nodes["child"]
    used = ~cabvh.is_empty(child)
    pi, ps = np.nonzero(used & ~cabvh.is_leaf(child))
    c = child[pi, ps].astype(np.int64)
    ok = (c >= 1) & (c < len(tree.nodes))
    failures = []
    if not ok.all():
        k = int(np.argmin(ok))
        failures.append(f"node {pi[k]} slot {ps[k]} references node {c[k]}, "
                        f"outside 1..{len(tree.nodes) - 1}")
    return pi[ok], ps[ok], c[ok], failures


def gather_leaf_triangles(tree):
    """Read every leaf block.

    Returns (ids, verts, owner, leaf_node, leaf_slot, failures): per-triangle
    id (T,), vertices (T,3,3) as float64, index of the owning leaf (T,), and
    the node and slot of each leaf. Leaves whose block lies outside the
    triangle section are reported and skipped.
    """
    node, slot, refs = tree.leaves()
    ids, verts, owner, failures = [], [], [], []
    for k, ref in enumerate(refs):
        try:
            tris = tree.leaf_triangles(ref)
        except ValueError as e:
            failures.append(f"node {node[k]} slot {slot[k]}: leaf block is outside "
                            f"the triangle section ({e})")
            continue
        ids.append(tris["id"].astype(np.int64))
        verts.append(tris["v"].astype(np.float64))
        owner.append(np.full(len(tris), k, dtype=np.int64))
    if ids:
        return (np.concatenate(ids), np.concatenate(verts), np.concatenate(owner),
                node, slot, failures)
    return (np.empty(0, np.int64), np.empty((0, 3, 3)), np.empty(0, np.int64),
            node, slot, failures)


# ---- Checks -----------------------------------------------------------------

def check_triangles(tree, ids, owner, leaf_node, leaf_slot):
    failures = []
    tri_count = int(tree.header["triCount"])
    if len(ids) != tri_count:
        failures.append(f"leaves hold {len(ids)} triangles, header triCount is {tri_count}")

    def where(i):
        return f"node {leaf_node[owner[i]]} slot {leaf_slot[owner[i]]}"

    oob = ids >= tri_count
    if oob.any():
        i = int(np.argmax(oob))
        failures.append(f"triangle id {ids[i]} at {where(i)} is outside 0..{tri_count - 1}")

    counts = np.bincount(ids[~oob], minlength=tri_count)
    dup = np.nonzero(counts > 1)[0]
    if len(dup):
        d = int(dup[0])
        first, second = np.nonzero(ids == d)[0][:2]
        failures.append(f"triangle id {d} is duplicated ({counts[d]} copies; at {where(first)} "
                        f"and {where(second)}); {len(dup)} duplicated id(s) in all")
    missing = np.nonzero(counts == 0)[0]
    if len(missing):
        failures.append(f"triangle id {int(missing[0])} is missing; {len(missing)} id(s) missing in all")
    return failures


def _outside(lo, hi, parent_lo, parent_hi):
    """True where [lo, hi] is not inside the parent box (NaN counts as outside)."""
    inside = np.all(lo >= parent_lo - BOX_TOL, axis=-1) & np.all(hi <= parent_hi + BOX_TOL, axis=-1)
    return ~inside


def check_boxes(tree, pi, ps, c, ids, verts, owner, leaf_node, leaf_slot):
    failures = []
    boxes = tree.nodes["box"].astype(np.float64)  # (N, W, 2, 3)
    used = ~cabvh.is_empty(tree.nodes["child"])   # (N, W)

    # Header sceneBox contains node 0's used child boxes.
    scene = np.asarray(tree.header["sceneBox"], dtype=np.float64)
    out0 = _outside(boxes[0, :, 0], boxes[0, :, 1], scene[0], scene[1]) & used[0]
    if out0.any():
        failures.append(f"node 0 slot {int(np.argmax(out0))}: box is outside header sceneBox")

    # Each internal child slot box contains the used child boxes of that child node.
    if len(c):
        plo, phi = boxes[pi, ps, 0], boxes[pi, ps, 1]
        out = _outside(boxes[c][:, :, 0], boxes[c][:, :, 1], plo[:, None], phi[:, None]) & used[c]
        if out.any():
            e, s = np.argwhere(out)[0]
            failures.append(f"node {c[e]} slot {s}: box is outside the box of slot {ps[e]} "
                            f"of its parent node {pi[e]}")

    # Each leaf slot box contains every vertex of the leaf's triangles.
    if len(verts):
        leaf_box = boxes[leaf_node[owner], leaf_slot[owner]]  # (T, 2, 3)
        vlo, vhi = verts.min(axis=1), verts.max(axis=1)
        out = _outside(vlo, vhi, leaf_box[:, 0], leaf_box[:, 1])
        if out.any():
            i = int(np.argmax(out))
            failures.append(f"node {leaf_node[owner[i]]} slot {leaf_slot[owner[i]]}: leaf box does "
                            f"not contain the vertices of triangle id {ids[i]}")
    return failures


def check_t3(tree, pi, ps, c):
    nodes = tree.nodes
    n = len(nodes)
    incoming = np.full(n, np.nan)
    has_parent = np.zeros(n, dtype=bool)
    incoming[0], has_parent[0] = float(tree.header["rootP"]), True
    incoming[c] = nodes["p"][pi, ps]
    has_parent[c] = True

    used = ~cabvh.is_empty(nodes["child"])
    p = nodes["p"].astype(np.float64)
    bad = used & has_parent[:, None] & ~(p <= incoming[:, None] + P_TOL)
    if bad.any():
        i, s = np.argwhere(bad)[0]
        return [f"node {i} slot {s}: p={p[i, s]:.8g} exceeds parent p={incoming[i]:.8g} (T3)"]
    return []


def validate_tree(tree):
    """Run all checks on a Tree. Returns a list of (check name, message) failures."""
    failures = []
    pi, ps, c, edge_failures = internal_edges(tree)
    failures += [("boxes", m) for m in edge_failures]
    ids, verts, owner, leaf_node, leaf_slot, leaf_failures = gather_leaf_triangles(tree)
    failures += [("triangles", m) for m in leaf_failures]
    failures += [("triangles", m) for m in check_triangles(tree, ids, owner, leaf_node, leaf_slot)]
    failures += [("boxes", m) for m in
                 check_boxes(tree, pi, ps, c, ids, verts, owner, leaf_node, leaf_slot)]
    failures += [("T3", m) for m in check_t3(tree, pi, ps, c)]
    return failures


# ---- CLI --------------------------------------------------------------------

def validate_file(path):
    """Print the result for one file. Returns True if it passes."""
    try:
        tree = cabvh.read_tree(path)
        failures = validate_tree(tree)
    except (OSError, ValueError) as e:
        print(f"FAIL  {path}\n      [read] {e}")
        return False
    if not failures:
        node, _, _ = tree.leaves()
        print(f"PASS  {path}  (nodes {len(tree.nodes)}, leaves {len(node)}, "
              f"triangles {int(tree.header['triCount'])})")
        return True
    print(f"FAIL  {path}")
    for check, message in failures:
        print(f"      [{check}] {message}")
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trees", nargs="+", metavar="tree.bvh")
    args = ap.parse_args(argv)
    results = [validate_file(p) for p in args.trees]
    if len(results) > 1:
        print(f"{sum(results)}/{len(results)} files passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
