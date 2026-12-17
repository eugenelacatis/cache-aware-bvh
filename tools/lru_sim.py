#!/usr/bin/env python3
"""Replay a node-access trace through a 32 B sector LRU cache and compare with A0.

    python3 tools/lru_sim.py <tree.bvh> <trace.trace> [--capacities-mb 4,48]
                             [--tau <float>] [--csv <out.csv>]

Each trace event is expanded into the sectors firstSector .. firstSector +
sectorCount - 1, in trace order (rays in index order, the independent-ray
model of docs/PROJECT_PLAN.md). For each capacity, with C = capacity_bytes // 32
sectors (1 MB = 2**20 bytes; the defaults are the RTX 2070 Super and RTX 5070 L2):

  F_LRU(C)       misses of a fully associative C-sector LRU cache.
  F_A0(C), F_A0(h), F_A0(h - 1)
                 offline A0 misses on the same trace, h = max(1, C // 2): count
                 visits per sector over the whole trace, pin the top C (or h, or
                 h - 1) sectors, and count every access to the other sectors.
                 Pinned sectors are treated as already resident, so their first
                 (cold) fetch is not counted.
  T7             checks F_LRU(k) <= k / (k - h + 1) * (F_A0(h - 1) + h - 1) + h
                 at k = C. A0 never loads unpinned sectors, so F_A0(h) can be
                 below Belady's MIN. Pinning h - 1 sectors and keeping one slot
                 free is a legal h-slot paging rule, which MIN cannot lose to.

It also prints E_mem(T, tau) = sum_n s(n) * min(P(n), tau) from the tree, with
tau from --tau or, if that is absent, the header tau when it is finite.

Exit status is 1 if any T7 check fails or a file cannot be read, otherwise 0.
"""

import argparse
import csv
import math
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cabvh  # noqa: E402

MB = 1 << 20
DEFAULT_CAPACITIES_MB = "4,48"
CSV_FIELDS = [
    "tree", "trace", "mode", "rays", "events", "sector_accesses", "distinct_sectors",
    "capacity_mb", "capacity_sectors", "half_sectors",
    "lru_misses", "lru_misses_per_ray", "a0_misses_c", "a0_misses_h",
    "t7_bound", "t7_pass", "tau", "emem_sectors",
]


# ---- Cache models -----------------------------------------------------------

def lru_misses(first, count, capacity, chunk=1 << 20):
    """Misses of a fully associative LRU cache of `capacity` sectors.

    first, count: numpy arrays (event firstSector and sectorCount). They are
    converted to Python lists a chunk at a time, so the inner loop works on
    plain ints instead of numpy scalars and memory stays bounded.
    """
    if capacity < 1:
        raise ValueError("capacity must be at least 1 sector")
    cache = OrderedDict()
    move_to_end, pop_oldest = cache.move_to_end, cache.popitem
    misses = 0
    for lo in range(0, len(first), chunk):
        for f, c in zip(first[lo:lo + chunk].tolist(), count[lo:lo + chunk].tolist()):
            for s in range(f, f + c):
                if s in cache:
                    move_to_end(s)
                else:
                    misses += 1
                    cache[s] = None
                    if len(cache) > capacity:
                        pop_oldest(False)
    return misses


def sector_visit_counts(first, count):
    """Number of accesses to each sector in the trace (difference-array trick)."""
    if len(first) == 0:
        return np.zeros(0, dtype=np.int64)
    start = first.astype(np.int64)
    end = start + count.astype(np.int64)
    lo, span = int(start.min()), int(end.max() - start.min())
    diff = np.bincount(start - lo, minlength=span + 1) - np.bincount(end - lo, minlength=span + 1)
    return np.cumsum(diff)[:span]


class A0:
    """Offline A0: pin the most-visited sectors, miss on everything else."""

    def __init__(self, first, count):
        counts = sector_visit_counts(first, count)
        self.total = int(count.astype(np.int64).sum())
        self.distinct = int(np.count_nonzero(counts))
        self._cum = np.cumsum(np.sort(counts)[::-1])

    def misses(self, capacity):
        k = min(int(capacity), len(self._cum))
        pinned = int(self._cum[k - 1]) if k > 0 else 0
        return self.total - pinned


def t7_ceiling(f_a0_h1, k, h):
    """Right side of the T7 ceiling: k / (k - h + 1) * (F_A0(h - 1) + h - 1) + h.

    f_a0_h1 is F_A0(h - 1), the A0 misses with h - 1 pinned sectors.
    """
    return k / (k - h + 1) * (f_a0_h1 + h - 1) + h


def t7_holds(f_lru_k, f_a0_h1, k, h):
    # The same comparison in exact integer arithmetic, multiplied through by k-h+1.
    return f_lru_k * (k - h + 1) <= k * (f_a0_h1 + h - 1) + h * (k - h + 1)


# ---- E_mem ------------------------------------------------------------------

def emem(tree, tau):
    """E_mem(T, tau) = sum_n s(n) * min(P(n), tau), in sectors per ray.

    Sums over every internal node (s = nodeBytes // 32, P = rootP for node 0 and
    the parent slot p otherwise) and every non-empty leaf (s = ceil(3k/2), P =
    its slot p).
    """
    nodes = tree.nodes
    child, p = nodes["child"], nodes["p"].astype(np.float64)
    used = ~cabvh.is_empty(child)

    incoming = np.full(len(nodes), np.nan)
    incoming[0] = float(tree.header["rootP"])
    pi, ps = np.nonzero(used & ~cabvh.is_leaf(child))
    c = child[pi, ps].astype(np.int64)
    if len(c) and (c.min() < 1 or c.max() >= len(nodes)):
        raise ValueError("a child reference points outside the node array")
    incoming[c] = p[pi, ps]
    if np.isnan(incoming).any():
        raise ValueError(f"node {int(np.argmax(np.isnan(incoming)))} has no parent")

    node_sectors = int(tree.header["nodeBytes"]) // cabvh.SECTOR
    total = node_sectors * float(np.minimum(incoming, tau).sum())

    leaf = used & cabvh.is_leaf(child)
    s = cabvh.leaf_sectors(cabvh.leaf_count(child[leaf]))
    total += float((s * np.minimum(p[leaf], tau)).sum())
    return total


# ---- CLI --------------------------------------------------------------------

def parse_capacities(text):
    try:
        mbs = [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad --capacities-mb {text!r}; expected e.g. 4,48")
    if not mbs or any(mb <= 0 for mb in mbs):
        raise argparse.ArgumentTypeError("capacities must be positive numbers of MB")
    return mbs


def run(tree_path, trace_path, capacities_mb, tau=None):
    """Simulate. Returns (info dict, list of per-capacity row dicts, emem or None, tau used)."""
    tree = cabvh.read_tree(tree_path)
    trace = cabvh.read_trace(trace_path)
    if int(trace.header["width"]) != tree.width:
        print(f"warning: trace was made on a width-{int(trace.header['width'])} tree but "
              f"{tree_path} has width {tree.width}", file=sys.stderr)

    first, count = trace.events["firstSector"], trace.events["sectorCount"]
    rays = int(trace.header["rayCount"])
    a0 = A0(first, count)
    info = {"mode": "all" if int(trace.header["mode"]) == 1 else "closest", "rays": rays,
            "events": len(first), "sector_accesses": a0.total, "distinct_sectors": a0.distinct,
            "width": tree.width, "nodes": len(tree.nodes)}

    rows = []
    for mb in capacities_mb:
        c = int(mb * MB) // cabvh.SECTOR
        if c < 1:
            raise ValueError(f"{mb} MB is less than one 32 B sector")
        h = max(1, c // 2)
        f_lru, f_a0_c, f_a0_h = lru_misses(first, count, c), a0.misses(c), a0.misses(h)
        f_a0_h1 = a0.misses(h - 1)
        rows.append({
            "capacity_mb": mb, "capacity_sectors": c, "half_sectors": h,
            "lru_misses": f_lru, "lru_misses_per_ray": f_lru / rays if rays else math.nan,
            "a0_misses_c": f_a0_c, "a0_misses_h": f_a0_h, "a0_misses_h1": f_a0_h1,
            "t7_bound": t7_ceiling(f_a0_h1, c, h), "t7_pass": t7_holds(f_lru, f_a0_h1, c, h),
        })

    if tau is None and math.isfinite(float(tree.header["tau"])):
        tau = float(tree.header["tau"])
    return info, rows, (emem(tree, tau) if tau is not None else None), tau


def print_summary(tree_path, trace_path, info, rows, e_mem, tau):
    print(f"tree  {tree_path}  (width {info['width']}, {info['nodes']} nodes)")
    print(f"trace {trace_path}  ({info['mode']}-hit, {info['rays']} rays, {info['events']} events, "
          f"{info['sector_accesses']} sector accesses, {info['distinct_sectors']} distinct sectors)")
    print()
    head = (f"{'cap MB':>8} {'C sectors':>10} {'h':>9} {'LRU misses':>12} {'LRU/ray':>10} "
            f"{'A0(C)':>12} {'A0(h-1)':>12} {'T7 ceiling':>14}  T7")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['capacity_mb']:>8g} {r['capacity_sectors']:>10d} {r['half_sectors']:>9d} "
              f"{r['lru_misses']:>12d} {r['lru_misses_per_ray']:>10.4f} {r['a0_misses_c']:>12d} "
              f"{r['a0_misses_h1']:>12d} {r['t7_bound']:>14.1f}  {'PASS' if r['t7_pass'] else 'FAIL'}")
    print()
    if e_mem is None:
        print("E_mem: not computed (no --tau and the tree header tau is not finite)")
    else:
        print(f"E_mem(T, tau={tau:g}) = {e_mem:.6f} sectors per ray")


def append_csv(path, tree_path, trace_path, info, rows, e_mem, tau):
    path = Path(path)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        # a0_misses_h1 stays out so rows still append to CSVs written before the T7 fix.
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for r in rows:
            w.writerow({
                "tree": tree_path, "trace": trace_path, "mode": info["mode"], "rays": info["rays"],
                "events": info["events"], "sector_accesses": info["sector_accesses"],
                "distinct_sectors": info["distinct_sectors"], **r,
                "t7_pass": int(r["t7_pass"]),
                "tau": "" if tau is None else f"{tau:g}",
                "emem_sectors": "" if e_mem is None else f"{e_mem:.9g}",
            })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tree", metavar="tree.bvh")
    ap.add_argument("trace", metavar="trace.trace")
    ap.add_argument("--capacities-mb", type=parse_capacities, default=parse_capacities(DEFAULT_CAPACITIES_MB),
                    help="comma-separated cache sizes in MB (default 4,48: RTX 2070 Super, RTX 5070)")
    ap.add_argument("--tau", type=float, help="tau for E_mem (default: the tree header's tau if finite)")
    ap.add_argument("--csv", metavar="out.csv", help="append one row per capacity to this CSV")
    args = ap.parse_args(argv)

    try:
        info, rows, e_mem, tau = run(args.tree, args.trace, args.capacities_mb, args.tau)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print_summary(args.tree, args.trace, info, rows, e_mem, tau)
    if args.csv:
        append_csv(args.csv, args.tree, args.trace, info, rows, e_mem, tau)
    return 0 if all(r["t7_pass"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
