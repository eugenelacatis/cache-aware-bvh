#!/usr/bin/env python3
"""Plot benchmark results written by scripts/run_benchmarks.sh.

    python3 tools/plot_results.py --results-dir results --out-dir results/plots
                                  [--ray-kind bounce] [--mode closest]

Every subdirectory of --results-dir that holds tree_metrics.csv, gpu_timing.csv
or ncu_metrics.csv is treated as one GPU (results/rtx2070s/, results/rtx5070/).
A missing file, a missing GPU folder or an ncu_metrics.csv with no rows only
leaves out the plots or panels that need that data.

For each workload (ray_kind, mode) in the data, three kinds of PNG are written:

  tau_sweep_<scene>_<ray_kind>_<mode>.png
      DRAM bytes read per ray (dram__bytes_read.sum / rays) and Mrays/s against
      tau for mem4 with surface-area P and with measured P; dashed lines show
      sah2, sah4 and msah4. One column per GPU.
  scaling_<ray_kind>_<mode>.png
      The same two metrics against tree_bytes / l2_bytes, one point per scene,
      for every GPU. mem4 shows its best tau per scene and GPU (lowest DRAM
      bytes per ray, or highest Mrays/s when there is no ncu data).
  fidelity_<gpu>_<ray_kind>_<mode>.png
      Per scene, predicted emem_sectors * 32 against measured DRAM bytes per
      ray over all trees, with the Spearman rank correlation. The correlations
      are also printed.

emem_sectors is logged at each tree's own tau (0.01 for sah2/sah4/msah4, the
build tau for mem4), so trees of one scene are not scored on the same terms.
With --trees-dir DIR (e.g. build/bench_work) the fidelity plot instead scores
every tree at its GPU's L2 size: the l2_bytes // 32 highest-P sectors stay
cached (policy A0) and every other sector costs P * 32 bytes per ray. Trees
are read from DIR/<scene>_<suffix>.bvh as scripts/run_benchmarks.sh names them;
a tree with no file there is left out of the plot.

P stored in a tree is a surface-area estimate or a count from a small ray
sample, so --traces-dir DIR instead counts each sector's accesses in
DIR/<scene>_<suffix>.trace, a tracedump of that tree on the benchmark's own
rays, and applies the same A0 rule to those counts.

Trees are joined across the CSVs on a shared tree_tag: kind for everything but
mem4, and mem4_<sa|meas>_<tau:g> for mem4 (meas when p_source is "measured").
"""

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cabvh  # noqa: E402
import lru_sim  # noqa: E402

CSV_NAMES = ("tree_metrics.csv", "gpu_timing.csv", "ncu_metrics.csv")
DRAM_METRIC = "dram__bytes_read.sum"
SECTOR = 32
# ncu prints byte metrics with an SI prefix unit (assumed decimal: 1 Mbyte = 1e6 bytes).
UNIT_BYTES = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12}

FAMILY_COLOR = {"sah2": "#7f7f7f", "sah4": "#1f77b4", "msah4": "#2ca02c",
                "mem4_sa": "#d62728", "mem4_meas": "#ff7f0e"}
FAMILY_LABEL = {"sah2": "sah2", "sah4": "sah4", "msah4": "msah4",
                "mem4_sa": "mem4 (SA P)", "mem4_meas": "mem4 (measured P)"}
GPU_MARKERS = ["o", "s", "^", "D", "v"]
GPU_LINES = ["-", "--", ":", "-."]
REFERENCE_FAMILIES = ("sah2", "sah4", "msah4")


# ---- Reading and joining ----------------------------------------------------

def to_float(x):
    try:
        return float(str(x).replace(",", "").strip().strip('"'))
    except ValueError:
        return math.nan


def read_csv(path):
    """Rows of a CSV as dicts. A missing or empty file gives []."""
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def tree_tag(kind, p_source, tau):
    """Shared key for tree_metrics.csv / gpu_timing.csv rows, matching ncu's tree_tag."""
    if kind != "mem4":
        return kind
    return f"mem4_{'meas' if str(p_source).strip() == 'measured' else 'sa'}_{to_float(tau):g}"


def parse_tag(tag):
    """(family, tau) of a tree_tag; tau is None except for mem4."""
    if tag.startswith("mem4_"):
        _, src, tau = tag.split("_", 2)
        return f"mem4_{src}", to_float(tau)
    return tag, None


def mean(values):
    values = [v for v in values if not math.isnan(v)]
    return sum(values) / len(values) if values else math.nan


class Gpu:
    """One results/<gpu>/ directory, flattened into one point per (scene, tree, workload)."""

    def __init__(self, path):
        self.name = Path(path).name
        tree_rows = read_csv(Path(path) / "tree_metrics.csv")
        timing_rows = read_csv(Path(path) / "gpu_timing.csv")
        ncu_rows = read_csv(Path(path) / "ncu_metrics.csv")

        emem = {}
        for r in tree_rows:
            tag = tree_tag(r.get("kind", ""), r.get("p_source", ""), r.get("tau", ""))
            emem[(r.get("scene", ""), tag)] = to_float(r.get("emem_sectors", ""))

        dram = defaultdict(list)
        for r in ncu_rows:
            if r.get("metric_name") != DRAM_METRIC:
                continue
            scale = UNIT_BYTES.get((r.get("metric_unit") or "byte").strip(), 1.0)
            key = (r.get("scene", ""), r.get("tree_tag", ""), r.get("ray_kind", ""), r.get("mode", ""))
            dram[key].append(to_float(r.get("metric_value", "")) * scale)
        self.has_dram = bool(dram)

        groups = defaultdict(list)
        for r in timing_rows:
            tag = tree_tag(r.get("kind", ""), r.get("p_source", ""), r.get("tau", ""))
            groups[(r.get("scene", ""), tag, r.get("ray_kind", ""), r.get("mode", ""))].append(r)

        self.points = []
        for (scene, tag, ray_kind, mode), rs in groups.items():
            rays = to_float(rs[0].get("rays", ""))
            family, tau = parse_tag(tag)
            l2 = to_float(rs[0].get("l2_bytes", ""))
            tree_bytes = to_float(rs[0].get("tree_bytes", ""))
            total = mean(dram.get((scene, tag, ray_kind, mode), []))
            self.points.append({
                "scene": scene, "tag": tag, "family": family, "tau": tau,
                "ray_kind": ray_kind, "mode": mode,
                "mrays": mean([to_float(r.get("mrays_per_s", "")) for r in rs]),
                "dram_per_ray": total / rays if rays > 0 else math.nan,
                "pred_bytes": emem.get((scene, tag), math.nan) * SECTOR,
                "size_ratio": tree_bytes / l2 if l2 > 0 else math.nan,
                "l2_bytes": l2,
            })

    def select(self, scene=None, workload=None, family=None):
        return [p for p in self.points
                if (scene is None or p["scene"] == scene)
                and (workload is None or (p["ray_kind"], p["mode"]) == workload)
                and (family is None or p["family"] == family)]


# ---- Prediction at a GPU's L2 size --------------------------------------------

def tree_file_suffix(tag):
    """The <suffix> of <scene>_<suffix>.bvh that scripts/run_benchmarks.sh writes for a tree_tag."""
    family, tau = parse_tag(tag)
    if family == "mem4_sa":
        return f"mem4_{tau:g}"
    if family == "mem4_meas":
        return f"mem4_meas_{tau:g}"
    return tag


def sector_items(tree):
    """(P, sectors) of every internal node and non-empty leaf: the terms lru_sim.emem sums."""
    nodes = tree.nodes
    child, p = nodes["child"], nodes["p"].astype(np.float64)
    used = ~cabvh.is_empty(child)
    incoming = np.full(len(nodes), np.nan)
    incoming[0] = float(tree.header["rootP"])
    pi, ps = np.nonzero(used & ~cabvh.is_leaf(child))
    incoming[child[pi, ps].astype(np.int64)] = p[pi, ps]
    node_sectors = np.full(len(nodes), int(tree.header["nodeBytes"]) // SECTOR, dtype=np.float64)
    leaf = used & cabvh.is_leaf(child)
    leaf_sectors = cabvh.leaf_sectors(cabvh.leaf_count(child[leaf])).astype(np.float64)
    return np.concatenate([incoming, p[leaf]]), np.concatenate([node_sectors, leaf_sectors])


def a0_bytes_per_ray(P, sectors, l2_bytes):
    """Predicted DRAM bytes per ray when the l2_bytes // 32 highest-P sectors stay cached (A0)
    and every other sector is fetched with probability P per ray (independent-ray model)."""
    order = np.argsort(-P, kind="mergesort")
    P, sectors = P[order], sectors[order]
    before = np.cumsum(sectors) - sectors
    uncached = np.clip(before + sectors - l2_bytes // SECTOR, 0.0, sectors)
    return float((P * uncached).sum()) * SECTOR


def tree_model(path):
    """A0 bytes per ray as a function of L2 bytes, with P as stored in the tree."""
    P, sectors = sector_items(cabvh.read_tree(path))
    return lambda l2: a0_bytes_per_ray(P, sectors, l2)


def trace_model(path):
    """A0 bytes per ray as a function of L2 bytes, with P counted from a trace of the tree."""
    trace = cabvh.read_trace(path)
    a0 = lru_sim.A0(trace.events["firstSector"], trace.events["sectorCount"])
    rays = int(trace.header["rayCount"])
    return lambda l2: a0.misses(l2 // SECTOR) * SECTOR / rays


def score_at_l2(gpus, directory, ext=".bvh", model=tree_model):
    """Set every point's pred_bytes to the A0 prediction at its GPU's L2 size, reading each
    <scene>_<suffix><ext> once from directory. Points without a file get NaN. Returns how many were missing."""
    l2_sizes = defaultdict(set)
    for g in gpus:
        for p in g.points:
            l2_sizes[(p["scene"], p["tag"])].add(p["l2_bytes"])
    scored, missing = {}, 0
    for (scene, tag), sizes in sorted(l2_sizes.items()):
        path = Path(directory) / f"{scene}_{tree_file_suffix(tag)}{ext}"
        if not path.is_file():
            missing += 1
            continue
        predict = model(path)
        for l2 in sizes:
            scored[(scene, tag, l2)] = predict(int(l2))
    for g in gpus:
        for p in g.points:
            p["pred_bytes"] = scored.get((p["scene"], p["tag"], p["l2_bytes"]), math.nan)
    return missing


# ---- Statistics -------------------------------------------------------------

def rankdata(a):
    """Ranks 0..n-1 with ties given their average rank."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(len(a))
    sorted_a, i = a[order], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman rank correlation; NaN when fewer than 3 points or one side is constant."""
    if len(x) < 3:
        return math.nan
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


# ---- Plots ------------------------------------------------------------------

def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def save(fig, path, bottom=0.0):
    """Save and close. `bottom` reserves that fraction of the height for a shared legend."""
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def shared_legend(fig, axes, ncol):
    """One legend under the figure with the unique labels of all axes. Returns the height it needs."""
    unique = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            unique.setdefault(label, handle)
    if not unique:
        return 0.0
    fig.legend(list(unique.values()), list(unique), loc="lower center", ncol=ncol, fontsize=8, frameon=False)
    return 0.06 * math.ceil(len(unique) / ncol) + 0.02


def note(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color="gray")


METRICS = [("dram_per_ray", "DRAM bytes read per ray"), ("mrays", "Mrays/s")]


def plot_tau_sweep(gpus, scene, workload, out_dir):
    """One figure: rows are DRAM bytes/ray and Mrays/s, columns are GPUs."""
    if not any(g.select(scene, workload, "mem4_sa") + g.select(scene, workload, "mem4_meas") for g in gpus):
        return None
    fig, axes = plt.subplots(2, len(gpus), figsize=(5.4 * len(gpus), 7), squeeze=False, sharex="col")
    for col, gpu in enumerate(gpus):
        for row, (metric, ylabel) in enumerate(METRICS):
            ax, drawn = axes[row][col], False
            for family in ("mem4_sa", "mem4_meas"):
                pts = sorted((p for p in gpu.select(scene, workload, family) if not math.isnan(p[metric])),
                             key=lambda p: p["tau"])
                if pts:
                    ax.plot([p["tau"] for p in pts], [p[metric] for p in pts], marker="o",
                            color=FAMILY_COLOR[family], label=FAMILY_LABEL[family])
                    drawn = True
            for family in REFERENCE_FAMILIES:
                for p in gpu.select(scene, workload, family):
                    if not math.isnan(p[metric]):
                        ax.axhline(p[metric], ls="--", color=FAMILY_COLOR[family], label=FAMILY_LABEL[family])
                        drawn = True
            if drawn:
                ax.set_xscale("log")
            else:
                note(ax, "no ncu data" if metric == "dram_per_ray" else "no data")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(gpu.name)
            if row == 1:
                ax.set_xlabel("tau")
    fig.suptitle(f"{scene}: tau sweep ({workload[0]} rays, {workload[1]}-hit)")
    bottom = shared_legend(fig, axes.flat, ncol=5)
    return save(fig, Path(out_dir) / f"tau_sweep_{safe(scene)}_{workload[0]}_{workload[1]}.png", bottom)


def best_mem4_points(gpu, workload):
    """For each scene and mem4 family, the tau with the least DRAM per ray (else the most Mrays/s)."""
    chosen = []
    for family in ("mem4_sa", "mem4_meas"):
        for scene in sorted({p["scene"] for p in gpu.select(workload=workload, family=family)}):
            pts = gpu.select(scene, workload, family)
            with_dram = [p for p in pts if not math.isnan(p["dram_per_ray"])]
            chosen.append(min(with_dram, key=lambda p: p["dram_per_ray"]) if with_dram
                          else max(pts, key=lambda p: -math.inf if math.isnan(p["mrays"]) else p["mrays"]))
    return chosen


def plot_scaling(gpus, workload, out_dir):
    """Both metrics against tree_bytes / l2_bytes, one line per (GPU, tree family)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, gpu in enumerate(gpus):
        pts = [p for p in gpu.select(workload=workload) if p["family"] in REFERENCE_FAMILIES]
        pts += best_mem4_points(gpu, workload)
        for family in FAMILY_COLOR:
            fam = sorted((p for p in pts if p["family"] == family and not math.isnan(p["size_ratio"])),
                         key=lambda p: p["size_ratio"])
            for ax, (metric, _) in zip(axes, METRICS):
                xy = [(p["size_ratio"], p[metric]) for p in fam if not math.isnan(p[metric])]
                if xy:
                    ax.plot(*zip(*xy), marker=GPU_MARKERS[k % len(GPU_MARKERS)],
                            ls=GPU_LINES[k % len(GPU_LINES)], color=FAMILY_COLOR[family],
                            label=f"{gpu.name}: {FAMILY_LABEL[family]}")
    for ax, (metric, ylabel) in zip(axes, METRICS):
        ax.set_xscale("log")
        ax.set_xlabel("tree_bytes / l2_bytes")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if not ax.get_lines():
            note(ax, "no ncu data" if metric == "dram_per_ray" else "no data")
    fig.suptitle(f"Scaling with working set over L2 ({workload[0]} rays, {workload[1]}-hit; "
                 "mem4 at best tau per scene)")
    bottom = shared_legend(fig, axes, ncol=5)
    return save(fig, Path(out_dir) / f"scaling_{workload[0]}_{workload[1]}.png", bottom)


def plot_fidelity(gpu, workload, out_dir, at_l2=None):
    """Predicted vs measured bytes per ray, one panel per scene. Returns (path, {scene: rho})."""
    by_scene = defaultdict(list)
    for p in gpu.select(workload=workload):
        if not (math.isnan(p["pred_bytes"]) or math.isnan(p["dram_per_ray"])):
            by_scene[p["scene"]].append(p)
    if not by_scene:
        return None, {}
    scenes = sorted(by_scene)
    ncols = min(3, len(scenes))
    nrows = -(-len(scenes) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.2 * nrows), squeeze=False)
    rhos = {}
    for ax, scene in zip(axes.flat, scenes):
        pts = by_scene[scene]
        for family in FAMILY_COLOR:
            fam = [p for p in pts if p["family"] == family]
            if fam:
                ax.scatter([p["pred_bytes"] for p in fam], [p["dram_per_ray"] for p in fam],
                           color=FAMILY_COLOR[family], label=FAMILY_LABEL[family], s=28)
        rho = spearman([p["pred_bytes"] for p in pts], [p["dram_per_ray"] for p in pts])
        rhos[scene] = rho
        ax.set_title(scene)
        ax.annotate(f"Spearman rho = {rho:.2f}  (n={len(pts)})" if not math.isnan(rho)
                    else f"Spearman rho n/a  (n={len(pts)})",
                    xy=(0.04, 0.95), xycoords="axes fraction", va="top", fontsize=9)
        ax.set_xlabel(f"predicted B/ray, {pts[0]['l2_bytes'] / 2**20:g} MiB L2 cached (A0, {at_l2})" if at_l2
                      else "predicted E_mem x 32 B per ray")
        ax.set_ylabel("measured DRAM bytes per ray")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    for ax in list(axes.flat)[len(scenes):]:
        ax.set_visible(False)
    fig.suptitle(f"{gpu.name}: model fidelity ({workload[0]} rays, {workload[1]}-hit)")
    return save(fig, Path(out_dir) / f"fidelity_{safe(gpu.name)}_{workload[0]}_{workload[1]}.png"), rhos


# ---- CLI --------------------------------------------------------------------

def find_gpu_dirs(results_dir):
    return sorted(p for p in Path(results_dir).iterdir()
                  if p.is_dir() and any((p / n).is_file() for n in CSV_NAMES))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="results/plots")
    ap.add_argument("--ray-kind", help="only plot this ray kind (isotropic, camera, bounce)")
    ap.add_argument("--mode", help="only plot this mode (closest, all)")
    scoring = ap.add_mutually_exclusive_group()
    scoring.add_argument("--trees-dir", help="score the fidelity plot at each GPU's L2 size from the .bvh files "
                                             "here (e.g. build/bench_work) instead of the logged emem_sectors")
    scoring.add_argument("--traces-dir", help="score the fidelity plot at each GPU's L2 size from sector counts "
                                              "in the .trace files here (tracedumps of the benchmark rays)")
    args = ap.parse_args(argv)

    results = Path(args.results_dir)
    if not results.is_dir():
        print(f"error: results directory {results} not found", file=sys.stderr)
        return 1
    dirs = find_gpu_dirs(results)
    if not dirs:
        print(f"error: no GPU folders with {', '.join(CSV_NAMES)} under {results}", file=sys.stderr)
        return 1
    gpus = [Gpu(d) for d in dirs]
    for g in gpus:
        if not g.points:
            print(f"note: {g.name}: no gpu_timing.csv rows, so nothing to plot for it")
        elif not g.has_dram:
            print(f"note: {g.name}: ncu_metrics.csv has no {DRAM_METRIC} rows; DRAM panels and "
                  "the fidelity plot will be empty")
    gpus = [g for g in gpus if g.points]
    if args.trees_dir or args.traces_dir:
        directory, ext, model = ((args.trees_dir, ".bvh", tree_model) if args.trees_dir
                                 else (args.traces_dir, ".trace", trace_model))
        missing = score_at_l2(gpus, directory, ext, model)
        if missing:
            print(f"note: {missing} trees have no {ext} file in {directory} and are left out of the fidelity plots")

    workloads = sorted({(p["ray_kind"], p["mode"]) for g in gpus for p in g.points
                        if (args.ray_kind in (None, p["ray_kind"])) and (args.mode in (None, p["mode"]))})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for workload in workloads:
        for scene in sorted({p["scene"] for g in gpus for p in g.select(workload=workload)}):
            written.append(plot_tau_sweep(gpus, scene, workload, out_dir))
        written.append(plot_scaling(gpus, workload, out_dir))
        for gpu in gpus:
            path, rhos = plot_fidelity(gpu, workload, out_dir,
                                       at_l2="trace counts" if args.traces_dir else "tree P" if args.trees_dir else None)
            written.append(path)
            for scene, rho in sorted(rhos.items()):
                print(f"spearman  {gpu.name}  {workload[0]}/{workload[1]}  {scene}: "
                      f"{'n/a' if math.isnan(rho) else f'{rho:.3f}'}")
    written = [p for p in written if p]
    for p in written:
        print(f"wrote {p}")
    if not written:
        print("note: no plots written (no matching data)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
