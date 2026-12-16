"""Validate the issue 16 captures and regenerate the paired results."""
import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from study_compression import HEIGHT, RAYS, SCENES, SECONDARY, VIEWS, WIDTH, schedule, write_rows

NAMES = dict(stock="Stock", nodes="Compact nodes", grouped="Grouped leaves", shared="Shared vertices",
             prepared="Prepared", direct="Direct", direct64="Direct · 64 registers",
             selective="Direct · 32 B threshold", register="Register ordering")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate(rows, scene, repeats):
    expected = {(i, tree, layout): j for i in range(repeats)
                for j, (tree, layout) in enumerate(schedule(scene, i))}
    if len(rows) != len(expected):
        raise ValueError(f"Incomplete run for {scene}")
    hashes = {}
    sizes = {}
    indexed = {}
    for row in rows:
        i, tree, layout = int(row["repeat"]), row["tree"], row["layout"]
        key = i, tree, layout
        if row["scene"] != scene or key in indexed or expected.get(key) != int(row["order"]):
            raise ValueError(f"Invalid or duplicate measurement {scene}/{key}")
        if not row["tree_sha256"] or hashes.setdefault(tree, row["tree_sha256"]) != row["tree_sha256"]:
            raise ValueError(f"Tree changed for {scene}/{tree}")
        if not row["rays_sha256"] or row["rays_sha256"] != rows[0]["rays_sha256"] or int(row["rays"]) != RAYS:
            raise ValueError(f"Ray workload changed for {scene}")
        if i == 0 and (int(row["verified_rays"]) != WIDTH * HEIGHT * VIEWS + SECONDARY or
                       int(row["mismatches"]) or int(row["near_ties"]) or not 0 <= int(row["ties"]) <= int(row["verified_rays"])):
            raise ValueError(f"Unresolved verification failure for {scene}/{key}")
        ms = float(row["mean_ms"])
        size = int(row["tree_bytes"])
        representation = "shared" if layout in ("prepared", "direct", "direct64", "register") else layout
        if size <= 0 or sizes.setdefault((tree, representation), size) != size:
            raise ValueError(f"Storage changed for {scene}/{tree}/{representation}")
        if not isfinite(ms) or ms <= 0:
            raise ValueError(f"Invalid timing for {scene}/{key}")
        indexed[key] = row
    return indexed


def summarize(rows, scene, repeats, counters):
    data = validate(rows, scene, repeats)
    profiles = {(r["tree"], r["layout"]): r for r in counters}
    if counters and (len(counters) != len(profiles) or set(profiles) != set(schedule(scene, 0))):
        raise ValueError(f"Incomplete profile for {scene}")
    for tree, layout in sorted(schedule(scene, 0)):
        row = data[0, tree, layout]
        series = [float(data[i, tree, layout]["mean_ms"]) for i in range(repeats)]
        profile = profiles.get((tree, layout))
        if profile:
            if any(profile[k] != row[k] for k in ("scene", "tree_sha256", "rays_sha256")):
                raise ValueError(f"Profile inputs differ for {scene}/{tree}/{layout}")
            total = int(profile["dram__bytes_read.sum"])
            if (total <= 0 or total != 32 * int(profile["dram__sectors_read.sum"]) or
                    total / int(row["rays"]) != float(profile["dram_B_per_ray"])):
                raise ValueError("Invalid DRAM result")
        baselines = ["stock", "grouped", "direct"]
        if layout == "prepared" and tree != "msah4":
            baselines.append(layout)
        for base_layout in baselines:
            base_tree = "msah4"
            if (tree, layout) == (base_tree, base_layout):
                continue
            base = data[0, base_tree, base_layout]
            delta = [100 * (t / float(data[i, base_tree, base_layout]["mean_ms"]) - 1)
                     for i, t in enumerate(series)]
            yield dict(scene=scene, tree=tree, layout=layout, baseline=base_layout,
                       mib=int(row["tree_bytes"]) / 2**20, median_ms=median(series),
                       size_pct=100 * (int(row["tree_bytes"]) / int(base["tree_bytes"]) - 1),
                       time_pct=median(delta), min_pct=min(delta), max_pct=max(delta),
                       wins=sum(d < 0 for d in delta), repeats=repeats,
                       dram_B_per_ray=float(profile["dram_B_per_ray"]) if profile else "",
                       dram_pct=100 * (float(profile["dram_B_per_ray"]) /
                                       float(profiles[base_tree, base_layout]["dram_B_per_ray"]) - 1) if profile else "")


def plot(table, out, gpu):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.6), sharey=True)
    fig.subplots_adjust(left=.17, right=.985, bottom=.18, top=.76, wspace=.12)
    fig.text(.025, .925, "How much does each BVH layout save?",
             weight="bold", size=18, color="#162B40")
    fig.text(.025, .865, f"{gpu}    /    One million bounce rays    /    Same MSAH4 tree within each scene",
             color="#40546B", size=12)
    order = ["nodes", "grouped", "shared", "prepared", "register", "direct", "direct64", "selective"]
    for ax, scene in zip(axes, SCENES):
        for y, layout in enumerate(order):
            r = table[scene, "msah4", layout, "stock"]
            ax.barh(y, -r["size_pct"], height=.57, color="#B7D9E7", label="BVH storage" if not y else None)
            if r["dram_pct"] != "":
                ax.scatter(-r["dram_pct"], y, marker="D", s=40, edgecolor="white", color="#006969",
                           zorder=4, label="DRAM bytes per ray" if not y else None)
            ax.plot([-r["min_pct"], -r["max_pct"]], [y, y], color="#A63F00", lw=2)
            ax.scatter(-r["time_pct"], y, color="#BF4800", s=46, zorder=3,
                       label="Kernel time" if not y else None)
        ax.set_title(scene.title(), weight="bold", pad=9)
        ax.set_xlim(-12, 68)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_yticks(range(len(order)), [NAMES[k] for k in order])
        ax.tick_params(length=0, pad=6)
        ax.axvline(0, color="#526473", linewidth=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E5EBF1")
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.55, .062))
    fig.text(.55, .037, "Positive values mean savings versus stock. Circles show median time savings and lines span the passes.",
             ha="center", color="#40546B", size=10)
    fig.savefig(out / "compression_tradeoffs.png", dpi=220)
    plt.close(fig)


def construction_plot(table, out, gpu):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), sharey=True)
    fig.subplots_adjust(left=.105, right=.975, top=.72, bottom=.27, wspace=.12)
    fig.text(.025, .90, "Does the collapse rule still matter after compression?",
             weight="bold", size=18, color="#162B40")
    fig.text(.025, .81, f"{gpu}    /    Kernel time change versus MSAH4 with the same layout",
             color="#40546B", size=12)
    layouts = ["stock", "grouped", "prepared", "direct"]
    for ax, scene in zip(axes, SCENES):
        for y, layout in enumerate(layouts):
            for tree, offset, color, marker in (("sah4", -.14, "#0072B2", "o"), ("mem4", .14, "#BE4F00", "D")):
                row = table[scene, tree, layout, layout]
                ax.plot([row["min_pct"], row["max_pct"]], [y+offset]*2, color=color, lw=1.8)
                ax.scatter(row["time_pct"], y+offset, color=color, marker=marker,
                           s=42, zorder=3, label=tree.upper() if not y else None)
        ax.set_title(scene.title(), weight="bold", pad=8)
        ax.set_yticks(range(len(layouts)), [NAMES[k] for k in layouts])
        ax.axvline(0, color="#526473", lw=1)
        ax.tick_params(length=0, pad=7)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E5EBF1")
    low = min(ax.get_xlim()[0] for ax in axes)
    high = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        ax.set_xlim(low, high)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.54, .075))
    fig.text(.54, .047, "Negative values mean less time. Markers show paired medians and lines span the passes.",
             ha="center", color="#40546B", size=10)
    fig.savefig(out / "compression_collapse.png", dpi=220)
    plt.close(fig)


def analyze(source, out, repeats):
    table = {}
    devices = set()
    for scene in SCENES:
        base = source / scene
        timings = read(base / "timings.csv")
        devices.update((r["gpu_name"], r["l2_bytes"]) for r in timings)
        views = read(base / "views.csv")
        if (len(views) != VIEWS or len({v["camera"] for v in views}) != VIEWS or
                any(v["scene"] != scene or not 0 < int(v["hits"]) <= int(v["pixels"]) == WIDTH * HEIGHT
                    for v in views)):
            raise ValueError(f"Incomplete camera checks for {scene}")
        counters = read(base / "profile.csv") if (base / "profile.csv").exists() else []
        for row in summarize(timings, scene, repeats, counters):
            table[scene, row["tree"], row["layout"], row["baseline"]] = row
    if len(devices) != 1:
        raise ValueError("Mixed GPUs")
    out.mkdir(parents=True, exist_ok=True)
    rounded = [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in table.values()]
    write_rows(out / "compression_summary.csv", rounded)
    gpu = devices.pop()[0]
    plot(table, out, gpu)
    construction_plot(table, out, gpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("docs/data/compression16"))
    parser.add_argument("--out", type=Path, default=Path("docs/plots"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    analyze(args.source, args.out, args.repeats)
