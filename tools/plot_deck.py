#!/usr/bin/env python3
"""Generate presentation-ready PNG charts for the RTX 2070 Super vs RTX 5070 BVH4 study."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from . import track2
    from .benchmark_tags import norm_tag, timing_tag
else:
    import track2
    from benchmark_tags import norm_tag, timing_tag


ROOT = Path(__file__).resolve().parent.parent
RES_2070 = ROOT / "results" / "rtx2070s_wsl"
RES_5070 = ROOT / "results" / "rtx5070"
OUT_DIR = ROOT / "docs" / "plots"
ARCHIVE_5070 = ROOT / "docs" / "data" / "rtx5070"
# Bistro Track 2 on the RTX 5070 ran separately at fa24b76 (PR #39).
BISTRO_5070 = ROOT / "docs" / "data" / "rtx5070-bistro"
FINDINGS_2070 = ROOT / "docs" / "rtx2070s_wsl_findings.md"
METHOD_FILES = ("method_timing.csv", "method_ncu.csv")

# Colorblind-safe slide palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SLATE = "#4C566A"
C_AMBER = "#E69F00"
C_RED = "#B91C1C"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
    })


def load_baseline(gpu_dir: Path):
    timing = {}
    with (gpu_dir / "gpu_timing.csv").open() as f:
        for r in csv.DictReader(f):
            if r["ray_kind"] == "bounce" and r["mode"] == "closest":
                timing[(r["scene"], timing_tag(r))] = {
                    "ms": float(r["mean_ms"]),
                    "mib": int(r["tree_bytes"]) / (1024 * 1024),
                    "rays": int(r["rays"]),
                }
    ncu = {}
    with (gpu_dir / "ncu_metrics.csv").open() as f:
        for r in csv.DictReader(f):
            if r["ray_kind"] == "bounce" and r["mode"] == "closest":
                ncu[(r["scene"], norm_tag(r["tree_tag"]), r["metric_name"])] = float(r["metric_value"])
    return timing, ncu


def load_method(gpu_dir: Path, *, timing_only: bool = False):
    ncu = {}
    if not timing_only:
        with (gpu_dir / "method_ncu.csv").open() as f:
            for r in csv.DictReader(f):
                if r["ray_kind"] != "bounce" or r["mode"] != "closest":
                    continue
                key = (r["scene"], r["tree_tag"], r["metric_name"])
                if key in ncu:
                    raise ValueError(f"duplicate method counter for {key}")
                if r["metric_name"] == "dram__bytes_read.sum" and r["metric_unit"] != "byte":
                    raise ValueError(f"expected base-unit bytes for {key}")
                ncu[key] = float(r["metric_value"])
    rows = {}
    with (gpu_dir / "method_timing.csv").open() as f:
        for r in csv.DictReader(f):
            if r.get("ray_kind", "bounce") != "bounce" or r.get("mode", "closest") != "closest":
                continue
            scene, arm = r["scene"].split(":", 1)
            rays = int(r["rays"])
            if rays <= 0:
                raise ValueError(f"invalid ray count for {scene}/{arm}")
            if (scene, arm) in rows or int(r.get("mismatches", 0)) != 0:
                raise ValueError(f"duplicate or mismatched method result for {scene}/{arm}")
            dram = ncu.get((scene, arm, "dram__bytes_read.sum"), np.nan)
            if not timing_only and (not np.isfinite(dram) or dram <= 0):
                continue
            rows[(scene, arm)] = {
                "mismatches": r.get("mismatches"),
                "ms": float(r["mean_ms"]),
                "std_ms": float(r["std_ms"]),
                "mib": int(r["tree_bytes"]) / (1024 * 1024),
                "rays": rays,
                "gpu_name": r.get("gpu_name"),
                "l2_bytes": r.get("l2_bytes"),
                "tree_path": r.get("tree_path"),
                "warmup": r.get("warmup"),
                "iters": r.get("iters"),
                "boxes": float(r.get("boxes_per_ray", "nan")),
                "tris": float(r.get("tris_tested_per_ray", "nan")),
                "dram": dram / rays,
                "l2": ncu.get((scene, arm, "lts__t_sector_hit_rate.pct"), np.nan),
                "stall": ncu.get((scene, arm, "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"), np.nan),
            }
    return rows


def load_5070_method(res_5070: Path, *, timing_only: bool = False):
    """Track 2 rows for the RTX 5070. The archive gains the separate Bistro run."""
    rows = load_method(res_5070, timing_only=timing_only)
    if res_5070 == ARCHIVE_5070:
        bistro = load_method(BISTRO_5070, timing_only=timing_only)
        if rows.keys() & bistro.keys():
            raise ValueError(f"{BISTRO_5070} repeats rows from {ARCHIVE_5070}")
        rows |= bistro
    return rows


def load_ablation(gpu_dir: Path):
    rows = {}
    with (gpu_dir / "turing_ablation.csv").open() as f:
        for r in csv.DictReader(f):
            rows[(r["scene"], r["arm"])] = {
                "mib": float(r["bvh_mib"]),
                "dram": float(r["dram_bpr"]),
                "ms": float(r["time_ms"]),
                "std_ms": float(r["std_ms"]),
                "l2": float(r["l2_hit_pct"]),
                "stall": float(r["stall_pct"]),
            }
    return rows


TRACK1_2070 = ROOT / "docs/data/rtx2070s_v2"
# The published refresh predates the matched fa24b76 rerun in rtx5070_v2.
TRACK1_5070 = ROOT / "docs/data/rtx5070_pr38"
# Figure 1 compares the GPUs on the same code revision as the 2070 Super run.
MATCHED_5070 = ROOT / "docs/data/rtx5070_v2"
SCENE_LABELS = {"t8_small": "T8 small", "t8_large": "T8 large", "sponza": "Sponza",
                "dragon": "Dragon", "sponza_2x2x1": "Sponza 2×2×1", "bistro": "Bistro",
                "sponza_large": "Sponza 3×3×2", "dragon_2x2x2": "Dragon 2×2×2"}


def plot1_l2_regime() -> None:
    profiles = [load_baseline(folder) for folder in (TRACK1_2070, MATCHED_5070)]
    timing = profiles[0][0]
    scenes = sorted(SCENE_LABELS, key=lambda s: timing[s, "msah4"]["mib"])
    keys = [(s, "msah4") for s in scenes]
    y = np.arange(len(keys))
    fig, (reads, hits) = plt.subplots(1, 2, figsize=(12, 5.7), sharey=True, width_ratios=[1.65, 1])
    fig.subplots_adjust(left=.20, right=.975, top=.81, bottom=.10, wspace=.10)
    for (times, counters), name, color, offset in zip(
            profiles, ("RTX 2070 Super  ·  4 MiB L2", "RTX 5070  ·  48 MiB L2"),
            (C_BLUE, C_ORANGE), (-.19, .19)):
        if any(times[k]["mib"] != timing[k]["mib"] or times[k]["rays"] != 1_000_000 for k in keys):
            raise ValueError("Unmatched Track 1 baseline")
        dram = [counters[k[0], k[1], "dram__bytes_read.sum"] / times[k]["rays"] for k in keys]
        l2 = [counters[k[0], k[1], "lts__t_sector_hit_rate.pct"] for k in keys]
        bars = reads.barh(y + offset, dram, .33, color=color, label=name)
        reads.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
        hits.scatter(l2, y + offset, color=color, s=45)
    reads.set_yticks(y, [f"{SCENE_LABELS[s]}   {timing[s, 'msah4']['mib']:.1f} MiB" for s in scenes])
    reads.set_ylim(len(y)-.5, -.5)
    reads.margins(x=.16)
    hits.set_xlim(80, 100)
    hits.set_xticks([80, 85, 90, 95, 100])
    for ax, title in zip((reads, hits), ("DRAM bytes read per ray", "L2 sector hit rate (%)")):
        ax.set_title(title, loc="left", pad=10)
        ax.axhspan(scenes.index("bistro")-.5, scenes.index("bistro")+.5, color="#f0f3f7", zorder=0)
        ax.grid(False, axis="y")
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
    fig.legend(loc="upper center", ncols=2, frameon=False, fontsize=12)
    fig.savefig(OUT_DIR / "plot1_l2_regime_2070s_vs_5070.png", dpi=220)
    plt.close(fig)


def plot2_track2_2070s() -> None:
    rows = load_method(RES_2070)
    scenes = ["dragon", "sponza", "sponza_2x2x1"]
    scene_labels = ["dragon\n(871K tris)", "sponza\n(262K tris)", "sponza_2x2x1\n(1.05M tris)"]
    arms = [
        ("stock_msah4", "Stock MSAH4", C_SLATE),
        ("compact_grouped", "Compact + Grouped", C_TEAL),
        ("sibling_direct", "Sibling Direct", C_ORANGE),
        ("mem4_sibling_direct", "Mem4 Sibling Direct", C_PURPLE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(scenes))
    w = 0.20

    for i, (arm, label, color) in enumerate(arms):
        offset = (i - 1.5) * w
        drams = [rows[(s, arm)]["dram"] for s in scenes]
        times = [rows[(s, arm)]["ms"] for s in scenes]
        b1 = ax1.bar(x + offset, drams, w, label=label, color=color)
        b2 = ax2.bar(x + offset, times, w, label=label, color=color)

        for j, bar in enumerate(b1):
            h = bar.get_height()
            base_d = rows[(scenes[j], "stock_msah4")]["dram"]
            pct = (h / base_d - 1.0) * 100.0
            txt = f"{h:.0f}" if arm == "stock_msah4" else f"{pct:+.0f}%"
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 22, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        for j, bar in enumerate(b2):
            h = bar.get_height()
            base_t = rows[(scenes[j], "stock_msah4")]["ms"]
            pct = (h / base_t - 1.0) * 100.0
            txt = f"{h:.1f}" if arm == "stock_msah4" else f"{pct:+.1f}%"
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.35, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(scene_labels)
    ax1.set_ylabel("DRAM Reads (Bytes / ray)")
    ax1.set_title("DRAM Traffic (vs. Stock MSAH4)")
    ax1.set_ylim(0, 1420)

    ax2.set_xticks(x)
    ax2.set_xticklabels(scene_labels)
    ax2.set_ylabel("Mean Kernel Time (ms, lower is better)")
    ax2.set_title("Kernel Time on Turing sm_75 (vs. Stock MSAH4)")
    ax2.set_ylim(0, 25.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=4, fontsize=9.8)
    fig.suptitle("RTX 2070 Super (sm_75): Track 2 Cuts DRAM ~50%, but Direct Child Order Regresses Time", fontsize=14, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(OUT_DIR / "plot2_track2_dram_and_time_2070s.png", dpi=300)
    plt.close(fig)


def plot3_turing_ablation(
    data_dir: Path | None = None,
    output_path: Path | None = None,
    counter_title: str = "Mechanism: Stall Collapse Signals Decode/Register Bottleneck",
) -> None:
    ab = load_ablation(data_dir if data_dir is not None else RES_2070)
    if output_path is None:
        output_path = OUT_DIR / "plot3_turing_ablation.png"
    arms = ["compact_grouped", "vertex_reuse", "sibling_basic", "sibling_prepared", "sibling_direct"]
    arm_labels = ["Compact\nGrouped", "+ Vertex\nReuse", "+ Sibling\nBasic", "+ Prepared\nDecode\n(Winner)", "+ Direct\nChild Order\n(Culprit)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3))
    x = np.arange(len(arms))

    # Left: Kernel Time (ms) + DRAM annotation
    for scene, color, marker in [("dragon", C_BLUE, "o"), ("sponza", C_TEAL, "s")]:
        ms = [ab[(scene, a)]["ms"] for a in arms]
        dram = [ab[(scene, a)]["dram"] for a in arms]
        ax1.plot(x, ms, f"{marker}-", color=color, lw=2.5, ms=8, label=f"{scene} time (ms)")
        for i, (t, d) in enumerate(zip(ms, dram)):
            dx = -0.14 if (scene == "sponza" and i == 3) else 0.0
            dy = 0.72 if scene == "sponza" else -1.15
            ax1.text(i + dx, t + dy, f"{t:.2f} ms\n({d:.0f} B/r)", ha="center", va="center", fontsize=8.3, color=color, fontweight="bold")

    ax1.axvspan(2.65, 3.35, color="#DCFCE7", alpha=0.65, zorder=0)
    ax1.axvspan(3.65, 4.35, color="#FEE2E2", alpha=0.65, zorder=0)
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=9.5)
    ax1.set_ylabel("Kernel Time (ms, lower is better)")
    ax1.set_title("Incremental Flag Ablation: Time & DRAM/ray")
    ax1.set_ylim(13.2, 22.3)
    ax1.legend(loc="upper left")

    # Right: L2 Hit Rate & Long-Scoreboard Stall %
    ax2_r = ax2.twinx()
    l2_d = [ab[("dragon", a)]["l2"] for a in arms]
    l2_s = [ab[("sponza", a)]["l2"] for a in arms]
    st_d = [ab[("dragon", a)]["stall"] for a in arms]
    st_s = [ab[("sponza", a)]["stall"] for a in arms]

    p1 = ax2.plot(x, l2_d, "o-", color=C_BLUE, lw=2.3, ms=7, label="dragon L2 hit %")
    p2 = ax2.plot(x, l2_s, "s-", color=C_TEAL, lw=2.3, ms=7, label="sponza L2 hit %")
    p3 = ax2_r.plot(x, st_d, "o--", color=C_ORANGE, lw=2.0, ms=6.5, label="dragon stall %")
    p4 = ax2_r.plot(x, st_s, "s--", color=C_RED, lw=2.0, ms=6.5, label="sponza stall %")

    ax2.axvspan(2.65, 3.35, color="#DCFCE7", alpha=0.65, zorder=0)
    ax2.axvspan(3.65, 4.35, color="#FEE2E2", alpha=0.65, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_labels, fontsize=9.5)
    ax2.set_ylabel("L2 Sector Hit Rate (%)", color=C_BLUE)
    ax2_r.set_ylabel("Long-Scoreboard Memory Stall (%)", color=C_ORANGE)
    ax2.set_ylim(81, 96)
    ax2_r.set_ylim(15, 55)
    ax2_r.grid(False)
    ax2.set_title(counter_title)

    lines = p1 + p2 + p3 + p4
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.8)

    fig.suptitle("Turing (sm_75) Flag Ablation: Dropping --sibling-direct-child-order Eliminates the +24% Slowdown", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot4_collapse_vs_representation() -> None:
    if __package__:
        from .track2_medians import load_runs, paired
    else:
        from track2_medians import load_runs, paired

    timing, counters = load_baseline(TRACK1_2070)
    methods, runs = load_runs(TRACK1_2070)
    scenes = ("dragon", "sponza", "sponza_2x2x1", "bistro")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(top=.77, bottom=.11, left=.13, right=.96, wspace=.11)
    styles = [("MSAH4", C_SLATE), ("Lowest-read Mem4", C_AMBER),
              ("Compact + Grouped", C_BLUE), ("Sibling Prepared", C_TEAL)]
    changes = []
    for scene in scenes:
        reads = {t: counters[s, t, "dram__bytes_read.sum"] for s, t in timing if s == scene}
        best = min((t for t in reads if t.startswith("mem4")), key=reads.get)
        stock = methods[scene, "stock_msah4"]
        values = [(100 * (1 - reads[t] / reads["sah4"]),
                   100 * (1 - timing[scene, t]["ms"] / timing[scene, "sah4"]["ms"]))
                  for t in ("msah4", best)]
        values += [(100 * (1 - methods[scene, arm]["dram"] / stock["dram"]),
                    -np.median(paired(runs, scene, arm, "stock_msah4")))
                   for arm in ("compact_grouped", "sibling_prepared")]
        changes.append(values)
    y = np.arange(len(scenes))
    for i, (ax, title) in enumerate(zip(axes, ("DRAM reads saved (%)", "Traversal time saved (%)"))):
        for j, (label, color) in enumerate(styles):
            bars = ax.barh(y + (j - 1.5)*.2, np.array(changes)[:, j, i], .18, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set_yticks(y, [SCENE_LABELS[s] if i == 0 else "" for s in scenes])
        ax.set_ylim(len(y)-.5, -.5)
        ax.axvline(0, color=C_SLATE, lw=.9)
        ax.set_title(title, loc="left", pad=10)
        ax.grid(False, axis="y")
        ax.tick_params(length=0)
        ax.margins(x=.14)
        ax.spines[:].set_visible(False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, .99), bbox_transform=fig.transFigure,
                   ncols=4, frameon=False, fontsize=11)
    fig.savefig(OUT_DIR / "plot4_collapse_vs_representation.png", dpi=220)
    plt.close(fig)


def plot2b_track2_5070(res_5070: Path = RES_5070, out_dir: Path = OUT_DIR, *, rows=None) -> bool:
    if rows is None:
        if not all((res_5070 / f).is_file() for f in METHOD_FILES):
            print("Skipping RTX 5070 chart (missing timing or counter CSV)")
            return False
        rows = load_method(res_5070)
    triangles = {"dragon": "871K", "sponza": "262K", "sponza_2x2x1": "1.05M",
                 "bistro": "2.8M+", "dragon_2x2x2": "6.97M", "sponza_4x4x2": "8.39M"}
    colors = (C_SLATE, C_TEAL, C_BLUE, C_ORANGE, C_PURPLE)
    arms = [(arm, track2.LAYOUTS[arm], color) for arm, color in zip(track2.LAYOUTS, colors, strict=True)]
    scenes = []
    for scene in track2.SCENES:
        missing = [arm for arm, _, _ in arms if (scene, arm) not in rows]
        if not missing:
            scenes.append(scene)
        elif len(missing) < len(arms):
            print(f"Skipping incomplete Track 2 scene {scene} (missing {', '.join(missing)})")
    if not scenes:
        print("note: skipping plot2_track2_dram_and_time_5070.png (no complete Track 2 scenes found)")
        return False

    # Keep the Turing deck's two panels and rotate labels to fit five bars per scene.
    fig, axes = plt.subplots(1, 2, figsize=(max(14, 3 * len(scenes)), 6.5))
    fig.subplots_adjust(left=.055, right=.986, wspace=.12, top=.765, bottom=.17)
    x = np.arange(len(scenes))
    width = .86 / len(arms)
    scene_labels = [f"{track2.SCENES[s]}\n({triangles[s]} tris)" for s in scenes]
    for ax, metric, title in zip(axes, ("dram", "ms"), ("DRAM reads (bytes/ray)", "Mean kernel time (ms)")):
        for i, (arm, name, color) in enumerate(arms):
            values = [rows[s, arm][metric] for s in scenes]
            errors = [rows[s, arm]["std_ms"] for s in scenes] if metric == "ms" else None
            offset = (i - (len(arms) - 1) / 2) * width
            bars = ax.bar(x + offset, values, width=width, color=color, label=name, yerr=errors,
                          error_kw={"ecolor": track2.INK, "elinewidth": 1, "capsize": 2})
            if arm == track2.STOCK:
                labels = [f"{v:.1f}" if metric == "dram" else f"{v:.2f}" for v in values]
            else:
                labels = [f"{track2.change(rows, s, arm, track2.STOCK, metric):+.1f}%" for s in scenes]
            ax.bar_label(bars, labels=labels, padding=4, rotation=90, size=9, weight="bold", color=track2.INK)
        ax.set_title(title, pad=12)
        ax.set_xticks(x, scene_labels, fontsize=10)
        ax.margins(x=.025, y=.26)
        ax.grid(False, axis="x")
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1 - .56 / fig.get_figheight()),
               ncol=len(arms), frameon=False, fontsize=11, columnspacing=1.8, handlelength=1.3)
    fig.suptitle("RTX 5070  ·  Track 2 traversal on Blackwell (sm_120, 48 MiB L2)",
                 fontsize=17, weight="bold", y=1 - .14 / fig.get_figheight())
    fig.text(.5, .22 / fig.get_figheight(),
             "Stock labels show absolute values. Percentages show changes from stock within each scene. "
             "Whiskers show ±1 SD across kernel launches.",
             ha="center", fontsize=10.5, color=C_SLATE)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "plot2_track2_dram_and_time_5070.png", dpi=300)
    plt.close(fig)
    return True


def plot_track2(res_5070: Path, out_dir: Path) -> None:
    """Generate the complete comparison only from verified five-layout workloads."""
    rows = load_5070_method(res_5070)
    portable = track2.published_rows(FINDINGS_2070)
    ablation = track2.published_rows(FINDINGS_2070, ablation=True)
    scenes = [s for s in track2.SCENES if s in (*track2.SHARED, "dragon_2x2x2")
              or any((s, arm) in rows for arm in track2.LAYOUTS)]
    track2.validate(rows, scenes, track2.LAYOUTS, check_5070=True)
    track2.validate(portable, track2.SHARED, (track2.STOCK, track2.COMPACT, track2.DIRECT))
    track2.validate(ablation, track2.PAIRED, (track2.PREP, track2.DIRECT))
    out_dir.mkdir(parents=True, exist_ok=True)
    plot2b_track2_5070(res_5070, out_dir, rows=rows)
    track2.order_chart(ablation, rows, out_dir)
    track2.savings_chart(portable, rows, out_dir)
    track2.report(portable, ablation, rows, scenes, out_dir)


def plot6_matched_pressure_2070s_vs_5070(
    res_2070: Path = RES_2070,
    res_5070: Path = RES_5070,
    out_dir: Path = OUT_DIR,
    *,
    timing_only: bool = False,
) -> bool:
    files = ["method_timing.csv"]
    if not timing_only:
        files.append("method_ncu.csv")
    published = res_2070 == RES_2070 and not any((res_2070 / name).exists() for name in files)
    directories = [res_5070] if published else [res_2070, res_5070]
    for directory in directories:
        for name in files:
            if not (directory / name).is_file():
                print(f"Skipping matched pressure (missing {directory / name})")
                return False

    turing = track2.published_rows(FINDINGS_2070) if published else load_method(res_2070, timing_only=timing_only)
    if not published and any(res_2070.glob("rep*/method_timing.csv")):
        # Report the five-run median times, as Table tab:track2-2070s does.
        if __package__:
            from .track2_medians import load_runs
        else:
            from track2_medians import load_runs
        _, runs = load_runs(res_2070)
        for key, row in turing.items():
            row["ms"] = float(np.median([run[key]["ms"] for run in runs]))
    blackwell = load_5070_method(res_5070, timing_only=timing_only)
    common = ("stock_msah4", "compact_grouped")
    all_arms = common + ("sibling_prepared", "sibling_direct", "mem4_sibling_direct")
    scenes = [
        ("2070S", 4, turing, "dragon", common),
        ("2070S", 4, turing, "sponza_2x2x1", common),
        ("5070", 48, blackwell, "dragon_2x2x2", all_arms),
        ("5070", 48, blackwell, "sponza_4x4x2", all_arms),
        ("5070", 48, blackwell, "dragon_3x3x2", common),
    ]
    if ("bistro", "stock_msah4") in blackwell:
        scenes.append(("5070", 48, blackwell, "bistro", all_arms))

    labels = []
    table = [
        "| GPU | Scene | Stock BVH / L2 | Stock B/ray | Compact B/ray | Stock ms | Compact ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gpu, l2_mib, rows, scene, arms in scenes:
        for arm in arms:
            row = rows.get((scene, arm))
            if not row or row.get("rays", 1_000_000) != 1_000_000:
                print(f"Missing valid 1M-ray result for {gpu} {scene}/{arm}")
                return False
            expected = "RTX 2070 SUPER" if gpu == "2070S" else "RTX 5070"
            if row.get("gpu_name") and not row["gpu_name"].upper().endswith(expected):
                raise ValueError(f"expected {expected} for {scene}/{arm}, found {row['gpu_name']}")
            if row.get("l2_bytes") and int(row["l2_bytes"]) != l2_mib * 1024**2:
                raise ValueError(f"expected {l2_mib} MiB L2 for {gpu} {scene}/{arm}")
            if not np.isfinite(row["ms"]) or row["ms"] <= 0:
                raise ValueError(f"invalid timing for {gpu} {scene}/{arm}")

        stock = rows[scene, "stock_msah4"]
        compact = rows[scene, "compact_grouped"]
        ratio = stock["mib"] / l2_mib
        labels.append(f"{gpu}\n{scene}\n({ratio:.1f}× L2)")
        dram = "— | —" if timing_only else f"{stock['dram']:.1f} | {compact['dram']:.1f}"
        table.append(f"| {gpu} | {scene} | {ratio:.1f}× | {dram} | {stock['ms']:.3f} | {compact['ms']:.3f} |")

    metrics = [("ms", "Mean kernel time (ms)", ".2f")]
    if not timing_only:
        metrics.insert(0, ("dram", "DRAM reads (bytes per ray)", ".0f"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.5 * len(metrics), 5.4), squeeze=False)
    x = np.arange(len(scenes))
    for ax, (key, title, fmt) in zip(axes[0], metrics):
        stock = np.array([rows[scene, "stock_msah4"][key] for _, _, rows, scene, _ in scenes])
        compact = np.array([rows[scene, "compact_grouped"][key] for _, _, rows, scene, _ in scenes])
        base = ax.bar(x - 0.19, stock, 0.38, label="Stock MSAH4", color=C_SLATE)
        tuned = ax.bar(x + 0.19, compact, 0.38, label="Compact + Grouped", color=C_TEAL)
        ax.bar_label(base, labels=[format(v, fmt) for v in stock], padding=3, fontsize=9)
        ax.bar_label(tuned, labels=[f"{v:+.1%}" for v in compact / stock - 1],
                     padding=3, fontsize=9, fontweight="bold")
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, max(stock.max(), compact.max()) * 1.14)

    fig.suptitle("Matched cache pressure on RTX 2070 Super and RTX 5070", fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.93), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    stem = "plot6_matched_pressure_2070s_vs_5070"
    if timing_only:
        stem += "_timing_only"
        table.extend(["", "Timing only. DRAM counters are pending."])
    table.extend(["", "One million closest-hit bounce rays per configuration. Compact uses compact_grouped."])
    if published:
        table.append("RTX 2070 Super values use the rounded portable BVH4 results in docs/rtx2070s_wsl_findings.md.")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    (out_dir / f"{stem}.md").write_text("\n".join(table) + "\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-pressure", action="store_true",
                        help="Generate only the matched-pressure table and figure.")
    parser.add_argument("--timing-only", action="store_true",
                        help="Generate a separate matched-pressure timing preview without Nsight data.")
    parser.add_argument("--track1", action="store_true", help="Rebuild figures 1 and 4 from the archived profiles.")
    parser.add_argument("--track2", action="store_true", help="Generate the three Track 2 charts and analysis.")
    parser.add_argument("--ieee-ablation", action="store_true",
                        help="Rebuild the IEEE report's Turing ablation figure from its archived CSV.")
    args = parser.parse_args()
    if args.ieee_ablation and (args.track1 or args.track2 or args.matched_pressure or args.timing_only):
        parser.error("--ieee-ablation must be used by itself")
    if args.track1 and (args.track2 or args.matched_pressure or args.timing_only):
        parser.error("--track1 must be used by itself")
    if args.track2 and (args.matched_pressure or args.timing_only):
        parser.error("--track2 cannot be combined with matched-pressure options")
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.ieee_ablation:
        output_path = OUT_DIR / "fig4_turing_ablation_ieee.pdf"
        plot3_turing_ablation(
            data_dir=ROOT / "docs" / "data" / "rtx2070s_wsl",
            output_path=output_path,
            counter_title="L2 Hit Rate and Memory Stalls by Layout",
        )
        print(f"Wrote {output_path}")
        return
    if args.track1:
        plot1_l2_regime()
        plot4_collapse_vs_representation()
        return
    if args.matched_pressure or args.timing_only:
        try:
            generated = plot6_matched_pressure_2070s_vs_5070(timing_only=args.timing_only)
        except ValueError as exc:
            parser.error(str(exc))
        if not generated:
            raise SystemExit(1)
        print(f"Wrote matched-pressure figure and table in {OUT_DIR}")
        return
    # A partial local run must never be silently mixed with the archived measurements.
    source = RES_5070 if any((RES_5070 / f).exists() for f in METHOD_FILES) else ARCHIVE_5070
    try:
        plot_track2(source, OUT_DIR)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote three Track 2 figures and track2_analysis.md using {source}")
    if args.track2:
        return

    plot1_l2_regime()
    plot4_collapse_vs_representation()
    if all((RES_2070 / f).is_file() for f in METHOD_FILES):
        plot2_track2_2070s()
    if (RES_2070 / "turing_ablation.csv").is_file():
        plot3_turing_ablation()
    plot6_matched_pressure_2070s_vs_5070(res_5070=source)


if __name__ == "__main__":
    main()
