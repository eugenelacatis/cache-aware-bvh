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
else:
    import track2


ROOT = Path(__file__).resolve().parent.parent
RES_2070 = ROOT / "results" / "rtx2070s_wsl"
RES_5070 = ROOT / "results" / "rtx5070"
OUT_DIR = ROOT / "docs" / "plots"
ARCHIVE_5070 = ROOT / "docs" / "data" / "rtx5070"
FINDINGS_2070 = ROOT / "docs" / "rtx2070s_wsl_findings.md"
METHOD_FILES = ("harsha_method_timing.csv", "harsha_method_ncu.csv")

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


def norm_tag(tag: str) -> str:
    if tag.startswith("mem4_"):
        _, src, tau = tag.split("_", 2)
        src = "meas" if src.startswith("meas") else src
        return f"mem4_{src}_{float(tau):g}"
    return tag


def load_baseline(gpu_dir: Path):
    timing = {}
    with (gpu_dir / "gpu_timing.csv").open() as f:
        for r in csv.DictReader(f):
            if r["ray_kind"] == "bounce" and r["mode"] == "closest":
                kind = r["kind"]
                if kind in ("sah2", "sah4", "msah4"):
                    tag = kind
                else:
                    src = "meas" if r["p_source"].startswith("meas") else r["p_source"]
                    tag = f"mem4_{src}_{float(r['tau']):g}"
                timing[(r["scene"], tag)] = {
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
        with (gpu_dir / "harsha_method_ncu.csv").open() as f:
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
    with (gpu_dir / "harsha_method_timing.csv").open() as f:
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


def plot1_l2_regime() -> None:
    t2070, n2070 = load_baseline(RES_2070)
    t5070, n5070 = load_baseline(RES_5070)

    scenes = ["t8_small", "t8_large", "sponza", "dragon", "sponza_2x2x1", "sponza_large", "dragon_2x2x2"]
    labels = ["t8_small\n(0.4 MiB)", "t8_large\n(6.6 MiB)", "sponza\n(17 MiB)", "dragon\n(58 MiB)",
              "sponza_2x2\n(68 MiB)", "sponza_lg\n(306 MiB)", "dragon_2x2x2\n(467 MiB)"]

    mibs = [t2070[(s, "msah4")]["mib"] for s in scenes]
    d2070 = [n2070[(s, "msah4", "dram__bytes_read.sum")] / t2070[(s, "msah4")]["rays"] for s in scenes]
    d5070 = [n5070[(s, "msah4", "dram__bytes_read.sum")] / t5070[(s, "msah4")]["rays"] for s in scenes]
    l2_2070 = [n2070[(s, "msah4", "lts__t_sector_hit_rate.pct")] for s in scenes]
    l2_5070 = [n5070[(s, "msah4", "lts__t_sector_hit_rate.pct")] for s in scenes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(scenes))
    w = 0.38

    b1 = ax1.bar(x - w / 2, d2070, w, label="RTX 2070 Super (4 MiB L2)", color=C_ORANGE)
    b2 = ax1.bar(x + w / 2, d5070, w, label="RTX 5070 (48 MiB L2)", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("DRAM Reads (Bytes / ray)")
    ax1.set_title("DRAM Traffic Across 7 Scenes (MSAH4, 1M Bounce Rays)")
    ax1.set_ylim(0, 2350)
    ax1.legend(loc="upper left")

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 30, f"{h:.0f}", ha="center", va="bottom", fontsize=8.5, color="#7C2D12", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 30, f"{h:.0f}", ha="center", va="bottom", fontsize=8.5, color="#0C4A6E")

    # Callout on sponza 14.8x
    ax1.annotate(
        "14.8x more DRAM/ray\n(17 MiB spills 4 MiB L2,\nfits 48 MiB L2)",
        xy=(2 - w / 2, d2070[2] + 110),
        xytext=(0.42, 1540),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.9),
    )

    ax2.plot(mibs, l2_2070, "o-", color=C_ORANGE, lw=2.3, ms=7, label="RTX 2070 Super (4 MiB L2)")
    ax2.plot(mibs, l2_5070, "s-", color=C_BLUE, lw=2.3, ms=7, label="RTX 5070 (48 MiB L2)")
    ax2.axvline(4.0, color=C_ORANGE, ls=":", lw=1.6, alpha=0.85)
    ax2.axvline(48.0, color=C_BLUE, ls=":", lw=1.6, alpha=0.85)
    ax2.text(4.4, 99.1, "2070S L2 (4 MiB)", color=C_ORANGE, fontsize=9, fontweight="bold", va="center")
    ax2.text(53.0, 99.1, "5070 L2 (48 MiB)", color=C_BLUE, fontsize=9, fontweight="bold", va="center")

    ax2.set_xscale("log")
    ax2.set_xlabel("BVH Footprint (MiB, log scale)")
    ax2.set_ylabel("L2 Sector Hit Rate (%)")
    ax2.set_title("L2 Hit Rate Drop vs. BVH Footprint")
    ax2.set_ylim(84, 100.8)
    ax2.legend(loc="lower left")

    fig.suptitle("Cross-GPU Cache Regime: 4 MiB L2 (Turing) vs. 48 MiB L2 (Blackwell)", fontsize=14.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "plot1_l2_regime_2070s_vs_5070.png", dpi=300)
    plt.close(fig)


def plot2_track2_2070s() -> None:
    rows = load_method(RES_2070)
    scenes = ["dragon", "sponza", "sponza_2x2x1"]
    scene_labels = ["dragon\n(871K tris)", "sponza\n(262K tris)", "sponza_2x2x1\n(1.05M tris)"]
    arms = [
        ("stock_msah4", "Stock MSAH4", C_SLATE),
        ("compact_grouped", "Compact + Grouped", C_TEAL),
        ("harsha_sibling_direct", "Harsha Sibling Direct", C_ORANGE),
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


def plot3_turing_ablation() -> None:
    ab = load_ablation(RES_2070)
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
    ax2.set_title("Mechanism: Stall Collapse Signals Decode/Register Bottleneck")

    lines = p1 + p2 + p3 + p4
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.8)

    fig.suptitle("Turing (sm_75) Flag Ablation: Dropping --sibling-direct-child-order Eliminates the +24% Slowdown", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "plot3_turing_ablation.png", dpi=300)
    plt.close(fig)


def plot4_collapse_vs_representation() -> None:
    t2070, n2070 = load_baseline(RES_2070)
    meth = load_method(RES_2070)
    ab = load_ablation(RES_2070)

    # Compare vs SAH4 baseline on dragon and sponza
    scenes = ["dragon", "sponza"]
    stages = [
        ("MSAH4\n(Collapse)", C_SLATE),
        ("Best Mem4\n(Collapse)", C_AMBER),
        ("Compact +\nGrouped", C_BLUE),
        ("Sibling\nPrepared", C_TEAL),
    ]

    dram_red = {s: [] for s in scenes}
    time_red = {s: [] for s in scenes}
    best_mem = {"dragon": "mem4_sa_0.03", "sponza": "mem4_sa_0.1"}

    for s in scenes:
        sah4_d = n2070[(s, "sah4", "dram__bytes_read.sum")] / t2070[(s, "sah4")]["rays"]
        sah4_t = t2070[(s, "sah4")]["ms"]
        msah4_d = n2070[(s, "msah4", "dram__bytes_read.sum")] / t2070[(s, "msah4")]["rays"]
        msah4_t = t2070[(s, "msah4")]["ms"]
        mem_d = n2070[(s, best_mem[s], "dram__bytes_read.sum")] / t2070[(s, best_mem[s])]["rays"]
        mem_t = t2070[(s, best_mem[s])]["ms"]

        # Track 2 vs stock_msah4 combined with msah4 vs sah4 (or direct vs stock_msah4)
        stock_d = meth[(s, "stock_msah4")]["dram"]
        stock_t = meth[(s, "stock_msah4")]["ms"]
        cmp_d = meth[(s, "compact_grouped")]["dram"]
        cmp_t = meth[(s, "compact_grouped")]["ms"]
        # Prefer Sibling Prepared from the same run as stock; older runs only have it in the ablation.
        sib = meth.get((s, "sibling_prepared")) or ab[(s, "sibling_prepared")]
        sib_d = sib["dram"]
        sib_t = sib["ms"]

        dram_red[s] = [
            (1.0 - msah4_d / sah4_d) * 100.0,
            (1.0 - mem_d / sah4_d) * 100.0,
            (1.0 - cmp_d / stock_d) * 100.0,
            (1.0 - sib_d / stock_d) * 100.0,
        ]
        time_red[s] = [
            (1.0 - msah4_t / sah4_t) * 100.0,
            (1.0 - mem_t / sah4_t) * 100.0,
            (1.0 - cmp_t / stock_t) * 100.0,
            (1.0 - sib_t / stock_t) * 100.0,
        ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    x = np.arange(len(stages))
    w = 0.38

    b1 = ax1.bar(x - w / 2, dram_red["dragon"], w, label="dragon (871K tris)", color=C_BLUE)
    b2 = ax1.bar(x + w / 2, dram_red["sponza"], w, label="sponza (262K tris)", color=C_TEAL)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"-{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([st[0] for st in stages])
    ax1.set_ylabel("DRAM Traffic Reduction (%, higher is better)")
    ax1.set_title("DRAM Savings: Collapse Only vs. Representation")
    ax1.set_ylim(0, 56)
    ax1.legend(loc="upper left")

    b3 = ax2.bar(x - w / 2, time_red["dragon"], w, label="dragon (871K tris)", color=C_BLUE)
    b4 = ax2.bar(x + w / 2, time_red["sponza"], w, label="sponza (262K tris)", color=C_TEAL)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"-{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([st[0] for st in stages])
    ax2.set_ylabel("Kernel Time Reduction (%, higher is better)")
    ax2.set_title("Speedup: Collapse Only vs. Representation")
    ax2.set_ylim(0, 20)
    ax2.legend(loc="upper left")

    fig.suptitle("RTX 2070 Super Takeaway: Compact Nodes & Shared Vertices Deliver 20x Larger DRAM Cuts Than Collapse Alone", fontsize=13.2, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "plot4_collapse_vs_representation.png", dpi=300)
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
    rows = load_method(res_5070)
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
    files = ["harsha_method_timing.csv"]
    if not timing_only:
        files.append("harsha_method_ncu.csv")
    published = res_2070 == RES_2070 and not any((res_2070 / name).exists() for name in files)
    directories = [res_5070] if published else [res_2070, res_5070]
    for directory in directories:
        for name in files:
            if not (directory / name).is_file():
                print(f"Skipping matched pressure (missing {directory / name})")
                return False

    turing = track2.published_rows(FINDINGS_2070) if published else load_method(res_2070, timing_only=timing_only)
    blackwell = load_method(res_5070, timing_only=timing_only)
    common = ("stock_msah4", "compact_grouped")
    all_arms = common + ("sibling_prepared", "harsha_sibling_direct", "mem4_sibling_direct")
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
    parser.add_argument("--track2", action="store_true", help="Generate the three Track 2 charts and analysis.")
    args = parser.parse_args()
    if args.track2 and (args.matched_pressure or args.timing_only):
        parser.error("--track2 cannot be combined with matched-pressure options")
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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

    # The original deck requires local Turing CSVs. Keep its published PNGs
    # intact when only the portable results and the 5070 profiles are available.
    baseline = ("gpu_timing.csv", "ncu_metrics.csv")
    if all((folder / f).is_file() for folder in (RES_2070, RES_5070) for f in baseline):
        plot1_l2_regime()
    if all((RES_2070 / f).is_file() for f in METHOD_FILES):
        plot2_track2_2070s()
    if (RES_2070 / "turing_ablation.csv").is_file():
        plot3_turing_ablation()
        if all((RES_2070 / f).is_file() for f in (*baseline, *METHOD_FILES)):
            plot4_collapse_vs_representation()
    plot6_matched_pressure_2070s_vs_5070(res_5070=source)


if __name__ == "__main__":
    main()
