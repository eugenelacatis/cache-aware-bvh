"""Compare the portable BVH4 run and the separate child-order experiment."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

STOCK, COMPACT = "stock_msah4", "compact_grouped"
PREP, DIRECT, MEM4 = "sibling_prepared", "harsha_sibling_direct", "mem4_sibling_direct"
LAYOUTS = {STOCK: "Stock MSAH4", COMPACT: "Compact + Grouped", PREP: "Sibling Prepared",
           DIRECT: "Sibling Direct", MEM4: "Mem4 Sibling Direct"}
SCENES = {"dragon": "Dragon", "sponza": "Sponza", "sponza_2x2x1": "Sponza 2×2×1",
          "bistro": "Bistro", "dragon_2x2x2": "Dragon 2×2×2", "sponza_4x4x2": "Sponza 4×4×2"}
SHARED = ("dragon", "sponza", "sponza_2x2x1")
PAIRED = ("dragon", "sponza")
TURING = "RTX 2070 Super"
BLACKWELL = "RTX 5070"
INK, SLATE = "#172438", "#4C566A"
BLUE, ORANGE = "#0072B2", "#D55E00"


def published_rows(path: Path, *, ablation=False):
    """Read one named table. Direct has different timings in the two experiments."""
    title = "Turing flag ablation" if ablation else "1M-ray portable BVH4 comparison"
    section = path.read_text(encoding="utf-8").partition("## " + title)[2].split("\n## ", 1)[0]
    table = [[cell.strip(" `") for cell in line.strip("|").split("|")]
             for line in section.splitlines() if line.startswith("|")]
    if not table:
        raise ValueError(f"Missing {title} in {path}")
    rows = {}
    for cells in table[2:]:
        record = dict(zip(table[0], cells, strict=True))
        arm = record["Arm"]
        if ablation and arm == "sibling_direct":
            arm = DIRECT
        key = record["Scene"], arm
        if key in rows:
            raise ValueError(f"Duplicate {title} row for {key}")
        rows[key] = dict(mib=float(record["BVH (MiB)"]), dram=float(record["DRAM (B/ray)"]),
                         ms=float(record["Time (ms)"].split()[0]), l2=float(record["L2 hit (%)"]),
                         stall=float(record["Long-scoreboard stall (%)"]))
    return rows


def validate(rows, scenes, arms, *, check_5070=False):
    for scene in scenes:
        for arm in arms:
            r = rows.get((scene, arm))
            if not r or not all(0 < r[k] < np.inf for k in ("ms", "dram", "mib")):
                raise ValueError(f"Missing or invalid result for {scene}/{arm}")
            if not all(0 <= r[k] <= 100 for k in ("l2", "stall")):
                raise ValueError(f"Invalid counter for {scene}/{arm}")
            if check_5070 and (r["gpu_name"] != "NVIDIA GeForce RTX 5070" or r["l2_bytes"] != "50331648"
                               or r["mismatches"] != "0"
                               or r["rays"] != 1_000_000 or r["warmup"] != "5" or r["iters"] != "20"
                               or not 0 <= r["std_ms"] < np.inf):
                raise ValueError(f"Unexpected RTX 5070 workload for {scene}/{arm}")
        if PREP in arms and rows[scene, PREP]["mib"] != rows[scene, DIRECT]["mib"]:
            raise ValueError(f"Prepared and Direct differ in size for {scene}")
        if check_5070:
            paths = {rows[scene, a]["tree_path"] for a in (COMPACT, PREP, DIRECT)}
            if len(paths) != 1 or not all(paths):
                raise ValueError(f"Expected the same tuned tree for {scene}")


def change(rows, scene, arm, base, metric):
    return 100 * (rows[scene, arm][metric] / rows[scene, base][metric] - 1)


def finish(fig, output, title, subtitle, footnote):
    fig.suptitle(title, fontsize=18, weight="bold", color=INK, y=.965)
    fig.text(.5, .862, subtitle, ha="center", color=SLATE, fontsize=11.5)
    fig.text(.5, .045, footnote, ha="center", color=SLATE, fontsize=10)
    fig.savefig(output, dpi=240)
    plt.close(fig)


def order_chart(ablation, blackwell, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.116, right=.975, top=.72, bottom=.19, wspace=.09)
    y = np.array([0, 2.6])
    for ax, rows, gpu in zip(axes, (ablation, blackwell), ("RTX 2070 Super  ·  Turing", "RTX 5070  ·  Blackwell")):
        for i, (metric, color, label) in enumerate((("dram", BLUE, "DRAM reads per ray"),
                                                   ("ms", ORANGE, "Kernel time"))):
            values = [change(rows, s, DIRECT, PREP, metric) for s in PAIRED]
            bars = ax.barh(y + i, values, height=.74, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:+.1f}%" for v in values], padding=5, weight="bold", color=INK)
        ax.set_title(gpu, pad=13, color=INK)
        ax.axvline(0, color=SLATE, lw=1.2)
        ax.axhline(1.8, color="#CBD5E1", lw=.8)
        ax.grid(False, axis="y")
        ax.set_yticks(y + .5, [SCENES[s] for s in PAIRED], fontsize=12, weight="bold")
        ax.tick_params(axis="y", length=0, pad=12)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines[:].set_visible(False)
        ax.margins(x=.20)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .078),
               ncol=2, frameon=False, fontsize=11)
    finish(fig, out / "plot2_cross_gpu_comparison.png", "What changes with direct child ordering?",
           "Change from Sibling Prepared to Sibling Direct on the same packed tree within each GPU",
           "Negative values mean fewer bytes or less time. Each percentage uses that GPU’s Prepared result.")


def savings_chart(portable, blackwell, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.083, right=.978, top=.74, bottom=.265, wspace=.09)
    for ax, scene in zip(axes, SHARED):
        ax.set_title(SCENES[scene], color=INK, pad=12)
        ax.axhline(0, color=SLATE, lw=1.2)
        ax.spines[:].set_visible(False)
        for rows, color, gpu in ((portable, ORANGE, TURING), (blackwell, BLUE, BLACKWELL)):
            x, y = [[-change(rows, scene, arm, STOCK, metric) for arm in (COMPACT, DIRECT)]
                    for metric in ("dram", "ms")]
            ax.plot(x, y, color=color, lw=1.6, alpha=.72)
            for i, (marker, layout) in enumerate((("o", "Compact + Grouped"), ("D", "Sibling Direct"))):
                ax.scatter(x[i], y[i], color=color, marker=marker, s=115, edgecolor="white",
                           linewidth=1.3, label=f"{gpu}   /   {layout}", zorder=3)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.margins(x=.18, y=.13)
    axes[0].set_ylabel("Kernel time saved", labelpad=8)
    axes[1].set_xlabel("DRAM bytes saved per ray", labelpad=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .081),
               ncol=4, frameon=False, fontsize=10, columnspacing=1.4, handletextpad=.3)
    finish(fig, out / "plot2_memory_vs_runtime.png", "Do fewer DRAM reads translate into faster traversal?",
           "Savings relative to Stock MSAH4 on each GPU and scene. Points below zero took longer than stock.",
           "Lines connect two layouts of the same tuned MSAH4 tree. Moving right saves traffic. Moving up saves time.")


def report(portable, ablation, blackwell, scenes, out):
    def effect(rows, scene):
        v = change(rows, scene, DIRECT, PREP, "ms")
        if v == 0:
            return f"the same time on {SCENES[scene]}"
        return f"{abs(v):.1f}% {'less' if v < 0 else 'more'} time on {SCENES[scene]}"

    lines = [
        "# Track 2 · Sibling traversal on Turing and Blackwell", "",
        "With direct child ordering enabled, the **RTX 2070 Super** took "
        f"{effect(ablation, 'dragon')} and {effect(ablation, 'sponza')}. The **RTX 5070** took "
        f"{effect(blackwell, 'dragon')} and {effect(blackwell, 'sponza')}. "
        "Both comparisons start from Sibling Prepared.", "",
        "## What changes when the traversal order changes?", "",
        "Sibling Prepared packs shared vertices and prepares the decoder. Sibling Direct adds "
        "`--sibling-direct-child-order` on the same tuned MSAH4 tree. The packed size stays fixed.", "",
        "![Direct relative to Prepared on Dragon and Sponza](plot2_cross_gpu_comparison.png)", "",
        "Each pair reads **Prepared → Direct**. Negative changes mean less traffic or time. "
        "L2 hit is the sector hit rate. Stall is the long-scoreboard stall percentage per active warp.", "",
        "| GPU | Scene | DRAM B/ray | Kernel ms | L2 hit | Stall |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for gpu, rows in ((TURING, ablation), (BLACKWELL, blackwell)):
        for s in PAIRED:
            p, d = rows[s, PREP], rows[s, DIRECT]
            lines.append(f"| {gpu} | {SCENES[s]} | {p['dram']:.1f} → {d['dram']:.1f} "
                         f"({change(rows, s, DIRECT, PREP, 'dram'):+.1f}%) | "
                         f"{p['ms']:.3f} → {d['ms']:.3f} ({change(rows, s, DIRECT, PREP, 'ms'):+.1f}%) | "
                         f"{p['l2']:.1f}% → {d['l2']:.1f}% | {p['stall']:.1f}% → {d['stall']:.1f}% |")
    if all(rows[s, DIRECT][k] < rows[s, PREP][k] for rows in (ablation, blackwell)
           for s in PAIRED for k in ("dram", "l2", "stall")):
        lines += ["", "Direct reduced DRAM reads and long-scoreboard stalls in all four pairs, even as L2 hit "
                  "rates fell. The stall percentage alone cannot explain the timing difference. These runs "
                  "also differ in hardware and software environment, so they cannot isolate the role of cache size."]

    lines += [
        "", "## When do memory savings translate into time savings?", "",
        "The baseline here is **Stock MSAH4** for the same GPU and scene. Positive savings mean "
        "less traffic or time. Each line links Compact + Grouped and Sibling Direct. Both use the "
        "same tuned tree, but they differ in packing, decoding and child ordering.", "",
        "![DRAM and kernel time savings against stock for three shared scenes](plot2_memory_vs_runtime.png)", "",
        "| GPU | Scene | Compact DRAM saved | Compact time saved | Direct DRAM saved | Direct time saved |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for gpu, rows in ((TURING, portable), (BLACKWELL, blackwell)):
        for s in SHARED:
            cells = [f"{-change(rows, s, arm, STOCK, k):+.1f}%" for arm in (COMPACT, DIRECT) for k in ("dram", "ms")]
            lines.append(f"| {gpu} | {SCENES[s]} | " + " | ".join(cells) + " |")
    if all(portable[s, DIRECT]["ms"] > portable[s, STOCK]["ms"] > portable[s, COMPACT]["ms"]
           and blackwell[s, DIRECT]["ms"] < blackwell[s, COMPACT]["ms"] < blackwell[s, STOCK]["ms"]
           for s in SHARED):
        lines += ["", "For these three workloads, Compact + Grouped beat stock on both GPUs. "
                  "Sibling Direct beat Compact + Grouped on the RTX 5070 and took longer than stock on "
                  "the RTX 2070 Super. Choose the layout by measured kernel time on the target GPU."]

    wins = sum(blackwell[s, DIRECT]["ms"] < blackwell[s, PREP]["ms"] for s in scenes)
    lines += [
        "", "## Five layouts on the RTX 5070", "",
        f"Sibling Direct finished ahead of Prepared on **{wins} of {len(scenes)} scenes**. "
        "Mem4 Sibling Direct changes the tree collapse rule as well, so it cannot isolate the cost of child ordering. "
        "Dragon 3×3×2 exceeds the sibling offset limit and has only Stock and Compact results.", "",
        "![Five layouts by DRAM reads and time on Blackwell](plot2_track2_dram_and_time_5070.png)", "",
        "The chart labels changes from stock. Whiskers and ± values show one standard deviation "
        "across the 20 timed launches. They describe variation within one run.", "",
        "| Scene | Layout | BVH MiB | DRAM B/ray | Mean ± SD (ms) | L2 hit | Stall |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in scenes:
        for arm, name in LAYOUTS.items():
            r = blackwell[s, arm]
            lines.append(f"| {SCENES[s]} | {name} | {r['mib']:.1f} | {r['dram']:.1f} | "
                         f"{r['ms']:.3f} ± {r['std_ms']:.3f} | {r['l2']:.2f}% | {r['stall']:.2f}% |")
    lines += [
        "", "### Repeatability", "",
        "In [three separate timing passes](sibling_packing_5070.md#three-additional-timing-passes), "
        "Direct saved a median 8.8% versus Prepared on Dragon 2×2×2 (8.5–10.9%) and 12.6% on "
        "Sponza 4×4×2 (11.4–13.6%). The runs used a fixed layout order. These ranges exclude "
        "the profiled run and cover only the two heavy scenes.", "",
        "## Sources and reproduction", "",
        "- The [RTX 2070 Super results](../rtx2070s_wsl_findings.md) include two experiments. "
        "The flag ablation supplies the Prepared and Direct pairs. The portable BVH4 comparison supplies "
        "the stock-relative points. It lacks Prepared, so its stock timings are never paired with ablation timings.",
        "- The RTX 5070 analysis uses the [timing](../data/rtx5070/harsha_method_timing.csv) and "
        "[Nsight Compute](../data/rtx5070/harsha_method_ncu.csv) CSVs from the five-layout run. "
        "Direct means `harsha_sibling_direct` unless labeled Mem4.",
        "- Each timing averages 20 launches after five warmups on one million closest-hit bounce rays. "
        "The [runner](../../scripts/run_2070s_method.sh) checks 32,768 separate rays against the CPU. "
        "Nsight measures a separate launch. DRAM bytes per ray divide `dram__bytes_read.sum` by ray count.",
        "- Run `python3 tools/plot_deck.py --track2` from the repository root. The command prefers "
        "the method CSVs in `results/rtx5070/` when present and otherwise uses the archived pair. "
        "Percentages use the available precision before rounding, including rounded Turing measurements.", "",
    ]
    (out / "track2_analysis.md").write_text("\n".join(lines), encoding="utf-8")
