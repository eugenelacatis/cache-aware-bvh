#!/usr/bin/env python3
"""Report the RTX 5070 size sweep and five paired heavy passes."""

import argparse
import math
from statistics import median

import plot_deck as deck
import matplotlib.pyplot as plt


STOCK, COMPACT = "stock_msah4", "compact_grouped"
GROUPS = {
    "Dragon": ("dragon", "dragon_2x1x1", "dragon_2x2x1", "dragon_3x2x1",
               "dragon_2x2x2", "dragon_3x2x2", "dragon_3x3x2"),
    "Sponza": ("sponza", "sponza_2x1x1", "sponza_3x1x1", "sponza_2x2x1", "sponza_4x4x2"),
}
SCENES = GROUPS["Dragon"] + GROUPS["Sponza"]
HEAVY = ("dragon_2x2x2", "sponza_4x4x2", "dragon_3x3x2")
L2_MIB = 48


def label(scene):
    return scene.capitalize().replace("_", " ").replace("x", "×")


def load_passes(folder, timing_only):
    if not (folder / "complete").is_file():
        raise ValueError(f"No complete study in {folder}. Run scripts/run_5070_study.sh first.")
    passes = []
    for number in range(1, 6):
        rows = deck.load_method(folder / f"pass-{number}", timing_only=timing_only)
        scenes = SCENES if number == 1 else HEAVY
        arms = [STOCK, COMPACT] if number % 2 else [COMPACT, STOCK]
        if set(rows) != {(s, a) for s in scenes for a in arms}:
            raise ValueError(f"Missing or unexpected pairs in pass {number}")
        for scene in scenes:
            if [a for s, a in rows if s == scene] != arms:
                raise ValueError(f"Incorrect run order for {scene} in pass {number}")
        for key, r in rows.items():
            if (r["gpu_name"] != "NVIDIA GeForce RTX 5070" or r["l2_bytes"] != str(L2_MIB * 2**20)
                    or r["rays"] != 1_000_000 or r["warmup"] != "5" or r["iters"] != "20"
                    or not all(0 < r[k] < math.inf for k in ("ms", "mib", "boxes", "tris"))):
                raise ValueError(f"Invalid workload for {key} in pass {number}")
            if not timing_only and not 0 <= r["l2"] <= 100:
                raise ValueError(f"Invalid L2 hit rate for {key} in pass {number}")
            if passes and any(r[k] != passes[0][key][k] for k in ("mib", "boxes", "tris")):
                raise ValueError(f"Workload changed for {key} in pass {number}")
        passes.append(rows)
    return passes


def samples(passes, scene, metric, arm=None):
    """Compare each pair before computing its median or range."""
    result = []
    for rows in passes:
        if (scene, STOCK) not in rows:
            continue
        if arm:
            result.append(rows[scene, arm][metric])
        else:
            result.append(100 * (1 - rows[scene, COMPACT][metric] / rows[scene, STOCK][metric]))
    return result


def spread(values, digits):
    return (f"{median(values):.{digits}f} "
            f"[{min(values):.{digits}f}, {max(values):.{digits}f}]")


def plot(passes, profiles, output):
    deck.setup_style()
    metrics = [("ms", "Kernel time (ms)")]
    if profiles:
        metrics += [("dram", "DRAM reads (B/ray)"), ("l2", "L2 sector hit rate (%)")]
    fig, axes = plt.subplots(len(metrics), 2, figsize=(13, 3.25 + 2.1 * len(metrics)),
                             sharex="col", sharey="row", squeeze=False)
    fig.subplots_adjust(top=1 - 1.48 / fig.get_figheight(), bottom=.95 / fig.get_figheight(),
                        left=.08, right=.98, hspace=.17, wspace=.07)
    fig.suptitle("RTX 5070 traversal as the BVH grows", weight="bold", fontsize=19, y=.98)
    for col, (title, scenes) in enumerate(GROUPS.items()):
        axes[0, col].set_title(title, pad=10)
        x = [passes[0][s, STOCK]["mib"] / L2_MIB for s in scenes]
        for i, (metric, ylabel) in enumerate(metrics):
            ax = axes[i, col]
            if col == 0:
                ax.set_ylabel(ylabel)
            ax.set_xscale("log")
            ax.set_xlim(min(x) * .87, max(x) * 1.15)
            ax.set_xticks(x, [f"{v:.2f}" if v < 2 else f"{v:.1f}" for v in x])
            ax.minorticks_off()
            if min(x) < 1:
                ax.axvspan(min(x) * .87, 1, color="#EDF2F7", zorder=-1)
                ax.axvline(1, lw=1, ls="--", color=deck.C_SLATE)
            for arm, color, marker, name in [(STOCK, deck.C_BLUE, "o", "Stock MSAH4"),
                                              (COMPACT, deck.C_ORANGE, "s", "Compact + Grouped")]:
                data = passes if metric == "ms" else profiles
                vals = [samples(data, s, metric, arm) for s in scenes]
                y = [median(v) if v else math.nan for v in vals]
                # Leave a gap between 4 and 32 copies of Sponza.
                end = -1 if title == "Sponza" else None
                ax.plot(x[:end], y[:end], color=color, lw=1.9)
                ax.scatter(x, y, color=color, s=46 if arm == STOCK else 28,
                           marker=marker, label=name, zorder=3)
                for pos, mid, values in zip(x, y, vals):
                    if len(values) > 1:
                        ax.errorbar(pos, mid, yerr=[[mid - min(values)], [max(values) - mid]],
                                    color=deck.C_SLATE, capsize=5, lw=1.4)
            if metric == "dram":
                ax.set_ylim(bottom=0)
            elif metric == "l2":
                ax.set_ylim(top=100)
        axes[-1, col].set_xlabel("Stock BVH size / 48 MiB L2  (log scale)", labelpad=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center",
               bbox_to_anchor=(.5, 1 - .41 / fig.get_figheight()), frameon=False)
    note = "Shading marks a stock BVH smaller than L2. Whiskers span five heavy passes."
    if len(profiles) == 1:
        note += " Only the original six scenes have counters."
    fig.text(.5, .02, note, ha="center", color=deck.C_SLATE, fontsize=10)
    fig.savefig(output.with_suffix(".png"), dpi=175)
    plt.close(fig)


def original_profiles(first):
    """Attach historical counters only for matching scenes and traversal work."""
    rows = deck.load_method(deck.RES_5070)
    matched = {}
    for s in ("dragon", "sponza", "sponza_2x2x1", *HEAVY):
        for a in (STOCK, COMPACT):
            reference, current = rows.get((s, a)), first[s, a]
            if (not reference or not 0 <= reference["l2"] <= 100 or any(reference[k] != current[k] for k in
                    ("gpu_name", "l2_bytes", "rays", "mib", "boxes", "tris"))):
                raise ValueError(f"Original profile does not match {s}/{a}")
            matched[s, a] = reference
    return [matched]


def pair(data, scene, metric, digits, divisor=1):
    if not data or (scene, STOCK) not in data[0]:
        return "—"
    return " / ".join(f"{median(samples(data, scene, metric, a)) / divisor:.{digits}f}"
                      for a in (STOCK, COMPACT))


def report(passes, profiles, output):
    gains = {s: median(samples(passes, s, "ms")) for s in SCENES}
    wins = sum(v > 0 for v in gains.values())
    pressure = {s: passes[0][s, STOCK]["mib"] / L2_MIB for s in SCENES}
    lines = [
        "# RTX 5070 traversal across BVH sizes", "",
        f"Compact + Grouped was faster than Stock MSAH4 at **{wins} of {len(SCENES)}** scene sizes.",
        "",
    ]
    if wins == len(SCENES):
        lines += [
            f"Compact saved {gains['sponza']:.1f}% on Sponza "
            f"at {pressure['sponza']:.2f}× L2. Savings on Dragon went from {gains['dragon']:.1f}% "
            f"for one copy to {gains['dragon_3x3x2']:.1f}% for 18 copies.", "",
        ]
    lines += [
        f"The Sponza samples near L2 capacity saved {gains['sponza_2x1x1']:.1f}% at "
        f"{pressure['sponza_2x1x1']:.2f}×, {gains['sponza_3x1x1']:.1f}% at "
        f"{pressure['sponza_3x1x1']:.2f}× and {gains['sponza_2x2x1']:.1f}% at "
        f"{pressure['sponza_2x2x1']:.2f}×. The stock BVH for one Dragon already exceeds L2 capacity. Tiling changes traversal "
        "work and ray paths, so a change near 1× alone cannot establish a cache threshold.", "",
    ]
    if len(profiles) < len(passes):
        lines += ["**Counter coverage.** " + (
            "Six profiles from the earlier RTX 5070 run supply the DRAM and L2 measurements. "
            "The other six sizes have timing data only. Dashes indicate missing measurements."
            if profiles else "This run measured timing only."), ""]
    lines += [
        f"![Kernel time and available counters versus stock BVH size]({output.name}.png)", "",
        "## Size sweep", "",
        "Each pair shows Stock / Compact. The x-axis uses stock size for both layouts so each pair "
        "represents the same scene. Heavy points use five-pass medians for repeated metrics. "
        "Other points use one pass. Positive savings mean less time for Compact.", "",
        "| Scene | BVH / L2 | Kernel ms | Time saved | DRAM B/ray | L2 hit % | Boxes/ray | Triangles/ray |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SCENES:
        lines.append(f"| {label(s)} | {pair(passes, s, 'mib', 2, L2_MIB)} | {pair(passes, s, 'ms', 3)} "
                     f"| {gains[s]:.1f}% | {pair(profiles, s, 'dram', 1)} | {pair(profiles, s, 'l2', 2)} "
                     f"| {pair(passes, s, 'boxes', 2)} | {pair(passes, s, 'tris', 2)} |")
    lines += [
        "", "## Repeatability", "",
        "Each cell gives the median [minimum, maximum] across five passes. Savings are calculated "
        "inside each pass as 100 × (1 − compact / stock) before taking the median. "
        "Each pass launches separate processes using the same cached trees and rays. "
        "Stock runs first on passes 1, 3 and 5. Compact runs first on passes 2 and 4.", "",
        "| Scene | Metric | Stock | Compact | Paired savings (%) | Compact wins |",
        "|---|---|---:|---:|---:|---:|",
    ]
    metrics = [("ms", "Kernel ms", 3)]
    if len(profiles) == len(passes):
        metrics.append(("dram", "DRAM B/ray", 1))
    for s in HEAVY:
        for k, name, digits in metrics:
            base, compact = (spread(samples(passes, s, k, a), digits) for a in (STOCK, COMPACT))
            changes = samples(passes, s, k)
            lines.append(f"| {label(s)} | {name} | {base} | {compact} | {spread(changes, 1)} "
                         f"| {sum(x > 0 for x in changes)}/5 |")
    lines += [
        "", "## Measurement details", "",
        "- The 5070 has 48 MiB of L2. BVH size measures the GPU layout. The active working set "
        "also depends on which nodes and triangles the rays visit.",
        "- Each layout gets a separate 32,768-ray CPU check (seed 104790). Kernel time averages "
        "20 launches after five warmups on one million closest-hit bounce rays (seed 104789). "
        "The generator samples surface hits and fills the remaining rays from triangle surfaces. "
        "Both layouts read the same ray file for a given scene.",
        "- Compact + Grouped combines tuned build costs, breadth-first reordering, compact nodes, "
        "grouped triangles and a lazy stack. The comparison measures their combined effect.",
        "- Nsight Compute measures DRAM reads and sector hit rate in a separate launch after one "
        "warmup with base clocks and no cache flush. The time column comes from unprofiled launches.",
        "- The [five-layout comparison](sibling_packing_5070.md) examines sibling packing separately. "
        "The default [study runner](../../scripts/run_5070_study.sh) repeats Stock and Compact.", "",
    ]
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-only", action="store_true", help="Use the five unprofiled timing passes")
    parser.add_argument("--original-counters", action="store_true",
                        help="Overlay six profiles from the earlier RTX 5070 run on a timing-only sweep")
    args = parser.parse_args()
    if args.original_counters and not args.timing_only:
        parser.error("--original-counters requires --timing-only")
    mode = "timing" if args.timing_only else "profiled"
    passes = load_passes(deck.ROOT / "results/rtx5070-study" / mode, args.timing_only)
    profiles = [] if args.timing_only else passes
    if args.original_counters:
        profiles = original_profiles(passes[0])
    output = deck.OUT_DIR / ("study_5070_timing" if args.timing_only else "study_5070")
    output.parent.mkdir(parents=True, exist_ok=True)
    plot(passes, profiles, output)
    report(passes, profiles, output)
    print(output.with_suffix(".md"))


if __name__ == "__main__":
    main()
