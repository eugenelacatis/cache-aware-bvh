#!/usr/bin/env python3
"""Compare the five RTX 5070 method stages on the two heavy, sibling-capable scenes."""

import math
from statistics import median

import plot_deck as deck
import matplotlib.pyplot as plt
from cabvh import TREE_HEADER


SCENES = {"dragon_2x2x2": "Dragon 2×2×2", "sponza_4x4x2": "Sponza 4×4×2"}
BASE, PREP, DIRECT = "compact_grouped", "sibling_prepared", "harsha_sibling_direct"
STAGES = {
    "stock_msah4": ("Stock MSAH4", deck.C_SLATE),
    BASE: ("Compact + Grouped", deck.C_BLUE),
    PREP: ("Sibling Prepared", deck.C_ORANGE),
    DIRECT: ("Sibling Direct", deck.C_TEAL),
    "mem4_sibling_direct": ("Mem4 Sibling Direct", deck.C_PURPLE),
}
OUTPUT = deck.OUT_DIR / "sibling_packing_5070"
REPEATS = deck.ROOT / "results/rtx5070-study/siblings"


def load_rows(folder=deck.RES_5070, *, timing_only=False):
    rows = deck.load_method(folder, timing_only=timing_only)
    fields = ("ms", "std_ms") if timing_only else ("ms", "std_ms", "l2", "stall")
    for scene in SCENES:
        for arm in STAGES:
            row = rows.get((scene, arm))
            if not row or not all(math.isfinite(row[k]) for k in fields):
                raise ValueError(f"Missing or incomplete timing or counters for {scene}/{arm}")
            if (row["gpu_name"] != "NVIDIA GeForce RTX 5070" or row["rays"] != 1_000_000
                    or row["warmup"] != "5" or row["iters"] != "20" or row["ms"] <= 0 or row["std_ms"] < 0):
                raise ValueError(f"Unexpected RTX 5070 benchmark parameters for {scene}/{arm}")
        paths = {rows[scene, arm]["tree_path"] for arm in (BASE, PREP, DIRECT)}
        if len(paths) != 1 or not all(paths):
            raise ValueError(f"Expected a shared tuned MSAH4 tree for {scene}")
        if rows[scene, PREP]["mib"] != rows[scene, DIRECT]["mib"]:
            raise ValueError(f"Sibling Prepared and Direct differ in size for {scene}")
    return rows


def identical_payload(rows, scene):
    """The two collapse rules can produce the same BVH despite distinct header metadata."""
    paths = [deck.ROOT / rows[scene, a]["tree_path"] for a in (DIRECT, "mem4_sibling_direct")]
    if not all(p.is_file() and p.stat().st_size > TREE_HEADER.itemsize for p in paths):
        return False
    with paths[0].open("rb") as a, paths[1].open("rb") as b:
        a.seek(TREE_HEADER.itemsize)
        b.seek(TREE_HEADER.itemsize)
        while True:
            chunk = a.read(1024 * 1024)
            if chunk != b.read(1024 * 1024):
                return False
            if not chunk:
                return True


def change(row, reference, key):
    return f"{row[key] / reference[key] - 1:+.1%}"


def repeat_table(folder, original):
    runs = [load_rows(folder / f"pass-{i}", timing_only=True) for i in (1, 2, 3)]
    expected = [(s, a) for s in SCENES for a in STAGES]
    if any(list(rows) != expected for rows in runs):
        raise ValueError("Expected all five layouts in order for both heavy scenes")
    lines = ["## Three additional timing passes", ""]
    if all(0 < sum(r[s, PREP]["ms"] < r[s, BASE]["ms"] for r in runs) < len(runs)
           and all(r[s, DIRECT]["ms"] < r[s, BASE]["ms"] for r in runs) for s in SCENES):
        lines += ["Prepared finished ahead of Compact in some passes and behind it in others "
                  "on both scenes. Direct finished ahead of Compact in all six comparisons.", ""]
    lines += [
        "Each pass runs all five layouts in the table order using the original rays. "
        "These medians and ranges exclude the original profiled run. "
        "Each percentage compares two mean times from the same pass. "
        "The fixed order could affect small differences.", "",
        "| Scene | Layout | Median ms [min, max] | Δ time vs Compact [min, max] | Faster than Compact |",
        "|---|---|---:|---:|---:|",
    ]
    for scene, name in SCENES.items():
        for arm, (stage, _) in STAGES.items():
            key = (scene, arm)
            times = []
            changes = []
            for rows in runs:
                r = rows[key]
                if any(r[k] != original[key][k] for k in ("l2_bytes", "mib", "boxes", "tris")):
                    raise ValueError(f"Missing or changed sibling workload for {key}")
                times.append(r["ms"])
                changes.append(r["ms"] / rows[scene, BASE]["ms"] - 1)
            delta = (f"{median(changes):+.1%} [{min(changes):+.1%}, {max(changes):+.1%}]"
                     if arm != BASE else "—")
            wins = f"{sum(d < 0 for d in changes)}/3" if arm != BASE else "—"
            lines.append(f"| {name} | {stage} | {median(times):.3f} [{min(times):.3f}, {max(times):.3f}] "
                         f"| {delta} | {wins} |")
    lines.extend(["", "### Direct child ordering on the same tree", ""])
    for scene, name in SCENES.items():
        changes = [r[scene, DIRECT]["ms"] / r[scene, PREP]["ms"] - 1 for r in runs]
        lines.append(f"- On {name}, the median time change from Prepared to Direct was {median(changes):+.1%} "
                     f"(range {min(changes):+.1%} to {max(changes):+.1%}).")
    return lines + [""]


def plot(rows):
    deck.setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7), sharex="col", sharey=True)
    fig.subplots_adjust(left=.18, right=.985, bottom=.15, top=.81, hspace=.18, wspace=.06)
    fig.suptitle("Sibling packing and traversal on the RTX 5070", fontsize=19, weight="bold", y=.97)
    fig.text(.5, .90, "Changes are relative to Compact + Grouped. Whiskers show ±1 SD across 20 launches.",
             ha="center", color=deck.C_SLATE)
    for col, (metric, title, digits) in enumerate([("dram", "DRAM reads (bytes/ray)", 1),
                                                   ("ms", "Mean kernel time (ms)", 3)]):
        axes[0, col].set_title(title, pad=10)
        limit = max(rows[s, arm][metric] for s in SCENES for arm in STAGES)
        for i, (scene, name) in enumerate(SCENES.items()):
            ax = axes[i, col]
            ax.set_xlim(0, limit * 1.42)
            ax.grid(False, axis="y")
            ax.tick_params(axis="y", length=0, pad=9)
            if col == 0:
                ax.set_ylabel(name, weight="bold", labelpad=12)
                ax.set_yticks(range(0, -len(STAGES), -1), [label for label, _ in STAGES.values()])
            for j, (arm, (_, color)) in enumerate(STAGES.items()):
                row = rows[scene, arm]
                value = row[metric]
                sd = row["std_ms"] if metric == "ms" else None
                ax.barh(-j, value, color=color, height=.63, xerr=sd, capsize=3, ecolor="#172033")
                delta = "baseline" if arm == BASE else change(row, rows[scene, BASE], metric)
                ax.text(value + (sd or 0) + limit * .02, -j, f"{value:.{digits}f}  ({delta})",
                        va="center", fontsize=10)
    shifts = [f"{name}   {change(rows[s, DIRECT], rows[s, PREP], 'ms')}" for s, name in SCENES.items()]
    fig.text(.5, .035, "Mean time for Direct vs Prepared     •     " + "     •     ".join(shifts),
             ha="center", weight="bold", color=deck.C_SLATE)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=180)
    plt.close(fig)


def report(rows):
    lines = ["# Sibling packing and traversal on the RTX 5070", ""]
    if all(rows[s, PREP]["dram"] < rows[s, BASE]["dram"]
           and rows[s, DIRECT]["ms"] < rows[s, BASE]["ms"] < rows[s, PREP]["ms"] for s in SCENES):
        lines.extend(["In the original run, Prepared read fewer bytes than Compact + Grouped but took longer "
                      "on both scenes. Direct child ordering brought mean time below Compact + Grouped "
                      "without changing the size of the packed BVH.", ""])
    lines.extend([
        "![DRAM reads and mean traversal time for five stages on two scenes](sibling_packing_5070.png)", "",
        "## Original measurements relative to Compact + Grouped", "",
        "Negative changes indicate fewer bytes read or less kernel time. "
        "All deltas use the original CSV precision before rounding.", "",
    ])
    for scene, name in SCENES.items():
        base = rows[scene, BASE]
        lines.extend([
            f"### {name}", "",
            "| Stage | BVH MiB | DRAM B/ray | Δ DRAM | L2 hit | Mean ± SD (ms) | Δ time |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for arm, (label, _) in STAGES.items():
            row = rows[scene, arm]
            dram, ms = (change(row, base, k) if arm != BASE else "—" for k in ("dram", "ms"))
            lines.append(f"| {label} | {row['mib']:.1f} | {row['dram']:.1f} | {dram} | {row['l2']:.2f}% "
                         f"| {row['ms']:.3f} ± {row['std_ms']:.3f} | {ms} |")
        lines.append("")
    lines.extend([
        "## What changes on the same tuned MSAH4 tree?", "",
        "Compact + Grouped uses compact nodes, dense triangle groups and a lazy stack. "
        "Prepared adds sibling vertex reuse across up to four leaves, tail filling and prepared decoding together. "
        "This comparison cannot isolate the effect of packing alone. "
        "Direct adds only `--sibling-direct-child-order`, selecting a specialized kernel at the same BVH size.", "",
        "| Scene | Step | Δ DRAM B/ray | Δ kernel time (ms) | Long-scoreboard stalls per active warp |",
        "|---|---|---:|---:|---:|",
    ])
    for scene, name in SCENES.items():
        for a, b, label in [(BASE, PREP, "Compact + Grouped → Prepared"), (PREP, DIRECT, "Prepared → Direct")]:
            ref, row = rows[scene, a], rows[scene, b]
            lines.append(f"| {name} | {label} | {row['dram'] - ref['dram']:+.1f} ({change(row, ref, 'dram')}) "
                         f"| {row['ms'] - ref['ms']:+.3f} ({change(row, ref, 'ms')}) "
                         f"| {ref['stall']:.2f}% → {row['stall']:.2f}% |")
    lines.extend([
        "",
        "The counters alone cannot establish why the kernel time changed. "
        "Stock uses a different MSAH4 build, and Mem4 Sibling Direct changes the tree collapse to Mem4 (τ = 0.1). "
        "Dragon 3×3×2 exceeds the 256 MiB sibling offset limit.", "",
    ])
    for scene, name in SCENES.items():
        if identical_payload(rows, scene):
            lines += [f"**{name}.** The two Direct trees in the local cache are byte-identical "
                      "after the 128-byte header. Their timing difference cannot establish an "
                      "advantage for the Mem4 collapse rule.", ""]
    if (REPEATS / "complete").is_file():
        lines.extend(repeat_table(REPEATS, rows))
    lines.extend([
        "## Measurement and reproduction", "",
        "- By default, the [runner](../../scripts/run_2070s_method.sh) checks each stage against the CPU using 32,768 "
        "separate rays (seed 104790) before timing 1,000,000 closest-hit bounce rays (seed 104789). "
        "It stops on hit/miss differences or distance errors above `1e-4 × max(1, |CPU distance|)`. "
        "The timing CSV does not record the separate verification pass.",
        "- Each timing run has five warmups and 20 measured launches. Sample SD measures within-run variation. "
        "Small differences need independent runs to establish repeatability.",
        "- Nsight Compute profiles a separate launch after one warmup "
        "(defaults `--clock-control base --cache-control none`). DRAM reads equal "
        "`dram__bytes_read.sum` divided by the ray count. L2 hit rates count sectors.",
        "- Run `python3 tools/analyze_sibling_packing.py` from the repository root with "
        "`harsha_method_timing.csv` and `harsha_method_ncu.csv` in `results/rtx5070/`. "
        "Generate the inputs with `./scripts/run_5070_method.sh` if needed. "
        "Run `./scripts/run_5070_study.sh --siblings` before the analysis to include the three timing passes.", "",
    ])
    OUTPUT.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    data = load_rows()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    plot(data)
    report(data)
