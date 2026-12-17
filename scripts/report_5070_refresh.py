"""Validate, archive and plot measured RTX 5070 timings. No historical fallback."""
import argparse
import csv
import json
import os
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from ncu_metrics import DRAM_METRICS, OTHER_METRICS
from track1_checkpoint import tag
import analyze_compression
from study_compression import write_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import analyze_5070_study as sizes

SCENES = ("t8_small", "t8_large", "dragon", "dragon_2x2x2", "sponza",
          "sponza_2x2x1", "sponza_large", "bistro")
LABELS = ("T8 small", "T8 large", "Dragon", "Dragon\n2×2×2", "Sponza",
          "Sponza\n2×2×1", "Sponza\n3×3×2", "Bistro")
WORK = {("isotropic", "all"): "Isotropic · all hits", ("isotropic", "closest"): "Isotropic · closest",
        ("bounce", "closest"): "Bounce · closest", ("camera", "closest"): "Camera · closest"}
KINDS = ("sah2", "sah4", "msah4", *(f"SA {t}" for t in (0.1, 0.03, 0.01, 0.003, 0.001, 0.0003)),
         *(f"Measured {t}" for t in (0.01, 0.003, 0.001)))
ARMS = ("stock_msah4", "compact_grouped", "sibling_prepared", "harsha_sibling_direct", "mem4_sibling_direct")
GROUPS = ("shared", "shared-next", "branches", "overlap")
COLOR = "#183650"
CMAP = LinearSegmentedColormap.from_list("time", ["#b74723", "#faf9f6", "#006d71"])


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def archive(source, data):
    # Only publish measured data, stripping workstation prefixes from tree paths.
    for suite in ("track1", "method", "sizes", "siblings", "compression", "images", "matched",
                  "repartition", *GROUPS):
        if f"Passed {suite}" not in (source / "status").read_text().splitlines():
            raise ValueError(f"No completed {suite} run recorded in {source}")
    checks = []
    log = (source / "images.log").read_text().splitlines()
    for image in json.loads((source / "web/manifest.json").read_text()):
        scene = image["slug"]
        if image["mismatched_pixels"] or image["total_pixels"] != 1920*1080:
            raise ValueError(f"Invalid full resolution comparison for {scene}")
        for layout in ("stock", "prepared", "direct"):
            if log.count(f"GPU {scene} {layout} matches the CPU stock render") != 1:
                raise ValueError(f"Missing CUDA check for {scene}/{layout}")
            checks.append(dict(scene=scene, layout=layout, reference="cpu_stock",
                               pixels=image["total_pixels"], mismatches=image["mismatched_pixels"]))
    if {r["scene"] for r in checks} != {"dragon", "sponza", "bistro"} or len(checks) != 9:
        raise ValueError("Incomplete CUDA image verification")
    data.mkdir(parents=True, exist_ok=True)
    write_rows(data / "images.csv", checks)
    profiled = bool(rows(source / "track1/ncu_metrics.csv"))
    sweep = "profiled" if profiled else "timing"
    if (data / "study" / ("timing" if profiled else "profiled")).exists():
        raise ValueError("Use separate archive directories for profiled and timing-only measurements")
    files = ["checksums.csv", "device.csv", "track1/gpu_timing.csv", "track1/tree_metrics.csv", "method/harsha_method_timing.csv",
             "matched/matched.csv"]
    if profiled:
        if "Passed counters" not in (source / "status").read_text().splitlines():
            raise ValueError("Missing compression profiles")
        files.extend(["track1/ncu_metrics.csv", "method/harsha_method_ncu.csv"])
        files.extend(f"study/profiled/pass-{p}/harsha_method_ncu.csv" for p in range(1, 6))
        files.extend(f"compression/{scene}/profile.csv" for scene in ("dragon", "sponza", "bistro"))
    for mode, passes in ((sweep, 5), ("siblings", 3)):
        if not (source / "study" / mode / "complete").is_file():
            raise ValueError(f"Missing completion marker for {mode}")
        files.extend(f"study/{mode}/pass-{p}/harsha_method_timing.csv" for p in range(1, passes + 1))
    for scene in ("dragon", "sponza", "bistro"):
        files.extend(f"compression/{scene}/{name}.csv" for name in ("views", "timings"))
    inputs = []
    for name in GROUPS:
        for scene in ("dragon", "sponza_2x2x1", "bistro_exterior"):
            manifest = json.loads((source / name / scene / "inputs.json").read_text())
            for arm, info in manifest["arms"].items():
                inputs.append(dict(suite=name, scene=scene, arm=arm, profile_as=info["profile_as"],
                                   tree_sha256=info["sha256"], flags=" ".join(info["flags"]),
                                   seed=manifest["seed"], rays_sha256=manifest["ray_sha256"]))
            if len({a["profile_as"] for a in manifest["arms"].values()}) > 1:
                files.append(f"{name}/{scene}/paired.csv")
    write_rows(data / "grouping_inputs.csv", inputs)
    for name in files + [f"{source.name}-leaves/matched.csv"]:
        measurements = rows(source / name)
        if not measurements:
            raise ValueError(f"Empty measurements in {name}")
        for r in measurements:
            if "tree_path" in r:
                r["tree_path"] = Path(r["tree_path"]).name
        dest = data / ("leaves/matched.csv" if name.endswith("-leaves/matched.csv") else name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_rows(dest, measurements)
    for mode in (sweep, "siblings"):
        (data / "study" / mode / "complete").write_text("Complete\n")
    brute = (source / "track1/bruteforce_vs_bvh.txt").read_text().splitlines()
    (data / "track1/bruteforce_vs_bvh.txt").write_text("\n".join(
        line for line in brute if not line.strip().startswith("Tree ")) + "\n")


def check(r):
    if (not 0 < float(r["mean_ms"]) < float("inf") or int(r["tree_bytes"]) <= 0
            or int(r.get("mismatches") or 0) or int(r.get("rays", 1_000_000)) != 1_000_000
            or ("gpu_name" in r and r["gpu_name"] != "NVIDIA GeForce RTX 5070")):
        raise ValueError(f"Invalid measurement {r}")


def kind(r):
    if r["kind"] != "mem4":
        return r["kind"]
    source = {"sa": "SA", "measured": "Measured"}[r["p_source"]]
    return f'{source} {float(r["tau"]):.4g}'


def track1(data):
    return track1_timings(data / "track1")


def track1_timings(folder):
    timings, trees = {}, {}
    for r in rows(folder / "tree_metrics.csv"):
        key = r["scene"], kind(r)
        if key in trees:
            raise ValueError(f"Duplicate tree {key}")
        trees[key] = int(r["total_bytes"])
    for r in rows(folder / "gpu_timing.csv"):
        check(r)
        scene, variant = r["scene"], kind(r)
        key = scene, variant, (r["ray_kind"], r["mode"])
        if (key in timings or (r["warmup"], r["iters"]) != ("2", "5")
                or trees[scene, variant] != int(r["tree_bytes"])):
            raise ValueError(f"Duplicate or inconsistent Track 1 result {key}")
        timings[key] = float(r["mean_ms"])
    if set(timings) != set(product(SCENES, KINDS, WORK)) or len(trees) != len(SCENES)*len(KINDS):
        raise ValueError("Incomplete Track 1 matrix")
    return timings


def heat(ax, values, columns, labels, limit):
    ax.grid(False)
    ax.imshow(values, aspect="auto", cmap=CMAP, vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(columns)), columns, fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(values):
        label = "—" if np.isnan(value) else f"{value:+.1f}" if abs(value) >= .05 else "0.0"
        ax.text(j, i, label, ha="center", va="center", fontsize=9,
                color="white" if abs(value) > .74*limit else COLOR)


def track1_counters(folder, timings):
    variants = {tag(r): kind(r) for r in rows(folder / "tree_metrics.csv")}
    counters = {key: {} for key in timings}
    units = dict(zip((*DRAM_METRICS, *OTHER_METRICS), ("byte", "sector", "%", "%")))
    for row in rows(folder / "ncu_metrics.csv"):
        key = row["scene"], variants.get(row["tree_tag"]), (row["ray_kind"], row["mode"])
        name, value = row["metric_name"], float(row["metric_value"])
        if (key not in counters or name in counters[key] or units.get(name) != row["metric_unit"]
                or not np.isfinite(value) or value < 0 or (units[name] == "%" and value > 100)):
            raise ValueError(f"Invalid or duplicate Nsight measurement {key} {name}")
        counters[key][name] = value
    for key, metrics in counters.items():
        if metrics.keys() != units.keys() or metrics[DRAM_METRICS[0]] != 32 * metrics[DRAM_METRICS[1]]:
            raise ValueError(f"Incomplete or inconsistent Nsight capture {key}")
    return counters


def plot_track1(timings, out, *, dram=False):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.subplots_adjust(left=.10, right=.98, top=.85, bottom=.10, wspace=.25, hspace=.38)
    metric = "DRAM reads" if dram else "Traversal time"
    source = "Nsight Compute   •   Positive values indicate fewer bytes read" if dram else (
        "Mean of 5 launches after 2 warmups   •   Positive values indicate less time")
    fig.text(.035, .955, f"Track 1    /    {metric} saved against MSAH4", weight="bold", fontsize=21)
    fig.text(.035, .918, f"RTX 5070   •   1 million rays per cell   •   {source} (%)", fontsize=12)
    variants = [v for v in KINDS if v != "msah4"]
    for ax, (work, title) in zip(axes.flat, WORK.items()):
        values = np.array([[100*(1-timings[s, v, work]/timings[s, "msah4", work])
                            for s in SCENES] for v in variants])
        heat(ax, values, LABELS, variants, 10)
        ax.set_title(title, weight="bold", loc="left", pad=12)
    legend = "Teal = fewer bytes    /    Orange = more bytes" if dram else "Teal = faster    /    Orange = slower"
    fig.text(.035, .021, legend + "    /    Color saturates at ±10%.    "
             "SA and Measured use Mem4 with the indicated τ and probability source.", fontsize=11)
    fig.savefig(out / ("track1_dram.png" if dram else "track1.png"), dpi=150)
    plt.close(fig)


def methods(data, out):
    scenes = ("sponza", "sponza_2x2x1", "dragon", "bistro",
              "dragon_2x2x2", "sponza_4x4x2", "dragon_3x3x2")
    expected = {(s, a) for s, a in product(scenes, ARMS) if s != scenes[-1] or a in ARMS[:2]}
    measured = sizes.deck.load_method(data / "method", timing_only=True)
    if set(measured) != expected:
        raise ValueError("Incomplete method comparison")
    repeats = []
    for p in range(1, 4):
        block = sizes.deck.load_method(data / "study/siblings" / f"pass-{p}", timing_only=True)
        if set(block) != set(product(scenes[4:6], ARMS)):
            raise ValueError("Missing sibling repeats")
        repeats.append(block)
    for block in [measured, *repeats]:
        for key, r in block.items():
            if (r["gpu_name"] != "NVIDIA GeForce RTX 5070" or r["rays"] != 1_000_000
                    or (r["warmup"], r["iters"]) != ("5", "20")
                    or not 0 < r["ms"] < float("inf") or not 0 < r["mib"] == measured[key]["mib"]):
                raise ValueError(f"Inconsistent method row {key}")

    def saved(block, s, a, field):
        return 100*(1-block[s, a][field]/block[s, ARMS[0]][field])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.subplots_adjust(top=.73, bottom=.16, left=.17, right=.98, wspace=.08)
    fig.text(.035, .9, "Track 2    /    Storage and traversal savings against stock MSAH4", fontsize=19, weight="bold")
    fig.text(.035, .83, "RTX 5070   •   1 million bounce rays   •   Mean of 20 launches   •   Positive values indicate savings (%)", fontsize=12)
    for ax, field, title, limit in zip(axes, ("mib", "ms"), ("GPU tree storage", "Kernel time"), (50, 30)):
        values = np.array([[saved(measured, s, a, field) if (s, a) in measured else np.nan
                            for a in ARMS[1:]] for s in scenes])
        heat(ax, values, ["Grouped", "Prepared", "Direct", "Mem4 Direct"],
             [sizes.label(s) for s in scenes], limit)
        ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=12)
    fig.text(.035, .045, "Tuned compact layouts include tree construction changes. Dashes mark the sibling offset limit on Dragon 3×3×2.", fontsize=11)
    fig.savefig(out / "method.png", dpi=150)
    plt.close(fig)
    names = dict(zip(ARMS[1:], ("Grouped", "Prepared", "Direct", "Mem4 Direct")))
    lines = ["| Scene | Layout | Median time saved | Min to max |",
             "|---|---|---:|---:|"]
    for s, a in product(scenes[4:6], ARMS[1:]):
        values = [saved(b, s, a, "ms") for b in repeats]
        lines.append(f"| {sizes.label(s)} | {names[a]} | {median(values):.2f}% | {min(values):.2f}% to {max(values):.2f}% |")
    return lines


def paired(rows_, baseline, rounds, variant):
    lookup = {}
    for r in rows_:
        check(r)
        key = int(r["round"]), r[variant]
        if key in lookup:
            raise ValueError(f"Duplicate round and arm {key}")
        lookup[key] = r
    arms = sorted({name for _, name in lookup})
    if baseline not in arms or set(lookup) != set(product(range(1, rounds+1), arms)):
        raise ValueError("Missing paired timings")
    for arm in arms:
        times = [float(lookup[p, arm]["mean_ms"]) for p in range(1, rounds+1)]
        deltas = [100*(1-t/float(lookup[p, baseline]["mean_ms"])) for p, t in enumerate(times, 1)]
        yield dict(arm=arm, baseline=baseline, rounds=rounds, median_ms=median(times),
                   median_saved_pct=round(median(deltas), 4), min_saved_pct=round(min(deltas), 4),
                   max_saved_pct=round(max(deltas), 4))


def verify_aliases(arms, count):
    signatures = {r["arm"]: (r["tree_sha256"], r["flags"], r["rays_sha256"]) for r in arms}
    if (len(signatures) != count or len(arms) != count or "baseline" not in signatures
            or any(not r["tree_sha256"] or not r["rays_sha256"]
                   or signatures[r["arm"]] != signatures.get(r["profile_as"]) for r in arms)):
        raise ValueError("Incomplete or inconsistent grouping inputs")


def experiments(data, out):
    summary = []
    for name, ref, count in [("matched", "msah4_sa_8", 28), ("leaves", "msah", 5)]:
        groups = defaultdict(list)
        for r in rows(data / name / "matched.csv"):
            groups[r["scene"]].append(r)
        if set(groups) != {"t8_small", "t8_large", "bistro" if name == "matched" else "bistro_exterior"}:
            raise ValueError(f"Missing scenes for {name}")
        for scene, group in groups.items():
            if len(group) != 3*count:
                raise ValueError(f"Missing trials for {name}/{scene}")
            summary.extend(dict(suite=name, scene=scene, **record) for record in paired(group, ref, 3, "variant"))
    inputs = rows(data / "grouping_inputs.csv")
    for name, count in zip(GROUPS, (3, 9, 3, 3)):
        for scene in ("dragon", "sponza_2x2x1", "bistro_exterior"):
            arms = [r for r in inputs if r["suite"] == name and r["scene"] == scene]
            verify_aliases(arms, count)
            measured = {a["profile_as"] for a in arms}
            if measured == {"baseline"}:
                continue
            group = rows(data / name / scene / "paired.csv")
            if {r["arm"] for r in group} != measured or len(group) != 5*len(measured):
                raise ValueError(f"Missing trials for {name}/{scene}")
            summary.extend(dict(suite=name, scene=scene, **record) for record in paired(group, "baseline", 5, "arm"))
    write_rows(out / "experiment_summary.csv", summary)
    return summary


def plot_experiments(summary, out):
    fig = plt.figure(figsize=(14, 10))
    grid = fig.add_gridspec(2, 2, left=.17, right=.98, top=.85, bottom=.10, hspace=.6,
                            wspace=.78, height_ratios=[4, 14])
    fig.text(.035, .94, "Calibration experiments    /    Median paired time saved (%)", fontsize=19, weight="bold")
    fig.text(.035, .89, "RTX 5070   •   Per-scene controls   •   Teal = faster    /    Orange = slower"
             "   •   Color saturates at ±15%", fontsize=11)
    controls = [
        (grid[:, 0], ("matched",), "Matched BVH4 vs MSAH4 SA 8"),
        (grid[0, 1], ("leaves",), "Leaf repartitioning vs MSAH"),
        (grid[1, 1], GROUPS, "Grouping vs each experiment’s baseline"),
    ]
    arms = [(r["suite"], r["arm"]) for r in summary if r["arm"] != r["baseline"]]
    for position, suites, title in controls:
        ax = fig.add_subplot(position)
        keys = list(dict.fromkeys(k for k in arms if k[0] in suites))
        matrix = []
        for suite, arm in keys:
            values = {r["scene"]: r["median_saved_pct"] for r in summary if r["suite"] == suite and r["arm"] == arm}
            scenes = ("t8_small", "t8_large") if suite in ("matched", "leaves") else ("dragon", "sponza_2x2x1")
            matrix.append([values.get(s, np.nan) for s in (*scenes, "bistro" if suite == "matched" else "bistro_exterior")])
        labels = ["Dragon", "Sponza 2×2×1", "Bistro"] if suites == GROUPS else ["T8 small", "T8 large", "Bistro"]
        heat(ax, np.array(matrix), labels, [arm.replace("_", " ") for _, arm in keys], 15)
        ax.set_title(title, pad=12, weight="bold")
        for i in range(1, len(keys)):
            if keys[i][0] != keys[i-1][0]:
                ax.axhline(i-.5, color="white", linewidth=4)
    fig.text(.035, .025, "Three rounds for BVH4 and repartitioning. Five for grouping. Dashes mark duplicate inputs "
             "with no independent timings. See experiment_summary.csv for ranges.", fontsize=10)
    fig.savefig(out / "experiments.png", dpi=150)
    plt.close(fig)


def report(data, out, track1_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"text.color": COLOR, "xtick.color": COLOR, "ytick.color": COLOR})
    folder = track1_dir or data / "track1"
    timings = track1_timings(folder)
    counters = {}
    if track1_dir or ((folder / "ncu_metrics.csv").exists() and rows(folder / "ncu_metrics.csv")):
        counters = track1_counters(folder, timings)
        dram = {key: metrics[DRAM_METRICS[0]] / 1e6 for key, metrics in counters.items()}
        plot_track1(dram, out, dram=True)
    plot_track1(timings, out)
    sibling_lines = methods(data, out)
    profiled = (data / "study/profiled/complete").is_file()
    sweep = "profiled" if profiled else "timing"
    passes = sizes.load_passes(data / "study" / sweep, timing_only=not profiled)
    sizes.plot(passes, passes if profiled else [], out / "sizes")
    analyze_compression.analyze(data / "compression", out, 3)
    summary = experiments(data, out)
    plot_experiments(summary, out)
    lines = ["# RTX 5070 benchmark refresh", "",
             "These results measure CUDA traversal on one RTX 5070. Positive savings mean less time or storage. "
             "Tree size measures storage, so it cannot establish a change in DRAM traffic.", "",
             ("Track 1 includes 384 separate Nsight Compute captures. The other suites in this refresh use timings only."
              if counters and not profiled else "Nsight captures were collected separately from kernel timing."
              if profiled else "This timing-only run contains no DRAM or cache measurements."), "",
             "## Track 1", "",
             "All 384 timings cover one million rays each. Each cell compares a tree with the same scene and "
             "workload on MSAH4. The runner averages five timed launches after two warmups. "
             "One run per cell makes small differences tentative. Only SAH2 isotropic all-hit traversal "
             "receives the full CPU comparison on each scene.", "",
             "![Time savings across eight scenes and four workloads](track1.png)", "",
             "### Bistro Exterior", "",
             "| Workload | MSAH4 ms | Lowest observed ms | Tree |", "|---|---:|---:|---|"]
    for work, title in WORK.items():
        time, variant = min((timings["bistro", v, work], v) for v in KINDS)
        lines.append(f"| {title} | {timings['bistro', 'msah4', work]:.4f} | {time:.4f} | {variant} |")
    if counters:
        lines += ["", "### Nsight Compute", "",
                  f"The [Track 1 archive]({os.path.relpath(folder, out)}/) contains the timings and counters. "
                  "Each 32-byte DRAM sector count agrees with the byte counter. L2 and long-scoreboard "
                  "stall rates are percentages. Each case has one capture.", "",
                  "![DRAM read savings across eight scenes and four workloads](track1_dram.png)", "",
                  "Bistro Exterior with stock MSAH4", "",
                  "| Workload | B/ray | L2 hit | Long scoreboard | Lowest B/ray | Tree |",
                  "|---|---:|---:|---:|---:|---|"]
        for work, title in WORK.items():
            key = "bistro", "msah4", work
            best, variant = min((dram["bistro", v, work], v) for v in KINDS)
            hit, stall = (counters[key][metric] for metric in OTHER_METRICS)
            lines.append(f"| {title} | {dram[key]:.2f} | {hit:.2f}% | {stall:.2f}% | {best:.2f} | {variant} |")
        base = "bistro", "sah4", ("bounce", "closest")
        stock = "bistro", "msah4", ("bounce", "closest")
        lines += ["", f"On Bistro bounce rays, switching from SAH4 to MSAH4 reduced DRAM reads by "
                  f"{100*(1-dram[stock]/dram[base]):.2f}% and time by "
                  f"{100*(1-timings[stock]/timings[base]):.2f}%. Small differences need repeated runs."]
    lines += ["", "## Track 2", "",
              "The seven-scene method run compares 32 configurations. Layouts include tuned build costs, "
              "breadth-first order and traversal options. Each uses one million bounce rays after a separate "
              "32,768-ray CPU check.", "", "![Layout comparisons](method.png)", "",
              "### Sibling repeatability", "",
              "Three additional fixed-order passes on the two heavy scenes give the following paired time "
              "savings against Stock MSAH4. Each pass uses five warmups and twenty timed launches.", "", *sibling_lines,
              "", "### Size sweep", "",
              "Stock and Grouped switch order between passes on the three heavy scenes. Other sizes run once. "
              "Tiling changes ray paths as well as tree size.", "", "![Time by tree size](sizes.png)", "",
              "| Heavy scene | Median time saved | Range over five passes | Wins |", "|---|---:|---:|---:|"]
    for s in sizes.HEAVY:
        v = sizes.samples(passes, s, "ms")
        lines.append(f"| {sizes.label(s)} | {median(v):.2f}% | {min(v):.2f}% to {max(v):.2f}% | {sum(x>0 for x in v)}/5 |")
    lines += ["", "## Compression and collapse", "",
              "The separate three-scene sweep runs 17 configurations in three randomized passes per scene. "
              "These builds and their baselines differ from the tuned Track 2 method run.", "",
              "The [full-resolution checks](../../../results/rtx5070-refresh/images.csv) compare the CPU Stock reference "
              "with CUDA Stock, Prepared and Direct under identical CPU shading. All nine images matched byte for "
              "byte across three 1920 × 1080 views. These views cannot prove equality for every camera or material.", "",
              "![Comparison figure](../plot5_visual_quality_comparison.png)", "",
              "![Compression trade-offs](compression_tradeoffs.png)", "",
              "![Collapse costs](compression_collapse.png)", "",
              "[Paired changes](compression_summary.csv) use negative values for decreases.", "",
              "## Exploratory suites", "",
              "The matched grid compares both leaf caps, two probability sources and six Mem4 thresholds "
              "against MSAH4 with surface-area probabilities and a leaf cap of eight. The CUDA leaf experiment "
              "uses its own MSAH control. Both use three rounds. The four grouping experiments each use "
              "five rounds with their own baseline on checksum-verified archived inputs. The shared experiment "
              "uses indexed vertices, shared-next uses sibling reuse, and branches and overlap use grouped leaves. "
              "The measurements are fresh. These exploratory comparisons do not establish a confirmed winner.", "",
              "The grouping runner skips duplicate tree hashes and traversal flags. Dashes indicate "
              "that no distinct timing was collected. See the [input hashes and flags](../../../results/rtx5070-refresh/grouping_inputs.csv).", "",
              "![Paired experiments](experiments.png)", "", "[Medians and ranges](experiment_summary.csv)", "",
              "## Reproduction", "",
              "Run `python3 scripts/report_5070_refresh.py` from the repository root to regenerate "
              "the figures and tables with Matplotlib and NumPy from the [archived CSVs](../../../results/rtx5070-refresh/). "
              "The [device record](../../../results/rtx5070-refresh/device.csv) and [file hashes](../../../results/rtx5070-refresh/checksums.csv) identify the GPU, driver, binaries and ray files. "
              "No GPU is needed to regenerate them. See the [runner instructions](../../../README.md#rtx-5070-benchmark-refresh) "
              "for fresh measurements.", ""]
    text = "\n".join(lines).replace("../../../results/rtx5070-refresh", os.path.relpath(data, out))
    if data.resolve() != ROOT / "results/rtx5070-refresh":
        text = text.replace("scripts/report_5070_refresh.py`",
                            f"scripts/report_5070_refresh.py --data {os.path.relpath(data, ROOT)} "
                            f"--out {os.path.relpath(out, ROOT)}`")
    if (out.parent / "comparison.png").exists():
        text = text.replace("../plot5_visual_quality_comparison.png", "../comparison.png")
    (out / "README.md").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Import a completed run from results/")
    parser.add_argument("--data", type=Path, default=ROOT / "results/rtx5070-refresh")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/plots/refresh5070")
    args = parser.parse_args()
    if args.archive:
        archive(args.archive, args.data)
    # The published refresh combines a later Track 1 profile with the earlier timing suites.
    published = not args.archive and args.data.resolve() == ROOT / "results/rtx5070-refresh"
    report(args.data, args.out, ROOT / "docs/data/rtx5070_v2" if published else None)
