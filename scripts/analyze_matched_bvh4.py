"""Select an RTX 5070 BVH4 rule on calibration data or report its confirmation."""

import argparse
import csv
import json
import math
import mmap
import random
import statistics
import struct
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from run_matched_bvh4 import REFINE_RANKING_SEED, REFINE_SELECTION_SEED, Variant, digest as digest_tree, run, traversal_digest


CALIBRATION = ("t8_small", "t8_large", "bistro_exterior")
PRIMARY = ("dragon", "sponza_2x2x1")
EVALUATION = ("dragon", "dragon_2x2x2", "sponza", "sponza_2x2x1", "sponza_large")
CONFIRM_SEEDS = (104789, 104801, 104803)
METRICS = ("dram_read_bytes", "mean_ms")
INTERIM_TRAFFIC_TARGET_PCT = 3.0
TREELET_CALIBRATION_SEED = 104759
TREELET_CONFIRMATION_SEEDS = (106001, 106013, 106027)
TREELET_CANDIDATE = "treelet_cache24"
TREELET_CONTROLS = ("tuned_msah4", "treelet_cold")
TREELET_VARIANTS = (*TREELET_CONTROLS, TREELET_CANDIDATE, "mem4_tau_0_1")
TREELET_BINARIES = ("bvhtrace_sha256", "bvhbuild_sha256", "bvhrefine_sha256")


def load_rows(directory):
    with (directory / "matched.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def keyed(rows):
    lookup = {}
    for row in rows:
        key = row["scene"], row["variant"], int(row["seed"]), int(row["round"])
        if key in lookup:
            raise ValueError(f"duplicate measurement {key}")
        lookup[key] = row
    return lookup


def matched_run_metadata(directories):
    manifests = [json.loads((directory / "run.json").read_text()) for directory in directories]
    for key in ("bvhtrace_sha256", "bvhbuild_sha256", "normalized_metric"):
        if len({manifest[key] for manifest in manifests}) != 1:
            raise ValueError(f"runs differ in {key}; compare captures from the same build and metric")
    if any("NVIDIA GeForce RTX 5070," not in manifest["gpu"] for manifest in manifests):
        raise ValueError("all runs must use the RTX 5070")
    grouped = [manifest.get("bvhrefine_sha256") for manifest in manifests
               if any(variant.get("grouped_refine") for variant in manifest.get("variants", ()))]
    if grouped and (not grouped[0] or len(set(grouped)) != 1):
        raise ValueError("grouped refinement runs must use the same recorded bvhrefine binary")
    return manifests


def scene_metadata(directory, scene):
    return json.loads((directory / scene / "inputs.json").read_text())


def select(directories, output, traffic_target_pct=INTERIM_TRAFFIC_TARGET_PCT):
    candidate_rows = load_rows(directories[-1])
    if {row["scene"] for row in candidate_rows} != set(CALIBRATION):
        raise ValueError("candidate calibration must contain all three scenes before selecting a finalist")
    configurations = {}
    relative = defaultdict(dict)
    scene_inputs = {}
    equivalent_samples = defaultdict(list)
    fingerprints = {}
    tree_shas = {}
    refine_inputs = {}
    for directory, manifest in zip(directories, matched_run_metadata(directories)):
        registered = {item["name"]: Variant(**item) for item in manifest.get("variants", ())}
        rows = load_rows(directory)
        lookup = keyed(rows)
        for row in rows:
            label = row["variant"]
            configurations.setdefault(label, registered.get(label) or Variant(
                label, row["objective"], row["p_source"], int(row["leaf_cap"]), row["tau"],
            ))
        scenes = {row["scene"] for row in rows}
        variant_names = {row["variant"] for row in rows}
        stock = "msah4_sa_8" if "msah4_sa_8" in variant_names else "msah_sa_8"
        for scene in scenes:
            inputs = scene_metadata(directory, scene)
            tree_dir = Path(manifest["work_dir"]) / scene if "work_dir" in manifest else None
            identity = tuple(inputs[key] for key in
                             ("base_sha256", "training_rays_sha256", "profile_rays_sha256"))
            if scene_inputs.setdefault(scene, identity) != identity:
                raise ValueError(f"calibration inputs differ between runs for {scene}")
            for label in variant_names:
                pair = []
                for round_id in (1, 2, 3):
                    measured = lookup.get((scene, label, 104759, round_id))
                    baseline = lookup.get((scene, stock, 104759, round_id))
                    if not measured or not baseline or not measured["dram_read_bytes"]:
                        break
                    pair.append(tuple(float(measured[m]) / float(baseline[m]) for m in METRICS))
                if len(pair) == 3:
                    variant = configurations[label]
                    measured_hash = inputs.get("traversal_sha256", {}).get(label)
                    tree = tree_dir / f"{label}.bvh" if tree_dir is not None else None
                    if not measured_hash and tree is not None and tree.is_file():
                        if inputs["trees_sha256"][label] != digest_tree(tree):
                            raise ValueError(f"file checksum differs from the calibration manifest: {tree}")
                        measured_hash = traversal_digest(tree)
                    key = (scene, measured_hash or "file:" + inputs["trees_sha256"][label],
                           tuple(variant.traversal_flags()))
                    if fingerprints.setdefault((label, scene), key) != key:
                        raise ValueError(f"configuration {label} builds different inputs for {scene}")
                    tree_shas[label, scene] = inputs["trees_sha256"][label]
                    if variant.grouped_refine:
                        provenance = (inputs["grouped_refine_starts"][label]["sha256"],
                                      inputs["grouped_refine_samples"])
                        if refine_inputs.setdefault((label, scene), provenance) != provenance:
                            raise ValueError(f"grouped refinement inputs changed for {label} on {scene}")
                    equivalent_samples[key].extend(pair)

    estimates = {key: tuple(statistics.median(column) for column in zip(*pairs))
                 for key, pairs in equivalent_samples.items()}
    for (label, scene), key in fingerprints.items():
        relative[label][scene] = estimates[key]

    completed = {label: relative[label] for label in relative if set(relative[label]) == set(CALIBRATION)}
    if not completed:
        raise ValueError("no configurations have all three calibration scenes")

    def score(label, reference=None):
        values = completed[label]
        ratios = [tuple(values[scene][i] / (completed[reference][scene][i] if reference else 1.0)
                        for i in range(2)) for scene in CALIBRATION]
        return max(time for _, time in ratios), math.prod(dram for dram, _ in ratios) ** (1 / len(ratios)), \
            statistics.mean(time for _, time in ratios)

    def cache_aware(variant):
        return variant.objective == "mem4" or bool(variant.refine_mib)

    controls = [label for label in completed if not cache_aware(configurations[label]) and score(label)[0] <= 1.01]
    if not controls:
        raise ValueError("no valid calibration baseline")
    tuned = min(controls, key=lambda label: (score(label)[1:], label))
    grouped_study = any(variant.grouped_refine for variant in configurations.values())
    candidates = [label for label in completed if cache_aware(configurations[label])
                  and (not grouped_study or configurations[label].grouped_refine)]
    if not candidates:
        raise ValueError("no complete cache-aware candidate")
    grouped_controls = {}
    for label in candidates:
        chosen = configurations[label]
        if not chosen.grouped_refine:
            continue
        cold_settings = replace(chosen, refine_mib=0).build_settings()
        cold = next((control for control in completed if configurations[control].build_settings() == cold_settings
                     and configurations[control].traversal_flags() == chosen.traversal_flags()), None)
        start = next((control for control in completed
                      if configurations[control].build_settings() == chosen.refinement_start_settings()
                      and configurations[control].traversal_flags() == chosen.traversal_flags()), None)
        if cold is None or start is None:
            continue
        for scene in CALIBRATION:
            if (refine_inputs[label, scene] != refine_inputs[cold, scene] or
                    refine_inputs[label, scene][0] != tree_shas[start, scene]):
                raise ValueError(f"grouped refinement arms did not share the pinned start and samples on {scene}")
        grouped_controls[label] = (start, cold)

    def required_controls(label):
        return (tuned, *grouped_controls.get(label, ()))

    eligible = [label for label in candidates
                if (not configurations[label].grouped_refine or label in grouped_controls)
                and all(score(label, control)[0] <= 1.01 for control in required_controls(label))]
    target_eligible = [label for label in eligible if all(
        completed[label]["bistro_exterior"][0] <= completed[control]["bistro_exterior"][0] *
        (1 - traffic_target_pct / 100) for control in required_controls(label))]
    finalist = min(target_eligible or eligible or candidates, key=lambda label: (
        score(label, tuned)[1:] if eligible else score(label, tuned),
        sum(bool(getattr(configurations[label], name)) for name in
            ("reuse_mib", "reuse_ray_group", "triangle_cost", "compact_gpu", "refine_mib", "box_cost", "node_reuse_only", "packed_gpu", "dense_gpu",
             "grouped_dense_gpu", "packed_triangle_cost", "breadth_first", "lazy_stack", "compact_refine",
             "grouped_refine")), label,
    ))
    chosen = configurations[finalist]
    matched = replace(chosen, name="matched_msah4", objective="msah4", tau="", reuse_mib=0, reuse_ray_group=0, reuse_weight=1.0,
                      refine_mib=None if chosen.refine_mib is None else 0, node_reuse_only=False)
    # The grouped confirmation keeps both the original starting tree and the cold-search control.
    frozen_tuned = grouped_controls[finalist][0] if finalist in grouped_controls else tuned
    frozen = [Variant("stock_msah4", "msah4", "sa", 8), Variant("sah4", "sah4", "sa", 8),
              replace(configurations[frozen_tuned], name="tuned_msah4"), matched, replace(chosen, name="finalist")]
    output.mkdir(parents=True)
    (output / "confirmation.json").write_text(json.dumps([vars(variant) for variant in frozen], indent=2) + "\n")
    with (output / "calibration.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("variant", "worst_slowdown_vs_tuned_pct", "dram_change_vs_tuned_pct", "selected"))
        for label in sorted(completed):
            worst_time, dram, _ = score(label, tuned)
            writer.writerow((label, (worst_time - 1) * 100, (dram - 1) * 100,
                             "reference" if label == tuned else "finalist" if label == finalist else ""))
    with (output / "calibration_by_scene.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scene", "variant", "dram_change_vs_tuned_pct", "kernel_time_change_vs_tuned_pct"))
        for scene in CALIBRATION:
            for label in sorted(completed):
                relative_metrics = [100 * (observed / baseline - 1) for observed, baseline in
                                    zip(completed[label][scene], completed[tuned][scene])]
                writer.writerow((scene, label, *relative_metrics))
    bistro_ratio = completed[finalist]["bistro_exterior"][0] / completed[tuned]["bistro_exterior"][0]
    (output / "calibration_decision.json").write_text(json.dumps({
        "finalist": finalist, "tuned_msah4": tuned, "speed_gate_passed": bool(eligible),
        "bistro_dram_change_pct": 100 * (bistro_ratio - 1),
        "traffic_target_pct": traffic_target_pct,
        "passes_screen": bool(target_eligible),
        **({"grouped_refine_controls": grouped_controls[finalist], "frozen_tuned_msah4": frozen_tuned}
           if finalist in grouped_controls else {}),
    }, indent=2) + "\n")
    print(f"Tuned MSAH: {tuned}; finalist: {finalist}; calibration speed gate: {'pass' if eligible else 'miss'}")


def interval(pairs):
    def mean(groups):
        return sum(sum(group) / len(group) for group in groups) / len(groups)

    rng = random.Random(8317)
    distribution = sorted(mean([rng.choices(group, k=len(group)) for group in pairs]) for _ in range(10000))
    return mean(pairs), distribution[250], distribution[9749]


def paired_effect(lookup, scene, variant, baseline, metric, rounds, seeds):
    pairs = [[100 * (float(lookup[scene, variant, seed, index][metric]) /
                     float(lookup[scene, baseline, seed, index][metric]) - 1)
              for index in range(1, rounds + 1)] for seed in seeds]
    return interval(pairs)


def grouped_leaf_blocks(leaves):
    """Yield aligned groups in the same window and residue order as the uploader."""
    for first in range(0, len(leaves), 64):
        window = leaves[first:first + 64]
        bins = [deque() for _ in range(4)]
        for ref in window:
            bins[(ref >> 27) & 3].append(ref)
        for group in ((0,), (2, 2), (3, 1), (2, 1, 1), (1, 1, 1, 1)):
            requirements = [(residue, group.count(residue)) for residue in set(group)]
            while all(len(bins[residue]) >= count for residue, count in requirements):
                yield [bins[residue].popleft() for residue in group]
        leftover = {ref for bucket in bins for ref in bucket}
        for ref in window:
            if ref in leftover:
                yield [ref]


def dense_leaf_addresses(path, compact, grouped=False):
    sector_mask = (1 << 27) - 1
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        width, node_bytes, nodes = struct.unpack_from("<III", data, 12)
        node_offset, tri_offset = struct.unpack_from("<QQ", data, 32)
        if width != 4 or node_bytes != 128:
            raise ValueError(f"dense upload requires a four-wide BVH: {path}")
        leaves = set()
        for index in range(nodes):
            refs = struct.unpack_from("<4I", data, node_offset + node_bytes * index + 96)
            leaves.update(ref for ref in refs if ref > (1 << 31))
        file_sectors = (len(data) + 31) // 32
    address = nodes * 64 if compact else tri_offset
    addresses = {}
    ordered = sorted(leaves, key=lambda value: (value & sector_mask, value))
    blocks = grouped_leaf_blocks(ordered) if grouped else (ordered,)
    for block in blocks:
        address = (address + 31) // 32 * 32
        for ref in block:
            count = (ref >> 27) & 15
            addresses[(tri_offset // 32 + (ref & sector_mask), count)] = address
            address += 40 * count
    return node_offset // 32, file_sectors, addresses


def working_set(run_directory, scene, output):
    manifest = json.loads((run_directory / "run.json").read_text())
    location = Path(manifest["work_dir"]) / scene
    finalist = next(item for item in manifest["variants"] if item["name"] == "finalist")
    tree = location / "finalist.bvh"
    with TemporaryDirectory(dir=output) as directory:
        trace = Path(directory) / "working-set.trace"
        run(Path(manifest["binary_dir"]) / "tracedump", tree,
            location / "verify.rays", trace, "closest")
        contents = trace.read_bytes()
    records = memoryview(contents)[32:]
    grouped = finalist.get("grouped_dense_gpu", False)
    dense = finalist.get("dense_gpu", False) or grouped
    if dense:
        original_node_sector, last, addresses = dense_leaf_addresses(tree, finalist["compact_gpu"], grouped)
    else:
        last = max((first + count for _, first, count, _, _ in struct.iter_unpack("<IIHBB", records)), default=0)
    touched = bytearray(last)
    for _, first, count, kind, _ in struct.iter_unpack("<IIHBB", records):
        if kind == 0 and finalist["compact_gpu"]:
            if dense:
                first = (first - original_node_sector) // 4 * 2
            count = 2
        elif kind == 1 and (dense or finalist.get("packed_gpu", False)):
            triangle_count = 2 * count // 3  # Original leaves have 48-byte triangles in 32-byte sectors.
            start = addresses[(first, triangle_count)] if dense else first * 32
            first = start // 32
            count = (start + 40 * triangle_count + 31) // 32 - first
        touched[first:first + count] = b"\x01" * count
    return touched.count(1) * 32


def plot_report(results, workloads, output, traffic_target_pct):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = [(-results[scene, "tuned_msah4", METRICS[0]][0],
               results[scene, "tuned_msah4", METRICS[1]][0]) for scene in EVALUATION]
    savings, runtime = zip(*points)
    for filename, x, label in (
        ("traffic-vs-kernel-time.svg", runtime, "Kernel-time change vs tuned MSAH (%)"),
        ("traffic-vs-working-set.svg", [workloads[scene] / (48 * 2**20) for scene in EVALUATION],
         "Unique BVH sectors touched / L2 capacity"),
    ):
        fig, axis = plt.subplots(figsize=(8.4, 4.2), layout="constrained")
        axis.axhline(traffic_target_pct, color="slategray", linestyle="--", linewidth=1,
                     label=f"{traffic_target_pct:g}% savings target")
        if filename == "traffic-vs-kernel-time.svg":
            axis.axvline(1, color="darkorange", linestyle="--", linewidth=1, label="1% timing limit")
        elif all(value > 0 for value in x):
            axis.set_xscale("log")
        for scene, value, effect in zip(EVALUATION, x, savings):
            axis.scatter(value, effect, color="tab:blue" if scene in PRIMARY else "slategray")
            axis.annotate(scene.replace("_", " "), (value, effect), xytext=(4, 4), textcoords="offset points")
        axis.set_xlabel(label)
        axis.set_ylabel("DRAM reads saved vs tuned MSAH (%)")
        axis.margins(x=0.18, y=0.15)
        axis.legend(loc="best", frameon=False)
        fig.savefig(output / filename)
        plt.close(fig)


def confirmation(directories, output, seeds=CONFIRM_SEEDS, traffic_target_pct=INTERIM_TRAFFIC_TARGET_PCT,
                 representation_ablation=False):
    manifests = matched_run_metadata(directories)
    configurations = [[Variant(**item) for item in manifest["variants"]] for manifest in manifests]
    if any(items != configurations[0] for items in configurations[1:]):
        raise ValueError("confirmation seeds use different frozen configurations")
    by_name = {variant.name: variant for variant in configurations[0]}
    finalist = by_name["finalist"]
    grouped = finalist.grouped_refine
    if grouped and (by_name["tuned_msah4"].build_settings() != finalist.refinement_start_settings() or
                    by_name["matched_msah4"].build_settings() != replace(finalist, refine_mib=0).build_settings() or
                    any(by_name[role].traversal_flags() != finalist.traversal_flags()
                        for role in ("tuned_msah4", "matched_msah4"))):
        raise ValueError("grouped confirmation requires the unedited start and exact cold-search control")
    if representation_ablation:
        baseline = by_name["tuned_msah4"]
        expected_flags = {
            "stock_msah4": [],
            "tuned_msah4": ["--compact-nodes"],
            "matched_msah4": ["--compact-nodes", "--lazy-stack"],
            "finalist": ["--compact-nodes", "--packed-triangles", "--lazy-stack"],
        }
        for role, flags in expected_flags.items():
            variant = by_name[role]
            if (baseline.objective != "msah4" or variant.build_settings() != baseline.build_settings() or
                    variant.traversal_flags() != flags):
                raise ValueError(f"unexpected builder settings or traversal flags for {role}")
        if any(manifest["ray_kind"] != "bounce" for manifest in manifests):
            raise ValueError("representation confirmation requires bounce rays")
    for scene in EVALUATION:
        inputs = [scene_metadata(directory, scene) for directory in directories]
        checksums = inputs[0]["trees_sha256"]
        if representation_ablation and len({checksums[role] for role in
                                          ("stock_msah4", "tuned_msah4", "matched_msah4", "finalist")}) != 1:
            raise ValueError(f"representation ablation changed the serialized MSAH tree for {scene}")
        if set(item["profile_seed"] for item in inputs) != set(seeds):
            raise ValueError(f"confirmation is missing a held-out seed for {scene}")
        if len({item["profile_rays_sha256"] for item in inputs}) != len(seeds):
            raise ValueError(f"confirmation reused evaluation rays for {scene}")
        if grouped:
            for item in inputs:
                if item["grouped_refine_samples"] != inputs[0]["grouped_refine_samples"] or any(
                        item["grouped_refine_starts"][role]["sha256"] != item["trees_sha256"]["tuned_msah4"]
                        for role in ("matched_msah4", "finalist")):
                    raise ValueError(f"confirmation changed grouped refinement samples or starting tree for {scene}")
        for item in inputs[1:]:
            for key in ("base_sha256", "training_rays_sha256", "trees_sha256"):
                if item[key] != inputs[0][key]:
                    raise ValueError(f"confirmation changed {key} between seeds for {scene}")
    lookup = keyed(row for directory in directories for row in load_rows(directory))
    names = ("stock_msah4", "tuned_msah4", "matched_msah4")
    for scene in EVALUATION:
        for variant in (*names, "sah4", "finalist"):
            for seed in seeds:
                for index in range(1, 10):
                    row = lookup.get((scene, variant, seed, index))
                    if not row or not row["mean_ms"] or (index <= 7 and not row["dram_read_bytes"]):
                        raise ValueError(f"missing confirmation pair: {scene}, {variant}, seed {seed}, round {index}")
                    if representation_ablation and int(row["rays"]) != 1_000_000:
                        raise ValueError(f"representation confirmation requires one million rays per arm: {scene}, {variant}")
    results = {}
    output.mkdir(parents=True)
    with (output / "confirmation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scene", "baseline", "metric", "change_pct", "low_95_pct", "high_95_pct"))
        for scene in EVALUATION:
            for baseline in names:
                for metric, rounds in zip(METRICS, (7, 9)):
                    estimate = paired_effect(lookup, scene, "finalist", baseline, metric, rounds, seeds)
                    results[scene, baseline, metric] = estimate
                    writer.writerow((scene, baseline, metric, *estimate))
    gate_baselines = ("tuned_msah4", "matched_msah4") if grouped else ("tuned_msah4",)
    traffic = all(results[scene, baseline, METRICS[0]][0] <= -traffic_target_pct and
                  results[scene, baseline, METRICS[0]][2] < 0 for scene in PRIMARY for baseline in gate_baselines)
    speed = all(results[scene, baseline, METRICS[1]][2] <= 1 for scene in EVALUATION for baseline in gate_baselines)
    with (output / "msah-ablation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scene", "same_serialized_tree", "metric", "tuned_vs_stock_pct", "low_95_pct", "high_95_pct"))
        for scene in EVALUATION:
            checksums = scene_metadata(directories[0], scene)["trees_sha256"]
            same_tree = checksums["stock_msah4"] == checksums["tuned_msah4"]
            for metric, rounds in zip(METRICS, (7, 9)):
                effect = paired_effect(lookup, scene, "tuned_msah4", "stock_msah4", metric, rounds, seeds)
                writer.writerow((scene, same_tree, metric, *effect))
    workloads = {}
    with (output / "workloads.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scene", "variant", "dram_bytes_per_ray", "kernel_ms", "boxes_per_ray",
                         "triangles_per_ray", "gpu_bvh_bytes", "build_seconds", "sampled_finalist_working_set_bytes"))
        for scene in EVALUATION:
            workloads[scene] = working_set(directories[0], scene, output)
            inputs = scene_metadata(directories[0], scene)
            for variant in (*names, "sah4", "finalist"):
                samples = [lookup[scene, variant, seed, index] for seed in seeds for index in range(1, 10)]
                writer.writerow((scene, variant,
                                 statistics.mean(float(row["dram_read_bytes"]) / int(row["rays"])
                                                 for row in samples if row["dram_read_bytes"]),
                                 *(statistics.mean(float(row[metric]) for row in samples) for metric in
                                   ("mean_ms", "boxes_per_ray", "tris_tested_per_ray", "tree_bytes")),
                                 inputs["build_seconds"][variant], workloads[scene] if variant == "finalist" else ""))
    plot_report(results, workloads, output, traffic_target_pct)
    (output / "decision.json").write_text(json.dumps({
        "passed": traffic and speed, "traffic_passed": traffic, "speed_passed": speed,
        "traffic_target_pct": traffic_target_pct,
        "confirmation_seeds": seeds,
        "comparison": "representation_vs_fixed_compact_msah" if representation_ablation else "cache_aware_vs_tuned_msah",
        **({"grouped_refine_gate_baselines": gate_baselines} if grouped else {}),
    }, indent=2) + "\n")
    with (output / "summary.md").open("w") as handle:
        handle.write("# RTX 5070 confirmation\n\n")
        if representation_ablation:
            handle.write("This ablation measures aligned 40-byte triangles and lazy stack initialization against "
                         "the fixed compact MSAH baseline. All MSAH variants used byte-identical BVH files.\n\n")
        if grouped:
            handle.write("The traffic and timing gates apply against both the unedited MSAH starting tree "
                         "and the same search at zero cache capacity.\n\n")
        handle.write(f"The joint target {'passed' if traffic and speed else 'was not met'}. "
                     "Comparisons below use the frozen tuned MSAH baseline. Negative changes are reductions.\n\n")
        handle.write("| Scene | DRAM read change (95% CI) | Kernel-time change (95% CI) |\n"
                     "| --- | ---: | ---: |\n")
        for scene in EVALUATION:
            changes = ["{:+.2f}% [{:+.2f}%, {:+.2f}%]".format(*results[scene, "tuned_msah4", metric])
                       for metric in METRICS]
            handle.write(f"| {scene} | {changes[0]} | {changes[1]} |\n")
        handle.write(f"\nThe traffic gate requires at least {traffic_target_pct:g}% observed savings with a confidence interval "
                     "supporting a reduction on Dragon and Sponza 2×2×1. The timing gate requires the "
                     "upper confidence bound to stay at or below +1% on all five scenes.\n\n"
                     "[All paired effects](confirmation.csv) · [Tuned versus stock MSAH](msah-ablation.csv) · "
                     "[Per-variant measurements](workloads.csv) · "
                     "[Traffic versus kernel time](traffic-vs-kernel-time.svg) · "
                     "[Traffic versus working set](traffic-vs-working-set.svg)\n")
    print(f"Joint target: {'pass' if traffic and speed else 'miss'} (traffic={traffic}, speed={speed})")


def camera(directories, output):
    if len(directories) != 1:
        raise ValueError("camera analysis expects one complete secondary run")
    manifest, = matched_run_metadata(directories)
    if manifest.get("ray_kind") != "camera":
        raise ValueError("camera analysis requires camera-ray measurements")
    rows = load_rows(directories[0])
    seed, = {int(row["seed"]) for row in rows}
    lookup = keyed(rows)
    contrasts = (("tuned_msah4", "stock_msah4"), ("finalist", "tuned_msah4"), ("finalist", "matched_msah4"))
    output.mkdir(parents=True)
    with (output / "camera.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scene", "variant", "baseline", "dram_change_pct", "kernel_time_change_pct"))
        for scene in EVALUATION:
            for variant, baseline in contrasts:
                changes = []
                for metric in METRICS:
                    ratios = [float(lookup[scene, variant, seed, trial][metric]) /
                              float(lookup[scene, baseline, seed, trial][metric]) for trial in range(1, 4)]
                    changes.append(100 * (statistics.median(ratios) - 1))
                writer.writerow((scene, variant, baseline, *changes))
    print(f"Camera comparison complete across {len(EVALUATION)} scenes (descriptive medians from seed {seed})")


def treelet_study(directories, output, frozen=None):
    confirm = frozen is not None
    scenes = EVALUATION if confirm else CALIBRATION
    seeds = TREELET_CONFIRMATION_SEEDS if confirm else (TREELET_CALIBRATION_SEED,)
    profile_rounds, timing_rounds = (7, 9) if confirm else (3, 3)
    manifests = matched_run_metadata(directories)
    ordered_runs = {manifest["seed"]: (directory, manifest) for directory, manifest in zip(directories, manifests)}
    if set(ordered_runs) != set(seeds) or len(directories) != len(seeds):
        raise ValueError(f"treelet study requires exactly one run for each seed {seeds}")
    first_manifest = ordered_runs[seeds[0]][1]
    configuration = {key: first_manifest[key] for key in (*TREELET_BINARIES, "variants", "normalized_metric")}
    variants = {item["name"]: Variant(**item) for item in configuration["variants"]}
    if set(variants) != set(TREELET_VARIANTS) or len(configuration["variants"]) != len(TREELET_VARIANTS):
        raise ValueError("treelet study requires tuned MSAH, node-only mem4, and both search arms")
    start = variants["tuned_msah4"]
    expected = {
        TREELET_CANDIDATE: replace(start, name=TREELET_CANDIDATE, refine_mib=24, grouped_refine=True, treelet_regroup=True),
        "treelet_cold": replace(start, name="treelet_cold", refine_mib=0, grouped_refine=True, treelet_regroup=True),
        "mem4_tau_0_1": replace(start, name="mem4_tau_0_1", objective="mem4", tau="0.1", node_reuse_only=True),
    }
    if (start.objective != "msah4" or start.build_settings() != start.refinement_start_settings() or
            not start.breadth_first or start.traversal_flags() !=
            ["--compact-nodes", "--grouped-dense-triangles", "--lazy-stack"] or
            any(variants[name] != variant for name, variant in expected.items())):
        raise ValueError("treelet study controls differ from the matched search and traversal settings")
    if confirm:
        frozen_settings = json.loads(frozen.read_text())
        if (frozen_settings.get("study") != "treelet_regroup" or not frozen_settings.get("calibration_passed") or
                any(frozen_settings.get(key) != value for key, value in configuration.items())):
            raise ValueError("confirmation must use the treelet settings and binaries frozen after calibration")

    first_inputs = {}
    ray_hashes = defaultdict(set)
    for seed in seeds:
        directory, manifest = ordered_runs[seed]
        if (any(manifest[key] != value for key, value in configuration.items()) or
                (manifest["ray_kind"], manifest["rays"], manifest["profile_rounds"], manifest["timing_rounds"]) !=
                ("bounce", 1_000_000, profile_rounds, timing_rounds) or not manifest["verify"]):
            raise ValueError(f"run settings differ from the treelet study for seed {seed}")
        for scene in scenes:
            inputs = scene_metadata(directory, scene)
            if (inputs["profile_seed"] != seed or inputs["verification_ray_count"] != 32768 or
                    inputs["brute_force_ray_count"] != 256 or any(
                        inputs["grouped_refine_starts"][name]["sha256"] != inputs["trees_sha256"][start.name]
                        for name in (TREELET_CANDIDATE, "treelet_cold"))):
                raise ValueError(f"unexpected start tree or verification sample for {scene}, seed {seed}")
            for role, offline_seed in (("ranking", REFINE_RANKING_SEED), ("selection", REFINE_SELECTION_SEED)):
                sample = inputs["grouped_refine_samples"][role]
                if (sample["seed"], sample["ray_count"]) != (offline_seed, 131072):
                    raise ValueError(f"unexpected {role} sample for {scene}, seed {seed}")
            reference = first_inputs.setdefault(scene, inputs)
            for key in ("base_sha256", "trees_sha256", "grouped_refine_samples"):
                if inputs[key] != reference[key]:
                    raise ValueError(f"treelet confirmation changed {key} between seeds for {scene}")
            ray_sha = inputs["profile_rays_sha256"]
            if ray_sha in ray_hashes[scene]:
                raise ValueError(f"treelet study reused profiling rays for {scene}")
            ray_hashes[scene].add(ray_sha)

    lookup = keyed(row for directory in directories for row in load_rows(directory))
    expected_keys = {(scene, name, seed, index) for scene in scenes for name in TREELET_VARIANTS
                     for seed in seeds for index in range(1, timing_rounds + 1)}
    if lookup.keys() != expected_keys:
        missing = sorted(expected_keys - lookup.keys())
        raise ValueError(f"incomplete treelet pairs or unexpected rows, missing {missing[:4]}. Check verification logs")
    for key, row in lookup.items():
        profile = key[-1] <= profile_rounds
        if (int(row["rays"]) != 1_000_000 or not float(row["mean_ms"]) > 0 or
                bool(row["dram_read_bytes"]) != profile or (profile and not int(row["dram_read_bytes"]) > 0)):
            raise ValueError(f"incomplete or invalid treelet measurement {key}")

    output.mkdir(parents=True, exist_ok=True)
    effects = {}
    with (output / "paired_effects.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scene", "baseline", "metric", "change_pct", "low_95_pct", "high_95_pct"))
        for scene in scenes:
            for baseline in TREELET_CONTROLS:
                for metric, rounds in zip(METRICS, (profile_rounds, timing_rounds)):
                    if confirm:
                        effect = paired_effect(lookup, scene, TREELET_CANDIDATE, baseline, metric, rounds, seeds)
                    else:
                        ratios = (float(lookup[scene, TREELET_CANDIDATE, seeds[0], i][metric]) /
                                  float(lookup[scene, baseline, seeds[0], i][metric]) for i in range(1, rounds + 1))
                        effect = (100 * (statistics.median(ratios) - 1), None, None)
                    effects[scene, baseline, metric] = effect
                    writer.writerow((scene, baseline, metric, *effect))

    gate_baselines = (start.name,) if confirm else TREELET_CONTROLS
    traffic_scenes = PRIMARY if confirm else ("bistro_exterior",)
    traffic = all(effects[scene, name, METRICS[0]][0] <= -INTERIM_TRAFFIC_TARGET_PCT and
                  (not confirm or effects[scene, name, METRICS[0]][2] < 0)
                  for scene in traffic_scenes for name in gate_baselines)
    time_index = 2 if confirm else 0
    speed = all(effects[scene, name, METRICS[1]][time_index] <= 1 for scene in scenes for name in gate_baselines)
    passed = traffic and speed
    (output / "decision.json").write_text(json.dumps({
        "passed": passed, "traffic_passed": traffic, "speed_passed": speed,
        "traffic_target_pct": INTERIM_TRAFFIC_TARGET_PCT, "gate_baselines": gate_baselines, "seeds": seeds,
        "run_directories": [str(directory.resolve()) for directory in directories],
    }, indent=2) + "\n")
    if passed and not confirm:
        (output / "frozen.json").write_text(json.dumps({
            "study": "treelet_regroup", "calibration_passed": True, "confirmation_seeds": TREELET_CONFIRMATION_SEEDS,
            **configuration,
        }, indent=2) + "\n")

    aggregate = statistics.mean if confirm else statistics.median
    with (output / "workloads.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scene", "variant", "dram_bytes_per_ray", "kernel_ms", "boxes_per_ray", "triangles_per_ray",
                         "gpu_bvh_bytes", "offline_build_seconds"))
        for scene in scenes:
            for name in TREELET_VARIANTS:
                samples = [lookup[scene, name, seed, index] for seed in seeds for index in range(1, timing_rounds + 1)]
                traffic_per_ray = aggregate(int(row["dram_read_bytes"]) / int(row["rays"])
                                            for row in samples if row["dram_read_bytes"])
                writer.writerow((scene, name, traffic_per_ray, *(aggregate(float(row[metric]) for row in samples)
                                for metric in ("mean_ms", "boxes_per_ray", "tris_tested_per_ray")),
                                samples[0]["tree_bytes"], first_inputs[scene]["build_seconds"][name]))

    stage = "confirmation" if confirm else "calibration"
    with (output / "summary.md").open("w") as handle:
        handle.write(f"# RTX 5070 treelet regrouping {stage}\n\n")
        handle.write(f"Treelet regrouping **{'passed' if passed else 'missed'}** the {stage} gate. "
                     f"Traffic {'passed' if traffic else 'fell short'} and timing "
                     f"{'passed' if speed else 'fell short'}.\n\n")
        if confirm:
            handle.write("Each estimate weights seeds equally and gives a paired 95% bootstrap interval.\n\n")
        else:
            handle.write("Changes are medians of three within-round comparisons with one million bounce rays each. "
                         "Calibration requires 3% fewer Bistro DRAM bytes per ray and a kernel-time increase "
                         "of at most 1% on every scene against both controls.\n\n")
            for name in TREELET_CONTROLS:
                shortfall = INTERIM_TRAFFIC_TARGET_PCT + effects["bistro_exterior", name, METRICS[0]][0]
                if shortfall > 0:
                    handle.write(f"Bistro fell {shortfall:.2f} percentage points short against {name}.\n\n")
            identical = [scene for scene in scenes if len({first_inputs[scene]["trees_sha256"][name]
                                                          for name in (*TREELET_CONTROLS, TREELET_CANDIDATE)}) == 1]
            if identical:
                handle.write(f"Both searches returned byte-identical tuned MSAH trees on {', '.join(identical)}. "
                             "The measured DRAM variation there occurred on identical tree and ray bytes.\n\n")
            if not passed:
                handle.write("The study stopped at calibration.\n\n")
        for name in TREELET_CONTROLS:
            handle.write(f"## Against {name}\n\n"
                         "| Scene | DRAM bytes per ray change | Kernel-time change |\n"
                         "| --- | ---: | ---: |\n")
            for scene in scenes:
                fmt = "{:+.2f}% [{:+.2f}%, {:+.2f}%]" if confirm else "{:+.2f}%"
                dram, timing = (fmt.format(*effects[scene, name, metric]) for metric in METRICS)
                handle.write(f"| {scene} | {dram} | {timing} |\n")
            handle.write("\n")
        handle.write("Offline build times reflect work performed in the measured run. Reused trees have zero build time.\n\n")
        handle.write("[Paired effects](paired_effects.csv) · [Per-variant measurements](workloads.csv) · "
                     "[Gate decision](decision.json)\n")
    print(f"Treelet {stage}: {'pass' if passed else 'miss'} (traffic={traffic}, timing={speed})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "confirm", "camera", "treelet-calibrate", "treelet-confirm"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--confirmation-seeds", nargs=3, type=int, default=CONFIRM_SEEDS)
    parser.add_argument("--traffic-target-pct", type=float, default=INTERIM_TRAFFIC_TARGET_PCT)
    parser.add_argument("--representation-ablation", action="store_true", help="verify the MSAH tree stays identical")
    parser.add_argument("--frozen", type=Path, help="treelet configuration frozen by treelet-calibrate")
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if not 0 < args.traffic_target_pct < 100:
        parser.error("traffic savings target must be between 0 and 100 percent")
    if args.mode == "select":
        select(args.runs, args.output, args.traffic_target_pct)
    elif args.mode == "camera":
        camera(args.runs, args.output)
    elif args.mode == "treelet-calibrate":
        treelet_study(args.runs, args.output)
    elif args.mode == "treelet-confirm":
        if args.frozen is None:
            parser.error("treelet-confirm requires --frozen from a passing calibration")
        treelet_study(args.runs, args.output, args.frozen)
    else:
        if len(set(args.confirmation_seeds)) != 3 or any(seed <= 0 for seed in args.confirmation_seeds):
            parser.error("confirmation requires three distinct positive seeds")
        confirmation(args.runs, args.output, args.confirmation_seeds, args.traffic_target_pct, args.representation_ablation)


if __name__ == "__main__":
    main()
