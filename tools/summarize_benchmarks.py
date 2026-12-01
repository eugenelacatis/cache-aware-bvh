"""Print a terminal summary from a GPU benchmark directory."""

import argparse
import csv
import math
from pathlib import Path

from benchmark_terminal import print_summary


MIB = 1024**2
TIMING_FIELDS = (
    "gpu_name l2_bytes scene kind p_source tau ray_kind mode rays tris tree_bytes "
    "mrays_per_s boxes_per_ray tris_tested_per_ray mean_ms std_ms"
).split()
TREE_FIELDS = "scene kind p_source tau mean_leaf_tris max_depth".split()
NCU_FIELDS = "scene tree_tag ray_kind mode metric_name metric_unit metric_value".split()
NCU_METRICS = {
    "dram__bytes_read.sum": ("dram", "byte"),
    "dram__bytes_op_read.sum": ("dram", "byte"),
    "lts__t_sector_hit_rate.pct": ("l2Hit", "%"),
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": ("stall", "%"),
}


def csv_rows(path, fields, *, optional=False):
    if optional and (not path.exists() or not path.stat().st_size):
        return
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError(f"{path}: duplicate CSV columns")
        missing = sorted(set(fields) - set(columns))
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(missing)}")
        for row in reader:
            line = f"{path}:{reader.line_num}"
            if None in row or any(row[field] is None for field in fields):
                raise ValueError(f"{line}: invalid column count")
            yield row, line


def number(row, field, line, *, integer=False, minimum=0):
    value = row[field]
    try:
        parsed = int(value) if integer else float(value)
    except ValueError:
        raise ValueError(f"{line}: invalid {field} value {value!r}") from None
    if not math.isfinite(parsed) or parsed < minimum:
        raise ValueError(f"{line}: invalid {field} value {value!r}")
    return parsed


def variant(row, line):
    kind = row["kind"]
    if kind != "mem4":
        return kind
    sources = {"sa": "sa", "measured": "meas"}
    if row["p_source"] not in sources:
        raise ValueError(f"{line}: invalid memory-aware probability source")
    tau = number(row, "tau", line)
    # The C++ writer stores tau as float32 before printing it into the CSV.
    return f"mem4_{sources[row['p_source']]}_{tau:.6g}"


def add_unique(rows, key, data, line):
    if not all(key):
        raise ValueError(f"{line}: missing workload identifier")
    if key in rows:
        raise ValueError(f"{line}: duplicate benchmark row for {', '.join(key)}")
    rows[key] = data


def read_trees(directory):
    trees = {}
    for row, line in csv_rows(directory / "tree_metrics.csv", TREE_FIELDS, optional=True):
        key = (row["scene"], variant(row, line))
        stats = {
            "leafMean": number(row, "mean_leaf_tris", line),
            "depth": number(row, "max_depth", line, integer=True),
        }
        add_unique(trees, key, stats, line)
    return trees


def read_profiles(directory):
    profiles = {}
    fields = ("scene", "tree_tag", "ray_kind", "mode")
    for row, line in csv_rows(directory / "ncu_metrics.csv", NCU_FIELDS, optional=True):
        metric = NCU_METRICS.get(row["metric_name"])
        if metric is None:
            continue
        name, unit = metric
        if row["metric_unit"].strip().lower().removesuffix("s") != unit:
            raise ValueError(f"{line}: expected {unit!r} units for {row['metric_name']}")
        key = tuple(row[field] for field in fields) + (name,)
        value = number(row, "metric_value", line)
        if unit == "%" and value > 100:
            raise ValueError(f"{line}: percentage exceeds 100")
        add_unique(profiles, key, value, line)
    return profiles


def load_benchmarks(directory):
    trees = read_trees(directory)
    profiles = read_profiles(directory)
    workloads = {}
    gpu, l2 = None, None
    for row, line in csv_rows(directory / "gpu_timing.csv", TIMING_FIELDS):
        current_gpu = row["gpu_name"].strip()
        current_l2 = number(row, "l2_bytes", line, integer=True, minimum=1)
        if not current_gpu:
            raise ValueError(f"{line}: missing GPU name")
        if gpu is None:
            gpu, l2 = current_gpu, current_l2
        elif (gpu, l2) != (current_gpu, current_l2):
            raise ValueError(f"{line}: GPU and L2 capacity must match the other rows")

        scene, tree_variant, ray_kind, mode = key = (
            row["scene"], variant(row, line), row["ray_kind"], row["mode"],
        )
        tree_size = number(row, "tree_bytes", line, integer=True, minimum=1)
        triangles = number(row, "tris", line, integer=True, minimum=1)
        rays = number(row, "rays", line, integer=True, minimum=1)
        dram_bytes = profiles.get((*key, "dram"))
        tree = trees.get(key[:2], {})
        metrics = {
            "throughput": number(row, "mrays_per_s", line),
            "dram": None if dram_bytes is None else dram_bytes / rays,
            "treeMiB": tree_size / MIB,
            "l2Ratio": tree_size / current_l2,
            "boxes": number(row, "boxes_per_ray", line),
            "triangles": number(row, "tris_tested_per_ray", line),
            "l2Hit": profiles.get((*key, "l2Hit")),
            "stall": profiles.get((*key, "stall")),
            "leafMean": tree.get("leafMean"),
            "bytesPerTriangle": tree_size / triangles,
            "depth": tree.get("depth"),
            "time": number(row, "mean_ms", line),
            "timeStd": number(row, "std_ms", line),
        }
        add_unique(workloads, key, {
            "scene": scene, "variant": tree_variant, "rayKind": ray_kind, "mode": mode,
            "metrics": metrics,
        }, line)
    if not workloads:
        raise ValueError(f"{directory / 'gpu_timing.csv'}: no benchmark rows")
    return {"gpu": gpu, "l2MiB": l2 / MIB, "rows": list(workloads.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/rtx5070"),
                        help="directory containing the benchmark CSV files")
    parser.add_argument("--scene", help="scene to compare, such as sponza_large")
    parser.add_argument("--ray-kind", help="ray workload, such as bounce or camera")
    parser.add_argument("--mode", choices=("all", "closest"), help="traversal mode")
    args = parser.parse_args()
    try:
        data = load_benchmarks(args.results_dir)
        print_summary(data, scene=args.scene, ray_kind=args.ray_kind, mode=args.mode)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
