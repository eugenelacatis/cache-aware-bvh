"""Validate a stopped Track 1 run before the launcher appends any measurements."""
import csv
from pathlib import Path
import sys

from ncu_metrics import DRAM_METRICS, OTHER_METRICS


def read(path):
    if not path.read_bytes().endswith(b"\n"):
        raise ValueError(f"Incomplete last row in {path}")
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def tag(row):
    if row["kind"] != "mem4":
        return row["kind"]
    source = {"sa": "sa", "measured": "meas"}[row["p_source"]]
    return f"mem4_{source}_{float(row['tau']):.4g}"


def checkpoint(folder, work):
    scenes = {}
    trees = {}
    for row in read(folder / "tree_metrics.csv"):
        scene, layout = row["scene"], tag(row)
        name = layout.replace("mem4_sa_", "mem4_")
        tree = work / f"{scene}_{name}.bvh"
        if (scene, layout) in trees or tree.stat().st_size != int(row["total_bytes"]):
            raise ValueError(f"Duplicate or changed tree {tree}")
        trees[scene, layout] = tree
        scenes.setdefault(scene, set()).add(layout)
    for scene, layouts in scenes.items():
        if len(layouts) != 12:
            raise ValueError(f"Cannot resume during tree construction for {scene}")
        for ray_kind in ("isotropic", "bounce", "camera"):
            if (work / f"{scene}_{ray_kind}.rays").stat().st_size != 32 + 32 * 1_000_000:
                raise ValueError(f"Unexpected ray file for {scene}/{ray_kind}")
    timed = set()
    for row in read(folder / "gpu_timing.csv"):
        key = row["scene"], tag(row), row["ray_kind"], row["mode"]
        if (key in timed or trees.get(key[:2]) != Path(row["tree_path"])
                or row["rays"] != "1000000" or row["mismatches"] != "0"
                or not 0 < float(row["mean_ms"]) < float("inf")):
            raise ValueError(f"Inconsistent timing {key}")
        timed.add(key)
    metrics = {}
    for row in read(folder / "ncu_metrics.csv"):
        key = row["scene"], row["tree_tag"], row["ray_kind"], row["mode"]
        names = metrics.setdefault(key, set())
        if key not in timed or row["metric_name"] in names:
            raise ValueError(f"Duplicate or unmatched counter {key}")
        names.add(row["metric_name"])
    if any(names != set(DRAM_METRICS + OTHER_METRICS) for names in metrics.values()):
        raise ValueError("Partial Nsight capture. Saved files left unchanged.")
    return scenes, timed, metrics


if __name__ == "__main__":
    scenes, timed, metrics = checkpoint(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Reusing {len(timed)} timings and {len(metrics)} Nsight captures", file=sys.stderr)
    for name in scenes:
        print("built", name)
    for key in sorted(timed):
        print("profiled" if key in metrics else "timed", "/".join(key))
