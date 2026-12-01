"""Print a compact comparison from the benchmark report data."""

import os
import sys


METRICS = (
    ("dram", "DRAM traffic (B/ray)", 1),
    ("throughput", "Throughput (Mray/s)", 1),
    ("treeMiB", "BVH size (MiB)", 1),
    ("l2Ratio", "BVH size / L2 (x)", 2),
    ("leafMean", "Triangles per leaf", 2),
    ("boxes", "Box tests per ray", 1),
    ("triangles", "Triangle tests per ray", 1),
    ("l2Hit", "L2 sector hit rate (%)", 2),
    ("stall", "Long-scoreboard stalls (%)", 2),
)


def print_summary(data, *, scene=None, ray_kind=None, mode=None, stream=None):
    """Print one workload, preferring Sponza bounce rays in closest-hit mode."""
    if stream is None:
        stream = sys.stdout
    rows = data["rows"]
    filters = {"scene": scene, "rayKind": ray_kind, "mode": mode}
    workloads = [row for row in rows if all(
        value is None or row[key] == value for key, value in filters.items()
    )]
    if not workloads:
        requested = " / ".join(value for value in filters.values() if value is not None)
        available = "; ".join(
            f"{label}: {', '.join(dict.fromkeys(row[key] for row in rows))}"
            for key, label in (("scene", "scenes"), ("rayKind", "rays"), ("mode", "modes"))
        )
        raise ValueError(f"no workload matches {requested!r}; available {available}")

    workload = min(workloads, key=lambda row: (
        row["scene"] != "sponza", row["rayKind"] != "bounce", row["mode"] != "closest",
    ))
    variants = {row["variant"]: row["metrics"] for row in workloads if all(
        row[key] == workload[key] for key in filters
    )}
    preferred = ("sah4", "msah4", "mem4_meas_0.01")
    memory_aware = (variant for variant in variants if variant.startswith("mem4_"))
    ordering = dict.fromkeys((*preferred, *memory_aware, *variants))
    selected = [variant for variant in ordering if variant in variants][:3]
    headers = {"sah2": "SAH2", "sah4": "SAH4", "msah4": "MSAH-cost"}
    notes = []
    for variant in selected:
        if variant.startswith("mem4_"):
            _, source, tau = variant.split("_")
            headers[variant] = f"mem4 {source} {tau}"
    if any(variant.startswith("mem4_") for variant in selected):
        notes.append("mem4: sa = surface area, meas = measured; numbers are tau.")

    color = stream.isatty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"

    def heading(text):
        return f"\033[1;36m{text}\033[0m" if color else text

    width = max(14, *(len(headers.get(key, key)) for key in selected))
    label_width = max(len(label) for _, label, _ in METRICS)
    rule = "-" * (label_width + (width + 2) * len(selected))
    table = [f"{'Metric':<{label_width}}" + "".join(
        f"  {headers.get(variant, variant):>{width}}" for variant in selected
    ), rule]
    missing = False
    for metric, label, digits in METRICS:
        cells = []
        for variant in selected:
            value = variants[variant][metric]
            if value is None:
                cells.append("--")
                missing = True
            else:
                cells.append(f"{value:,.{digits}f}")
        table.append(f"{label:<{label_width}}" + "".join(f"  {cell:>{width}}" for cell in cells))

    if missing:
        notes.append("-- = unavailable for this run.")
    scene_count = len({row["scene"] for row in rows})
    print(heading("BENCHMARK SUMMARY"), file=stream)
    print(f"{data['gpu']}  |  L2 {data['l2MiB']:g} MiB  |  {scene_count} scenes, {len(rows)} workloads",
          file=stream)
    print(f"{workload['scene']}  |  {workload['rayKind']} rays, {workload['mode']}-hit", file=stream)
    print(file=stream)
    print(heading(table[0]), *table[1:], *notes, sep="\n", file=stream)
