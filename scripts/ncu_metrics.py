"""Select Nsight counters and export them under the benchmark's CSV names."""

import argparse
import csv
import math
import sys


DRAM_METRICS = ("dram__bytes_read.sum", "dram__sectors_read.sum")
BLACKWELL_DRAM_METRICS = ("dram__bytes_op_read.sum", "dram__sectors_op_read.sum")
OTHER_METRICS = (
    "lts__t_sector_hit_rate.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
)
ALIASES = dict(zip(BLACKWELL_DRAM_METRICS, DRAM_METRICS))
METRIC_COLUMNS = ("Metric Name", "Metric Unit", "Metric Value")


def select_metrics(lines):
    available = {fields[0] for line in lines if (fields := line.split())}
    for pair in (DRAM_METRICS, BLACKWELL_DRAM_METRICS):
        if available.issuperset(pair):
            return (*pair, *OTHER_METRICS)
    raise ValueError("target GPU exposes neither supported Nsight DRAM read counter pair")


def format_metrics(lines, workload, requested):
    indices = None
    results = {}
    for row in csv.reader(lines):
        if all(column in row for column in METRIC_COLUMNS):
            indices = [row.index(column) for column in METRIC_COLUMNS]
            continue
        if indices is None or len(row) <= max(indices):
            continue
        name, unit, value = (row[index] for index in indices)
        if name not in requested:
            continue
        if name in results:
            raise ValueError(f"multiple Nsight rows for {name}")
        value = value.strip().replace(",", "")
        try:
            numeric = float(value)
        except ValueError:
            raise ValueError(f"invalid value for {name}: {value!r}") from None
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError(f"invalid value for {name}: {value!r}")
        results[name] = (*workload, ALIASES.get(name, name), unit, value)

    missing = [name for name in requested if name not in results]
    if missing:
        raise ValueError(f"missing Nsight rows for {', '.join(missing)}")
    return [results[name] for name in requested]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("select")
    formatter = commands.add_parser("format")
    for name in ("scene", "tree_tag", "ray_kind", "mode", "metrics"):
        formatter.add_argument(name)
    args = parser.parse_args()

    try:
        if args.command == "select":
            print(",".join(select_metrics(sys.stdin)))
        else:
            workload = (args.scene, args.tree_tag, args.ray_kind, args.mode)
            rows = format_metrics(sys.stdin, workload, args.metrics.split(","))
            csv.writer(sys.stdout, lineterminator="\n").writerows(rows)
    except (ValueError, csv.Error) as error:
        parser.exit(1, f"Nsight Compute: {error}\n")


if __name__ == "__main__":
    main()
