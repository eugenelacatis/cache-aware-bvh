#!/usr/bin/env python3
"""Compare two benchmark result directories (old vs. rerun) and flag DRAM/timing drift."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable


def norm_tag(tag: str) -> str:
    if tag.startswith("mem4_"):
        _, src, tau = tag.split("_", 2)
        src = "meas" if src.startswith("meas") else src
        return f"mem4_{src}_{float(tau):g}"
    return tag


def load_timing_map(csv_path: Path) -> dict[tuple[str, str, str, str], dict[str, float]]:
    rows: dict[tuple[str, str, str, str], dict[str, float]] = {}
    if not csv_path.exists():
        return rows
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            if ":" in r["scene"] and "kind" not in r:
                scene, tag = r["scene"].split(":", 1)
                ray_kind, mode = "bounce", "closest"
            elif ":" in r["scene"]:
                scene, tag = r["scene"].split(":", 1)
                ray_kind, mode = r.get("ray_kind", "bounce"), r.get("mode", "closest")
            else:
                scene = r["scene"]
                kind = r["kind"]
                if kind in ("sah2", "sah4", "msah4"):
                    tag = kind
                else:
                    src = "meas" if r["p_source"].startswith("meas") else r["p_source"]
                    tag = f"mem4_{src}_{float(r['tau']):g}"
                ray_kind, mode = r["ray_kind"], r["mode"]
            rows[(scene, tag, ray_kind, mode)] = {
                "mean_ms": float(r["mean_ms"]),
                "rays": float(r["rays"]),
                "mismatches": float(r.get("mismatches", 0)),
            }
    return rows


def load_ncu_map(csv_path: Path) -> dict[tuple[str, str, str, str, str], float]:
    rows: dict[tuple[str, str, str, str, str], float] = {}
    if not csv_path.exists():
        return rows
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            key = (r["scene"], norm_tag(r["tree_tag"]), r["ray_kind"], r["mode"], r["metric_name"])
            rows[key] = float(r["metric_value"])
    return rows


def pct_delta(old: float, new: float) -> float:
    if old == 0.0:
        return 0.0 if new == 0.0 else float("inf")
    return (new / old - 1.0) * 100.0


def compare_pair(
    old_dir: Path,
    new_dir: Path,
    timing_name: str,
    ncu_name: str,
    threshold_pct: float,
) -> tuple[list[str], int, int]:
    old_t = load_timing_map(old_dir / timing_name)
    new_t = load_timing_map(new_dir / timing_name)
    old_n = load_ncu_map(old_dir / ncu_name)
    new_n = load_ncu_map(new_dir / ncu_name)

    shared = sorted(set(old_t) & set(new_t))
    if not shared:
        return [], 0, 0

    lines = [
        f"\n=== {timing_name} ({len(shared)} matched rows, drift threshold +/-{threshold_pct:.1f}%) ===",
        f"{'Scene':<16} {'Tag':<22} {'Ray/Mode':<15} {'Old ms':>8} {'New ms':>8} {'dTime':>8} {'Old B/r':>8} {'New B/r':>8} {'dDRAM':>8} {'Flag'}",
    ]
    flagged = 0
    for key in shared:
        scene, tag, rk, md = key
        ot, nt = old_t[key], new_t[key]
        dt = pct_delta(ot["mean_ms"], nt["mean_ms"])
        od_raw = old_n.get((scene, tag, rk, md, "dram__bytes_read.sum"))
        nd_raw = new_n.get((scene, tag, rk, md, "dram__bytes_read.sum"))
        od = None if od_raw is None else od_raw / ot["rays"]
        nd = None if nd_raw is None else nd_raw / nt["rays"]
        dd = None if (od is None or nd is None) else pct_delta(od, nd)

        reasons = []
        if abs(dt) > threshold_pct:
            reasons.append("TIME")
        if dd is not None and abs(dd) > threshold_pct:
            reasons.append("DRAM")
        if nt["mismatches"] > 0:
            reasons.append("MISMATCH")
        if reasons:
            flagged += 1

        od_s = "--" if od is None else f"{od:.1f}"
        nd_s = "--" if nd is None else f"{nd:.1f}"
        dd_s = "--" if dd is None else f"{dd:+.2f}%"
        flag_s = ",".join(reasons) if reasons else "OK"
        lines.append(
            f"{scene:<16} {tag:<22} {rk + '/' + md:<15} "
            f"{ot['mean_ms']:>8.3f} {nt['mean_ms']:>8.3f} {dt:>+7.2f}% "
            f"{od_s:>8} {nd_s:>8} {dd_s:>8} {flag_s}"
        )
    return lines, len(shared), flagged


def run_cli(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diff two benchmark result directories (old vs. rerun).")
    parser.add_argument("old_dir", type=Path, help="Baseline results directory (e.g. results/rtx2070s_wsl)")
    parser.add_argument("new_dir", type=Path, help="Rerun results directory (e.g. results/rtx2070s_rerun)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.0,
        help="Flag rows whose timing or DRAM delta exceeds +/-THRESHOLD percent (default: 2.0)",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit non-zero if any matched row exceeds --threshold or has mismatches",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    total_rows = 0
    total_flagged = 0
    for timing_name, ncu_name in [
        ("gpu_timing.csv", "ncu_metrics.csv"),
        ("harsha_method_timing.csv", "harsha_method_ncu.csv"),
    ]:
        lines, matched, flagged = compare_pair(
            args.old_dir, args.new_dir, timing_name, ncu_name, args.threshold
        )
        for line in lines:
            print(line)
        total_rows += matched
        total_flagged += flagged

    if total_rows == 0:
        print(f"error: no matching benchmark rows found between {args.old_dir} and {args.new_dir}")
        return 1

    print(f"\nSummary: {total_rows} matched rows, {total_flagged} flagged (> +/-{args.threshold:.1f}% or mismatch).")
    return 1 if (args.fail_on_drift and total_flagged > 0) else 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
