#!/usr/bin/env python3
"""Recompute the five-run RTX 2070 Super Track 2 medians from the archived CSVs.

Run 1 is the top-level folder (timing plus one Nsight Compute pass). Runs 2-5
are the timing-only repeats in rep2/ to rep5/. Each time change is computed
against stock (or another arm) in the same run, then the median is taken over
runs. Prints the rows of the 2070S Track 2 table in docs/report_ieee.tex, then the
paired changes the report text quotes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median

if __package__:
    from . import plot_deck
    from .track2 import COMPACT, DIRECT, MEM4, PREP, STOCK
else:
    import plot_deck
    from track2 import COMPACT, DIRECT, MEM4, PREP, STOCK

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "data" / "rtx2070s_v2"
SCENES = ("dragon", "sponza", "sponza_2x2x1", "bistro")
TABLE_ARMS = (STOCK, COMPACT, PREP, DIRECT)
ALL_ARMS = TABLE_ARMS + (MEM4,)


def load_runs(data_dir: Path) -> tuple[dict, list[dict]]:
    """Return run 1 with its Nsight counters, and the timing of every run."""
    profiled = plot_deck.load_method(data_dir)
    reps = sorted(p for p in data_dir.glob("rep*") if p.is_dir())
    runs = [plot_deck.load_method(data_dir, timing_only=True)]
    runs += [plot_deck.load_method(p, timing_only=True) for p in reps]
    keys = {(s, a) for s in SCENES for a in ALL_ARMS}
    for i, run in enumerate(runs, 1):
        missing = keys - run.keys()
        if missing:
            raise ValueError(f"run {i} is missing {sorted(missing)}")
    missing = keys - profiled.keys()
    if missing:
        raise ValueError(f"run 1 has no Nsight counters for {sorted(missing)}")
    return profiled, runs


def paired(runs: list[dict], scene: str, arm: str, base: str) -> list[float]:
    """Per-run percent change of arm against base in the same run."""
    return [100 * (r[scene, arm]["ms"] / r[scene, base]["ms"] - 1) for r in runs]


def tex(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def table_rows(profiled: dict, runs: list[dict]) -> list[str]:
    lines = []
    for scene in SCENES:
        if lines:
            lines.append(r"\midrule")
        stock_dram = profiled[scene, STOCK]["dram"]
        for arm in TABLE_ARMS:
            p = profiled[scene, arm]
            ms = median(r[scene, arm]["ms"] for r in runs)
            dt = median(paired(runs, scene, arm, STOCK))
            dd = 100 * (p["dram"] / stock_dram - 1)
            lines.append(
                f"{tex(scene)} & {tex(arm):<34} & {p['mib']:5.1f} & {p['dram']:6.1f} & "
                f"{dd:+6.2f}\\% & {ms:6.3f} & {dt:+5.1f}\\% & {p['l2']:.1f}\\% & {p['stall']:.1f}\\% \\\\"
            )
    return lines


def change_rows(runs: list[dict]) -> list[str]:
    def fmt(values: list[float]) -> str:
        return f"{median(values):+6.1f}% [{min(values):+6.1f}, {max(values):+6.1f}]"

    lines = [f"{'scene':<14} {'arm':<22} {'median ms':>9}  {'time vs stock':<24} {'time vs compact':<24}"]
    for scene in SCENES:
        for arm in ALL_ARMS:
            ms = median(r[scene, arm]["ms"] for r in runs)
            lines.append(f"{scene:<14} {arm:<22} {ms:9.3f}  "
                         f"{fmt(paired(runs, scene, arm, STOCK)):<24} {fmt(paired(runs, scene, arm, COMPACT)):<24}")
        lines.append(f"{scene:<14} {'prepared -> direct':<22} {'':9}  {fmt(paired(runs, scene, DIRECT, PREP))}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR,
                    help="run 1 folder with rep*/ subfolders (default: docs/data/rtx2070s_v2)")
    args = ap.parse_args()
    profiled, runs = load_runs(args.data_dir)
    print(f"% Table tab:track2-2070s rows from {len(runs)} runs in {args.data_dir}")
    print("\n".join(table_rows(profiled, runs)))
    print(f"\nPaired time changes, median [min, max] over {len(runs)} runs")
    print("\n".join(change_rows(runs)))


if __name__ == "__main__":
    main()
