"""Unit tests for tools/diff_benchmarks.py."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import diff_benchmarks


def test_mem4_layout_and_numeric_tree_tags_are_distinct():
    assert diff_benchmarks.norm_tag("mem4_sibling_direct") == "mem4_sibling_direct"
    assert diff_benchmarks.norm_tag("mem4_sa_0.010") == "mem4_sa_0.01"
    row = {"kind": "mem4", "p_source": "measured", "tau": "1e-3"}
    assert diff_benchmarks.timing_tag(row) == diff_benchmarks.norm_tag("mem4_meas_0.0010") == "mem4_meas_0.001"


def write_method(gpu_dir: Path, ms: float, dram_bpr: float) -> None:
    gpu_dir.mkdir(parents=True, exist_ok=True)
    rays = 1_000_000
    with (gpu_dir / "method_timing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "rays", "mean_ms", "std_ms", "tree_bytes", "mismatches"])
        w.writerow(["dragon:compact_grouped", rays, ms, 0.1, 41_800_000, 0])
    with (gpu_dir / "method_ncu.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "tree_tag", "ray_kind", "mode", "metric_name", "metric_unit", "metric_value"])
        w.writerow(["dragon", "compact_grouped", "bounce", "closest", "dram__bytes_read.sum", "byte", dram_bpr * rays])


def test_diff_within_threshold_passes(tmp_path: Path) -> None:
    old_d, new_d = tmp_path / "old", tmp_path / "new"
    write_method(old_d, ms=15.70, dram_bpr=751.6)
    write_method(new_d, ms=15.80, dram_bpr=755.0)
    rc = diff_benchmarks.run_cli([str(old_d), str(new_d), "--threshold", "2.0", "--fail-on-drift"])
    assert rc == 0


def test_diff_flags_dram_and_time_drift(tmp_path: Path) -> None:
    old_d, new_d = tmp_path / "old", tmp_path / "new"
    write_method(old_d, ms=15.70, dram_bpr=751.6)
    write_method(new_d, ms=17.50, dram_bpr=820.0)
    rc = diff_benchmarks.run_cli([str(old_d), str(new_d), "--threshold", "2.0", "--fail-on-drift"])
    assert rc == 1
