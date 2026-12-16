import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_5070_refresh as report


def test_track1_coverage():
    timings = report.track1(ROOT / "results/rtx5070-refresh")
    assert len(timings) == 384
    assert sum(scene == "bistro" for scene, _, _ in timings) == 48


@pytest.mark.parametrize("field,value", [
    ("mean_ms", "nan"), ("mean_ms", "0"), ("mismatches", "1"),
    ("tree_bytes", "0"), ("rays", "12"), ("gpu_name", "other"),
])
def test_reject_invalid_measurements(field, value):
    row = {"mean_ms": "1", "tree_bytes": "64", field: value}
    with pytest.raises(ValueError):
        report.check(row)


def test_paired_savings_use_per_round_baseline():
    rows = [{"arm": name, "round": i, "mean_ms": ms, "tree_bytes": 64}
            for i, times in enumerate([(2, 1), (20, 18), (8, 10)], 1)
            for name, ms in zip(("stock", "test"), times)]
    result, = [r for r in report.paired(rows, "stock", 3, "arm") if r["arm"] == "test"]
    assert result["median_saved_pct"] == 10
    assert result["min_saved_pct"] == -25
    assert result["max_saved_pct"] == 50
    with pytest.raises(ValueError, match="Duplicate"):
        list(report.paired(rows + rows[:1], "stock", 3, "arm"))
    with pytest.raises(ValueError, match="Missing"):
        list(report.paired(rows[:-1], "stock", 3, "arm"))


def test_grouping_skips_only_identical_inputs():
    arms = [dict(arm=a, tree_sha256="tree", rays_sha256="rays", flags="same", profile_as="baseline")
            for a in ("baseline", "rebuild_cold", "rebuild_cache24")]
    report.verify_aliases(arms, 3)
    for key in ("tree_sha256", "flags", "rays_sha256"):
        with pytest.raises(ValueError):
            report.verify_aliases([*arms[:2], dict(arms[2], **{key: "changed"})], 3)
