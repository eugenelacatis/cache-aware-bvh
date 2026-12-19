import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_5070_refresh as report
import plot_deck


def test_track1_coverage():
    timings = report.track1(ROOT / "results/rtx5070-refresh")
    assert len(timings) == 384
    assert sum(scene == "bistro" for scene, _, _ in timings) == 48


def test_published_refresh_uses_original_bistro_baseline():
    # The matched run used the same tree and measured different timings and counters.
    timings = report.track1_timings(report.TRACK1_5070)
    baseline, counters = plot_deck.load_baseline(plot_deck.TRACK1_5070)
    assert timings["bistro", "msah4", ("bounce", "closest")] == 17.107098
    assert baseline["bistro", "msah4"]["ms"] == 17.107098
    assert counters["bistro", "msah4", "dram__bytes_read.sum"] == 881_530_368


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


def test_bistro_track2_matches_2070s_workloads_and_has_all_counters():
    folder = ROOT / "docs/data/rtx5070-bistro"
    measured = plot_deck.load_method(folder)
    reference = plot_deck.load_method(ROOT / "docs/data/rtx2070s_v2")
    assert set(measured) == {("bistro", arm) for arm in report.ARMS}
    for key, row in measured.items():
        for field in ("rays", "warmup", "iters", "mib", "boxes", "tris"):
            assert row[field] == reference[key][field]

    counters = report.rows(folder / "method_ncu.csv")
    metrics = (*report.DRAM_METRICS, *report.OTHER_METRICS)
    assert len(counters) == len(measured) * len(metrics)
    assert {(r["scene"], r["tree_tag"], r["metric_name"]) for r in counters} == {
        (scene, arm, metric) for scene, arm in measured for metric in metrics
    }


@pytest.mark.parametrize("archive,bistro_bytes", [
    ("rtx5070-refresh-track1", 881_530_368),
    ("rtx5070_v2", 884_762_624),
])
def test_track1_profile_includes_bistro_and_rejects_incomplete_capture(tmp_path, archive, bistro_bytes):
    folder = ROOT / "docs/data" / archive
    timings = report.track1_timings(folder)
    counters = report.track1_counters(folder, timings)
    assert len(counters) == 384
    assert sum(s == "bistro" for s, _, _ in counters) == 48
    assert counters["bistro", "msah4", ("bounce", "closest")]["dram__bytes_read.sum"] == bistro_bytes
    (tmp_path / "tree_metrics.csv").write_bytes((folder / "tree_metrics.csv").read_bytes())
    lines = (folder / "ncu_metrics.csv").read_text().splitlines(keepends=True)
    (tmp_path / "ncu_metrics.csv").write_text("".join(lines[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        report.track1_counters(tmp_path, timings)
