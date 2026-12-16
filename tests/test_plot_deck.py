"""Unit tests for the RTX 5070 Track 2 and matched-pressure charts in tools/plot_deck.py."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import plot_deck


def write_method_csvs(gpu_dir: Path, entries: list[tuple[str, str, float, float, float]]) -> None:
    """Write synthetic harsha_method_timing.csv and harsha_method_ncu.csv.

    Each entry is (scene, arm, mean_ms, dram_bpr, l2_hit_pct).
    """
    gpu_dir.mkdir(parents=True, exist_ok=True)
    rays = 1_000_000
    with (gpu_dir / "harsha_method_timing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "rays", "mean_ms", "std_ms", "tree_bytes"])
        for scene, arm, ms, _, _ in entries:
            w.writerow([f"{scene}:{arm}", rays, ms, 0.1, 60 * 1024 * 1024])
    with (gpu_dir / "harsha_method_ncu.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "tree_tag", "ray_kind", "mode", "metric_name", "metric_unit", "metric_value"])
        for scene, arm, _, dram_bpr, l2 in entries:
            w.writerow([scene, arm, "bounce", "closest", "dram__bytes_read.sum", "byte", dram_bpr * rays])
            w.writerow([scene, arm, "bounce", "closest", "lts__t_sector_hit_rate.pct", "%", l2])
            w.writerow([
                scene,
                arm,
                "bounce",
                "closest",
                "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
                "%",
                35.0,
            ])


def test_plot2b_and_plot6_skip_cleanly_when_missing(tmp_path: Path) -> None:
    out_dir = tmp_path / "plots"
    out_dir.mkdir()
    assert plot_deck.plot2b_track2_5070(res_5070=tmp_path / "missing", out_dir=out_dir) is False
    assert plot_deck.plot6_matched_pressure_2070s_vs_5070(
        res_2070=tmp_path / "m2070", res_5070=tmp_path / "m5070", out_dir=out_dir
    ) is False


def test_plot2b_track2_5070_and_plot6_matched_pressure(tmp_path: Path) -> None:
    plot_deck.setup_style()
    res_2070 = tmp_path / "rtx2070s"
    res_5070 = tmp_path / "rtx5070"
    out_dir = tmp_path / "plots"
    out_dir.mkdir()

    write_method_csvs(res_2070, [
        ("dragon", "stock_msah4", 18.6, 1272.9, 88.9),
        ("dragon", "compact_grouped", 15.7, 751.6, 91.0),
        ("sponza_2x2x1", "stock_msah4", 19.2, 1234.3, 89.2),
        ("sponza_2x2x1", "compact_grouped", 17.8, 788.0, 91.2),
    ])

    arms_5070 = []
    for scene, base_ms, base_d in [
        ("dragon", 6.2, 272.8),
        ("dragon_2x2x2", 8.0, 937.5),
        ("sponza_4x4x2", 8.6, 1080.0),
    ]:
        arms_5070.extend([
            (scene, "stock_msah4", base_ms, base_d, 90.0),
            (scene, "compact_grouped", base_ms * 0.90, base_d * 0.60, 92.5),
            (scene, "sibling_prepared", base_ms * 0.88, base_d * 0.52, 93.0),
            (scene, "harsha_sibling_direct", base_ms * 0.85, base_d * 0.49, 92.0),
            (scene, "mem4_sibling_direct", base_ms * 0.85, base_d * 0.48, 92.1),
        ])
    # Option B1 heavy scene: stock + compact_grouped only
    arms_5070.extend([
        ("dragon_3x3x2", "stock_msah4", 9.8, 1380.0, 84.5),
        ("dragon_3x3x2", "compact_grouped", 8.4, 830.0, 88.2),
    ])
    write_method_csvs(res_5070, arms_5070)

    assert plot_deck.plot2b_track2_5070(res_5070=res_5070, out_dir=out_dir) is True
    p2 = out_dir / "plot2_track2_dram_and_time_5070.png"
    assert p2.exists() and p2.stat().st_size > 10_000

    assert plot_deck.plot6_matched_pressure_2070s_vs_5070(
        res_2070=res_2070, res_5070=res_5070, out_dir=out_dir
    ) is True
    p6 = out_dir / "plot6_matched_pressure_2070s_vs_5070.png"
    assert p6.exists() and p6.stat().st_size > 10_000
    table = p6.with_suffix(".md").read_text()
    assert "| 5070 | dragon_3x3x2 | 1.2× | 1380.0 | 830.0 | 9.800 | 8.400 |" in table
    assert "| 2070S | dragon | 15.0× | 1272.9 | 751.6 | 18.600 | 15.700 |" in table


def test_matched_pressure_requires_each_heavy_counter(tmp_path: Path, monkeypatch) -> None:
    turing = tmp_path / "unavailable"
    monkeypatch.setattr(plot_deck, "RES_2070", turing)
    blackwell = tmp_path / "rtx5070"
    plots = tmp_path / "plots"
    arms = ["stock_msah4", "compact_grouped", "sibling_prepared", "harsha_sibling_direct", "mem4_sibling_direct"]
    write_method_csvs(blackwell, [
        (scene, arm, 8.0, 950.0, 86.0)
        for scene in ("dragon_2x2x2", "sponza_4x4x2", "dragon_3x3x2")
        for arm in (arms[:2] if scene == "dragon_3x3x2" else arms)
    ])
    counters = blackwell / "harsha_method_ncu.csv"
    lines = counters.read_text().splitlines(keepends=True)
    counters.write_text("".join(line for line in lines if "sibling_prepared,bounce,closest,dram__" not in line))
    assert not plot_deck.plot6_matched_pressure_2070s_vs_5070(turing, blackwell, plots)
    assert not (plots / "plot6_matched_pressure_2070s_vs_5070.png").exists()

    counters.write_text(lines[0])
    assert not plot_deck.plot2b_track2_5070(blackwell, plots)
    assert plot_deck.plot6_matched_pressure_2070s_vs_5070(turing, blackwell, plots, timing_only=True)
    preview = (plots / "plot6_matched_pressure_2070s_vs_5070_timing_only.md").read_text()
    assert "18.588 | 15.724" in preview
    assert "Timing only" in preview

    counters.write_text("".join(lines))
    assert plot_deck.plot6_matched_pressure_2070s_vs_5070(turing, blackwell, plots)
    table = (plots / "plot6_matched_pressure_2070s_vs_5070.md").read_text()
    assert "17.0× | 1234.3 | 788.0" in table
    assert "rtx2070s_wsl_findings.md" in table

    timing = blackwell / "harsha_method_timing.csv"
    lines = timing.read_text().splitlines()
    timing.write_text(lines[0] + ",mismatches\n" + lines[1] + ",1\n")
    with pytest.raises(ValueError, match="mismatched"):
        plot_deck.plot6_matched_pressure_2070s_vs_5070(turing, blackwell, plots)


def test_track2_uses_separate_turing_experiments():
    t = plot_deck.track2
    portable = t.published_rows(plot_deck.FINDINGS_2070)
    flags = t.published_rows(plot_deck.FINDINGS_2070, ablation=True)
    assert ("dragon", t.PREP) not in portable
    assert ("dragon", t.STOCK) not in flags
    assert flags["dragon", t.DIRECT]["ms"] == 19.352
    assert portable["dragon", t.DIRECT]["ms"] == 19.825
    assert t.change(flags, "dragon", t.DIRECT, t.PREP, "ms") == pytest.approx(23.96, abs=.01)
    assert t.change(portable, "dragon", t.DIRECT, t.STOCK, "ms") == pytest.approx(6.65, abs=.01)


def test_track2_rebuilds_from_archive_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(plot_deck, "RES_5070", tmp_path / "no-local-csvs")
    monkeypatch.setattr(plot_deck, "OUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["plot_deck.py", "--track2"])
    plot_deck.main()
    assert {p.name for p in tmp_path.iterdir()} == {
        "plot2_track2_dram_and_time_5070.png", "plot2_cross_gpu_comparison.png",
        "plot2_memory_vs_runtime.png", "track2_analysis.md",
    }
    for p in tmp_path.glob("*.png"):
        assert p.read_bytes().startswith(b"\x89PNG") and p.stat().st_size > 10_000
    report = (tmp_path / "track2_analysis.md").read_text()
    assert "5.297 → 4.596 (-13.2%)" in report
    assert "15.612 → 19.352 (+24.0%)" in report
    assert "| RTX 5070 | Dragon | +66.5% | +15.6% | +75.4% | +21.5% |" in report
    t = plot_deck.track2
    for scene in (*t.SHARED, "dragon_2x2x2", "sponza_4x4x2"):
        for label in t.LAYOUTS.values():
            assert report.count(f"| {t.SCENES[scene]} | {label} |") == 1


@pytest.mark.parametrize("fault", ["missing", "counter", "tree", "gpu", "rays", "timing", "mismatches"])
def test_track2_rejects_incomparable_measurements(fault):
    t = plot_deck.track2
    rows = plot_deck.load_method(plot_deck.ARCHIVE_5070)
    key = ("dragon", t.PREP)
    if fault == "missing":
        del rows[key]
    else:
        broken = {"counter": ("stall", float("nan")), "tree": ("tree_path", "other.bvh"),
                  "gpu": ("gpu_name", "NVIDIA GeForce RTX 2070 SUPER"), "rays": ("rays", 8),
                  "timing": ("ms", 0), "mismatches": ("mismatches", None)}
        field, value = broken[fault]
        rows[key][field] = value
    with pytest.raises(ValueError, match="dragon"):
        t.validate(rows, t.SHARED, t.LAYOUTS, check_5070=True)


def test_track2_bar_labels_fit_each_panel(tmp_path, monkeypatch):
    plot_deck.setup_style()
    figures = []
    monkeypatch.setattr(plot_deck.plt.Figure, "savefig", lambda fig, *args, **kwargs: figures.append(fig))
    assert plot_deck.plot2b_track2_5070(plot_deck.ARCHIVE_5070, tmp_path)
    fig, = figures
    fig.canvas.draw()
    for ax in fig.axes:
        boxes = [label.get_window_extent() for label in ax.texts]
        assert len(boxes) == 25
        for i, box in enumerate(boxes):
            assert ax.bbox.contains(*box.get_points()[0]) and ax.bbox.contains(*box.get_points()[1])
            assert not any(box.overlaps(other) for other in boxes[:i])


def test_track2_does_not_mix_partial_local_data_with_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(plot_deck, "RES_5070", tmp_path)
    monkeypatch.setattr(plot_deck, "OUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["plot_deck.py", "--track2"])
    timing, _ = plot_deck.METHOD_FILES
    (tmp_path / timing).write_bytes((plot_deck.ARCHIVE_5070 / timing).read_bytes())
    with pytest.raises(SystemExit) as exc:
        plot_deck.main()
    assert exc.value.code == 2
    assert not list(tmp_path.glob("*.png"))
