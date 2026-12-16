"""Paired statistics and report validation for the RTX 5070 follow-up."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_5070_study as study
import analyze_sibling_packing as siblings


@pytest.fixture
def passes(monkeypatch, tmp_path):
    (tmp_path / "complete").touch()
    sets = {}
    # The median of the paired changes (20%) differs from the ratio of medians (10%).
    for i, (stock, compact) in enumerate([(5, 4), (10, 9), (20, 16), (15, 9), (6, 7)], 1):
        scenes = study.SCENES if i == 1 else study.HEAVY
        arms = [(study.STOCK, stock), (study.COMPACT, compact)]
        if i % 2 == 0:
            arms.reverse()
        sets[f"pass-{i}"] = {
            (s, arm): dict(ms=ms, gpu_name="NVIDIA GeForce RTX 5070", l2_bytes="50331648",
                           rays=1_000_000, warmup="5", iters="20", boxes=60, tris=6,
                           mib=10 * (study.SCENES.index(s) + 1), dram=ms * 10, l2=95)
            for s in scenes for arm, ms in arms
        }
    monkeypatch.setattr(study.deck, "load_method", lambda path, **kw: sets[path.name])
    return sets


def test_paired_savings_and_counter_coverage(tmp_path, passes):
    data = study.load_passes(tmp_path, timing_only=False)
    out = tmp_path / "report"
    study.report(data, data, out)
    report = out.with_suffix(".md").read_text()
    assert report.count("| 20.0 [-16.7, 40.0] | 4/5 |") == 6
    assert "10.000 [5.000, 20.000]" in report
    study.report(data, [], out)
    report = out.with_suffix(".md").read_text()
    assert "| DRAM B/ray | 100.0" not in report
    assert report.count("| — | — |") == 12


@pytest.mark.parametrize("fault", ["missing", "order", "work", "counter", "incomplete"])
def test_invalid_pass_is_rejected(tmp_path, passes, fault):
    scene = study.HEAVY[0]
    rows = passes["pass-2"]
    key = (scene, study.COMPACT)
    if fault == "missing":
        del rows[key]
    elif fault == "order":
        rows[key] = rows.pop(key)
    elif fault == "work":
        rows[key]["boxes"] += 1
    elif fault == "counter":
        rows[key]["l2"] = float("nan")
    else:
        (tmp_path / "complete").unlink()
    with pytest.raises(ValueError):
        study.load_passes(tmp_path, timing_only=False)


def test_sibling_direct_requires_same_tree(monkeypatch, tmp_path):
    rows = {(s, a): dict(ms=6, std_ms=.1, l2=95, stall=60, mib=200, tree_path="tuned.bvh",
                         l2_bytes="50331648", boxes=100, tris=8,
                         gpu_name="NVIDIA GeForce RTX 5070", rays=1_000_000, warmup="5", iters="20")
            for s in siblings.SCENES for a in siblings.STAGES}
    monkeypatch.setattr(siblings.deck, "load_method", lambda path, **kw: rows)
    assert siblings.load_rows() == rows
    rows["dragon_2x2x2", siblings.DIRECT]["ms"] = 5.4
    table = "\n".join(siblings.repeat_table(tmp_path, rows))
    assert "5.400 [5.400, 5.400] | -10.0% [-10.0%, -10.0%] | 3/3" in table
    rows["dragon_2x2x2", siblings.DIRECT]["tree_path"] = "other.bvh"
    with pytest.raises(ValueError, match="shared"):
        siblings.repeat_table(tmp_path, rows)


def test_tree_payload_comparison_skips_header_only(tmp_path):
    a, b = tmp_path / "a.bvh", tmp_path / "b.bvh"
    data = {("dragon", siblings.DIRECT): {"tree_path": str(a)},
            ("dragon", "mem4_sibling_direct"): {"tree_path": str(b)}}
    a.write_bytes(b"A" * 128 + b"nodes")
    b.write_bytes(b"B" * 128 + b"nodes")
    assert siblings.identical_payload(data, "dragon")
    b.write_bytes(b"B" * 128 + b"other")
    assert not siblings.identical_payload(data, "dragon")
