import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from track1_checkpoint import checkpoint, tag, read, DRAM_METRICS, OTHER_METRICS


def save(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_resume_preserves_unpaired_timing_and_rejects_partial_capture(tmp_path):
    source = ROOT / "results/rtx5070-refresh/track1"
    trees = read(source / "tree_metrics.csv")[:12]
    save(tmp_path / "tree_metrics.csv", trees)
    for tree in trees:
        name = tag(tree).replace("mem4_sa_", "mem4_")
        with (tmp_path / f"t8_small_{name}.bvh").open("wb") as f:
            f.truncate(int(tree["total_bytes"]))
    for kind in ("isotropic", "bounce", "camera"):
        with (tmp_path / f"t8_small_{kind}.rays").open("wb") as f:
            f.truncate(32_000_032)
    timings = read(source / "gpu_timing.csv")[:2]
    for r in timings:
        r["tree_path"] = str(tmp_path / r["tree_path"])
    save(tmp_path / "gpu_timing.csv", timings)
    metrics = [dict(scene="t8_small", tree_tag="sah2", ray_kind="isotropic", mode="all",
                    metric_name=m) for m in DRAM_METRICS + OTHER_METRICS]
    save(tmp_path / "ncu_metrics.csv", metrics)
    _, timed, captured = checkpoint(tmp_path, tmp_path)
    assert timed - captured.keys() == {("t8_small", "sah2", "isotropic", "closest")}
    save(tmp_path / "ncu_metrics.csv", metrics[:-1])
    with pytest.raises(ValueError, match="Partial Nsight"):
        checkpoint(tmp_path, tmp_path)
