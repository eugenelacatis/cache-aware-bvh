"""Check experiment isolation and fail closed on stale or missing GPU inputs."""
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import study_compression as study


def test_matched_design():
    base = study.schedule("bistro", 0)
    assert len(base) == len(set(base)) == 17
    assert sorted(base) == sorted(study.schedule("dragon", 2))
    assert base != study.schedule("bistro", 1)
    for tree in study.TREES:
        assert all((tree, layout) in base for layout in ("stock", "grouped", "prepared", "direct"))
    assert study.LAYOUTS["direct"] == study.LAYOUTS["prepared"] + ["--sibling-direct-child-order"]
    assert study.LAYOUTS["direct64"] == study.DIRECT + ["--direct-64-registers"]
    assert study.LAYOUTS["selective"] == study.DIRECT + ["--sibling-min-saving", "32"]


def test_profiler_requires_same_inputs(tmp_path, monkeypatch):
    work = tmp_path / "dragon" / "dragon"
    work.mkdir(parents=True)
    rays = work / "bounce.rays"
    rays.write_bytes(b"input")
    tree = work / "msah4.bvh"
    tree.write_bytes(b"tree")
    monkeypatch.setattr(study, "schedule", lambda *_: [("msah4", "stock")])
    monkeypatch.setattr(study.shutil, "which", lambda _: "ncu")
    args = SimpleNamespace(output=tmp_path, build=tmp_path, scenes=["dragon"], repeats=1,
                           profile=True, sudo_ncu=False)
    study.write_rows(work.parent / "timings.csv", [
        dict(repeat=0, tree="msah4", layout="stock", tree_sha256=study.digest(tree),
             rays_sha256=study.digest(rays))])
    metrics = ["dram__bytes_op_read.sum", "dram__sectors_op_read.sum",
               "lts__t_sector_hit_rate.pct", "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]

    def fake_ncu(*cmd):
        assert cmd[0] == "ncu"
        if "--query-metrics" in cmd:
            return "\n".join(metrics)
        assert rays in cmd and tree in cmd and "--lazy-stack" in cmd
        return "Metric Name,Metric Unit,Metric Value\n" + "\n".join(
            f"{key},{unit},{value}" for key, unit, value in zip(metrics, ("byte", "sector", "%", "%"),
                                                               (32000000, 1000000, 92, 55)))
    monkeypatch.setattr(study, "run", fake_ncu)
    study.study(args)
    with (work.parent / "profile.csv").open() as f:
        row, = csv.DictReader(f)
    assert float(row["dram_B_per_ray"]) == 32
    rays.write_bytes(b"different rays")
    with pytest.raises(ValueError, match="Inputs changed"):
        study.study(args)


def test_camera_export_matches_image_grid(tmp_path):
    import os
    import subprocess
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from cabvh import read_rays

    root = Path(__file__).resolve().parents[1]
    binaries = Path(os.environ.get("CABVH_BIN", root / "build")).resolve()
    if not (binaries / "bvhrender").exists():
        pytest.skip("Build bvhrender to test camera export")
    obj = tmp_path / "triangle.obj"
    obj.write_text("v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n")
    tree = tmp_path / "tree.bvh"
    rays = tmp_path / "camera.rays"
    subprocess.run([binaries / "bvhbuild", obj, tree, "--kind", "sah2"], check=True)
    subprocess.run([binaries / "bvhrender", tree, tmp_path / "image.ppm", "--export-rays", rays,
                    "--width", "5", "--height", "3", "--orbit", "0", "0"], check=True)
    camera = read_rays(rays)
    assert camera.header["rayKind"] == 1 and len(camera.rays) == 15
    grid = camera.rays["dir"].reshape(3, 5, 3)
    np.testing.assert_allclose(grid[1, 2], [0, 0, -1])
    assert grid[0, 0, 0] < 0 < grid[0, -1, 0]
    assert grid[-1, 0, 1] < 0 < grid[0, 0, 1]

    ids_file = tmp_path / "camera.ids"
    ids = np.full(15, 0xffffffff, dtype=np.uint32)
    ids[7] = 0
    ids.tofile(ids_file)
    out = tmp_path / "shaded.ppm"
    command = [binaries / "bvhrender", tree, out, "--width", "5", "--height", "3",
               "--orbit", "0", "0", "--shade-ids", ids_file]
    subprocess.run(command, check=True)
    pixels = out.read_bytes()[-45:]
    assert pixels[:3] == bytes([12, 18, 28])
    assert pixels[21:24] == (tmp_path / "image.ppm").read_bytes()[-45:][21:24] != pixels[:3]

    for data, message in [(ids.tobytes()[:-1], "incomplete camera IDs"),
                          (ids.tobytes() + b"x", "too many camera IDs"),
                          (np.ones(15, dtype=np.uint32).tobytes(), "unknown triangle ID")]:
        ids_file.write_bytes(data)
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode != 0 and message in result.stderr


@pytest.mark.parametrize("field,value", [
    ("tree_sha256", "changed"), ("rays_sha256", "changed"), ("mean_ms", "nan"),
    ("near_ties", "1"), ("mismatches", "1"), ("verified_rays", "0"), ("tree_bytes", "1"),
])
def test_analysis_rejects_corrupt_runs(field, value):
    import analyze_compression as analysis

    path = Path(__file__).resolve().parents[1] / "docs/data/compression16/bistro/timings.csv"
    rows = analysis.read(path)
    rows[0][field] = value
    with pytest.raises(ValueError):
        analysis.validate(rows, "bistro", 3)


def test_paired_changes_use_each_pass_baseline():
    import analyze_compression as analysis

    path = Path(__file__).resolve().parents[1] / "docs/data/compression16/bistro/timings.csv"
    rows = analysis.read(path)
    for row in rows:
        if row["tree"] == "msah4" and row["layout"] in ("stock", "direct"):
            values = [10, 20, 30] if row["layout"] == "stock" else [15, 16, 12]
            row["mean_ms"] = str(values[int(row["repeat"])])
    direct = next(r for r in analysis.summarize(rows, "bistro", 3, [])
                  if r["tree"] == "msah4" and r["layout"] == "direct" and r["baseline"] == "stock")
    assert direct["wins"] == 2 and direct["time_pct"] == pytest.approx(-20)
    assert direct["min_pct"] == pytest.approx(-60) and direct["max_pct"] == pytest.approx(50)
    assert direct["dram_B_per_ray"] == ""


@pytest.mark.parametrize("field", ["tree_sha256", "rays_sha256", "dram__bytes_read.sum",
                                  "dram__sectors_read.sum", "dram_B_per_ray"])
def test_profile_consistency(field):
    import analyze_compression as analysis

    folder = Path(__file__).resolve().parents[1] / "docs/data/compression16/dragon"
    timings = analysis.read(folder / "timings.csv")
    counters = analysis.read(folder / "profile.csv")
    rows = list(analysis.summarize(timings, "dragon", 3, counters))
    direct = next(r for r in rows if (r["tree"], r["layout"], r["baseline"]) == ("msah4", "direct", "stock"))
    assert direct["dram_pct"] == pytest.approx(-59.38, abs=.01)
    counters[0][field] = "1"
    with pytest.raises(ValueError):
        list(analysis.summarize(timings, "dragon", 3, counters))
