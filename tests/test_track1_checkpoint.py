import csv
import hashlib
import shutil
import subprocess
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


@pytest.fixture
def mesh(tmp_path):
    folder = tmp_path / "meshes"
    folder.mkdir()
    path = folder / "dragon.obj"
    path.write_bytes(b"v 0 0 0\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "SHA256SUMS").write_text(f"{digest}  meshes/dragon.obj\n")
    return path


def test_track1_only_stops_before_method_and_full_report(tmp_path, monkeypatch, mesh):
    tag = "rtx5070-profiled-20261216-235540"
    run = tmp_path / "results" / tag
    (run / "track1").mkdir(parents=True)
    (run / "status").write_text("Starting track1\n")
    (run / "track1.log").write_text("previous log\n")
    build = tmp_path / "build"
    (build / tag / "bench_work").mkdir(parents=True)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("profile_5070.sh", "run_5070_refresh.sh", "benchmark_progress.py", "ncu_metrics.py"):
        shutil.copy(ROOT / "scripts" / name, scripts)
    for name, body in {
        "ncu": "echo dram__bytes_read.sum; echo dram__sectors_read.sum",
        "nvidia-smi": "exit 0",
        "run_benchmarks.sh": f'[[ $1 == {tag}/track1 && $2 == --resume ]]',
    }.items():
        path = scripts / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)
    monkeypatch.setenv("BUILD_DIR", str(build))
    monkeypatch.setenv("PATH", str(scripts), prepend=":")
    subprocess.run(["./scripts/profile_5070.sh", "--resume", tag, "--track1-only"],
                   cwd=tmp_path, check=True)
    assert (run / "status").read_text().splitlines() == ["Starting track1", "Starting track1", "Passed track1"]
    assert (run / "track1-only.complete").exists()
    assert (run / "track1.log").read_text() == "previous log\n"
    assert mesh.read_bytes() == b"v 0 0 0\n"


@pytest.mark.parametrize("contents", [None, b"changed"])
def test_profile_rejects_missing_or_changed_mesh_before_start(tmp_path, mesh, contents):
    if contents is None:
        mesh.unlink()
    else:
        mesh.write_bytes(contents)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    launcher = shutil.copy(ROOT / "scripts/profile_5070.sh", scripts)
    result = subprocess.run([launcher], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1
    assert "raw benchmark OBJ files" in result.stderr
    assert not (tmp_path / "results").exists()
    assert (mesh.read_bytes() if mesh.exists() else None) == contents
