"""Exercise the real 5070 study scripts without building meshes or using a GPU."""

import csv
import os
import shutil
import subprocess
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HEAVY = ["dragon_2x2x2", "sponza_4x4x2", "dragon_3x3x2"]
SWEEP = [
    "sponza", "sponza_2x1x1", "sponza_3x1x1", "sponza_2x2x1",
    "dragon", "dragon_2x1x1", "dragon_2x2x1", "dragon_3x2x1", "dragon_3x2x2",
    *HEAVY,
]


def test_refresh_keeps_render_outputs_in_run_directory(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(SCRIPTS / "run_5070_refresh.sh", scripts)
    run = tmp_path / "results" / "trial"
    (run / "track1").mkdir(parents=True)
    (scripts / "benchmark_progress.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[3] == 'images':\n"
        "    root = Path(sys.argv[1]).resolve()\n"
        "    for name in ('OUT_FIG', 'HEAT_FIG', 'WEB_DIR'):\n"
        "        assert Path(os.environ[name]).resolve().parent == root\n"
    )
    subprocess.run(["./scripts/run_5070_refresh.sh", "trial", "experiments"], cwd=tmp_path, check=True,
                   env=dict(os.environ, BUILD_DIR=str(tmp_path), RUN_NCU="0"))
    assert "Passed images" in (run / "status").read_text().splitlines()


@pytest.fixture
def study(tmp_path):
    for directory in ("scripts", "tools", "meshes", "build"):
        (tmp_path / directory).mkdir()
    for script in ("run_5070_study.sh", "run_5070_method.sh", "run_2070s_method.sh", "ncu_metrics.py"):
        shutil.copy(SCRIPTS / script, tmp_path / "scripts")
    for mesh in ("dragon.obj", "sponza.obj"):
        (tmp_path / "meshes" / mesh).touch()
    (tmp_path / "tools/reorder_bvh4.py").write_text(
        "import shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])\n"
    )

    def stub(name, body):
        path = tmp_path / "build" / name
        path.write_text("#!/bin/bash\nset -eu\n" + body)
        path.chmod(0o755)

    stub("bvhbuild", r"""
if [[ $1 == *.obj ]]; then
    [[ $# == 4 || ( $# == 6 && $5 == --grid ) ]]
    mesh=${1##*/}
    echo "${mesh%.obj}${6:+_$6}" >> grids
fi
: > "$2"
""")
    stub("raygen", ': > "$2"\n')
    stub("ncu", r"""
if [[ $1 == --query-metrics ]]; then
    printf '%s\n' dram__bytes_op_read.sum dram__sectors_op_read.sum
    exit 0
fi
[[ "$*" == *"--cache-control none --clock-control base"* ]]
echo "Metric Name,Metric Unit,Metric Value"
echo "dram__bytes_op_read.sum,byte,32000000"
echo "dram__sectors_op_read.sum,sector,1000000"
echo "lts__t_sector_hit_rate.pct,%,88"
echo "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,%,70"
""")
    stub("bvhtrace", r"""
[[ -f $1 && -f $2 ]]
[[ $PAIR_ONLY == 0 || "$*" != *sibling* ]]
while (($#)); do
    case "$1" in
        --verify) exit "${VERIFY_STATUS:-0}" ;;
        --scene) scene=$2 ;;
        --csv) csv=$2 ;;
    esac
    shift
done
[[ -f $csv ]] || echo scene,rays,mean_ms,mrays_per_s,tree_bytes,boxes_per_ray,tris_tested_per_ray > "$csv"
echo "$scene,1000000,1,1000,100,1,1" >> "$csv"
""")

    def run(*args, verify_status=0, profile=False):
        env = dict(os.environ, RUN_NCU=str(int(profile)), BUILD_DIR=str(tmp_path / "build"),
                   PATH=f"{tmp_path}/build:{os.environ['PATH']}", NCU_SUDO="0", VERIFY_STATUS=str(verify_status))
        return subprocess.run(["./scripts/run_5070_study.sh", *args], cwd=tmp_path, env=env,
                              timeout=30, capture_output=True, text=True)

    return run, tmp_path / "results/rtx5070-study/timing"


def test_sweep_and_alternating_heavy_pairs(study, tmp_path):
    run, out = study
    result = run()
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "grids").read_text().splitlines() == SWEEP
    assert (out / "complete").is_file()
    assert len(list(out.glob("pass-*"))) == 5
    for number in range(1, 6):
        scenes = SWEEP if number == 1 else HEAVY
        arms = ["stock_msah4", "compact_grouped"]
        if number % 2 == 0:
            arms.reverse()
        with (out / f"pass-{number}/harsha_method_timing.csv").open() as timing:
            actual = [row["scene"] for row in csv.DictReader(timing)]
        assert actual == [f"{scene}:{arm}" for scene in scenes for arm in arms]


def test_failed_verification_clears_previous_completion(study):
    run, out = study
    out.mkdir(parents=True)
    (out / "complete").touch()
    assert run(verify_status=7).returncode == 7
    assert not (out / "complete").exists()
    assert not (out / "pass-1/harsha_method_timing.csv").exists()


def test_profiled_study_exports_each_counter_for_each_pair(study):
    run, timing_dir = study
    result = run(profile=True)
    assert result.returncode == 0, result.stderr
    out = timing_dir.parent / "profiled"
    assert (out / "complete").is_file() and not timing_dir.exists()
    for number in range(1, 6):
        with (out / f"pass-{number}/harsha_method_ncu.csv").open() as counters:
            rows = list(csv.DictReader(counters))
        assert len(rows) == (len(SWEEP) if number == 1 else len(HEAVY)) * 2 * 4
        assert rows[0]["metric_name"] == "dram__bytes_read.sum"


def test_sibling_repeats_exclude_oversized_dragon(study):
    run, timing_dir = study
    result = run("--siblings")
    assert result.returncode == 0, result.stderr
    out = timing_dir.parent / "siblings"
    assert (out / "complete").is_file() and not timing_dir.exists()
    assert len(list(out.glob("pass-*"))) == 3
    arms = ["stock_msah4", "compact_grouped", "sibling_prepared",
            "harsha_sibling_direct", "mem4_sibling_direct"]
    for number in range(1, 4):
        with (out / f"pass-{number}/harsha_method_timing.csv").open() as timing:
            assert [r["scene"] for r in csv.DictReader(timing)] == [
                f"{scene}:{arm}" for scene in HEAVY[:2] for arm in arms
            ]
