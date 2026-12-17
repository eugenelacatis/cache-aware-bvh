import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_progress as progress


def test_live_snapshot_counts_only_complete_records(tmp_path):
    run = tmp_path / "rtx5070-profiled-sample"
    track = run / "track1"
    track.mkdir(parents=True)
    (run / "track1.log").write_text(
        "Nsight Compute counters: test\n=== Scene: dragon ===\n"
        "  Tree          /long/path/dragon_msah4.bvh\n"
        "  Workload      1,000,000 bounce rays, closest-hit\n  Timing        4.5 ms mean, 0.1 ms std dev\n"
    )
    (track / "gpu_timing.csv").write_text("header\na\nb\npartial")
    (track / "ncu_metrics.csv").write_text(
        "header\nx,dram__bytes_read.sum,byte,32\nx,dram__sectors_read.sum,sector,1\n"
        "y,dram__bytes_read.sum,byte,"
    )
    message = progress.progress(run, "track1")
    assert "2/384 timed" in message and "1 Nsight captures" in message
    assert "dragon_msah4.bvh" in message and "bounce rays" in message and "4.5 ms" in message
    assert "/long/path" not in message


@pytest.mark.parametrize("exit_code", [0, 42])
def test_runner_keeps_logs_and_exit_status(tmp_path, exit_code):
    result = subprocess.run([
        sys.executable, progress.__file__, str(tmp_path), "--run", "method",
        sys.executable, "-c", "import sys; print('=== Scene: dragon ==='); "
        "print('details', file=sys.stderr); sys.exit(int(sys.argv[1]))", str(exit_code)
    ], capture_output=True, text=True)
    assert result.returncode == exit_code
    assert "method | dragon" in result.stdout
    assert (tmp_path / "method.log").read_text() == "=== Scene: dragon ===\ndetails\n"


def test_watcher_changes_suites_and_reports_failures(tmp_path, monkeypatch, capsys):
    status = tmp_path / "status"
    status.write_text("Starting sizes\n")
    (tmp_path / "sizes.log").write_text(
        "=== RTX 5070 study, pass 2/5 ===\n=== Scene: dragon ===\n  [dragon] stock: verifying ...\n"
    )
    (tmp_path / "overlap.log").write_text("dragon paired round 2/5\n")
    events = iter(["Failed sizes\nStarting overlap\n", "Passed overlap\n"])

    def advance(_):
        with status.open("a") as file:
            file.write(next(events))

    monkeypatch.setattr(progress.time, "sleep", advance)
    assert progress.watch(tmp_path) == 1
    output = capsys.readouterr().out
    assert "pass 2/5 | dragon | stock: verifying" in output
    assert "overlap | dragon paired round 2/5" in output


def test_heartbeat_only_after_idle_interval(monkeypatch, capsys):
    ticks = iter([0, 1, 16, 17])
    monkeypatch.setattr(progress.time, "monotonic", lambda: next(ticks))
    display = progress.Display()
    for step in ("building", "building", "building", "timing"):
        display.update(step)
    output = capsys.readouterr().out
    assert output.count("building") == 2
    assert "no new progress for 16s" in output
    assert "timing" in output


def test_viewer_stops_when_launcher_exited(tmp_path, monkeypatch, capsys):
    (tmp_path / "status").write_text("Starting track1\n")
    monkeypatch.setattr(progress, "launcher_stopped", lambda _: True)
    assert progress.watch(tmp_path) == 1
    assert "No profile launcher is running" in capsys.readouterr().out


def test_viewer_stops_after_failed_resume(tmp_path, monkeypatch):
    (tmp_path / "status").write_text("Starting track1\nStarting track1\nFailed track1\n")
    monkeypatch.setattr(progress, "launcher_stopped", lambda _: True)
    assert progress.watch(tmp_path, once=True) == 1


def test_successful_resume_clears_previous_failure(tmp_path):
    (tmp_path / "status").write_text(
        "Starting track1\nFailed track1\nStarting track1\nPassed track1\nStarting overlap\nPassed overlap\n"
    )
    assert progress.watch(tmp_path, once=True) == 0
