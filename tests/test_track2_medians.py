"""Check tools/track2_medians.py against the archived RTX 2070 Super runs."""

import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import track2_medians as tm  # noqa: E402


def test_archive_reproduces_report_rows():
    profiled, runs = tm.load_runs(tm.DATA_DIR)
    assert len(runs) == 5
    rows = [r for r in tm.table_rows(profiled, runs) if r.startswith(r"\texttt")]
    assert len(rows) == 16
    assert rows[3].split() == (r"\texttt{dragon} & \texttt{harsha\_sibling\_direct} & 31.3 & 634.6 & "
                               r"-49.87\% & 20.268 & +7.2\% & 87.6\% & 20.3\% \\").split()
    assert rows[13].split()[-8:] == r"41.137 & -14.3\% & 85.1\% & 54.7\% \\".split()


def test_changes_are_paired_within_each_run():
    profiled, runs = tm.load_runs(tm.DATA_DIR)
    change = median(tm.paired(runs, "dragon", tm.DIRECT, tm.PREP))
    assert round(change, 1) == 21.9
    by_medians = 100 * (median(r["dragon", tm.DIRECT]["ms"] for r in runs)
                        / median(r["dragon", tm.PREP]["ms"] for r in runs) - 1)
    assert round(by_medians, 1) != 21.9
