import importlib.util
import io
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ncu_metrics.py"
SPEC = importlib.util.spec_from_file_location("ncu_metrics", SCRIPT)
ncu_metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ncu_metrics)


@pytest.mark.parametrize("pair", [ncu_metrics.DRAM_METRICS, ncu_metrics.BLACKWELL_DRAM_METRICS])
def test_select_metrics_for_supported_gpu(pair):
    lines = [f"  {name}    Counter    unit" for name in pair]
    assert ncu_metrics.select_metrics(lines) == (*pair, *ncu_metrics.OTHER_METRICS)


def test_select_metrics_requires_a_complete_pair():
    with pytest.raises(ValueError, match="neither supported"):
        ncu_metrics.select_metrics(["dram__bytes_op_read.sum Counter byte"])


WORKLOAD = ("t8_small", "sah2", "isotropic", "all")
HEADER = '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'


def test_export_preserves_values_and_maps_blackwell_names():
    raw = io.StringIO(
        "==PROF== Connected to process\n" + HEADER
        + '"0","bvhTraceKernel<2, true>","dram__bytes_op_read.sum","byte","12,288"\n'
        + '"0","bvhTraceKernel<2, true>","dram__sectors_op_read.sum","sector","384"\n'
    )
    assert ncu_metrics.format_metrics(raw, WORKLOAD, ncu_metrics.BLACKWELL_DRAM_METRICS) == [
        (*WORKLOAD, "dram__bytes_read.sum", "byte", "12288"),
        (*WORKLOAD, "dram__sectors_read.sum", "sector", "384"),
    ]


@pytest.mark.parametrize("rows, error", [
    ([], "missing Nsight rows"),
    (['"0","trace","dram__bytes_read.sum","byte","n/a"\n'], "invalid value"),
    (['"0","trace","dram__bytes_read.sum","byte","32"\n'] * 2, "multiple Nsight rows"),
])
def test_export_rejects_invalid_capture(rows, error):
    with pytest.raises(ValueError, match=error):
        ncu_metrics.format_metrics(io.StringIO(HEADER + "".join(rows)), WORKLOAD, ncu_metrics.DRAM_METRICS)
