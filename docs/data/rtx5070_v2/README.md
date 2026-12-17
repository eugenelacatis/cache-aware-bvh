# RTX 5070 Track 1 · December 16, 2026

Run `rtx5070-profiled-20261216-235540` resumed through Bistro and stopped after Track 1.
The three CSVs preserve the measurements from the completed run. Tree paths use filenames
only. The CPU check log omits the workstation path.

- 96 trees across eight scenes, including Bistro Exterior
- 384 CUDA timings, each averaging five launches after two warmups on one million rays
- 384 separate Nsight Compute captures with four counters each

The RTX 5070 ran on native Ubuntu 26.04.1 with driver 620.73.04, CUDA 13.4.92
and Nsight Compute 2026.3.1. The runner maps Blackwell's `dram__bytes_op_read.sum`
and `dram__sectors_op_read.sum` to the shared DRAM column names. One sector is 32 bytes.

The [2070 Super archive](../rtx2070s_v2/) predates the parallel-ray box test fix in
PR #22. The 5070 includes it. All 96 bounce/closest pairs agree on tree size, node
count and reported box and triangle tests per ray. Other ray types can differ.
