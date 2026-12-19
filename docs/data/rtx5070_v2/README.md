# RTX 5070 Track 1 (December 16, 2026)

This run used the same traversal code as the [RTX 2070 Super run](../rtx2070s_v2/).
Both runs predate the fix for rays parallel to a box face.
The published refresh uses the [dedicated Track 1 archive](../rtx5070-refresh-track1/).
That run used newer traversal code and measured 17.1071 ms for Bistro MSAH4 bounce rays.
This matched run measured 17.4365 ms.

- Hardware and software were an RTX 5070 with 48 MiB L2 and 64 B maximum L2 fetch
  granularity, driver 620.73.04, CUDA 13.4.92 and Nsight Compute 2026.3.1.
- `scripts/run_benchmarks.sh rtx5070_v2` used 1,000,000 rays per case, two warmups and
  five timed launches. The seeds were 1 for isotropic, 2 for camera, 3 for bounce and
  99 for the smaller trace used to build the measured-probability trees.
  [Bistro Track 2](../rtx5070-bistro/) separately used seed 104789, five warmups and
  20 timed launches.
- The runner checked the completed cases before resuming an interrupted run.
  Tree paths in the CSV are relative to the build checkout. The CPU check log omits
  the workstation path.

## Coverage and comparison

All 96 tree records match the 2070 Super archive byte for byte. The 384 timing rows
cover 12 trees and four workloads for each of eight scenes, including Bistro Exterior.
Every row reports zero mismatches. The runner checked one workload per scene against
the CPU and ran a separate brute-force comparison on T8 Large.

The 384 separate Nsight Compute captures each contain four metrics. The runner
maps Blackwell's `dram__bytes_op_read.sum` and `dram__sectors_op_read.sum` to
the shared DRAM names. Each sector is 32 bytes.

Reported box and triangle test counts agree with the 2070 Super for all 288
isotropic and bounce cases. In 47 of 96 camera cases the reported averages differ
by at most 0.0002 box tests and 0.0003 triangle tests per ray. These counts measure traversal work. The CPU checks test hit correctness.
