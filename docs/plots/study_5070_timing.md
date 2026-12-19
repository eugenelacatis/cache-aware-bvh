# RTX 5070 traversal across BVH sizes

Compact + Grouped was faster than Stock MSAH4 at **12 of 12** scene sizes.

Compact saved 6.0% on Sponza at 0.35× L2. Savings on Dragon went from 16.7% for one copy to 25.4% for 18 copies.

The Sponza samples near L2 capacity saved 8.4% at 0.71×, 10.6% at 1.06× and 8.6% at 1.42×. The stock BVH for one Dragon already exceeds L2 capacity. Tiling changes traversal work and ray paths, so a change near 1× alone cannot establish a cache threshold.

**Counter coverage.** Six profiles from the earlier RTX 5070 run supply the DRAM and L2 measurements. The other six sizes have timing data only. Dashes indicate missing measurements.

![Kernel time and available counters versus stock BVH size](study_5070_timing.png)

## Size sweep

Each pair shows Stock / Compact. The x-axis uses stock size for both layouts so each pair represents the same scene. Heavy points use five-pass medians for repeated metrics. Other points use one pass. Positive savings mean less time for Compact.

| Scene | BVH / L2 | Kernel ms | Time saved | DRAM B/ray | L2 hit % | Boxes/ray | Triangles/ray |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dragon | 1.22 / 0.87 | 5.882 / 4.901 | 16.7% | 274.8 / 92.0 | 94.40 / 98.48 | 76.61 / 77.13 | 5.37 / 5.51 |
| Dragon 2×1×1 | 2.43 / 1.74 | 6.490 / 5.218 | 19.6% | — | — | 79.45 / 79.98 | 5.43 / 5.57 |
| Dragon 2×2×1 | 4.86 / 3.49 | 7.052 / 5.600 | 20.6% | — | — | 82.76 / 83.30 | 5.50 / 5.65 |
| Dragon 3×2×1 | 7.29 / 5.23 | 7.331 / 5.790 | 21.0% | — | — | 84.82 / 85.40 | 5.52 / 5.67 |
| Dragon 2×2×2 | 9.72 / 6.97 | 7.930 / 6.228 | 21.5% | 921.7 / 488.3 | 87.20 / 93.65 | 89.81 / 90.37 | 5.82 / 5.97 |
| Dragon 3×2×2 | 14.58 / 10.46 | 8.354 / 6.483 | 22.4% | — | — | 92.64 / 93.30 | 5.86 / 6.02 |
| Dragon 3×3×2 | 21.87 / 15.68 | 9.058 / 6.731 | 25.4% | 1206.0 / 639.2 | 85.25 / 92.38 | 94.93 / 95.57 | 5.93 / 6.09 |
| Sponza | 0.35 / 0.26 | 6.793 / 6.385 | 6.0% | 69.5 / 52.3 | 98.09 / 98.87 | 82.39 / 82.71 | 9.21 / 9.77 |
| Sponza 2×1×1 | 0.71 / 0.52 | 7.149 / 6.546 | 8.4% | — | — | 87.22 / 87.55 | 9.09 / 9.64 |
| Sponza 3×1×1 | 1.06 / 0.77 | 7.462 / 6.668 | 10.6% | — | — | 90.45 / 90.83 | 8.97 / 9.48 |
| Sponza 2×2×1 | 1.42 / 1.03 | 7.377 / 6.745 | 8.6% | 301.0 / 119.2 | 94.52 / 98.10 | 87.14 / 87.53 | 8.98 / 9.50 |
| Sponza 4×4×2 | 11.32 / 8.26 | 8.450 / 7.434 | 12.3% | 751.4 / 424.8 | 89.59 / 94.49 | 92.09 / 92.63 | 8.38 / 8.75 |

## Repeatability

Each cell gives the median [minimum, maximum] across five passes. Savings are calculated inside each pass as 100 × (1 − compact / stock) before taking the median. Each pass launches separate processes using the same cached trees and rays. Stock runs first on passes 1, 3 and 5. Compact runs first on passes 2 and 4.

| Scene | Metric | Stock | Compact | Paired savings (%) | Compact wins |
|---|---|---:|---:|---:|---:|
| Dragon 2×2×2 | Kernel ms | 7.930 [7.902, 7.975] | 6.228 [6.224, 6.237] | 21.5 [21.1, 21.9] | 5/5 |
| Sponza 4×4×2 | Kernel ms | 8.450 [8.408, 8.531] | 7.434 [7.359, 7.503] | 12.3 [11.3, 12.9] | 5/5 |
| Dragon 3×3×2 | Kernel ms | 9.058 [8.993, 9.164] | 6.731 [6.717, 6.816] | 25.4 [24.8, 26.7] | 5/5 |

## Measurement details

- The 5070 has 48 MiB of L2. BVH size measures the GPU layout. The active working set also depends on which nodes and triangles the rays visit.
- Each layout gets a separate 32,768-ray CPU check (seed 104790). Kernel time averages 20 launches after five warmups on one million closest-hit bounce rays (seed 104789). The generator samples surface hits and fills the remaining rays from triangle surfaces. Both layouts read the same ray file for a given scene.
- Compact + Grouped combines tuned build costs, breadth-first reordering, compact nodes, grouped triangles and a lazy stack. The comparison measures their combined effect.
- Nsight Compute measures DRAM reads and sector hit rate in a separate launch after one warmup with base clocks and no cache flush. The time column comes from unprofiled launches.
- The [five-layout comparison](sibling_packing_5070.md) examines sibling packing separately. The default [study runner](../../scripts/run_5070_study.sh) repeats Stock and Compact.
