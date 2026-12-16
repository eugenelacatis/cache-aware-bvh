# RTX 5070 traversal across BVH sizes

Compact + Grouped took less time than Stock MSAH4 on **12 of 12** scene sizes.

We saw no timing crossover. Compact already saved 4.8% on Sponza at 0.35× L2. Savings on Dragon went from 17.4% for one copy to 25.5% for 18 copies.

The Sponza samples near L2 capacity saved 6.2% at 0.71×, 8.7% at 1.06× and 9.5% at 1.42×. Even one stock Dragon exceeds L2. Tiling changes traversal work and ray paths, so a change near 1× alone cannot establish a cache threshold.

![Kernel time and available counters versus stock BVH size](study_5070.png)

## Size sweep

Each pair shows Stock / Compact. The x-axis uses stock size for both layouts so each pair represents the same scene. Heavy points use five-pass medians for repeated metrics. Other points use one pass. Positive savings mean less time for Compact.

| Scene | BVH / L2 | Kernel ms | Time saved | DRAM B/ray | L2 hit % | Boxes/ray | Triangles/ray |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dragon | 1.22 / 0.87 | 5.770 / 4.765 | 17.4% | 273.7 / 86.1 | 94.67 / 98.25 | 76.61 / 77.13 | 5.37 / 5.51 |
| Dragon 2×1×1 | 2.43 / 1.74 | 6.407 / 5.386 | 15.9% | 482.8 / 210.0 | 91.58 / 96.80 | 79.45 / 79.98 | 5.43 / 5.57 |
| Dragon 2×2×1 | 4.86 / 3.49 | 7.178 / 5.497 | 23.4% | 679.1 / 352.4 | 89.04 / 95.14 | 82.76 / 83.30 | 5.50 / 5.65 |
| Dragon 3×2×1 | 7.29 / 5.23 | 7.188 / 5.737 | 20.2% | 814.1 / 418.5 | 87.78 / 94.16 | 84.82 / 85.40 | 5.52 / 5.67 |
| Dragon 2×2×2 | 9.72 / 6.97 | 7.866 / 6.160 | 21.3% | 923.3 / 496.8 | 87.20 / 93.74 | 89.81 / 90.37 | 5.82 / 5.97 |
| Dragon 3×2×2 | 14.58 / 10.46 | 8.217 / 6.648 | 19.1% | 1066.0 / 560.2 | 86.29 / 93.13 | 92.64 / 93.30 | 5.86 / 6.02 |
| Dragon 3×3×2 | 21.87 / 15.68 | 8.901 / 6.674 | 25.5% | 1200.8 / 647.3 | 85.34 / 92.33 | 94.93 / 95.57 | 5.93 / 6.09 |
| Sponza | 0.35 / 0.26 | 6.446 / 6.134 | 4.8% | 55.6 / 37.1 | 98.66 / 99.04 | 82.39 / 82.71 | 9.21 / 9.77 |
| Sponza 2×1×1 | 0.71 / 0.52 | 6.796 / 6.374 | 6.2% | 133.0 / 58.0 | 97.43 / 99.03 | 87.22 / 87.55 | 9.09 / 9.64 |
| Sponza 3×1×1 | 1.06 / 0.77 | 7.195 / 6.573 | 8.7% | 223.2 / 78.9 | 96.31 / 98.84 | 90.45 / 90.83 | 8.97 / 9.48 |
| Sponza 2×2×1 | 1.42 / 1.03 | 7.204 / 6.522 | 9.5% | 284.8 / 118.0 | 95.08 / 98.39 | 87.14 / 87.53 | 8.98 / 9.50 |
| Sponza 4×4×2 | 11.32 / 8.26 | 8.349 / 7.290 | 12.3% | 748.3 / 418.1 | 89.64 / 94.61 | 92.09 / 92.63 | 8.38 / 8.75 |

## Repeatability

Each cell gives the median [minimum, maximum] across five passes. Savings are calculated inside each pass as 100 × (1 − compact / stock) before taking the median. Each pass launches separate processes using the same cached trees and rays. Stock runs first on passes 1, 3 and 5. Compact runs first on passes 2 and 4.

| Scene | Metric | Stock | Compact | Paired savings (%) | Compact wins |
|---|---|---:|---:|---:|---:|
| Dragon 2×2×2 | Kernel ms | 7.866 [7.749, 7.971] | 6.160 [6.096, 6.408] | 21.3 [19.6, 22.3] | 5/5 |
| Dragon 2×2×2 | DRAM B/ray | 923.3 [919.5, 933.1] | 496.8 [491.0, 497.8] | 46.3 [45.9, 46.8] | 5/5 |
| Sponza 4×4×2 | Kernel ms | 8.349 [8.250, 8.461] | 7.290 [7.219, 7.537] | 12.3 [10.4, 14.7] | 5/5 |
| Sponza 4×4×2 | DRAM B/ray | 748.3 [741.4, 753.1] | 418.1 [412.4, 425.3] | 44.1 [43.1, 44.9] | 5/5 |
| Dragon 3×3×2 | Kernel ms | 8.901 [8.793, 9.323] | 6.674 [6.576, 6.899] | 25.5 [21.5, 28.2] | 5/5 |
| Dragon 3×3×2 | DRAM B/ray | 1200.8 [1192.8, 1201.1] | 647.3 [638.6, 650.7] | 46.0 [45.8, 46.8] | 5/5 |

## Measurement details

- The 5070 has 48 MiB of L2. BVH size measures the GPU layout. The active working set also depends on which nodes and triangles the rays visit.
- Each layout gets a separate 32,768-ray CPU check (seed 104790). Kernel time averages 20 launches after five warmups on one million closest-hit bounce rays (seed 104789). The generator samples surface hits and fills the remaining rays from triangle surfaces. Both layouts read the same ray file for a given scene.
- Compact + Grouped combines tuned build costs, breadth-first reordering, compact nodes, grouped triangles and a lazy stack. The comparison measures their combined effect.
- Nsight Compute measures DRAM reads and sector hit rate in a separate launch after one warmup with base clocks and no cache flush. The time column comes from unprofiled launches.
- The [five-layout comparison](sibling_packing_5070.md) examines sibling packing separately. The default [study runner](../../scripts/run_5070_study.sh) repeats Stock and Compact.
