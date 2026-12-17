# Track 2 · Sibling traversal on Turing and Blackwell

With direct child ordering enabled, the **RTX 2070 Super** took 24.0% more time on Dragon and 23.5% more time on Sponza. The **RTX 5070** took 13.2% less time on Dragon and 11.8% less time on Sponza. Both comparisons start from Sibling Prepared.

## What changes when the traversal order changes?

Sibling Prepared packs shared vertices and prepares the decoder. Sibling Direct adds `--sibling-direct-child-order` on the same tuned MSAH4 tree. The packed size stays fixed.

![Direct relative to Prepared on Dragon and Sponza](plot2_cross_gpu_comparison.png)

Each pair reads **Prepared → Direct**. Negative changes mean less traffic or time. L2 hit is the sector hit rate. Stall is the long-scoreboard stall percentage per active warp.

| GPU | Scene | DRAM B/ray | Kernel ms | L2 hit | Stall |
|---|---|---:|---:|---:|---:|
| RTX 2070 Super | Dragon | 672.8 → 654.4 (-2.7%) | 15.612 → 19.352 (+24.0%) | 91.7% → 83.5% | 45.0% → 20.4% |
| RTX 2070 Super | Sponza | 466.8 → 420.6 (-9.9%) | 16.249 → 20.060 (+23.5%) | 93.2% → 87.1% | 43.6% → 23.0% |
| RTX 5070 | Dragon | 68.6 → 67.6 (-1.5%) | 5.297 → 4.596 (-13.2%) | 98.7% → 98.2% | 70.5% → 54.9% |
| RTX 5070 | Sponza | 57.0 → 46.5 (-18.5%) | 6.459 → 5.696 (-11.8%) | 98.8% → 97.4% | 53.7% → 35.5% |

Direct reduced DRAM reads and long-scoreboard stalls in all four pairs, even as L2 hit rates fell. The stall percentage alone cannot explain the timing difference. These runs also differ in hardware and software environment, so they cannot isolate the role of cache size.

## When do memory savings translate into time savings?

The baseline here is **Stock MSAH4** for the same GPU and scene. Positive savings mean less traffic or time. Each line links Compact + Grouped and Sibling Direct. Both use the same tuned tree, but they differ in packing, decoding and child ordering.

![DRAM and kernel time savings against stock for three shared scenes](plot2_memory_vs_runtime.png)

| GPU | Scene | Compact DRAM saved | Compact time saved | Direct DRAM saved | Direct time saved |
|---|---|---:|---:|---:|---:|
| RTX 2070 Super | Dragon | +41.0% | +15.4% | +49.3% | -6.7% |
| RTX 2070 Super | Sponza | +37.9% | +3.2% | +52.8% | -9.5% |
| RTX 2070 Super | Sponza 2×2×1 | +36.2% | +7.1% | +46.8% | -16.2% |
| RTX 5070 | Dragon | +66.5% | +15.6% | +75.4% | +21.5% |
| RTX 5070 | Sponza | +24.8% | +6.5% | +33.1% | +14.3% |
| RTX 5070 | Sponza 2×2×1 | +60.4% | +7.7% | +74.0% | +20.7% |

For these three workloads, Compact + Grouped beat stock on both GPUs. Sibling Direct beat Compact + Grouped on the RTX 5070 and took longer than stock on the RTX 2070 Super. Choose the layout by measured kernel time on the target GPU.

## Five layouts on the RTX 5070

Sibling Direct finished ahead of Prepared on **6 of 6 scenes**. Mem4 Sibling Direct changes the tree collapse rule as well, so it cannot isolate the cost of child ordering. Dragon 3×3×2 exceeds the sibling offset limit and has only Stock and Compact results.

![Five layouts by DRAM reads and time on Blackwell](plot2_track2_dram_and_time_5070.png)

The chart labels changes from stock. Whiskers and ± values show one standard deviation across the 20 timed launches. They describe variation within one run.

| Scene | Layout | BVH MiB | DRAM B/ray | Mean ± SD (ms) | L2 hit | Stall |
|---|---|---:|---:|---:|---:|---:|
| Dragon | Stock MSAH4 | 58.3 | 274.8 | 5.854 ± 0.171 | 94.40% | 76.56% |
| Dragon | Compact + Grouped | 41.8 | 92.0 | 4.943 ± 0.238 | 98.48% | 71.00% |
| Dragon | Sibling Prepared | 31.3 | 68.6 | 5.297 ± 0.312 | 98.70% | 70.54% |
| Dragon | Sibling Direct | 31.3 | 67.6 | 4.596 ± 0.125 | 98.23% | 54.86% |
| Dragon | Mem4 Sibling Direct | 31.3 | 74.8 | 4.648 ± 0.141 | 98.32% | 54.24% |
| Sponza | Stock MSAH4 | 17.0 | 69.5 | 6.645 ± 0.276 | 98.09% | 57.79% |
| Sponza | Compact + Grouped | 12.4 | 52.3 | 6.212 ± 0.119 | 98.87% | 50.29% |
| Sponza | Sibling Prepared | 9.6 | 57.0 | 6.459 ± 0.172 | 98.84% | 53.66% |
| Sponza | Sibling Direct | 9.6 | 46.5 | 5.696 ± 0.198 | 97.44% | 35.52% |
| Sponza | Mem4 Sibling Direct | 9.6 | 52.2 | 5.631 ± 0.200 | 97.87% | 35.70% |
| Sponza 2×2×1 | Stock MSAH4 | 68.0 | 301.0 | 7.507 ± 0.314 | 94.52% | 63.34% |
| Sponza 2×2×1 | Compact + Grouped | 49.6 | 119.2 | 6.928 ± 0.423 | 98.10% | 54.30% |
| Sponza 2×2×1 | Sibling Prepared | 38.6 | 94.6 | 6.719 ± 0.330 | 98.70% | 57.52% |
| Sponza 2×2×1 | Sibling Direct | 38.6 | 78.2 | 5.950 ± 0.227 | 97.56% | 39.29% |
| Sponza 2×2×1 | Mem4 Sibling Direct | 38.6 | 79.6 | 6.019 ± 0.192 | 97.22% | 39.10% |
| Bistro | Stock MSAH4 | 181.4 | 882.9 | 17.691 ± 0.391 | 92.42% | 68.44% |
| Bistro | Compact + Grouped | 133.2 | 435.9 | 15.944 ± 0.387 | 96.60% | 62.04% |
| Bistro | Sibling Prepared | 102.6 | 306.4 | 17.223 ± 0.170 | 97.71% | 60.41% |
| Bistro | Sibling Direct | 102.6 | 287.5 | 14.422 ± 0.312 | 95.82% | 46.05% |
| Bistro | Mem4 Sibling Direct | 102.6 | 286.5 | 14.472 ± 0.336 | 95.70% | 46.09% |
| Dragon 2×2×2 | Stock MSAH4 | 466.6 | 921.7 | 8.189 ± 0.163 | 87.20% | 77.11% |
| Dragon 2×2×2 | Compact + Grouped | 334.6 | 488.3 | 6.316 ± 0.254 | 93.65% | 73.63% |
| Dragon 2×2×2 | Sibling Prepared | 250.2 | 413.4 | 6.412 ± 0.247 | 94.72% | 73.71% |
| Dragon 2×2×2 | Sibling Direct | 250.2 | 395.5 | 5.831 ± 0.199 | 93.00% | 58.59% |
| Dragon 2×2×2 | Mem4 Sibling Direct | 250.2 | 390.7 | 5.774 ± 0.196 | 93.10% | 58.57% |
| Sponza 4×4×2 | Stock MSAH4 | 543.6 | 751.4 | 8.558 ± 0.221 | 89.59% | 68.39% |
| Sponza 4×4×2 | Compact + Grouped | 396.6 | 424.8 | 7.496 ± 0.280 | 94.49% | 60.49% |
| Sponza 4×4×2 | Sibling Prepared | 308.5 | 354.0 | 7.671 ± 0.214 | 95.63% | 63.02% |
| Sponza 4×4×2 | Sibling Direct | 308.5 | 344.1 | 6.653 ± 0.279 | 92.34% | 46.86% |
| Sponza 4×4×2 | Mem4 Sibling Direct | 308.5 | 330.2 | 6.417 ± 0.196 | 92.33% | 47.56% |

### Repeatability

In [three separate timing passes](sibling_packing_5070.md#three-additional-timing-passes), Direct saved a median 8.8% versus Prepared on Dragon 2×2×2 (8.5–10.9%) and 12.6% on Sponza 4×4×2 (11.4–13.6%). The runs used a fixed layout order. These ranges exclude the profiled run and cover only the two heavy scenes.

## Sources and reproduction

- The [RTX 2070 Super results](../rtx2070s_wsl_findings.md) include two experiments. The flag ablation supplies the Prepared and Direct pairs. The portable BVH4 comparison supplies the stock-relative points. It lacks Prepared, so its stock timings are never paired with ablation timings.
- The RTX 5070 analysis uses the [timing](../data/rtx5070/method_timing.csv) and [Nsight Compute](../data/rtx5070/method_ncu.csv) CSVs from the five-layout run. Direct means `sibling_direct` unless labeled Mem4.
- Each timing averages 20 launches after five warmups on one million closest-hit bounce rays. The [runner](../../scripts/run_2070s_method.sh) checks 32,768 separate rays against the CPU. Nsight measures a separate launch. DRAM bytes per ray divide `dram__bytes_read.sum` by ray count.
- Run `python3 tools/plot_deck.py --track2` from the repository root. The command prefers the method CSVs in `results/rtx5070/` when present and otherwise uses the archived pair. Percentages use the available precision before rounding, including rounded Turing measurements.
