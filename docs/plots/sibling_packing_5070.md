# Sibling packing and traversal on the RTX 5070

In the original run, Prepared read fewer bytes than Compact + Grouped but took longer on both scenes. Direct child ordering brought mean time below Compact + Grouped without changing the size of the packed BVH.

![DRAM reads and mean traversal time for five stages on two scenes](sibling_packing_5070.png)

## Original measurements relative to Compact + Grouped

Negative changes indicate fewer bytes read or less kernel time. All deltas use the original CSV precision before rounding.

### Dragon 2×2×2

| Stage | BVH MiB | DRAM B/ray | Δ DRAM | L2 hit | Mean ± SD (ms) | Δ time |
|---|---:|---:|---:|---:|---:|---:|
| Stock MSAH4 | 466.6 | 921.7 | +88.8% | 87.20% | 8.189 ± 0.163 | +29.7% |
| Compact + Grouped | 334.6 | 488.3 | — | 93.65% | 6.316 ± 0.254 | — |
| Sibling Prepared | 250.2 | 413.4 | -15.3% | 94.72% | 6.412 ± 0.247 | +1.5% |
| Sibling Direct | 250.2 | 395.5 | -19.0% | 93.00% | 5.831 ± 0.199 | -7.7% |
| Mem4 Sibling Direct | 250.2 | 390.7 | -20.0% | 93.10% | 5.774 ± 0.196 | -8.6% |

### Sponza 4×4×2

| Stage | BVH MiB | DRAM B/ray | Δ DRAM | L2 hit | Mean ± SD (ms) | Δ time |
|---|---:|---:|---:|---:|---:|---:|
| Stock MSAH4 | 543.6 | 751.4 | +76.9% | 89.59% | 8.558 ± 0.221 | +14.2% |
| Compact + Grouped | 396.6 | 424.8 | — | 94.49% | 7.496 ± 0.280 | — |
| Sibling Prepared | 308.5 | 354.0 | -16.7% | 95.63% | 7.671 ± 0.214 | +2.3% |
| Sibling Direct | 308.5 | 344.1 | -19.0% | 92.34% | 6.653 ± 0.279 | -11.2% |
| Mem4 Sibling Direct | 308.5 | 330.2 | -22.3% | 92.33% | 6.417 ± 0.196 | -14.4% |

## What changes on the same tuned MSAH4 tree?

Compact + Grouped uses compact nodes, dense triangle groups and a lazy stack. Prepared adds sibling vertex reuse across up to four leaves, tail filling and prepared decoding together. This comparison cannot isolate the effect of packing alone. Direct adds only `--sibling-direct-child-order`, selecting a specialized kernel at the same BVH size.

| Scene | Step | Δ DRAM B/ray | Δ kernel time (ms) | Long-scoreboard stalls per active warp |
|---|---|---:|---:|---:|
| Dragon 2×2×2 | Compact + Grouped → Prepared | -74.8 (-15.3%) | +0.095 (+1.5%) | 73.63% → 73.71% |
| Dragon 2×2×2 | Prepared → Direct | -17.9 (-4.3%) | -0.581 (-9.1%) | 73.71% → 58.59% |
| Sponza 4×4×2 | Compact + Grouped → Prepared | -70.8 (-16.7%) | +0.175 (+2.3%) | 60.49% → 63.02% |
| Sponza 4×4×2 | Prepared → Direct | -9.9 (-2.8%) | -1.017 (-13.3%) | 63.02% → 46.86% |

The counters alone cannot establish why the kernel time changed. Stock uses a different MSAH4 build, and Mem4 Sibling Direct changes the tree collapse to Mem4 (τ = 0.1). Dragon 3×3×2 exceeds the 256 MiB sibling offset limit.

**Dragon 2×2×2.** The two Direct trees in the local cache are byte-identical after the 128-byte header. Their timing difference cannot establish an advantage for the Mem4 collapse rule.

## Three additional timing passes

Prepared finished ahead of Compact in some passes and behind it in others on both scenes. Direct finished ahead of Compact in all six comparisons.

Each pass runs all five layouts in the table order using the original rays. These medians and ranges exclude the original profiled run. Each percentage compares two mean times from the same pass. The fixed order could affect small differences.

| Scene | Layout | Median ms [min, max] | Δ time vs Compact [min, max] | Faster than Compact |
|---|---|---:|---:|---:|
| Dragon 2×2×2 | Stock MSAH4 | 8.026 [7.926, 8.049] | +28.0% [+26.8%, +28.0%] | 0/3 |
| Dragon 2×2×2 | Compact + Grouped | 6.271 [6.252, 6.290] | — | — |
| Dragon 2×2×2 | Sibling Prepared | 6.265 [6.231, 6.332] | +0.2% [-0.9%, +1.0%] | 1/3 |
| Dragon 2×2×2 | Sibling Direct | 5.685 [5.644, 5.733] | -9.6% [-10.0%, -8.3%] | 3/3 |
| Dragon 2×2×2 | Mem4 Sibling Direct | 5.660 [5.656, 5.698] | -9.8% [-10.0%, -8.9%] | 3/3 |
| Sponza 4×4×2 | Stock MSAH4 | 8.383 [8.354, 8.555] | +13.7% [+11.7%, +14.1%] | 0/3 |
| Sponza 4×4×2 | Compact + Grouped | 7.476 [7.375, 7.496] | — | — |
| Sponza 4×4×2 | Sibling Prepared | 7.380 [7.377, 7.383] | -1.3% [-1.6%, +0.1%] | 2/3 |
| Sponza 4×4×2 | Sibling Direct | 6.452 [6.379, 6.535] | -12.6% [-14.9%, -12.5%] | 3/3 |
| Sponza 4×4×2 | Mem4 Sibling Direct | 6.449 [6.421, 6.538] | -14.0% [-14.1%, -11.4%] | 3/3 |

### Direct child ordering on the same tree

- On Dragon 2×2×2, the median time change from Prepared to Direct was -8.8% (range -10.9% to -8.5%).
- On Sponza 4×4×2, the median time change from Prepared to Direct was -12.6% (range -13.6% to -11.4%).

## Measurement and reproduction

- By default, the [runner](../../scripts/run_2070s_method.sh) checks each stage against the CPU using 32,768 separate rays (seed 104790) before timing 1,000,000 closest-hit bounce rays (seed 104789). It stops on hit/miss differences or distance errors above `1e-4 × max(1, |CPU distance|)`. The timing CSV does not record the separate verification pass.
- Each timing run has five warmups and 20 measured launches. Sample SD measures within-run variation. Small differences need independent runs to establish repeatability.
- Nsight Compute profiles a separate launch after one warmup (defaults `--clock-control base --cache-control none`). DRAM reads equal `dram__bytes_read.sum` divided by the ray count. L2 hit rates count sectors.
- Run `python3 tools/analyze_sibling_packing.py` from the repository root with `harsha_method_timing.csv` and `harsha_method_ncu.csv` in `results/rtx5070/`. Generate the inputs with `./scripts/run_5070_method.sh` if needed. Run `./scripts/run_5070_study.sh --siblings` before the analysis to include the three timing passes.
