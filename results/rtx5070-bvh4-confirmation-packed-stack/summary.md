# RTX 5070 confirmation

This ablation measures aligned 40-byte triangles and lazy stack initialization against the fixed compact MSAH baseline. All MSAH variants used byte-identical BVH files.

The joint target passed. Comparisons below use the frozen tuned MSAH baseline. Negative changes are reductions.

| Scene | DRAM read change (95% CI) | Kernel-time change (95% CI) |
| --- | ---: | ---: |
| dragon | -50.67% [-51.72%, -49.58%] | -5.12% [-5.51%, -4.76%] |
| dragon_2x2x2 | -15.78% [-16.20%, -15.36%] | -6.24% [-6.69%, -5.77%] |
| sponza | -18.92% [-23.13%, -14.70%] | -1.49% [-1.96%, -1.02%] |
| sponza_2x2x1 | -40.96% [-41.93%, -39.94%] | -3.39% [-3.92%, -2.87%] |
| sponza_large | -19.79% [-20.34%, -19.24%] | -3.04% [-3.48%, -2.63%] |

The traffic gate requires at least 3% observed savings with a confidence interval supporting a reduction on Dragon and Sponza 2×2×1. The timing gate requires the upper confidence bound to stay at or below +1% on all five scenes.

[All paired effects](confirmation.csv) · [Tuned versus stock MSAH](msah-ablation.csv) · [Per-variant measurements](workloads.csv) · [Traffic versus kernel time](traffic-vs-kernel-time.svg) · [Traffic versus working set](traffic-vs-working-set.svg)
