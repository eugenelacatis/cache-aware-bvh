# RTX 5070 confirmation

The joint target was not met. Comparisons below use the frozen tuned MSAH baseline. Negative changes are reductions.

| Scene | DRAM read change (95% CI) | Kernel-time change (95% CI) |
| --- | ---: | ---: |
| dragon | +2.01% [-0.70%, +4.86%] | +0.12% [-0.44%, +0.67%] |
| dragon_2x2x2 | +0.40% [-0.02%, +0.79%] | -0.38% [-0.74%, +0.00%] |
| sponza | +2.18% [-5.52%, +10.49%] | -0.06% [-0.42%, +0.29%] |
| sponza_2x2x1 | -0.88% [-3.00%, +1.11%] | -0.12% [-0.57%, +0.30%] |
| sponza_large | -0.08% [-0.78%, +0.58%] | -0.59% [-0.96%, -0.20%] |

The traffic gate requires at least 3% observed savings with a confidence interval supporting a reduction on Dragon and Sponza 2×2×1. The timing gate requires the upper confidence bound to stay at or below +1% on all five scenes.

[All paired effects](confirmation.csv) · [Tuned versus stock MSAH](msah-ablation.csv) · [Per-variant measurements](workloads.csv) · [Traffic versus kernel time](traffic-vs-kernel-time.svg) · [Traffic versus working set](traffic-vs-working-set.svg)
