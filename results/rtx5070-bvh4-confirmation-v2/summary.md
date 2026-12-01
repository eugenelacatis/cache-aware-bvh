# RTX 5070 confirmation

The joint target was not met. Comparisons below use the frozen tuned MSAH baseline. Negative changes are reductions.

| Scene | DRAM read change (95% CI) | Kernel-time change (95% CI) |
| --- | ---: | ---: |
| dragon | +32.63% [+31.27%, +33.95%] | +9.27% [+8.76%, +9.77%] |
| dragon_2x2x2 | +52.87% [+52.40%, +53.33%] | +13.24% [+12.64%, +13.85%] |
| sponza | -1.58% [-5.10%, +2.04%] | +7.32% [+6.89%, +7.76%] |
| sponza_2x2x1 | +47.94% [+46.16%, +49.63%] | +16.30% [+15.75%, +16.82%] |
| sponza_large | +56.94% [+56.08%, +57.80%] | +15.34% [+14.90%, +15.80%] |

The traffic gate requires at least 7% observed savings with a confidence interval supporting a reduction on Dragon and Sponza 2×2×1. The timing gate requires the upper confidence bound to stay at or below +1% on all five scenes.

[All paired effects](confirmation.csv) · [Tuned versus stock MSAH](msah-ablation.csv) · [Per-variant measurements](workloads.csv) · [Traffic versus kernel time](traffic-vs-kernel-time.svg) · [Traffic versus working set](traffic-vs-working-set.svg)
