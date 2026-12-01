# Corrected RTX 5070 matched calibration

The matched sweep recorded 252 profiles across three scenes. All 84 scene and variant combinations passed CPU/GPU closest-hit verification on 32,768 rays and the stratified 256-ray brute-force check. The cache-aware and MSAH trees in each pair used the same source BVH, visit probabilities, leaf cap, and traversal encoding.

| Scene | Best traffic reduction within the 1% timing margin | DRAM read change | Kernel-time change |
| --- | --- | ---: | ---: |
| Bistro Exterior | Surface-area probabilities, cap 4, τ = 0.1 | −1.35% | −2.13% |
| T8 large | Surface-area probabilities, cap 4, τ = 0.01 | −4.33% | −1.27% |
| T8 small | Surface-area probabilities, cap 4, τ = 0.1 | −3.99% | +0.23% |

Changes are medians of three paired calibration rounds. None of these matched variants reached 7% traffic savings on calibration. This table precedes selection of the tuned MSAH reference and the held-out Dragon and Sponza confirmation.

[Paired measurements](matched.csv) · [Bistro geometry provenance](../rtx5070-bvh4-matched-bistro/geometry.md)
