# Compact BVH4 builder calibration

The RTX 5070 sweep covered 22 configurations on T8 small, T8 large, and Bistro Exterior, with three paired trials per configuration. The selector pooled measurements when the traversal inputs and GPU flags matched. It retained separate raw trials and file checksums.

The selected cache-aware configuration used surface-area probabilities, a cache threshold of 0.01, and compact traversal. The tuned reference used surface-area MSAH and priced the compact nodes during the build.

| Calibration scene | DRAM read change | Kernel-time change |
| --- | ---: | ---: |
| T8 small | −2.64% | +0.33% |
| T8 large | −0.27% | −1.92% |
| Bistro Exterior | +1.25% | −1.88% |

The selected configuration met the calibration speed limit. Bistro traffic increased, so it did not advance to held-out confirmation. The previously verified compact MSAH topology is the starting control for the stack and triangle-layout ablations.

[Per-scene comparisons](calibration_by_scene.csv) · [Selection decision](calibration_decision.json) · [Paired measurements](../rtx5070-bvh4-work-compact/matched.csv)
