# RTX 5070 measured cache reuse with surface-area weights

The calibration reused the saved breadth-first grouped MSAH and threshold-based `mem4` trees. The two new `mem4` trees kept the surface-area probabilities and estimated internal-node miss fractions from 262,144 separate bounce rays. Leaf costs, the box-test cost, compact nodes, grouped 40-byte triangles, and lazy stack traversal were held constant. [Paired measurements](../rtx5070-bvh4-surface-area-reuse/matched.csv) · [Run manifest](../rtx5070-bvh4-surface-area-reuse/run.json)

The binary Bistro trace touched 91.30 MiB of unique sectors and produced distinct traversal data at both replay capacities. The two T8 traces touched 0.51 and 7.78 MiB. Within each T8 scene, both capacities produced identical traversal data and the selector pooled their captures. [Bistro inputs and checksums](../rtx5070-bvh4-surface-area-reuse/bistro_exterior/inputs.json)

| Candidate versus matched MSAH | Bistro DRAM read change | Bistro kernel-time change | Worst calibration slowdown |
| --- | ---: | ---: | ---: |
| Previous node-only threshold, τ = 0.1 | −3.25% | −0.91% | 0.00% |
| Measured reuse, 24 MiB | +1.85% | +3.16% | +20.54% |
| Measured reuse, 48 MiB | +3.43% | +3.19% | +20.54% |

The table gives the selector's estimates. Direct Bistro paired medians for the threshold candidate were −3.25% DRAM and +0.43% kernel time. This tree is byte-identical to the candidate that saved 0.11% in the preceding screen, so the fresh-seed confirmation estimates how much of the measured saving persists. [Selection decision](calibration_decision.json) · [Per-scene comparisons](calibration_by_scene.csv) · [Prior screen](../rtx5070-bvh4-selection-grouped-node-order/summary.md)
