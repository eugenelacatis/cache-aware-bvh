# RTX 5070 bounded cache discount calibration

The sweep applied 12.5% and 25% of the measured internal-node cache discount at 24 MiB. Both used the same checksummed 262,144-ray reuse trace as the raw discount, surface-area probabilities, full leaf costs, and the grouped breadth-first traversal. The stock, tuned MSAH, and threshold-based `mem4` controls reused their saved trees. [Paired measurements](../rtx5070-bvh4-bounded-reuse/matched.csv) · [Run manifest](../rtx5070-bvh4-bounded-reuse/run.json)

| Candidate versus matched MSAH | Bistro DRAM read change | Bistro kernel-time change | Worst calibration slowdown |
| --- | ---: | ---: | ---: |
| 12.5% of the measured discount | +0.71% | +0.23% | +0.72% |
| 25% of the measured discount | +0.54% | +0.43% | +1.73% |

The table gives the selector's estimates. Basing the discount on the same reuse trace and reducing its weight brought the worst slowdown down from 20.54% for the full discount to 0.72% at the smaller weight. Both weights increased Bistro DRAM reads, so neither advanced to held-out confirmation. [Selection decision](calibration_decision.json) · [Per-scene estimates](calibration_by_scene.csv) · [Full-discount calibration](../rtx5070-bvh4-selection-surface-area-reuse/summary.md)
