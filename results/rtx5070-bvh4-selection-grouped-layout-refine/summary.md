# RTX 5070 local replay in the grouped GPU layout

Both searches started from the same saved grouped breadth-first MSAH tree on each scene. Both used compact nodes, grouped 40-byte triangles, a lazy stack, and separate 131,072-ray ranking and selection samples. The 24 MiB search and zero-capacity control used the same traversal-work and hit guards. [Paired measurements](../rtx5070-bvh4-grouped-layout-refine/matched.csv) · [Run manifest](../rtx5070-bvh4-grouped-layout-refine/run.json)

| Scene | Cold-search edits | 24 MiB search edits | Initial 24 MiB selection misses |
| --- | ---: | ---: | ---: |
| T8 small | 3 | 0 | 0 |
| T8 large | 0 | 0 | 0 |
| Bistro Exterior | 0 | 0 | 610,498 |

The 24 MiB search returned the unedited MSAH traversal on all three scenes. On Bistro the cold search also returned that tree, so the selector pooled their GPU captures. The measured traffic and timing effects were both 0.00% at the shared traversal, and the 3% calibration screen remained unmet. [Calibration decision](calibration_decision.json) · [Bistro replay log](../rtx5070-bvh4-grouped-layout-refine/bistro_exterior/refinement.log)
