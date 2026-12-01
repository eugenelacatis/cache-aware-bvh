# RTX 5070 whole-subtree grouping calibration

The 24 MiB and zero-capacity searches used the same pinned grouped MSAH tree and the same two independent 131,072-ray samples. Both tried disjoint subtree batches with leaf limit 12 and a 0.25% selection-sample triangle-work allowance. GPU measurements retained the existing compact nodes, breadth-first order, grouped triangles, and lazy stack. [Paired measurements](../rtx5070-bvh4-subtree-refine/matched.csv) · [Run manifest](../rtx5070-bvh4-subtree-refine/run.json)

| Scene | 24 MiB modeled misses | 24 MiB accepted replacements | Modeled GPU tree sectors |
| --- | ---: | ---: | ---: |
| T8 small | 0 → 0 | 3 | 7,796 → 7,787 |
| T8 large | 0 → 0 | 0 | 148,202 → 148,202 |
| Bistro Exterior | 610,498 → 610,498 | 0 | 4,364,027 → 4,364,027 |

The two searches produced identical traversal data on each scene. In Bistro, all four proposed batches failed to improve the modeled miss count in both searches, and both outputs matched unedited MSAH. The selector pooled identical GPU traversals. The candidate's paired-calibration estimate against the cold search was 0.00% on traffic and timing. [Calibration decision](calibration_decision.json) · [Bistro replay counts](../rtx5070-bvh4-subtree-refine/bistro_exterior/refinement.log)
