# Spill-aware BVH4 subtree replay

The CPU replay used the saved breadth-first MSAH tree, compact node bounds, grouped 40-byte triangles, and a 12-entry short stack. It counted overflow pushes at the parent that issued them, then ranked disjoint subtree merges with at most 12 triangles by the overflow pushes they could remove. The 24 MiB replay used the same separate 131,072-ray ranking and selection samples as the [geometry-first subtree experiment](../rtx5070-bvh4-selection-subtree-refine/summary.md). All three scene manifests matched the archived base, control, and ray checksums. [Configuration](../../scripts/bvh4_configs/grouped-spill-refine.json) · [Bistro inputs](bistro_exterior/inputs.json)

| Scene | Ranking sample overflow pushes | Pushes inside the first ranked batch | Selection sample starting pushes | Best before work checks | Accepted pushes |
| --- | ---: | ---: | ---: | ---: | ---: |
| T8 small | 0 | 0 | 0 | 0 | 0 |
| T8 large | 0 | 0 | 0 | 0 | 0 |
| Bistro Exterior | 82,595 | 2,106 | 81,320 | 80,623 | 81,320 |

The best Bistro candidate removed 697 pushes, or 0.86%, before the work checks. All four proposed batches increased triangle tests. Two also increased modeled geometry misses. None exceeded the other traversal limits. The accepted spill-aware output was byte-identical to grouped MSAH on all three scenes, so the preflight produced no new tree to profile. Overflow pushes are modeled traversal events. The RTX 5070 DRAM counter also includes other local memory traffic and global accesses. [Bistro replay log](bistro_exterior/refinement.log) · [T8 small replay](t8_small/refinement.log) · [T8 large replay](t8_large/refinement.log) · [Prior hardware diagnostics](../rtx5070-bvh4-stack-pressure/summary.md)
