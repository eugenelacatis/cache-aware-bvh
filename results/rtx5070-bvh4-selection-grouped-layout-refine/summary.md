# RTX 5070 local replay in the grouped GPU layout

Both searches started from the same saved grouped breadth-first MSAH tree on each scene. Both used compact nodes, grouped 40-byte triangles, a lazy stack, and separate 131,072-ray ranking and selection samples. The 24 MiB search and zero-capacity control used the same traversal-work and hit guards. [Paired measurements](../rtx5070-bvh4-grouped-layout-refine/matched.csv) · [Run manifest](../rtx5070-bvh4-grouped-layout-refine/run.json)

| Scene | Cold-search edits | 24 MiB search edits | Initial 24 MiB selection misses |
| --- | ---: | ---: | ---: |
| T8 small | 3 | 0 | 0 |
| T8 large | 0 | 0 | 0 |
| Bistro Exterior | 0 | 0 | 610,498 |

The 24 MiB search returned the unedited MSAH traversal on all three scenes. On Bistro the cold search also returned that tree, so the selector pooled their GPU captures. The measured traffic and timing effects were both 0.00% at the shared traversal, and the 3% calibration screen remained unmet. [Calibration decision](calibration_decision.json) · [Bistro replay log](../rtx5070-bvh4-grouped-layout-refine/bistro_exterior/refinement.log)

## Bistro ranking preflight

An offline follow-up reused the same starting tree and samples. `--observed-ranking` used measured visits and miss fractions instead of surface-area visits to shortlist edits. All eight candidate batches in each setting passed the structure and hit checks. No candidate reduced modeled misses within the work guard.

| Ranking at 24 MiB | Batch limit | Candidates blocked by work guard | Best miss reduction before work guard |
| --- | ---: | ---: | ---: |
| Surface-area visits | 8 | 1 | 13 sectors (0.002%) |
| Observed visits | 8 | 1 | 94 sectors (0.015%) |
| Observed visits | 64 | 3 | 184 sectors (0.030%) |

The zero-capacity observed ranking at batch limit 8 also returned the starting tree. Its best candidate before the work guard reduced the cold-sector count by 2,365 out of 9,459,233. Every preflight output had the starting tree's checksum, so the hardware matrix stayed unchanged. [Bistro starting tree and sample checksums](../rtx5070-bvh4-grouped-layout-refine/bistro_exterior/inputs.json)
