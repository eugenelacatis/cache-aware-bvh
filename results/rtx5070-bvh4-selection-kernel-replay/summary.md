# RTX 5070 BVH4 traversal and layout calibration

The replay measured 11 configurations on T8 small, T8 large, and Bistro Exterior. Each configuration completed three paired rounds with one million closest-hit bounce rays per round. The selector took the median of each configuration's paired ratios to stock MSAH4 and pooled samples with identical traversal data and GPU flags. [Paired measurements](../rtx5070-bvh4-kernel-replay/matched.csv) · [Run manifest](../rtx5070-bvh4-kernel-replay/run.json)

## Layout and stack changes on the same MSAH4 tree

Switching the existing compact-node MSAH4 tree to 40-byte triangles in sector-aligned leaves and enabling the lazy stack reduced DRAM reads and kernel time in all three scenes. The table compares the selector's estimates for each variant with the old compact traversal on the same tree. Each cell shows the change in DRAM reads and kernel time, respectively. [Per-scene estimates](calibration_by_scene.csv)

| Scene | Aligned triangles | Lazy stack | Aligned triangles and lazy stack |
| --- | ---: | ---: | ---: |
| T8 small | −3.10%, +0.08% | −3.12%, −10.03% | −5.36%, −10.02% |
| T8 large | +0.07%, +0.03% | −3.62%, −6.98% | −5.86%, −7.03% |
| Bistro Exterior | −12.44%, −1.05% | −18.76%, −4.01% | −30.63%, −4.87% |

On Bistro Exterior, the combined variant also reduced GPU-resident BVH bytes by 7.78%. The L2 sector hit rate rose from 92.95% to 96.50%, and local-memory store sectors fell 10.60%. The four batched replay variants yielded the same traversal data and GPU flags as the lazy-stack control on all three scenes, so the selector pooled those results. [Bistro timings and BVH bytes](../rtx5070-bvh4-kernel-replay/bistro_exterior/timing.csv) · [Bistro counters](../rtx5070-bvh4-kernel-replay/bistro_exterior/diagnostics.csv) · [Traversal hashes for T8 small](../rtx5070-bvh4-kernel-replay/t8_small/inputs.json), [T8 large](../rtx5070-bvh4-kernel-replay/t8_large/inputs.json), and [Bistro Exterior](../rtx5070-bvh4-kernel-replay/bistro_exterior/inputs.json)

## Cache-aware topology against tuned MSAH4

The selector chose compact-node MSAH4 with aligned triangles and the lazy stack as the tuned reference. The selected cache-aware candidate used the same traversal settings and a surface-area-based, node-only cache objective with τ = 0.1. It met the calibration speed limit with a worst slowdown of +0.72%, but Bistro DRAM reads rose by 0.18%, missing the required 3% reduction. This replay covered the three calibration scenes. [Per-scene comparisons](calibration_by_scene.csv) · [Selection decision](calibration_decision.json)

| Scene | DRAM read change | Kernel-time change |
| --- | ---: | ---: |
| T8 small | +0.03% | +0.72% |
| T8 large | 0.00% | 0.00% |
| Bistro Exterior | +0.18% | −0.68% |
