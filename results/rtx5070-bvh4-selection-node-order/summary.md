# RTX 5070 node order with aligned triangles

The sweep reused the saved 4-wide MSAH and node-only `mem4` trees at τ = 0.1. Each tree ran in its saved depth-first order and a breadth-first copy with the same leaves. All four arms used compact nodes, aligned 40-byte triangles, and the lazy stack. Box and triangle tests per ray were unchanged when switching order within each tree. [Paired measurements](../rtx5070-bvh4-node-order/matched.csv) · [Run manifest](../rtx5070-bvh4-node-order/run.json)

On Bistro, breadth-first order lowered DRAM reads on both trees by a similar amount. The table shows median direct paired changes across the three Bistro rounds.

| Comparison | DRAM read change | Kernel-time change |
| --- | ---: | ---: |
| Breadth-first versus depth-first MSAH | −1.82% | +0.85% |
| Breadth-first versus depth-first `mem4` | −1.52% | +0.57% |
| Breadth-first `mem4` versus breadth-first MSAH | −0.08% | −2.28% |

The selector kept depth-first `mem4`. It met the timing margin on all three calibration scenes and reduced Bistro DRAM reads by 0.57% versus tuned MSAH. The 3% traffic screen remained unmet. [Selection decision](calibration_decision.json) · [Per-scene estimates](calibration_by_scene.csv)
