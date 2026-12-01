# RTX 5070 node order with grouped triangles

The sweep compared saved depth-first and breadth-first copies of the same grouped MSAH and cache-aware trees. The paired arms kept their leaf blocks, compact nodes, grouped triangle encoding, and lazy stack. All arms passed hit verification. [Paired measurements](../rtx5070-bvh4-grouped-node-order/matched.csv) · [Run manifest](../rtx5070-bvh4-grouped-node-order/run.json)

The selector kept breadth-first MSAH as the tuned reference. With the same order and GPU representation, the selected cache-aware tree reduced Bistro DRAM reads by 0.11% and met the timing guard on every calibration scene. The 3% traffic screen remained unmet. [Selection decision](calibration_decision.json) · [Per-scene estimates](calibration_by_scene.csv)

| Bistro comparison | DRAM read change | Kernel-time change |
| --- | ---: | ---: |
| Breadth-first versus depth-first MSAH | −1.84% | +0.36% |
| Breadth-first versus depth-first `mem4` | −1.95% | −0.23% |
| Breadth-first `mem4` versus dense MSAH | −3.19% | +0.96% |
| Breadth-first `mem4` versus breadth-first grouped MSAH | −0.11% | −0.96% |

The table gives median direct paired changes over three rounds. Applying breadth-first order to MSAH accounted for most of the apparent traffic advantage against the dense reference.
