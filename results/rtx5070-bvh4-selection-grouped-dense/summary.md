# RTX 5070 grouped triangle calibration

The sweep measured 13 configurations on T8 small, T8 large, and Bistro Exterior, with three paired rounds per configuration. All arms passed hit verification. [Paired measurements](../rtx5070-bvh4-grouped-dense/matched.csv) · [Run manifest](../rtx5070-bvh4-grouped-dense/run.json)

## Cache-aware grouping

The selected cache-aware configuration used node-only cache discounts at τ = 0.1, compact-node and packed-leaf costs, and grouped dense triangles. Compared with the tuned MSAH reference using dense triangles, it reduced Bistro DRAM reads by 1.10% and met the 1% timing margin on every calibration scene. The worst slowdown was 0.66%. The result fell short of the 3% traffic screen. In the direct Bistro comparison with the MSAH control using the same cost and layout settings, median paired changes were −0.73% DRAM reads and −0.96% kernel time. [Selection decision](calibration_decision.json) · [Per-scene estimates](calibration_by_scene.csv)

## Triangle layout on the fixed MSAH tree

On Bistro, grouped dense triangles reduced GPU-resident BVH bytes by 9.22%, DRAM reads by 0.80%, and kernel time by 0.66% compared with aligned 40-byte triangles. The aligned and grouped variants used the same serialized MSAH tree and lazy stack. These are median direct paired effects over three rounds. [Bistro inputs and tree checksums](../rtx5070-bvh4-grouped-dense/bistro_exterior/inputs.json)
