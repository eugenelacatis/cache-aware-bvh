# RTX 5070 shared-sector leaf ordering

The 4,096-leaf builder layout starts from the frequency permutation and swaps equal-residue leaves when the swaps increase co-access to an actual shared 32-byte sector. The four controls, ranking trace, million-ray profiling sample, and traversal binary match the [archived scale comparison](../rtx5070-bvh4-leaf-order-4096/summary.md) by checksum. Every arm retained the same logical BVH, uploaded bytes, and box and triangle test counts. [Run manifest](run.json) · [Bistro geometry check](bistro_exterior/geometry-validation.log)

| Scene | Frequency vs spatial DRAM / time | Shared-sector vs spatial DRAM / time | Shared-sector vs frequency DRAM / time |
| --- | ---: | ---: | ---: |
| T8 small | +0.57% / +0.03% | −0.55% / +0.03% | −1.87% / 0.00% |
| T8 large | −7.79% / +0.03% | +1.06% / −0.06% | +0.89% / −0.09% |
| Bistro Exterior | −1.09% / +0.12% | −1.66% / −0.37% | −0.67% / −0.02% |

The table gives medians of three direct paired rounds. The shared-sector order met the calibration timing limit on all three scenes and was 1.34 percentage points short of the 3% Bistro traffic screen. The shared-sector order avoided 59,939 more modeled requests than the frequency order on the ranking sample and 34,403 more on the separate selection sample of 131,072 rays. The latter is 0.88% of the frequency order's modeled leaf-sector requests. All 15 CPU/GPU hit and smaller brute-force checks passed. [Paired measurements](matched.csv) · [Bistro sector counts](bistro_exterior/mem_grouped_sector4096.leaf-order.json) · [Bistro hit checks](bistro_exterior/verification.log)
