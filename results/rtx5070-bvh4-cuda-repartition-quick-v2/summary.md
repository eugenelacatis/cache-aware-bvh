# Quarter-size Bistro screen for CUDA leaf repartitioning

All five arms used the same traversal binary on the RTX 5070 and passed exact primitive coverage, bounds, and hit verification. The three paired rounds used 262,144 bounce rays per launch. Nsight Compute measured DRAM after four warmup launches. Per-arm tree checksums match the 65,536-ray screen.

| Variant | Median DRAM change vs tuned MSAH | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector MSAH | +0.83% | +0.35% |
| CUDA repartition | +1.16% | −0.49% |
| CUDA repartition, then shared-sector placement | +7.42% | +0.18% |
| CUDA repartition without inter-group reuse, then shared-sector placement | +3.40% | −0.20% |

The combined warm variant's within-round traffic changes were −1.51%, +7.42%, and +13.38%. It missed the 3% screening target. Tuned MSAH traffic ranged from 93.19 to 95.85 MB per launch. The CUDA pass accepted 435 pairs in the warm arm, with 3,180 fewer modeled sectors on its offline selection sample. The resulting trees all occupied 139,648,864 bytes on the GPU. [Paired measurements](matched.csv) · [Run settings](run.json) · [Bistro hit checks](bistro_exterior/verification.log)
