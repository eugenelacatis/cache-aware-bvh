# Three-pass layout-first CUDA repartitioning on the Bistro quick screen

The CUDA pass started from the same saved shared-sector MSAH tree and kept every leaf's count and offset fixed. Inter-group reuse accepted 435, 41, and 2 exchanges in successive passes. With inter-group reuse disabled, the corresponding counts were 504, 55, and 5. All four trees passed primitive coverage, conservative bounds, and CUDA hit checks.

| Variant | Median DRAM change vs tuned MSAH | Median kernel-time change | Median DRAM change vs shared-sector MSAH |
| --- | ---: | ---: | ---: |
| Shared-sector MSAH | +1.87% | −0.08% | 0.00% |
| Three-pass CUDA repartition with inter-group reuse | −0.91% | −0.23% | −2.91% |
| Three-pass CUDA repartition without inter-group reuse | −1.79% | −0.77% | −1.07% |

Neither three-pass arm reached the 3% target versus tuned MSAH on the 262,144-ray sample. The reuse-aware arm had the stronger median effect against MSAH with the same layout, with two reductions and one increase across the three pairs. [Matched measurements](matched.csv) · [Run settings](run.json) · [Hit verification](bistro_exterior/verification.log)
