# RTX 5070 leaf ordering across 512-leaf tiles

The sweep reused the saved MSAH topology and the exact rank trace from the 64-leaf experiment. Both new orders exchanged equal-residue leaves across 512-leaf tiles, with the same grouped allocation, leaf membership, geometry bits, and box and triangle tests. [Paired measurements](matched.csv) · [Run manifest](run.json) · [Bistro geometry check](bistro_exterior/geometry-validation.log)

| Scene | Frequency order DRAM change | Frequency time change | Co-access order DRAM change | Co-access time change |
| --- | ---: | ---: | ---: | ---: |
| T8 small | −0.24% | −0.07% | −0.03% | +0.07% |
| T8 large | +1.10% | +0.02% | +2.54% | +0.04% |
| Bistro Exterior | −1.98% | +1.45% | −2.73% | +0.22% |

Changes are medians of three direct paired ratios against the saved spatial order. The direct Bistro comparison with frequency order gave the co-access arm +0.35% DRAM and −0.90% kernel time. Three-arm paired medians are calculated separately for each reference. Co-access order met the speed limit against both references and missed the 3% traffic gate. [Bistro reused trace and input checksums](bistro_exterior/inputs.json)
