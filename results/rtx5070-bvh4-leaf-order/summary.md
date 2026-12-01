# RTX 5070 leaf ordering within packing windows

All arms used the same grouped, compact, breadth-first MSAH topology and 12-slot lazy-stack kernel. The derived orders shared one closest-hit training trace of 131,072 independent rays. They retained the parent and slot of every leaf, the exact triangle bits, and all node bounds. GPU allocation and measured box and triangle tests agreed in every pair. [Paired measurements](matched.csv) · [Run manifest](run.json) · [Bistro geometry check](bistro_exterior/geometry-validation.log)

| Scene | Frequency order DRAM change | Frequency time change | Co-access order DRAM change | Co-access time change |
| --- | ---: | ---: | ---: | ---: |
| T8 small | +0.35% | +0.00% | −0.49% | +0.01% |
| T8 large | +3.39% | +0.01% | −0.51% | +0.07% |
| Bistro Exterior | −1.58% | +1.80% | −1.07% | +0.14% |

Changes are medians of three direct paired ratios against the saved spatial order. On Bistro, co-access order read 0.16% more DRAM and ran 1.63% faster than frequency order. It met the timing limit against the saved spatial order and missed the 3% calibration traffic screen. This experiment changed which leaf blocks could share sectors and kept their logical grouping fixed. [Bistro ranking provenance](bistro_exterior/inputs.json)
