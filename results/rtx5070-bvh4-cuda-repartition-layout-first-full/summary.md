# Million-ray Bistro check for layout-first CUDA leaf repartitioning

The layout-first candidate from the quarter-size screen was byte-identical. All three arms used the same million bounce rays and traversal binary, passed exact primitive coverage and bounds checks, and reported zero GPU hit mismatches. The CUDA search accepted 504 sibling exchanges with inter-group reuse disabled. All three trees occupied 139,648,864 bytes on the GPU.

| Comparison | Median DRAM read change | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector layout versus tuned MSAH | −2.42% | −2.29% |
| Shared-sector layout and CUDA repartition versus tuned MSAH | −2.66% | −2.37% |
| CUDA repartition versus shared-sector MSAH | −0.25% | −0.12% |

The combined variant reduced DRAM reads versus tuned MSAH by 2.66%, 3.16%, and 1.13% in the three pairs. Its worst paired slowdown was 0.09%. The median DRAM effect was 0.34 percentage points short of the 3% calibration target. This run measures Bistro calibration. Dragon and tiled Sponza still require held-out measurements. [Matched measurements](matched.csv) · [Run settings](run.json) · [Hit verification](bistro_exterior/verification.log)
