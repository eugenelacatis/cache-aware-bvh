# Quarter-size Bistro screen for CUDA exchanges across branches

The CUDA builder started from the shared-sector MSAH tree, ran one sibling pass, then searched for exchanges between overlapping neighboring branches. The cross-branch pass kept triangle blocks the same size and required each new leaf to fit inside its original branch bounds. It accepted eight additional exchanges in each arm.

| Variant | Median DRAM read change vs tuned MSAH | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector MSAH | −11.12% | −0.18% |
| Sibling and cross-branch passes, 64-group reuse window | +1.55% | −0.35% |
| Sibling and cross-branch passes, no inter-group reuse | −9.83% | −0.45% |

The combined arm with no inter-group reuse read 1.49% more DRAM than shared-sector MSAH in the median pair and read more in all three pairs. Tuned MSAH read 80.9–88.9 MB across the three 262,144-ray runs, and the shared-sector control ranged from 78.8 to 85.5 MB. The small run has substantial variation, and the consistent deficit versus shared-sector MSAH gives little reason to advance this variant. All four arms had exact geometry coverage, zero hit mismatches, and 139,648,864 GPU-resident BVH bytes. [Matched measurements](matched.csv) · [Builder log](bistro_exterior/sector_cold.log) · [Run settings](run.json)
