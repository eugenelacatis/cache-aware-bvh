# Quarter-size Bistro screen with shared-sector placement first

CUDA repartitioning used the saved shared-sector MSAH tree as its input. Sibling exchanges preserved leaf counts and offsets, so each candidate was scored against its final packed sector layout. This screen used 262,144 bounce rays, three paired rounds, four profiler warmups, and the same traversal binary as the repartition-first screen. Exact primitive coverage, bounds, and hit checks passed for all four arms.

| Variant | Median DRAM change vs tuned MSAH | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector MSAH | −0.52% | +0.18% |
| Shared-sector placement, then CUDA repartition with inter-group reuse | +3.41% | −0.20% |
| Shared-sector placement, then CUDA repartition without inter-group reuse | −3.14% | −0.30% |

The version without inter-group reuse reduced DRAM reads versus tuned MSAH by 3.14%, 9.25%, and 3.06% in the three pairs. This is a calibration candidate for a million-ray check. The inter-group reuse variant used 3.95% more DRAM than shared-sector MSAH in the median pair, so this screen gives no evidence that the extra reuse term helps. All arms used 139,648,864 GPU-resident BVH bytes. [Matched measurements](matched.csv) · [Run settings](run.json) · [Hit verification](bistro_exterior/verification.log)
