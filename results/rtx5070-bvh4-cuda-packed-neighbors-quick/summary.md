# Quarter-size Bistro screen with packed-neighbor scoring

Both CUDA arms started from the same shared-sector MSAH tree and kept the triangle count and packed offset of each leaf fixed. The new score traced the actual grouped representation and charged a shared boundary sector once when either leaf touched it in a submitted group of 32 rays. It applied 475 exchanges and skipped eight whose neighbors were already edited. The pair-only score applied 504 exchanges. All four arms occupied 139,648,864 GPU-resident BVH bytes and passed primitive, bound, and hit checks.

| Variant | Median DRAM read change vs tuned MSAH | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector MSAH | −2.29% | −0.69% |
| Sibling repartition scored using only the two edited leaves | +8.16% | −0.62% |
| Sibling repartition scored with adjacent packed leaves | −1.71% | −0.76% |

The adjacent-leaf arm read less than the pair-only arm in all three rounds, with paired changes of −0.12%, −19.06%, and −0.01%. It read 0.59% more than the shared-sector control in the median pair and read more in all three rounds. The pair-only tree matches the previous layout-first screen byte for byte, and its measured change ranged from −1.59% to +12.69% in this run. This level of variation makes small differences inconclusive. [Matched measurements](matched.csv) · [Run settings](run.json) · [Hit verification](bistro_exterior/verification.log)
