# Short Bistro screen using the pinned ray stream

This screen took the first 262,144 rays of the pinned, shuffled million-ray Bistro stream. Tuned MSAH tested 127.9286 boxes per ray, within 0.13% of the 128.0897 measured at one million rays. The earlier separately generated 262,144-ray file averaged 107.5295. Profiling used three paired rounds with a median of five launches per arm in each round.

| Variant | Median DRAM read change vs tuned MSAH | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector MSAH | −5.41% | +0.24% |
| CUDA sibling pass with a four-group reuse window | −4.23% | +0.15% |
| CUDA sibling pass with no inter-group reuse | −4.56% | −0.05% |

The frozen pass with no inter-group reuse reduced reads versus tuned MSAH by 4.56%, 8.19%, and 4.10%. The four-group window reduced reads versus the frozen pass by 0.13% in the median pair and increased kernel time by 0.17%. The shared-sector control read less than the frozen pass in two pairs. All arms had zero hit mismatches and occupied 139,648,864 GPU-resident BVH bytes. These measurements support keeping the shorter ray stream for screening and retaining the frozen pass for larger tests. [Matched measurements](matched.csv) · [Per-launch DRAM values](profile-launches.csv) · [Run settings](run.json)
