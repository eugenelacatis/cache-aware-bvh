# Million-ray Bistro check for three-pass CUDA repartitioning

The reuse-aware three-pass tree matched its quarter-size version by SHA-256. All three arms used the same archived million bounce rays and CUDA traversal binary. Primitive coverage, conservative bounds, and hit checks passed. All trees occupied 139,648,864 bytes on the GPU.

| Comparison | Median DRAM read change | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector MSAH versus tuned MSAH | −1.45% | −1.89% |
| Three-pass CUDA repartition and shared sectors versus tuned MSAH | −1.69% | −1.76% |
| Three-pass CUDA repartition versus shared-sector MSAH | +0.16% | −0.89% |

The combined reuse-aware variant was faster in all three pairs against tuned MSAH and saved 0.86% to 1.75% of DRAM reads. Its median was 1.31 percentage points short of the 3% screen. The one-pass candidate with inter-group reuse disabled remains the strongest Bistro result at 2.66% fewer reads versus tuned MSAH. [Matched measurements](matched.csv) · [Run settings](run.json) · [One-pass result](../rtx5070-bvh4-cuda-repartition-layout-first-full/summary.md)
