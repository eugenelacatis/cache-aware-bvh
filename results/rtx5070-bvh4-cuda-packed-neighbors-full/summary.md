# Million-ray Bistro check with packed-neighbor scoring

The adjacent-leaf variant matched the earlier short-screen tree byte for byte. Three paired rounds measured one million bounce rays per launch on the RTX 5070. Each DRAM row reports the median of five launches from one profiler process. CUDA-event timing used 20 launches after five warmups without the profiler.

| Comparison | Median DRAM read change | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector layout versus tuned MSAH | −2.51% | −0.01% |
| Shared-sector layout and neighbor-scored repartition versus tuned MSAH | −2.48% | −0.01% |
| Neighbor-scored repartition versus shared-sector MSAH | +0.04% | +0.00% |

The combined arm reduced DRAM reads versus tuned MSAH by 2.48%, 2.68%, and 2.21%. Its largest paired slowdown was 0.05%. All three arms occupied 139,648,864 GPU-resident BVH bytes and passed primitive coverage, bounds, and hit checks. The earlier pair-only pass retained the larger median Bistro reduction at 2.66% and was selected for the short Dragon and tiled Sponza screen. [Matched measurements](matched.csv) · [Per-launch DRAM values](profile-launches.csv) · [Run settings](run.json) · [Earlier pair-only check](../rtx5070-bvh4-cuda-repartition-layout-first-full/summary.md)
