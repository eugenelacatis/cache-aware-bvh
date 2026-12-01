# Lossless vertex packing on tiled Sponza

The existing vertex-packing prototype was tested on the same tuned MSAH, shared-sector, and CUDA-repartitioned trees from the short Sponza 2×2×1 screen. All five arms used the same prototype binary and 262,144 bounce rays. Each of three paired rounds took the median of five Nsight captures per arm and timed eight launches separately. Each arm passed the 32,768-ray hit check with zero mismatches.

| Comparison | Median DRAM read change | Median kernel-time change | GPU BVH size change |
| --- | ---: | ---: | ---: |
| Vertex-packed MSAH versus dense tuned MSAH | −8.25% | −3.93% | −14.77% |
| Vertex-packed shared-sector MSAH versus vertex-packed MSAH | +2.55% | +0.20% | +0.01% |
| Vertex-packed shared-sector and CUDA repartition versus dense tuned MSAH | −17.62% | −3.97% | −14.76% |
| Vertex-packed shared-sector and CUDA repartition versus vertex-packed MSAH | +0.33% | +0.21% | +0.02% |

The combined packed arm occupied 44,312,256 bytes versus 51,984,736 bytes for dense packing. CUDA reported 50,331,648 bytes of L2 on the RTX 5070. The size comparison makes cache fit a plausible explanation for Sponza’s speedup. The combined packed arm’s three DRAM changes versus dense tuned MSAH were −17.62%, −88.17%, and +8.18%. The comparison with packed MSAH leaves the incremental traffic benefit of the builder unestablished. In the Bistro timing preflight, the same packed candidate used 16.42% less GPU BVH memory and took 9.43–10.05% longer. [Matched measurements](matched.csv) · [Per-launch DRAM values](profile-launches.csv) · [Timing preflight](timing-preflight.csv) · [Run settings](run.json)
