# Fresh million-ray Dragon and tiled Sponza check

The tuned MSAH, shared-sector, and repartitioned trees matched the earlier short screen byte for byte. The GPU workload used one million fresh bounce rays from seed 106103 in each scene. Three paired rounds measured five Nsight captures per arm and timed 20 separate CUDA launches after five warmups. All arms passed primitive coverage, bounds, and hit checks.

| Scene | Shared-sector DRAM change vs tuned MSAH | Combined DRAM change vs tuned MSAH | Combined kernel-time change vs tuned MSAH |
| --- | ---: | ---: | ---: |
| Dragon | −1.89% | +2.65% | +0.01% |
| Sponza 2×2×1 | −7.66% | −1.64% | −0.06% |

Dragon’s combined DRAM changes were +6.32%, +2.65%, and −9.82%. Tiled Sponza’s were −1.64%, +12.12%, and −2.09%. Relative to the shared-sector control, repartitioning read 1.36% less on Dragon and 6.03% more on tiled Sponza in the median pair. The combined arm stayed within the timing limit in all six pairs, with the largest slowdown at 0.03%. The dense combined builder missed the 3% traffic target on both scenes in this run.

The GPU BVH sizes were 43,859,072 bytes on Dragon and 51,984,736 bytes on tiled Sponza for all three arms. Tiled Sponza’s tuned MSAH box-test rate rose from 44.2532 per ray in the independently generated short sample to 87.5832 per ray at one million rays. Future short screens can take a prefix of the full shuffled stream to preserve the mix. [Matched measurements](matched.csv) · [Per-launch DRAM values](profile-launches.csv) · [Run settings](run.json) · [Earlier short screen](../rtx5070-bvh4-cuda-repartition-primary-quick-106101/summary.md)
