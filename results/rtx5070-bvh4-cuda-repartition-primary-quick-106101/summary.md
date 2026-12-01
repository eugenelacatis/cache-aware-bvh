# Quarter-size Dragon and tiled Sponza screen

The frozen candidate first applied the 4,096-leaf shared-sector layout to the tuned MSAH tree. It then ran one fixed-count CUDA sibling pass with no inter-group reuse. Bistro calibration selected the parameters before either scene was profiled. The offline samples used seeds 104741 and 104743, and the 262,144-ray GPU sample used seed 106101. Each of the three paired rounds used the median of five Nsight captures per arm and separate CUDA-event timing.

| Scene | Shared-sector DRAM change vs tuned MSAH | Combined DRAM change vs tuned MSAH | Combined kernel-time change vs tuned MSAH |
| --- | ---: | ---: | ---: |
| Dragon | +0.23% | −5.84% | −0.28% |
| Sponza 2×2×1 | +2.32% | +1.51% | −0.07% |

Dragon’s three combined DRAM changes were +43.93%, −5.84%, and −9.32%. Tiled Sponza’s were +6.65%, +1.51%, and −9.29%. The combined variant changed DRAM reads relative to the shared-sector control by +5.18% on Dragon and −11.34% on tiled Sponza in the median pair. The variation precludes a confirmed traffic gain. The largest paired slowdown against tuned MSAH was 0.36% on Dragon and no pair was slower on tiled Sponza.

CUDA applied 668 fixed-count exchanges on Dragon and 181 on tiled Sponza. All arms passed exact primitive coverage, bounds, and hit checks. GPU-resident BVH size was unchanged at 43,859,072 bytes and 51,984,736 bytes, respectively. This pilot used one seed and two scenes. The confirmation plan calls for three seeds, million-ray launches, and speed checks on all five scenes. [Matched measurements](matched.csv) · [Per-launch DRAM values](profile-launches.csv) · [Run settings](run.json) · [Reference recipe](reference.json)
