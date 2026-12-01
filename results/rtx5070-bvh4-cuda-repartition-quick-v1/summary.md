# First RTX 5070 quick screen for CUDA leaf repartitioning

The two paired rounds used 65,536 bounce rays per scene with one profiler warmup. The CUDA pass exchanged triangles between sibling leaves while preserving their counts. All five arms passed geometry coverage, bounds, and hit verification on both scenes. The warm scoring rule accepted 28 edits on T8 Small and 435 on Bistro Exterior.

| Bistro Exterior | Round 1 | Round 2 |
| --- | ---: | ---: |
| Tuned MSAH DRAM read bytes | 11,551,232 | 4,686,336 |
| CUDA repartition with shared sectors DRAM read bytes | 6,723,584 | 6,515,456 |
| Tuned MSAH kernel time | 0.625168 ms | 0.621740 ms |
| CUDA repartition with shared sectors kernel time | 0.622432 ms | 0.625804 ms |

The tuned MSAH DRAM counter varied by 2.5× across the Bistro rounds. The combined effect changed direction, so these samples do not establish a traffic reduction. [Matched measurements](matched.csv) · [Run settings](run.json) · [Bistro hit verification](bistro_exterior/verification.log)
