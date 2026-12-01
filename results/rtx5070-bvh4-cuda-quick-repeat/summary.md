# Repeating quarter-size Bistro captures in one process

Each arm ran twice with the same 262,144 rays and the same tree from the packed-neighbor screen. An Nsight process profiled five launches after four warmups at base clocks. The same allocation stayed resident across all five launches. Within each tuned MSAH process, the highest DRAM count exceeded the lowest by 9.00% and 10.22%, respectively. The difference ranged from 13.81% to 30.10% for the other arms.

| Variant | Process 1 median vs tuned MSAH | Process 2 median vs tuned MSAH |
| --- | ---: | ---: |
| Shared-sector MSAH | −4.64% | −3.81% |
| Pair-only sibling repartition | −2.42% | −3.20% |
| Sibling repartition with adjacent packed sectors | −3.02% | −3.23% |

Repeating launches in one process leaves substantial variation between individual launches. A median over five launches gives similar combined effects in these two pairs and costs one profiler startup per arm per round. The adjacent-leaf variant still read more DRAM than the shared-sector control. [Per-launch counter values](launches.csv) · [Run settings](run.json) · [Trees and ray digests](../rtx5070-bvh4-cuda-packed-neighbors-quick/bistro_exterior/inputs.sha256)
