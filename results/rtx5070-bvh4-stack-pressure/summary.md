# RTX 5070 stack-pressure diagnostics

Source and memory counters were captured on saved compact, grouped, breadth-first MSAH trees. Each capture used one million of the original rays and the lazy stack. The SASS-address-space totals agree with the aggregate L1TEX request counts. [Raw counter totals](source-counters.csv) · [Capture provenance](source-manifest.json)

| Workload | Global L1 load-sector misses | Local L1 load-sector misses | Local share |
| --- | ---: | ---: | ---: |
| Bistro Exterior | 160,713,144 | 141,511,129 | 46.82% |
| Dragon | 88,148,624 | 65,585,683 | 42.66% |
| Tiled Sponza | 75,174,279 | 75,207,349 | 50.01% |

These counters measure L1 demand. The DRAM counter covers the whole kernel. The fixed-tree stack-slot ablation measures how sensitive that DRAM total is to a change in local-stack pressure.

A separate CPU analysis replayed the archived million-ray seed `105269` against the same Dragon and tiled Sponza trees. Mapping `tracedump` references to compact grouped addresses yielded 8.08 MiB of unique node sectors and 30.81 MiB of leaf sectors on Dragon, and 9.23 MiB of node sectors and 35.65 MiB of leaf sectors on tiled Sponza. The 48 MiB fully associative warm replay, with separate ray-input and hit-output sectors competing for capacity, attributed 20.35 of 21.32 modeled geometry-miss bytes per ray to leaves on Dragon and 33.22 of 35.66 on tiled Sponza. The model uses CPU ray order and omits GPU warp coalescing, cache associativity, and stack traffic. [Archived Dragon inputs](../rtx5070-bvh4-grouped-tau-confirm-105269/dragon/inputs.json) · [Archived tiled Sponza inputs](../rtx5070-bvh4-grouped-tau-confirm-105269/sponza_2x2x1/inputs.json)
