# RTX 5070 stack-pressure diagnostics

Source and memory counters were captured on saved compact, grouped, breadth-first MSAH trees. Each capture used one million of the original rays and the lazy stack. The SASS-address-space totals agree with the aggregate L1TEX request counts. [Raw counter totals](source-counters.csv) · [Capture provenance](source-manifest.json)

| Workload | Global L1 load-sector misses | Local L1 load-sector misses | Local share |
| --- | ---: | ---: | ---: |
| Bistro Exterior | 160,713,144 | 141,511,129 | 46.82% |
| Dragon | 88,148,624 | 65,585,683 | 42.66% |
| Tiled Sponza | 75,174,279 | 75,207,349 | 50.01% |

These counters measure L1 demand. The DRAM counter covers the whole kernel. The fixed-tree stack-slot ablation measures how sensitive that DRAM total is to a change in local-stack pressure.

A separate CPU analysis replayed the archived million-ray seed `105269` against the same Dragon and tiled Sponza trees. Mapping `tracedump` references to compact grouped addresses yielded 8.08 MiB of unique node sectors and 30.81 MiB of leaf sectors on Dragon, and 9.23 MiB of node sectors and 35.65 MiB of leaf sectors on tiled Sponza. The 48 MiB fully associative warm replay, with separate ray-input and hit-output sectors competing for capacity, attributed 20.35 of 21.32 modeled geometry-miss bytes per ray to leaves on Dragon and 33.22 of 35.66 on tiled Sponza. The model uses CPU ray order and omits GPU warp coalescing, cache associativity, and stack traffic. [Archived Dragon inputs](../rtx5070-bvh4-grouped-tau-confirm-105269/dragon/inputs.json) · [Archived tiled Sponza inputs](../rtx5070-bvh4-grouped-tau-confirm-105269/sponza_2x2x1/inputs.json)

## Fixed-tree comparison at 16 slots

Both binaries used the same build flags apart from the shared-stack slot count. All 56 instruction streams in the rebuilt 12-slot binary matched the archived tuning binary. The relevant kernel kept 55 registers per thread. The stack frame fell from 480 to 448 bytes per thread, and static shared memory rose from 13,312 to 17,408 bytes per block. Hit checks, box tests, triangle tests, and BVH bytes agreed between arms.

| Calibration scene | DRAM read change | Kernel-time change |
| --- | ---: | ---: |
| T8 small | +0.57% | +15.24% |
| T8 large | −6.00% | +14.05% |
| Bistro Exterior | −6.55% | +21.68% |

The table gives medians of three direct paired rounds. A separate diagnostic capture on Bistro showed 30.82% fewer local L1 load-sector misses at 16 slots. This stack change missed the speed gate on every scene. [Paired measurements](slots16/matched.csv) · [Local L1 diagnostics](slots16/diagnostics.csv) · [Build and input provenance](slots16/run.json)

## Fixed-tree comparison at 14 slots

With 55 registers and a 464-byte stack frame per thread, the 14-slot kernel allocated 15,360 shared bytes per block. It reduced Bistro local L1 load-sector misses by 14.58% in the diagnostic capture. The three paired rounds still missed the timing limit on all three scenes. [Paired measurements](slots14/matched.csv) · [Local L1 diagnostics](slots14/diagnostics.csv) · [Build and input provenance](slots14/run.json)

| Calibration scene | DRAM read change | Kernel-time change |
| --- | ---: | ---: |
| T8 small | +0.14% | +6.37% |
| T8 large | −1.97% | +6.03% |
| Bistro Exterior | −3.68% | +9.15% |

## Fixed-tree comparison at 13 slots

The 13-slot kernel met the 1% calibration timing limit on all three scenes. Its largest DRAM saving was 0.90% on Bistro, with 0.99% fewer local L1 load-sector misses in the separate diagnostic capture. It missed the 3% traffic gate. [Paired measurements](slots13/matched.csv) · [Local L1 diagnostics](slots13/diagnostics.csv) · [Build and input provenance](slots13/run.json)

| Calibration scene | DRAM read change | Kernel-time change |
| --- | ---: | ---: |
| T8 small | +0.67% | +0.08% |
| T8 large | +2.13% | −0.07% |
| Bistro Exterior | −0.90% | +0.46% |

On the same Bistro launch, Nsight reported shared-memory limits of seven blocks per SM at both 12 and 13 slots, six at 14, and five at 16. The extra slots reduced local misses substantially only at sizes that lowered the block limit. Keep 12 slots as the shared traversal control for this study. [Launch resource counters](occupancy.csv)
