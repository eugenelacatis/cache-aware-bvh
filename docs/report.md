# Can Software Beat the GPU Market? Cutting Ray-Tracing DRAM Accesses to Make Older GPUs Last Longer

Eugene Lacatis, Harsha Krishnaswamy, Diego Mateos
CMPE 214, San Jose State University, Fall 2026

Live 3D BVH visualizer and lossless render comparison: https://cache-aware-bvh.vercel.app

## Abstract

Upgrading a GPU has become expensive as third-party retail and secondary-market prices stay well above MSRP. At the same time, modern GPUs rely heavily on huge L2 caches (24 MiB to 96 MiB on Ada Lovelace and Blackwell) to hide memory traffic during incoherent ray tracing. Older cards from Turing (4 MiB L2) through Ampere (3 MiB to 6 MiB L2) spill L2 on medium scenes and stall waiting on DRAM.

We test how far software BVH changes alone can cut DRAM reads per ray on real hardware, comparing an RTX 2070 Super (Turing, `sm_75`, 4 MiB L2) against an RTX 5070 (Blackwell, `sm_120`, 48 MiB L2). We build a binary SAH tree, collapse it into 4-wide trees using standard SAH, MSAH-cost, and a cache-aware dynamic program (`mem4`) that we prove optimal inside an independent-ray cache model. We then measure compact node quantization (`CompactNode4`, 64 B) and lossless indexed vertex packing (`SiblingVertexTriangle`) on the same CUDA traversal kernel with Nsight Compute.

On Sponza, the RTX 5070 read 74.3 B/ray and the RTX 2070 Super read 882.7 B/ray. On Bistro, the 181.4 MiB tree exceeds both caches and the ratio fell from 11.9× to 4.6×. On the 2070 Super, compact nodes and shared-vertex leaves reduced reads by 40% to 48% across four scenes with zero pixel error.

## 1. Motivation and background

Incoherent secondary rays (diffuse bounces, ambient occlusion, path tracing) lose warp coherence after the first hit. Each thread in a warp walks a different branch of the bounding volume hierarchy (BVH), turning traversal into a stream of scattered 32-byte L2 sector fetches.

Previous work addresses this problem in two ways. Haydel et al. (HPG 2026) define a memory-based surface area heuristic (MSAH) that weights each node and leaf by its byte size and uses the Ylitie et al. (HPG 2017) dynamic program to collapse a binary BVH into a wide tree. Treelet and layout papers (Yoon and Manocha 2006, Aila and Karras 2010, Chou et al. 2023 and 2025) reorder or prefetch nodes without changing the tree's topology. Our project adds a cache-residency term to the 4-wide collapse DP, proves its optimality inside a stated cache model, and measures both collapse and data-representation changes on real Turing and Blackwell GPUs with Nsight Compute.

## 2. Formal cache model and theorems

We model a single cache of capacity `C = l2CacheSize / 32` sectors (32 bytes per sector) under an independent-ray model where each ray draws its set of visited sectors independently and touches each sector at most once. For any visit probabilities `P(n)` (either Crofton surface-area ratios `SA(n) / SA(root)` or frequencies measured from a low-resolution trace) and threshold `tau`, our memory-aware collapse minimizes:

```
E_mem(T, tau) = sum_n s(n) * min(P(n), tau)
```

where `s(n)` is the sector count of node `n`. Nodes with `P(n) >= tau` pay `tau * s(n)` (the Lagrangian cost of occupying cache space), and uncached nodes pay `P(n) * s(n)` in expected DRAM fetches. Setting `tau` above `1.0` reduces `E_mem` to sector-counted MSAH.

Full proofs of T1 (child-count byte bound), T1b (lexicographic tie-break), T3 (parent-child visit monotonicity), T4' (optimality of top-C policy A0 under independent rays), T5 (sector collapse condition `SA(c1) + SA(c2) > SA(p)`), T6 (exact DP optimality), and T8 (constructive strict gap over SAH and MSAH), along with cited remarks T2, T6b (Everett), and T7 (Sleator-Tarjan LRU bound), appear in Appendix A (`[PLACEHOLDER: Diego's LaTeX proof appendix]`).

## 3. Experimental setup

All CUDA traversal runs on shader cores (without RT cores) using a shared short-stack kernel (`traverse.h`, 12 shared-memory stack slots per thread to avoid local-memory stack spills polluting `dram__bytes_read.sum`). Every run verifies GPU hit IDs against the CPU reference tracer with 0 mismatches. Nsight Compute captures run with `--cache-control none` (warm L2) and `--clock-control base`.

| Hardware | Architecture | Compute capability | L2 cache | Max L2 fetch granularity |
| --- | --- | --- | ---: | ---: |
| RTX 2070 Super | Turing | `sm_75` | 4 MiB | 64 B |
| RTX 5070 | Blackwell | `sm_120` | 48 MiB | 64 B |

Scenes cover synthetic T8 (`t8_small`, `t8_large`), Crytek Sponza (262,267 triangles), Stanford Dragon (871,414 triangles), Amazon Lumberyard Bistro (2.8M+ triangles, real architectural geometry), and distinct-geometry tiled grids (`sponza_2x2x1`, `sponza_large`, `dragon_2x2x2`, `sponza_4x4x2`, and `dragon_3x3x2`) to cross both the 4 MiB and 48 MiB L2 thresholds.

## 4. Baseline L2 cache regime: RTX 2070 Super vs. RTX 5070

The December 16 [2070 Super](data/rtx2070s_v2/) and [5070](data/rtx5070_v2/) profiles cover 384 cases per GPU. The table compares stock MSAH4 on one million closest-hit bounce rays. Each time averages five launches after two warmups. Nsight measured counters separately.

![DRAM reads and L2 hit rates](plots/plot1_l2_regime_2070s_vs_5070.png)

| Scene | Stock BVH (MiB) | 2070S DRAM (B/ray) | 2070S L2 (%) | 2070S (ms) | 5070 DRAM (B/ray) | 5070 L2 (%) | 5070 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t8_small` | 0.4 | 82.0 | 96.2 | 4.74 | 35.2 | 97.2 | 1.28 |
| `t8_large` | 6.6 | 293.9 | 91.9 | 6.60 | 39.5 | 97.1 | 1.80 |
| `sponza` | 17.0 | 882.7 | 91.2 | 19.30 | 74.3 | 98.3 | 6.62 |
| `dragon` | 58.3 | 1265.8 | 89.0 | 19.88 | 276.4 | 94.3 | 5.95 |
| `sponza_2x2x1` | 68.0 | 1223.3 | 90.0 | 22.47 | 298.7 | 94.6 | 7.23 |
| `bistro` | 181.4 | 4043.0 | 81.3 | 51.39 | 884.8 | 92.4 | 17.44 |
| `sponza_large` | 305.8 | 1568.7 | 88.8 | 24.65 | 643.6 | 90.7 | 8.26 |
| `dragon_2x2x2` | 466.6 | 2021.9 | 86.1 | 22.22 | 924.8 | 87.2 | 7.85 |

Sponza fits in the 5070’s L2. Bistro exceeds it by a factor of 3.8 and reads more bytes per ray than the larger tiled Sponza scene. On Bistro, switching from SAH4 to MSAH4 saved 4.99% of DRAM reads and 4.10% of traversal time. Mem4 with surface-area probabilities and τ = 0.1 took 17.21 ms and read 879.6 B/ray, 1.3% less time and 0.6% fewer reads than MSAH4. See the [four workloads](plots/refresh5070/README.md).

Both GPUs ran the same code revision, from before the PR #22 parallel-ray fix. All 96 trees match byte for byte, and reported traversal counts agree for every isotropic and bounce case. Camera averages differ by at most 0.0003 tests per ray. Each configuration has one profile.

### Matched L2 spill pressure on the RTX 5070

Because Sponza and single Dragon barely stress the 5070's 48 MiB L2, we also test heavier scenes (`dragon_2x2x2` at 9.7x L2, `sponza_4x4x2` at 11.3x L2, and `dragon_3x3x2` at ~21.9x L2 on stock and `compact_grouped`) to match the 2070 Super's 14.6x to 17.0x L2 spill ratios (`[PLACEHOLDER: insert plot6_matched_pressure_2070s_vs_5070.png and heavy 5070 numbers from issue #14]`).

## 5. Collapse alone vs. compact data representation

On the RTX 2070 Super, the largest DRAM reduction from switching SAH4 to MSAH4 or Mem4 was 5.0% to 10.8% on the two synthetic scenes, 1.5% to 2.5% on Dragon, Sponza and Sponza 2×2×1, and 4.0% on Bistro.

![Collapse versus representation on the RTX 2070 Super](plots/plot4_collapse_vs_representation.png)

The figure compares collapse variants against SAH4 and compact layouts against Track 2 stock MSAH4. It uses the December 16 measurements and five-run paired medians for Track 2. The earlier Track 2 table below uses a separate run.

| Scene | Arm | BVH (MiB) | DRAM (B/ray) | DRAM vs. stock | Time (ms) | Time vs. stock | L2 hit (%) | Long-scoreboard stall (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dragon` | `stock_msah4` | 58.3 | 1272.9 | +0.00% | 18.588 | +0.00% | 88.9 | 63.9 |
| `dragon` | `compact_grouped` | 41.8 | 751.6 | -40.95% | 15.724 | -15.41% | 91.0 | 46.0 |
| `dragon` | `sibling_prepared` | 31.3 | 672.8 | -47.14% | 15.612 | -16.01% | 91.7 | 45.0 |
| `dragon` | `harsha_sibling_direct` | 31.3 | 645.2 | -49.31% | 19.825 | +6.65% | 86.8 | 20.4 |
| `sponza` | `stock_msah4` | 17.0 | 891.0 | +0.00% | 17.525 | +0.00% | 91.1 | 59.4 |
| `sponza` | `compact_grouped` | 12.4 | 553.1 | -37.93% | 16.966 | -3.19% | 92.4 | 45.1 |
| `sponza` | `sibling_prepared` | 9.6 | 466.8 | -47.61% | 16.249 | -7.28% | 93.2 | 43.6 |
| `sponza` | `harsha_sibling_direct` | 9.6 | 420.5 | -52.80% | 19.183 | +9.46% | 87.1 | 23.0 |

### The Turing surprise and RTX 5070 comparison

On the RTX 2070 Super, `harsha_sibling_direct` cut DRAM reads in half and dropped long-scoreboard memory stalls from ~60% down to ~20%, yet made the kernel 6.7% to 16.2% slower than stock (`docs/plots/plot2_track2_dram_and_time_2070s.png`). An incremental flag ablation (`docs/plots/plot3_turing_ablation.png`) isolated the entire regression to a single flag, `--sibling-direct-child-order` (+24.0% slower on Dragon, +23.5% on Sponza). Dropping that flag (`sibling_prepared`) kept ~47% DRAM reduction, achieved the highest L2 hit rate (91.7% to 93.2%), and beat `stock_msah4` on runtime by 7.3% to 16.0%.

`[PLACEHOLDER: insert docs/plots/plot2_track2_dram_and_time_5070.png and Blackwell sm_120 comparison from issue #15]`

## 6. Visual quality verification: why compaction is lossless

A natural concern when shrinking a BVH by 46% is whether quantization introduces visual artifacts or cracks along triangle edges. In our implementation, it does not:

- `CompactNode4` (64 bytes, 2 sectors) quantizes child bounding boxes to 8-bit coordinates on a per-node local grid, rounding every lower bound down (`floor`) and every upper bound up (`ceil`). Quantized boxes are strictly conservative, so they may cause a small number of extra box tests, and they never clip a triangle.
- `SiblingVertexTriangle` deduplicates shared vertices across up to 4 sibling leaves using 6-bit local vertex indices while keeping every stored vertex coordinate in full `fp32`.

Because triangle geometry stays exact, every ray returns the same closest triangle ID and hit distance as the stock tree. Our CPU/GPU `--verify` check reported 0 mismatches across all tested arms, and side-by-side renders with a 10x amplified pixel-difference map confirm 0 mismatched pixels and infinite PSNR (`[PLACEHOLDER: insert docs/plots/plot5_visual_quality_comparison.png from issue #16 and link to the live slider on Vercel]`).

## 7. Scaling across NVIDIA GPU generations (500 to 5000 series)

See `docs/gpu_generation_scaling.md` for the full hardware table and analysis across GeForce 500 (Fermi, 0.75 MiB L2) through 5000 (Blackwell, 48 MiB to 96 MiB L2). Every generation from Fermi through Ampere shipped with 0.5 MiB to 6 MiB of L2, so real scenes spill L2 by 3x to 116x and benefit heavily in DRAM traffic from compact BVH layouts. At the same time, our Turing ablation shows that speedup does not scale linearly with L2 ratio because older SMs have tighter register files, smaller instruction/decode caches, and no `sm_80` L2 persistence. Lightweight representations (`compact_grouped`, `sibling_prepared`) are the practical win on older cards.

## 8. Model fidelity and LRU simulation

`[PLACEHOLDER: insert Diego's validate_tree.py, lru_sim.py (4 MiB & 48 MiB T7 ceiling check), and plot_results.py Spearman rank-correlation charts from issue #19]`

## 9. Interactive 3D BVH visualizer

To make BVH construction, 4-wide collapse, and ray-traversal order easy to inspect, we deployed an interactive web showcase (https://cache-aware-bvh.vercel.app) combining Harsha's 3D BVH/ray-tracing visualizer with our lossless render comparison slider (`[PLACEHOLDER: screenshot + QR code from issue #18]`).

## 10. Conclusion

Cutting ray-tracing DRAM traffic can extend the useful life of older, smaller-L2 GPUs, with one clear architectural boundary. On our RTX 2070 Super (4 MiB L2), compact 64-byte conservative nodes and lossless shared-vertex leaves cut DRAM traffic by ~47% and sped up traversal by 7% to 16% with zero visual loss, roughly 20x more DRAM reduction than changing the collapse heuristic alone. Pushing decode complexity too far reverses those runtime gains once register and decode pressure replace memory stalls. Keeping the decoder light lets older GPUs punch above their L2 size without a hardware upgrade.

## Appendix A. Formal proofs

`[PLACEHOLDER: Diego's LaTeX proof appendix covering T1, T1b, T3, T4', T5, T6, T8 and remarks T2, T6b, T7]`
