# Scaling compact BVH representations across NVIDIA GPU generations (500 to 5000 series)

Our measurements on the RTX 2070 Super (4 MiB L2) and RTX 5070 (48 MiB L2) show that L2 capacity controls when a scene starts hitting DRAM heavily. On Crytek Sponza (17.0 MiB stock MSAH4), the RTX 5070 keeps almost the entire tree on chip at a 98.8% L2 hit rate and 60.2 B/ray from DRAM. The RTX 2070 Super spills its 4 MiB L2 by 4.25x, dropping to a 91.1% L2 hit rate and 888.2 B/ray from DRAM (14.8x more DRAM traffic per ray).

That 12x jump in L2 size between Turing and Blackwell is part of a wider shift in NVIDIA GPU design. Every GeForce generation from Fermi (500 series) through Ampere (3000 series) shipped with 0.5 MiB to 6 MiB of L2 cache. Starting with Ada Lovelace (4000 series) and continuing into Blackwell (5000 series), L2 sizes jumped to 24 MiB through 96 MiB.

## L2 cache sizes from the 500 series to the 5000 series

The table below compares representative GPUs from each generation against our two main scenes: Crytek Sponza (262K triangles, 17.0 MiB stock MSAH4, 9.6 MiB compacted) and Stanford Dragon (871K triangles, 58.3 MiB stock MSAH4, 31.3 MiB compacted).

| Generation | Architecture | Example GPUs | L2 cache | Sponza stock / L2 | Dragon stock / L2 | Register and cache notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 500 series | Fermi | GTX 580 | 0.75 MiB | 22.7x | 77.7x | 32K 32-bit registers per SM, 64 KiB split L1/shared, slow bit manipulation |
| 600 / 700 series | Kepler | GTX 680 / 780 Ti | 0.5 / 1.5 MiB | 34.0x / 11.3x | 116.6x / 38.9x | 64K registers per SM spread across 192 CUDA cores, tight per-thread budget |
| 900 series | Maxwell | GTX 980 Ti | 3.0 MiB | 5.7x | 19.4x | Larger L2 than Kepler, 64K registers per SM, no hardware RT or L2 persistence |
| 1000 series | Pascal | GTX 1080 Ti | 2.75 MiB | 6.2x | 21.2x | 64K registers per SM, 48 KiB L1/texture cache, software BVH stays DRAM-bound on medium scenes |
| 1600 / 2000 series | Turing | GTX 1660 / RTX 2070 Super | 1.5 / 4.0 MiB | 11.3x / 4.25x | 38.9x / 14.6x | Measured on 2070S: `sibling_prepared` cuts DRAM 47% and runtime 7% to 16%; `--sibling-direct-child-order` slows runtime +24% |
| 3000 series | Ampere | RTX 3060 / 3080 / 3090 | 3 / 5 / 6 MiB | 5.7x / 3.4x / 2.8x | 19.4x / 11.7x / 9.7x | Small L2 like Turing, adds `sm_80` L2 persistence (`cudaAccessPolicyWindow`) and higher FP32/INT32 throughput |
| 4000 series | Ada Lovelace | RTX 4060 / 4070 / 4090 | 24 / 36 / 72 MiB | 0.71x / 0.47x / 0.24x | 2.4x / 1.6x / 0.81x | 6x to 12x larger L2 than Ampere pushes the spill cliff up to multi-million-triangle scenes |
| 5000 series | Blackwell | RTX 5070 / 5090 | 48 / 96 MiB | 0.35x / 0.18x | 1.21x / 0.61x | Measured on 5070: Sponza fits in L2 (60.2 B/ray); heavy tiled scenes (`dragon_2x2x2` at 467 MiB) still spill L2 |

## Why smaller L2 caches see larger relative DRAM drops

On any GPU from the 500 series through the 3000 series, a normal scene like Sponza or Dragon exceeds L2 by 3x to 116x. Once a tree overflows L2, the cache can only hold the upper levels of the hierarchy, and every deeper visit that misses L2 pulls 32-byte sectors from DRAM. Shrinking the tree from 128-byte nodes and 48-byte padded triangles down to 64-byte `CompactNode4` blocks and indexed `fp32` vertex tables cuts total footprint by 43% to 46% (from 17.0 MiB to 9.6 MiB on Sponza, and from 58.3 MiB to 31.3 MiB on Dragon).

That smaller footprint helps small-L2 cards in two direct ways. First, a larger fraction of the upper tree stays resident in the same 1.5 MiB to 6 MiB L2 budget, which raises the L2 sector hit rate (from 88.9% to 91.7% on Dragon, and from 91.1% to 93.2% on Sponza on our 2070 Super). Second, every L2 miss transfers half as many bytes per node and fewer bytes per triangle leaf. Ampere cards (RTX 3060, 3080, 3090) sit in an especially interesting spot because they still have small 3 MiB to 6 MiB L2 caches, yet they add `sm_80` L2 persistence controls that Turing and earlier cards lack.

## Why wall-clock speedup does not scale linearly on older GPUs

Cutting DRAM traffic in half does not guarantee a 2x speedup, and on older architectures it can even slow the kernel down if the decode path gets too heavy. Our Turing (`sm_75`) ablation already ran into this limit. Turning on `--sibling-direct-child-order` dropped DRAM reads to 420.6 B/ray on Sponza (-52.8% vs. stock) and cut long-scoreboard memory stalls in half (from 45.1% down to 23.0%), yet kernel time went up by 23.5% (from 16.25 ms to 20.06 ms). Removing that single flag (`sibling_prepared`) kept ~47% DRAM savings, raised L2 hit rate to 93.2%, and ran faster than stock.

The same bottleneck gets tighter as you move backward from Turing to Pascal, Maxwell, Kepler, and Fermi:

- Register file limits: Fermi has 32K 32-bit registers per SM, and Kepler splits 64K registers across 192 cores per SM. Extra live state for bit-unpacking, quantized-grid math, and vertex-table indirection lowers active warp occupancy, which leaves fewer warps available to hide memory latency.
- Decode and instruction cache pressure: Older SMs have smaller L0/L1 instruction caches and lower integer/bit-field throughput than Ada or Blackwell. When a kernel shifts from memory-bound to compute-bound or instruction-fetch-bound, saving extra DRAM bytes stops translating into faster frame times.
- Missing cache-control features: Only `sm_80` (Ampere) and newer support `cudaAccessPolicyWindow` for pinning hot node or leaf ranges in L2. Earlier cards rely entirely on hardware replacement.

Because of those limits, older GPUs (500 through 2000 series) should favor lightweight representations like `compact_grouped` or `sibling_prepared` that trim footprint by 30% to 46% without adding heavy per-node decode logic. Meanwhile, 4000 and 5000 series GPUs only need compaction once working sets cross tens or hundreds of megabytes, where their larger register files and higher integer throughput can absorb heavier decoders more easily.
