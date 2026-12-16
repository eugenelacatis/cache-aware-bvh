# How much memory can we save without slowing traversal?

On the RTX 5070, **MSAH4 with Sibling Direct** used 42.8–46.3% less BVH storage than stock and took 14.4–15.9% less kernel time. It beat both Stock and Compact + Grouped in all nine paired comparisons against each. The earlier RTX 2070 Super data favors keeping the prepared decoder with conventional child ordering on that GPU.

## Same geometry, tree and rays

Each row compares the same MSAH4 tree before and after compression. Times are medians of three pass means. Percentages are medians of within-pass changes, so dividing the two median times can give a slightly different percentage. The range covers the three paired changes.

| Scene | Stock → Direct MiB | Storage saved | Stock → Direct ms | Time saved [range] | Time saved vs Grouped |
|---|---:|---:|---:|---:|---:|
| Dragon | 58.34 → 31.33 | 46.3% | 5.550 → 4.822 | 14.4% [12.1, 14.6] | 3.8% |
| Sponza | 16.99 → 9.72 | 42.8% | 6.639 → 5.674 | 14.5% [13.1, 14.9] | 12.3% |
| Bistro Exterior | 181.37 → 102.10 | 43.7% | 17.160 → 14.430 | 15.9% [15.4, 16.0] | 10.0% |

![Storage, DRAM and traversal savings against the same stock tree](compression_tradeoffs.png)

**Where storage goes.** Compact nodes alone saved 12.9–13.8% of the whole BVH. Adding dense grouped leaves brought cumulative savings to 27.0–28.8%. Sharing indexed FP32 vertices brought them to 42.8–46.3%. The four shared layouts with default packing use identical byte counts. Changing their traversal order or decoder affects execution time without changing the representation.

**Why the smallest layout can still be slow.** On Bistro, basic sharing used 102.10 MiB but took 2.7% longer than stock. Prepared reused the ray direction bound, bringing time to within 0.1% of stock in the median. Direct then reduced time by 15.9% relative to Prepared. On Dragon, Prepared was 3.3% slower than Grouped, while on Sponza it was 2.0% faster. The shared layouts tested the same number of triangles per ray to the logged precision. Differences in decoding and scheduling are plausible contributors. These measurements cannot separate their individual hardware costs.

Conservative boxes also have a measurable cost. On Sponza, compact nodes increased mean box visits from 82.39 to 83.48 and triangle tests from 9.21 to 9.66 per ray. The compact node kernel still saved 3.8% in time. Outward rounding can admit extra work while preserving the closest image surface.

## How much data actually reached DRAM?

The 51 matched Nsight Compute captures measure one warmed kernel launch per configuration. Each capture uses the same tree and bounce-ray hashes as its timing runs. DRAM bytes agree with sector counts times 32 for every capture. Time measurements come from the separate unprofiled passes.

| MSAH4 scene | Stock B/ray | Grouped B/ray | Prepared B/ray | Direct B/ray | Direct DRAM savings | Direct time savings |
|---|---:|---:|---:|---:|---:|---:|
| Dragon | 167.34 | 99.06 | 75.78 | 67.97 | 59.4% | 14.4% |
| Sponza | 63.06 | 64.14 | 43.57 | 50.95 | 19.2% | 14.5% |
| Bistro Exterior | 751.99 | 437.38 | 306.55 | 291.50 | 61.2% | 15.9% |

**Sponza illustrates the trade-off.** Direct read 16.9% more bytes per ray than Prepared yet took 10.7% less time. Stock Sponza occupies just 17 MiB against 48 MiB of L2. Its lower baseline traffic leaves less room for improvement. Cache capacity alone cannot explain these measurements. The raw Sponza Grouped L2 hit counter reported 100.21%, outside its valid range. We excluded that rate from interpretation and preserved the raw record. Small traffic differences merit repeated profiles.

## Can we improve on Direct?

| Opt-in change from Direct | Dragon | Sponza | Bistro |
|---|---:|---:|---:|
| Require 32 B savings per new shared block, change in storage | +3.75% | +1.99% | +2.12% |
| Same threshold, change in time | +0.34% | −0.27% | −0.60% |
| Cap registers at 64 instead of 72, change in time | +3.52% | +5.69% | +5.32% |

The packing threshold applies to candidate pairs and multi-leaf upgrades before final padding and tail filling. Existing per-leaf sector limits still apply. On Dragon it reduced the number of shared pairs from 75,490 to 1,128. Each scene had both faster and slower passes. Keep the original byte-saving rule unless a new workload shows a consistent gain.

The 64-register kernel lost all nine comparisons to Direct and saved no BVH storage. The [Blackwell compiler output](../data/compression16/build-rtx5070-resources.txt) shows 72 → 64 registers per thread and 440 → 448 stack bytes. The [Turing build](../data/compression16/build-study75-resources.txt) shows 440 stack bytes at both caps. These are static allocations. They cannot establish spill traffic or achieved occupancy. Both new options remain off by default.

## Does cache-aware collapse help after packing?

![SAH4 and Mem4 paired against MSAH4 for four representations](compression_collapse.png)

All three builders start from a single binary SAH tree per scene, use a leaf cap of eight for collapse and retain the builder's ordering. Mem4 uses surface-area probabilities and τ = 0.1. With Direct, Mem4 changed time by −0.6% on Dragon, +0.6% on Sponza and −1.8% on Bistro versus MSAH4. Only Bistro improved in all three passes. Mem4 and MSAH4 had nearly identical storage. SAH4 with Direct used 13.0–19.1% more storage than MSAH4 with Direct.

The representation and child order had the larger consistent effect here. With Direct, Mem4 changed DRAM reads by +9.1% on Dragon, −0.8% on Sponza and −1.7% on Bistro relative to MSAH4. Only Bistro showed both lower measured traffic and lower time in every paired pass. One τ and three workloads cannot establish a universal winner.

## How the earlier Turing and Blackwell experiments compare

These are **earlier** [Turing flag measurements](../rtx2070s_wsl_findings.md) and [Blackwell Track 2 results](track2_analysis.md) on tuned trees. Each cell compares Prepared → Direct within the same experiment. The new sweep above uses independently built trees and the corrected box test. No historical counter is assigned to a new timing.

| GPU | Scene | BVH MiB, both layouts | DRAM B/ray | Kernel ms |
|---|---|---:|---:|---:|
| RTX 2070 Super | Dragon | 31.3 | 672.8 → 654.4 | 15.612 → 19.352 |
| RTX 2070 Super | Sponza | 9.6 | 466.8 → 420.6 | 16.249 → 20.060 |
| RTX 5070 | Dragon | 31.3 | 68.6 → 67.6 | 5.297 → 4.596 |
| RTX 5070 | Sponza | 9.6 | 57.0 → 46.5 | 6.459 → 5.696 |

Direct reduced reads in all four pairs, yet took 23.5–24.0% longer on Turing. For older GPUs, test Prepared against Grouped first. In the Turing flag experiment Prepared saved about 22–25% storage versus Grouped but took 0.4–2.0% more time. A strict time budget can favor Grouped. Hardware, clock behavior and software environments differ across these runs.

The [paired summary](compression_summary.csv) reports storage of the GPU tree buffers, excluding rays, hits, host copies, temporary packing buffers and shading data. Timings exclude building, packing, uploads and verification.

## Correctness and reproducibility

- Run `GPU_CHECK=1 ./scripts/render_visual_comparison.sh build-rtx5070` with the scene files listed in the [README](../../README.md). For each 1920 × 1080 view, CUDA Stock, Prepared and Direct traced the exact same camera rays. The CPU applied the same geometric-normal shader to each kernel's closest triangle IDs. All nine PPMs matched CPU Stock byte for byte on the RTX 5070, covering 18,662,400 pixel comparisons. Identical colors can hide different triangle IDs, so we checked IDs separately on the workloads below.
- The [full-resolution comparison](plot5_visual_quality_comparison.png) covers 6,220,800 RGB pixels. Three additional 320 × 180 views per scene matched byte for byte between CPU Stock and Prepared, including the PPM header. The smaller set includes the original angles at a different resolution.
- Each of the 51 GPU configurations checked the same 172,800 camera rays per scene plus 32,768 independent bounce rays against its uncompressed CPU tree. This totals 10,483,968 checks with repeated inputs across configurations. No unresolved mismatches or adjacent-depth cases occurred. Each configuration had 0 different IDs on Dragon, 33 on Sponza and 17 on Bistro. Both reported triangles were independently intersected in double precision and returned the same FP32 depth in these cases. Equal depth need not imply identical materials.
- The verifier checks hit status, finite distances and a distance tolerance of 0.0001 times max(1, |CPU distance|). The analysis rejects unresolved IDs and even one-float depth differences. Synthetic tests cover edges, vertices, near-parallel directions and rays on box faces. A parallel slab test previously lost intersections through zero times infinity. Clamping both endpoints before combining them fixes this case for all layouts.
- Each timing pass uses one million closest-hit bounce rays (seed 104789), five warmups, 20 CUDA event timings and the lazy stack. The three deterministic shuffled orders reuse the same rays. Verification uses seed 104790 and runs before the first timing of each configuration. The three passes are repeatability checks on one GPU, not independent scene samples or confidence intervals.

### Reproduce

From the repository root, use a Release build with CUDA and the meshes listed in the [README](../../README.md#verify-stock-and-compact-renders). Python 3.11+, NumPy and Matplotlib are required. Set the CUDA compiler path and architecture for the target device.

```bash
cmake -S . -B build-rtx5070 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc
cmake --build build-rtx5070 --target bvhbuild bvhrender raygen bvhtrace bvh_tests tracedump -j 6
BUILD_DIR=build-rtx5070 ./scripts/run_tests.sh
python3 scripts/study_compression.py
python3 scripts/analyze_compression.py --source results/study16 --out results/study16/plots
```

With authorized profiling access, run `python3 scripts/study_compression.py --profile` after timing and rerun analysis. Add `--sudo-ncu` only when required by the local driver policy. The profiler checks the tree and ray hashes, then measures one warmed launch per configuration with base clocks and cache flushing disabled. Use a fresh output directory for a different GPU. To regenerate the published figures without CUDA, run `python3 scripts/analyze_compression.py` against the [archived measurements](../data/compression16/).
