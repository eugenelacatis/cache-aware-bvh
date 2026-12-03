# Final report notes and title options

## Working title (current pick)

Can Software Beat the GPU Market? Cutting Ray-Tracing DRAM Accesses to Make Older GPUs Last Longer

## Alternative title options for team review

If we want a different tone before submission, swap to one of these:

1. Subtle market angle:
   Stretching Older GPUs in an Expensive Hardware Market: Cutting Ray-Tracing DRAM Accesses Across Turing and Blackwell
2. Academic and direct (save the 3rd-party GPU pricing motivation for the first paragraph of the abstract):
   Could Cutting Ray-Tracing DRAM Accesses Make Older GPUs Last Longer? Cache-Aware BVH Compaction Across Turing and Blackwell
3. Hardware-focused:
   Making Older GPUs Punch Above Their L2: Memory-Aware 4-Wide BVH Compaction Across Turing and Blackwell

## Post-presentation additions tracked for the final report

- Matched L2 spill pressure comparison between the RTX 2070 Super (4 MiB L2) and RTX 5070 (48 MiB L2) using Option A + B1 (`dragon_2x2x2`, `sponza_4x4x2`, and `dragon_3x3x2` on stock + `compact_grouped`). See issue #14.
- RTX 5070 Track 2 bar chart (`docs/plots/plot2_track2_dram_and_time_5070.png`) paired with the RTX 2070 Super chart from "The Surprise" slide. See issue #15.
- Visual quality verification (`docs/plots/plot5_visual_quality_comparison.png`) proving that conservative 8-bit `CompactNode4` AABBs and indexed `fp32` `SiblingVertexTriangle` leaves are pixel-lossless (0 mismatched pixels, PSNR = inf). See issue #16.
- Cross-generation NVIDIA GPU L2 scaling discussion (500 through 5000 series) and the register/decode-cache caveat in `docs/gpu_generation_scaling.md`. See issue #17.
- Live Vercel showcase of Harsha's 3D BVH and ray-tracing visualizer plus the lossless comparison images. See issue #18.
- Diego's LaTeX proof appendix and `validate_tree.py` / `lru_sim.py` / `plot_results.py` outputs on the final 2070S and 5070 datasets. See issue #19.
