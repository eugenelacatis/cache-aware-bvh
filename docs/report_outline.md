# Report outline

This outline follows the section order of the first draft, `docs/report.tex`, which the IEEE paper (`docs/report_ieee.tex`) replaced. Each section lists the points to make, the numbers and figures behind them, and anything still missing. The numbers matched that draft.

Data sources:

- 2070S Track 2: medians of five runs from December 16 (`results/rtx2070s_wsl_v2*`, not in git).
- The December 16 Track 1 archives cover eight scenes and 384 cases per GPU in `docs/data/rtx2070s_v2/` and `docs/data/rtx5070_v2/`.
- 5070 Track 2 and size sweep: Harsha's December 16 runs (`docs/data/rtx5070/`, `docs/plots/*5070*`).

## Title and abstract

- Question: can software changes to the BVH cut DRAM reads per ray enough to keep older, small-L2 GPUs useful?
- Hardware: RTX 2070 Super (Turing, sm_75, 4 MiB L2) and RTX 5070 (Blackwell, sm_120, 48 MiB L2).
- Headline numbers:
  - Sponza reads 882.7 B/ray on the 2070S and 74.3 on the 5070. The 11.9× ratio falls to 4.6× on Bistro.
  - The best collapse variants save 1.5% to 2.5% on Dragon, Sponza and Sponza 2×2×1 and 4.0% on Bistro on Turing.
  - Compact nodes plus shared-vertex leaves save 40% to 48% DRAM and run 7.5% to 12.5% faster on the 2070S, with zero pixel error.
  - Direct child order is about 22% slower on Turing and 12% to 13% faster on Blackwell (Dragon and Sponza).
- Write the abstract last, after the sections settle.

## 1. Motivation and background

- GPU upgrades are expensive. Ada and Blackwell ship 24 to 96 MiB of L2; Fermi through Ampere shipped 0.5 to 6 MiB.
- Incoherent bounce rays touch BVH nodes all over memory, so a tree larger than L2 makes traversal wait on DRAM.
- The report cites six works inline and has no bibliography. Add a references section.

## 2. Formal cache model and theorems

- Cost model: E_mem(T, tau) = sum over nodes of s(n) * min(P(n), tau), where P(n) is the visit probability and s(n) the size in sectors.
- A0 policy: pin the C sectors with the highest P (theorem T4').
- T7 bound: F_LRU(k) <= k / (k - h + 1) * (F_A0(h - 1) + h - 1) + h.
- mem4 is optimal inside the independent-ray model. Section 8 tests how well that model predicts the hardware.
- Proofs are in the supplement (`docs/appendix_proofs_ieee.tex`).

## 3. Experimental setup

- Platform table and software table. The 2070S runs under WSL2 on Windows; the 5070 runs on native Ubuntu 26.04.1.
- Traversal runs in CUDA on the shader cores, without RT cores, using a 12-slot shared-memory stack.
- Measurement protocol:
  - 1M closest-hit bounce rays (seed 104789).
  - A separate 32,768-ray CPU check (seed 104790).
  - Kernel time is the mean of 20 launches after 5 warmups.
  - Nsight Compute runs with base clocks and no cache flush.
  - DRAM per ray is `dram__bytes_read.sum` divided by the ray count.
- Scenes: T8 synthetic, Sponza, Dragon, Bistro, tiled grids, and the extra 5070 sweep sizes.
- The 5070 reports 64 B maximum L2 fetch granularity, driver 620.73.04 and CUDA 13.4.

## 4. Baseline L2 regime (Track 1)

- Point: L2 capacity sets DRAM per ray. Sponza is 0.35x the 5070's L2 and 4.25x the 2070S's.
- Evidence: Table 3 (baseline) and Figure 1 (`plot1`).
- Caveat: DRAM on the 5070 moves between runs when the tree fits in L2 (Sponza: 55.6 to 74.3 B/ray across five runs).
- The 5070 numbers come from the matched run (`docs/data/rtx5070_v2/`, same code revision as the 2070S).
- On Bistro the 5070 reads 884.8 B/ray, hits L2 on 92.41% of sectors and averages 17.437 ms. MSAH4 saved 4.99% in reads and 4.10% in time against SAH4.

### 4.1 Matched spill pressure (5070)

- Tiled scenes push the 5070 to 9.7x to 21.9x L2, close to the 2070S's 14.6x to 17.0x.
- Compact + Grouped beat stock in 5 of 5 passes on all three heavy scenes:
  - Dragon 2x2x2: 21.3% less time, 46.3% less DRAM.
  - Sponza 4x4x2: 12.3% less time, 44.1% less DRAM.
  - Dragon 3x3x2: 25.5% less time, 46.0% less DRAM.
- On the 2070S, Dragon at 14.6x saves 11.2% time and 40.7% DRAM.
- The scenes use different tile counts, so this does not isolate the architecture.
- Bistro, the only untiled scene over the 5070's L2 (3.8x), comes from a separate run at the same code revision as the 2070S. Compact + Grouped cut 50.6% of DRAM and 9.9% of time.

### 4.2 Scene-size sweep (5070)

- 12 sizes from 0.35x to 21.9x L2. Compact was faster at every size in both the profiled and the timing-only sweep.
- Sponza savings rose from 4.8% (0.35x) to 12.3% (11.3x). Dragon ranged from 15.9% to 25.5%.
- Compaction still saved time when the tree fit in L2. We have no counter that explains why, so either leave it as an open question or name the candidates (fewer bytes per node from L2, fewer instructions) as untested.

## 5. Collapse alone vs. compact representation

- Caveat: Track 1 DRAM drifts by a median of 0.7% between runs (90th percentile about 4%), which is close to the large-scene savings. The December 16 rerun gives 1.5% to 2.5% on Dragon, Sponza and Sponza 2×2×1 and 5.0% to 10.8% on small ones.
- Representation changes save 36% to 48% DRAM on the same scenes (Table 4, now four scenes including Bistro).
- Compact + Grouped and Sibling Prepared tie on time: Prepared is 1.0% to 3.2% slower in median paired time. Prepared still reads 11% to 16% less DRAM than Compact.

### 5.1 The Turing surprise and the 5070 comparison

- On the 2070S, Sibling Direct:
  - cuts DRAM by 44% to 52%;
  - lowers long-scoreboard stalls from about 60% to between 20% and 34%;
  - runs 7.2% to 12.9% slower than stock on three scenes;
  - on Bistro, runs 8.4% faster than stock and 6.8% slower than Compact.
- The December 1 ablation traces the slowdown to one flag, `--sibling-direct-child-order` (+24.0% on Dragon, +23.5% on Sponza).
- On the 5070, the same flag saves time:
  - Prepared to Direct is 13.2% faster on Dragon and 11.8% faster on Sponza.
  - Three extra passes on the heavy scenes give a median of 8.8% and 12.6% faster.
  - A direct-order layout was the fastest on all six scenes.
- Point: the fastest layout depends on the GPU. Choose it by measured time on the target card.
- The two machines also differ in OS and driver, so cache size alone cannot explain the reversal.
- Bistro on the 5070 (separate run, PR #39): Sibling Direct read 67.4% less DRAM than stock, took 18.5% less time, and beat Compact + Grouped by 9.5%. On the 2070S, Compact + Grouped was 6.8% faster than Direct on Bistro.
- PR #22 also has 5070 Bistro timing on newer code with the corrected box test: Sibling Direct ran 15.9% faster than stock. It has no DRAM counters.

## 6. Visual quality (#16): from Harsha's PR #22

- CompactNode4 rounds child-box bounds outward (floor for lower bounds, ceil for upper bounds), so it never clips a triangle. SiblingVertexTriangle keeps every vertex in full fp32.
- PR #22 adds `docs/plots/plot5_visual_quality_comparison.png`: Dragon, Sponza and Bistro at 1920x1080, 6,220,800 pixels in total, 0 different, infinite PSNR. Bistro uses an exterior camera (`--orbit 270 32`).
- Memory per pixel (#28): `docs/plots/plot7_memory_per_pixel.png` shows the tree bytes each Sponza pixel's ray requests, counted in 32-byte sectors before caching. The mean drops from 2,983 to 1,554 bytes per pixel (47.9%). These are requested bytes, not the DRAM bytes Nsight measures.
- Triangle IDs are not always identical. PR #22 checked 172,800 camera rays and 32,768 bounce rays per scene against the uncompressed CPU tree. Every GPU layout, stock included, returned a different triangle ID on 0 Dragon rays, 33 Sponza rays and 17 Bistro rays. In each case both triangles hit at the same FP32 depth, and the rendered images still matched CPU Stock byte for byte (`docs/plots/compression_study.md`, Correctness section).
- Storage saved at each stage (PR #22): compact nodes alone 12.9% to 13.8%, plus dense grouped leaves 27.0% to 28.8%, plus shared fp32 vertices 42.8% to 46.3%.
- BVH sizes, stock to compact:
  - Dragon: 58.34 to 31.33 MiB (46.3% smaller).
  - Sponza: 16.99 to 9.72 MiB (42.8% smaller).
  - Bistro: 181.37 to 102.10 MiB (43.7% smaller).
- Conservative boxes add a little work. On Sponza, compact nodes raised box visits from 82.39 to 83.48 per ray and triangle tests from 9.21 to 9.66.

## 7. Scaling across GPU generations

- Table of L2 sizes from Fermi to Blackwell, with Sponza and Dragon as multiples of each L2.
- Ampere's L2 persistence (`cudaAccessPolicyWindow`) is available on GeForce Ampere (sm_86).
- This section extrapolates from two GPUs. Say so in Limitations.

## 8. Model fidelity and LRU simulation (#19)

- `validate_tree.py`: all 112 trees pass (96 from Track 1, 16 from Track 2).
- `lru_sim.py` T7 check: 32 of 32 pass (sah2 and msah4, 8 scenes, 4 and 48 MiB) on 1M-ray traces (`docs/data/model_checks/lru_sim_1m.csv`).
  - 24 runs overflow the cache and reach 19% to 56% of the corrected T7 ceiling. The other 8 see only cold misses.
  - The saved CSV uses the old ceiling. The report's table converts to the corrected one, which is never lower, so every pass holds.
- Fidelity method: score each tree with A0 using sector counts from a 1M-ray trace of that tree, at each GPU's L2 size, and compare the ranking with measured DRAM.
- 2070S Spearman rho over 12 trees per scene:

  | Scene | rho |
  |---|---|
  | Sponza 2x2x1 | +0.96 |
  | Sponza | +0.92 |
  | Sponza large | +0.85 |
  | Dragon | +0.81 |
  | Dragon 2x2x2 | +0.73 |
  | Bistro | +0.67 |
  | T8 large | +0.60 |
  | T8 small | n/a, fits in L2 |
- The model ranks trees well but underpredicts DRAM. Measured DRAM is 1.7x to 3.6x the prediction for msah4 on large scenes, and 20.9x on T8 large.
- 5070 (matched December 16 run, `docs/data/rtx5070_v2/`):
  - rho is +0.71 to +0.91 on the other scenes that overflow L2, including Bistro at +0.85, and -0.28 on Dragon (1.2x L2).
  - On Dragon, the model predicts the fewest bytes for the three mem4_meas trees, but they read the most (332 to 335 B/ray against 276 for msah4).
  - The model predicts almost nothing for trees that fit, while the GPU still reads 35 to 74 B/ray.
- mem4 on hardware:
  - Trees built from 32K-ray measured P (mem4_meas) read 8% to 29% more DRAM than msah4 on every scene except T8 small.
  - Surface-area mem4 trees land within -3% to +6% of msah4 on large scenes.
  - On the 5070, mem4_meas reads 20% to 33% more than msah4 on the five scenes that overflow L2. Surface-area mem4 lands within -3% to +3%.
  - mem4_meas leaves hold about twice as many triangles, and rays test 1.9x (Dragon) and 2.1x (Sponza) as many triangles.
  - The tree that is optimal in the model does not beat msah4 on hardware.
  - PR #22 agrees after packing: with Sibling Direct, Mem4 (tau 0.1) changed time by -0.6%, +0.6% and -1.8% against MSAH4 on Dragon, Sponza and Bistro, at nearly the same storage.
- Do not use the old pooled rho of 0.77. It pooled scenes of different sizes, so it mostly measured scene size.
- Figures: `docs/plots/fidelity_rtx2070s_bounce_closest.png` and `docs/plots/fidelity_rtx5070_bounce_closest.png`, both from the matched December 16 runs. `docs/report.tex` already has them, with the rho and T7 tables.
- Per-scene values for both GPUs: `docs/data/model_checks/fidelity_traces.txt`.
- Keep the paragraph about the interactive visualizer.

## 9. Limitations

Already in `report.tex`:

- different OS and driver on the two machines;
- single-run 5070 timings on small scenes;
- unstable 5070 DRAM on small scenes;
- the 256 MiB limit on sibling layouts;
- Mem4 and MSAH4 build the same tree on Dragon 2x2x2.

Worth adding:

- Section 7 extrapolates from two GPUs.
- Collapse-only savings on large scenes are close to run-to-run noise.
- Tiled scenes repeat one mesh.
- Only one machine of each GPU was tested.

## 10. Conclusion

- Compaction cuts DRAM by 40% to 48% on the 2070S at zero visual cost and runs 7.5% to 12.5% faster.
- On Turing, heavier decoding cancels those gains. On Blackwell, the same direct child order is the fastest layout.
- Pick the layout by measured time on the target GPU. A light decoder lets older cards do better than their L2 size suggests.

## Waiting on Harsha

Tracked in issue #23.

1. Run Track 1 again on current `main` with Bistro. This feeds the baseline table, Figure 1, and the 5070 half of section 8.
2. Run Bistro in the 5070 Track 2 comparison. This feeds sections 4.1 and 5.1.
3. The 5070 max L2 fetch granularity, driver version, and CUDA version for the setup tables.
4. Commit the size-sweep and sibling-pass CSVs to `docs/data/` so the numbers in sections 4.2 and 5.1 have a source in the repository.
