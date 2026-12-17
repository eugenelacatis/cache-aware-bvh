# Project plan

## Active plan: RTX 5070, 4-wide BVHs

**Research question.** Can a cache-aware builder change the topology or leaf grouping of a 4-wide BVH and reduce hardware DRAM reads by 7–10% versus a strong 4-wide MSAH-cost collapse while preserving traversal speed? All GPU experiments in this plan use software CUDA traversal on the RTX 5070. The original proposal, schedule, and proof outline are preserved below.

### Success criteria

- **Interim traffic target:** at least 3% fewer DRAM read bytes per submitted ray on both primary cases, **Dragon** and **Sponza 2×2×1**, with a paired 95% confidence interval supporting a reduction in each. The original 7–10% range remains the longer-term target.
- **Speed:** the upper end of the paired 95% confidence interval for kernel-time change must be at most +1% on **all five** closest-hit diffuse bounce workloads: Dragon, Dragon 2×2×2, Sponza, Sponza 2×2×1, and Sponza 3×3×2 (`sponza_large`). Report each workload separately. Report camera rays and GPU-resident BVH bytes as secondary outcomes.
- **Baseline:** compare the finalist against stock `msah4`, a tuned MSAH reference selected on calibration data, and a matched version of the finalist pipeline with cache residency disabled. Use the tuned reference for the joint performance gate and the matched control to establish what cache-aware grouping adds. Keep `sah4` as context. If a shared encoding or traversal optimization explains the gain, report that gain and the incremental effect of cache-aware grouping separately.

The pilot Sponza bounce configuration read 14–16% fewer DRAM bytes than stock `msah4` across the [two](../results/rtx5070/ncu_metrics.csv) [sweeps](../results/rtx5070-profiled/ncu_metrics.csv), but took about 6–9% longer per kernel and tested about twice as many triangles per ray. It also used measured visit probabilities while the control used surface area. Local leaf-cap trials near the L2 limit and blended-cost or replay trials on larger scenes also failed to establish the joint target against MSAH. Use these runs to motivate the experiment design; keep them out of the confirmation analysis.

### Algorithm experiments, in order

1. **Match the inputs and establish the reference.** On the same binary SAH tree, cross `msah4` and the original `mem4` objective with surface-area and measured probabilities. Use the same input probabilities and leaf cap for each pair. Screen the existing six τ values and leaf caps of 4 and 8. This is the control experiment for the original cache term and establishes how much room there is to improve on a tuned baseline.
2. **Rank topology changes by traffic and traversal work.** Start from the best calibrated reference build. Generate local alternatives that replace a grouped leaf with its source binary descendants, merge siblings into a legal leaf, or redistribute children across an adjacent pair of internal nodes. Enforce at most four children per node, the selected leaf cap, valid bounds, exact primitive coverage, and the traversal depth limit. Use the offline training trace to shortlist up to eight edits per round using expected visits × sectors × estimated miss fraction. Estimate miss fractions from binary subtree-entry reuse at 12, 24, and 48 MiB and handle unobserved entries as misses. Treat this as a ranking proxy. Replay the resulting 4-wide trees on separate offline rays with closest-hit traversal, measuring node and triangle misses, child box tests, triangle tests, and stack overflows. Accept the edit with the largest simulated miss reduction among those that increase none of the three work counters relative to the starting tree. Stop after four accepted edits or the first round with no qualifying edit. Run the same search with cold-sector traffic as the objective and ranking score for the matched cache-disabled control. Use actual GPU results to select finalists.
3. **Screen compact 4-wide nodes if topology changes alone miss the calibration target.** Trigger this experiment if no topology candidate cuts Bistro DRAM reads by the current traffic target while meeting the 1% timing margin on every calibration scene. Prototype a 64-byte node with a quantization grid stored in the node, conservative child bounds, and unchanged triangle encoding. Keep child references lossless and round quantized bounds outward so they contain the FP32 bounds. Measure identical topologies in both encodings first to isolate decode cost, extra box hits, and traffic saved by representation. Then rebuild MSAH and the best cache-aware candidate using the compact node's measured size in their costs. Retain the existing full-precision path for comparison and require hit verification before calibration. This is the first representation change to test because it can shrink the node working set without increasing triangle leaf size.
4. **Address at most one remaining traversal bottleneck on calibration.** If node traffic or long-scoreboard stalls dominate, test breadth-first node order against the existing order on identical trees. If stack spills dominate, test 16 shared short-stack slots against the current 12 and measure occupancy and local-memory traffic. If triangle work dominates, retain the more restrictive leaf grouping from step 2. Apply any layout or kernel variant to MSAH and the candidate, then screen it on hardware. If none meets the calibration speed guard, carry only the closest candidate into confirmation and report the shortfall.

### Calibration and confirmation

- **Separate selection from evaluation.** Use T8 small, T8 large, and [Amazon Lumberyard Bistro Exterior](https://developer.nvidia.com/orca/amazon-lumberyard-bistro) for calibration. Import Bistro as a triangulated OBJ and record its source, checksum, and triangle count. Use 32,768 offline training rays (seed `104729`), a separate 32,768-ray offline replay sample (seed `104743`), and one million GPU calibration rays (seed `104759`). A frozen rule may gather those same offline samples per evaluation scene. It may not use evaluation GPU measurements to pick parameters. Record training, replay, and build times.
- **Freeze one rule and one MSAH reference.** Screen candidates with three randomized paired profiling and timing rounds per calibration scene. Among settings within 1% of stock `msah4` kernel time on every calibration scene, choose the MSAH setting with the lowest equal-scene geometric mean DRAM ratio to stock. Include stock in the selection. Give MSAH the same probability sources, leaf caps, and shared encoding or traversal options as the candidate. Select the cache-aware configuration with the lowest equal-scene geometric mean DRAM ratio to the tuned MSAH reference among configurations within 1% of that reference's kernel time in every calibration scene. Break ties by lower mean kernel time and fewer changes. If no candidate qualifies, select the smallest worst-case slowdown, breaking ties by lower DRAM traffic. Freeze all settings before running any new Dragon or Sponza measurements.
- **Confirm on fresh rays.** Use evaluation seeds `104789`, `104801`, and `104803`, each with one million rays shared by every variant. Run seven randomized paired Nsight profiling rounds and nine randomized paired CUDA-event timing rounds per seed. Time 20 launches after five warmups, separately from the Nsight captures. Use `--cache-control none` and `--clock-control base` for profiling and record clocks for both passes. Measure `dram__bytes_read.sum` where available, or 32 × read sectors with the counter source recorded. Save the raw measurements and run manifest under a new run ID. Report paired percent changes and percentile bootstrap intervals, resampling rounds within each seed and weighting seeds equally.
- **Verify before timing.** Check coverage, bounds, width, and stack limits. Compare each finalist's CPU and GPU closest hits on 32,768 evaluation rays per scene, then check against brute force on a smaller stratified sample. Exclude unresolved hit mismatches. For compact nodes, include boundary rays and degenerate bounds in the correctness checks.
- **Report the joint outcome first.** Produce a per-scene table with DRAM bytes/ray, kernel time, boxes and triangles tested, BVH bytes, and offline build cost. Plot traffic savings against kernel-time change and against measured working-set size divided by L2 capacity. Claim the broad result only if both primary cases and all five speed checks pass. If they do not, report the measured regimes that pass and use trace replay or hardware counters to explain where the design loses. Complete the two primary cases and the speed checks before expanding the matrix.

Keep the original T6 proof for the stated additive reference objective. Verify its recurrence by enumerating small legal collapses. Evaluate replay-guided edits, quantization, and any kernel changes empirically.

### Running the 5070 study

Benchmark outputs go in `results/`. The current [RTX 5070 measurements](../results/rtx5070-refresh/) are tracked. Previously tracked reports are available in commit `0d544dd8ddf7229ba6384426cce46d5f426c3e19`. Saved-tree reruns also use the local build directories recorded in each run manifest.

`scripts/run_matched_bvh4.py` takes one or more `--scene NAME=SAH2_OR_OBJ` arguments and writes raw paired trials to a new `--output` directory. The default grid runs the matched reference experiment. Pass a variant list or a prior `run.json` to `--configurations` to reproduce a configuration matrix. `scripts/analyze_matched_bvh4.py select` freezes the finalist and controls from the calibration run directories. `confirm` reads the three held-out runs and writes the outcome table and plots. `camera` reports the secondary camera-ray comparisons.

The experimental `bvhtrace --compact-nodes` option packs nodes for the GPU upload and preserves the serialized `.bvh` layout. Use `bvhbuild --compact-node-cost` to build a topology scored for that encoding. Passing just the traversal flag measures the effect of changing encoding on an identical tree. `bvhrefine` takes separate training and replay ray files. A capacity of zero runs its cache-disabled control.

If the first finalist misses, compare the cache-aware and MSAH compact builds with identical probability sources and child-box test costs. `bvhbuild --node-reuse-only` keeps the full expected leaf-traffic charge while discounting internal-node reads. Compare each alternative against the same compact MSAH settings. The optional `bvhtrace --packed-triangles` experiment drops triangle padding during GPU upload. Use the same executable for the packed and unpacked arms and verify both before measuring. Packing is a shared representation change and needs its own MSAH control.

`bvhrefine --compact-replay --batch-edits N` replays conservatively quantized bounds and compact node addresses before accepting disjoint local edits. `bvhtrace --lazy-stack` avoids zeroing spill slots before the first push. Compare the stack variants with the same topology, ray stream, and GPU representation. `tools/reorder_bvh4.py SOURCE DEST` provides the breadth-first ordering control on a separate file.

`bvhtrace --dense-triangles` uses 8-byte device-only offsets so adjacent 40-byte triangle blocks can share sectors. `--grouped-dense-triangles` groups compatible leaf sizes in 64-leaf windows and preserves each leaf's aligned sector count. Compare both against aligned packing on the same topology before attributing any gain to the cache-aware builder.

Use `bvhbuild --packed-triangle-cost` in both builders when comparing topologies for the aligned or grouped 40-byte layout. This prices the GPU leaf sector count while retaining the standard disk format. The study records both the file SHA and a traversal-data SHA so metadata changes do not create independent calibration entries for GPU-identical trees.

Carry forward the aligned 40-byte triangles and lazy stack that reduced DRAM reads and kernel time on all three calibration scenes. The [held-out confirmation](../results/rtx5070-bvh4-confirmation-packed-stack/summary.md) used the saved `104789` trees and fresh seeds `105251`, `105253`, and `105263`. Compared with the previous compact MSAH traversal, DRAM reads fell 50.67% on Dragon and 40.96% on Sponza 2×2×1. All five workloads ran faster. The runner verified the saved trees by checksum with `--reuse-trees`, and `confirm --representation-ablation` checked that all MSAH arms used the same serialized tree before applying the interim criteria. Use the confirmed traversal settings in the next builder comparison.

The grouped-triangle recipe inherits the measured packed-and-lazy settings and keeps both the compact-only and lazy-only controls. Compare incremental layout changes on the same topology before retuning the builder. Screening prioritizes candidates that meet the Bistro traffic target and every calibration timing limit against equivalently optimized MSAH. Use `--traffic-target-pct 7` to evaluate a run against the original minimum.

If grouped packing misses, use `scripts/bvh4_configs/cache-aware-node-order.json` to compare depth-first and breadth-first node order on the saved MSAH and node-only cache-aware calibration trees. The four arms keep their respective topology, leaf blocks, and compact packed-and-lazy traversal. Advance breadth-first `mem4` if it meets the traffic and timing limits against the strongest tuned reference and its breadth-first MSAH control.

The [grouped calibration](../results/rtx5070-bvh4-selection-grouped-dense/summary.md) reached 1.10% fewer Bistro DRAM reads with the timing guard met. Use `scripts/bvh4_configs/grouped-cache-aware-node-order.json` to run the same node-order comparison on those saved grouped trees with the calibrated dense MSAH reference.

The [matched node-order comparison](../results/rtx5070-bvh4-selection-grouped-node-order/summary.md) found similar Bistro traffic savings when both builders used breadth-first order. Use `scripts/bvh4_configs/surface-area-reuse.json` to compare measured internal-node miss fractions at 24 and 48 MiB with the existing threshold and cache-disabled controls. `bvhbuild --reuse-trace` estimates miss fractions from a binary trace and keeps the input surface-area probabilities. Use `--reuse-ray-count 262144 --reuse-seed 104747` for the separate offline reuse sample so it can exercise capacity misses on Bistro. Pass the grouped node-order run to `--reuse-trees` together with `--build-missing-trees` to keep the saved controls. Hold leaf costs, box-test costs, and GPU traversal settings fixed, then screen the new builds against the same grouped breadth-first MSAH.

In the [measured-reuse calibration](../results/rtx5070-bvh4-selection-surface-area-reuse/summary.md), both measured-reuse settings missed the timing limit. The saved node-only threshold at τ = 0.1 met the interim calibration screen against equivalently optimized MSAH. The [three-seed confirmation](../results/rtx5070-bvh4-confirmation-grouped-tau/summary.md) passed the timing guard on all five workloads. DRAM reads rose 2.01% on Dragon and fell 0.88% on Sponza 2×2×1, so the builder missed the 3% traffic target.

The raw measured discount nearly eliminated the modeled node charge on T8, where the trace fits in cache. The [bounded-reuse calibration](../results/rtx5070-bvh4-selection-bounded-reuse/summary.md) kept the same 24 MiB reuse sample and applied 12.5% or 25% of the measured discount with full leaf pricing and identical traversal settings. The smaller discount limited worst calibration slowdown to 0.72%, with a 0.71% increase in Bistro DRAM reads.

`scripts/bvh4_configs/grouped-layout-refine.json` starts both local searches from the exact saved grouped breadth-first MSAH tree. `bvhrefine --grouped-replay` models its compact nodes and shares the GPU's 40-byte triangle packer for sector addresses. Use `--refine-ray-count 131072` with independent ranking and selection seeds `104741` and `104743`. Keep the unedited tree and a zero-capacity search as controls for the 24 MiB search. Hold hits, node visits, box and triangle tests, and stack work to the starting tree's limits. The replay models a sequential fully associative cache. Advance on GPU measurements against both controls.

The [grouped-layout calibration](../results/rtx5070-bvh4-selection-grouped-layout-refine/summary.md) found no accepted edits at 24 MiB. The T8 selection traces fit entirely in the modeled cache after warmup. Bistro began with 610,498 modeled misses, and its cold and finite-cache searches both returned the saved starting tree. Ranking by observed access counts and raising the batch limit to 64 yielded at most 0.03% fewer modeled misses before the work guard on the same Bistro sample.

`scripts/bvh4_configs/grouped-subtree-refine.json` tests whole-subtree grouping on the same pinned MSAH start. A replacement puts up to 12 triangles in one leaf and preserves the original parent bound and child order. The search ranks disjoint replacements by modeled sector savings and prefers fewer nodes at equal traffic. It tests batches of up to 65,536 replacements and uses the independent selection sample to reject higher misses, added node visits or box tests, higher stack work, and more than 0.25% additional triangle tests. Compare the 24 MiB search against both unedited MSAH and the same search at zero capacity. Treat allocated BVH size and modeled misses as supporting metrics and use RTX 5070 counters for the traffic gate.

The [whole-subtree calibration](../results/rtx5070-bvh4-selection-subtree-refine/summary.md) produced the same tree in the warm and cold arms on all three scenes. Both changed T8 small by three replacements and returned the starting tree on T8 large and Bistro. All four Bistro batches failed to improve the modeled miss count for either capacity.

The treelet regrouping recipe compares 24 MiB and zero-capacity searches with tuned MSAH and node-only `mem4` at τ = 0.1. Use the saved controls from `results/rtx5070-bvh4-subtree-refine` with `--reuse-trees` and `--build-missing-trees`, and generate the ranking and selection samples with `--refine-ray-count 131072`. The search can exchange several frontier subtrees in one edit and preserves every leaf block. [Benchmark recipe](../scripts/bvh4_configs/grouped-treelet-regroup.json) · [RTX 5070 calibration](../results/rtx5070-bvh4-treelet-regroup-calibration/summary.md)

Run `scripts/analyze_matched_bvh4.py treelet-calibrate` on the three-scene calibration directory. A passing calibration writes `frozen.json` for the matched runner's held-out seeds `106001`, `106013`, and `106027`, with seven profiling and nine timing rounds per seed. Analyze those runs with `treelet-confirm --frozen` to apply the existing paired bootstrap and report the cold-search comparison.

The [fixed-tree source captures](../results/rtx5070-bvh4-stack-pressure/summary.md) put local accesses at 43–50% of L1 load-sector misses on the grouped MSAH baselines. For the stack-size control, compile `bvhtrace` with `-DCMAKE_CUDA_FLAGS=-DCABVH_TRACE_SHORT_STACK_SLOTS=16` and keep the default 12-slot binary as the reference. Compare identical saved MSAH trees and ray files. This ablation measures shared traversal sensitivity and leaves the builder comparison separate.

The [stack-slot ablations](../results/rtx5070-bvh4-stack-pressure/summary.md) found 6.55% fewer Bistro DRAM reads at 16 slots with a 21.68% slowdown. Fourteen slots saved 3.68% with a 9.15% slowdown. Thirteen slots preserved the seven-block shared-memory limit and met the speed gate on calibration, with only 0.90% fewer Bistro DRAM reads. Retain 12 slots as the reference.

`scripts/bvh4_configs/grouped-leaf-order.json` tests whether leaves that rays access together benefit from sharing a sector. Keep each saved MSAH node, leaf membership, and 64-leaf packing window. Within each window, order leaves by a MinHash of the 32-ray groups that access them. Compare with the saved spatial order and an order based only on visit frequency. Use `--refine-ray-count 131072` with the independent ranking seed `104741` and keep the same one-million-ray GPU calibration sample for all arms. Verify identical geometry and GPU allocation. Compare the phase arm against both controls before advancing. This tests physical leaf grouping while preserving logical topology.

The [64-leaf ordering calibration](../results/rtx5070-bvh4-leaf-order/summary.md) found 1.07% fewer Bistro DRAM reads with a 0.14% slowdown for co-access order. Frequency order saved 1.58% with a 1.80% slowdown. The measured box and triangle counts and total GPU allocation were unchanged.

`scripts/bvh4_configs/grouped-leaf-order-512.json` extends the same frequency and co-access ranking across eight adjacent packing windows. Exchange leaves only between slots with equal triangle-count residues. This keeps every 64-leaf window's residue counts and the same grouped GPU allocation. Compare both 512-leaf arms with the pinned spatial order on the same archived ranking and profiling inputs.

The [512-leaf calibration](../results/rtx5070-bvh4-leaf-order-512/summary.md) put co-access order at 2.73% fewer Bistro DRAM reads and 0.22% slower than spatial order. The arm did not reach 3% against either control. `scripts/bvh4_configs/grouped-leaf-order-4096.json` keeps that exact 512-leaf tree in the comparison and contrasts a 4,096-leaf co-access tile with frequency and spatial controls.

In the [direct scale comparison](../results/rtx5070-bvh4-leaf-order-4096/summary.md), the 4,096-leaf co-access arm saved 1.35% on Bistro and the pinned 512-leaf arm saved 1.41%. Frequency order saved 2.47%. The same study measured a 20.06% estimated reduction in Bistro triangle payload bytes from lossless per-leaf vertex reuse, with a 30.90% reduction when weighted by ranking-trace visits. This gives a larger candidate for leaf-focused work than address ordering alone.

The next builder comparison retains the tuned 4-wide MSAH traversal settings and the saved node-only threshold tree. `scripts/bvh4_configs/grouped-ray-group-reuse.json` tests a node reuse estimate from the closest-hit trace. It charges a binary node entry once per group of 32 consecutive submitted rays that touches it, relative to all visits to that entry. Apply 25% or 50% of the estimated discount during 4-wide collapse and keep surface-area probabilities for both leaf traffic and traversal work. Use the separate 262,144-ray sample with seed `104747` and measure all variants on the same calibration rays. This tests a short interval in which requests might share a cache fill. The estimate leaves hardware scheduling and longer-term cache residency to the measured comparison.

The [ray-group calibration](../results/rtx5070-bvh4-ray-group-reuse/summary.md) found 0.03% fewer Bistro DRAM reads and a 0.48% slowdown with the 50% discount. The 25% discount saved 0.18% and slowed traversal by 1.44% in the direct paired comparison. Continue builder experiments with the existing 12-slot traversal. Use offline replay to estimate how many overflow pushes grouping small subtrees under their existing parent bounds can remove. Require fewer overflow pushes on independent rays and hold geometry misses and traversal work at or below the starting tree before profiling revised trees.

The [spill-aware subtree replay](../results/rtx5070-bvh4-spill-preflight/summary.md) attributed 2,106 of 82,595 Bistro training overflow pushes to its first ranked batch. The largest selection improvement was 697 of 81,320 pushes before the work checks. All four proposed batches added triangle tests, and two also added geometry misses. All three final trees were byte-identical to the tuned MSAH starting trees. The result limits the expected benefit of further ranking changes for small subtree merges.

`scripts/bvh4_configs/grouped-leaf-sector-4096.json` starts from the saved frequency order and scores the actual shared 32-byte sectors formed by each 64-leaf packing window. Within a 4,096-leaf tile, exchange leaves with the same triangle-count residue when the swap increases the number of 32-ray groups that access both leaves sharing a sector. The candidate preserves the logical BVH, the existing grouped allocation, and the traversal settings. Record the same score on independent rays before measuring the candidate against the pinned frequency, spatial, and co-access controls on the RTX 5070.

The [shared-sector calibration](../results/rtx5070-bvh4-leaf-sector-4096/summary.md) measured 1.66% fewer Bistro DRAM reads and 0.37% faster kernels versus spatial order. The direct comparison with frequency order saved 0.67% of Bistro DRAM reads. The candidate met the three calibration timing limits and fell short of the traffic target. Continue with 4-wide topology changes in the C++ builder using the existing CUDA traversal.

## Original proposal and schedule

Six weeks, three people, Oct 27 to Dec 6, 2026. This plan carries out the proposal in `Project_Proposal_BVH_Memory_Aware_Collapse.pdf`: a 2-wide SAH BVH, a 4-wide tree from the standard SAH collapse, and a 4-wide tree from our memory-aware collapse, all traced by the same CUDA kernel. It adds the math proof the professor asked for. The theorems hold inside a stated cache model, and our measurements test how much of that model carries over to real GPUs.

`LEARNING.md` is from our earlier path tracer idea and is not part of this plan.

## What checking the citations changed

These citation notes informed the original proposal and proof outline below.

1. Reading Haydel et al. in full confirms the proposal's positioning. Their paper (Proc. ACM CGIT 9(4), Article 48, HPG 2026) defines a memory-based SAH, MSAH = Σ A_n · c_n, where c_n is the size in bytes of the node block or primitive block. They build MSAH-optimal wide BVHs with the Ylitie dynamic program. MSAH has no cache-residency term, and their results come from the Arches cycle-level simulator configured like an RTX 2080, not from a real GPU. Section 3 of the proposal already names our differences: a fixed 4-wide layout, the cache term, and real-GPU measurements. The proof is a fourth. One small fix: the proposal's intro presents "least expected memory fetching" as new, and it should credit MSAH for that part.
2. Haydel's MSAH is the special case of our cost where nothing is cached (τ above every P(n)). So the same DP builds an MSAH-cost tree, and comparing it with ours isolates what the cache term adds. That tree is now in the benchmark matrix. It is not Haydel's method. They merge nodes into blocks of different sizes, while every internal node in our layout is a fixed 4-wide node of 4 sectors. In that layout MSAH reduces to SAH with a different ratio of node cost to triangle cost. The report calls it the MSAH-cost collapse.
3. T5 as first written is wrong under sector counting. Haydel et al. found that access granularity matters (their 64 B node blocks beat 128 B ones). With fp32 boxes, a binary node is about 64 B (2 sectors) and a 4-wide node about 112 B (4 sectors). Collapsing then lowers expected sectors only when SA(c1) + SA(c2) > SA(p), so it is a condition, not a guarantee. That makes a sharper statement of hypothesis 2, and we can measure it per node.
4. Sleator and Tarjan's LRU bound has an additive term. Theorem 6 of their paper reads F_LRU(s) ≤ n_LRU / (n_LRU − n_MIN + 1) · F_MIN(s) + n_MIN. T7 now includes the + n_MIN term, which only matters for cold misses.
5. Everett's theorem covers only the capacities that the τ sweep actually reaches. It says nothing about the capacities in between. We report those from the sweep's Pareto curve and don't claim a bound for them.
6. The Crofton constant depends on how the measure of lines is normalized (sources give π/4 or π/2 times surface area). Only ratios SA(B)/SA(A) appear in our proofs, so the constant cancels. T2 should say so explicitly.
7. Corrections to the proposal's references: Haydel et al. now has a venue (above). Barbier and Paulin is Computer Graphics Forum 2025, presented at HPG 2025. Haydel's 15.8% and 31.7% figures come from one scene (San Miguel), measured in a simulator against the Vaidyanathan et al. compressed 6-wide BVH. Chou et al. (both papers) are hardware proposals evaluated in Vulkan-Sim.
8. The proposal's related work has to separate our cache term from treelets and cache-friendly layouts, since both also aim to keep hot nodes on chip. Aila and Karras (2010) group nodes into treelets sized to fit in cache, Chou et al. group rays by treelet and prefetch treelets in hardware, and Yoon and Manocha (2006) reorder nodes in memory for locality. All three change where or when nodes are stored and leave the tree's shape alone. Our term changes the shape: the collapse is told which nodes are likely cached and builds the tree around them. The two can be combined, because a memory-aware tree can still be laid out or prefetched by treelet.

## What the plan review changed

A review of the first version of this plan (PR #1) found errors in the proof outline and gaps in the experiment design. The sections below already include these changes.

1. T1's bound pointed the wrong way. Every tree with n leaves satisfies n − 1 = Σ (k_i − 1) over its internal nodes, where k_i is the node's number of children. With k_i ≤ 4 that gives at least ⌈(n−1)/3⌉ internal nodes, and exactly that many only when every node is full. The Ylitie DP makes 2- and 3-child nodes, and a half-empty 4-slot node spends 112 B on 2 boxes where a binary node spends 56 B. T1 now states the lower bound and writes bytes per triangle in terms of the histogram of node child counts, which the builder logs.
2. The old T6 objective, Σ P(n)·s(n)·[P(n) < τ], gave cached nodes zero cost. The DP could then add cached nodes without counting the cache space they use, so Everett's theorem didn't apply to it. The new objective is Σ s(n)·min(P(n), τ). It is the Lagrangian relaxation of the capacity constraint, with τ as the multiplier, so every cached sector costs τ. The DP then prefers full nodes above τ, which fits more probability mass into the cache.
3. The Independent Reference Model fails even for isotropic random rays, because a ray visits a child only after its parent. Aho, Denning, and Ullman's result needs IRM. The model is now an independent-ray model, under which T4' has a short proof of our own.
4. Surface-area probabilities (Crofton, T2) describe lines that come from outside the scene. Bounce rays start on surfaces inside it, and camera rays all start at one point. T6 is now stated for any visit probabilities, and the builder runs the DP with surface-area P and with P measured from a low-resolution trace pass.
5. The SAH baseline uses the SAH-optimal Ylitie DP, not a greedy collapse. Otherwise part of any gain would come from DP vs. greedy and not from the cache term.
6. T6's corollary holds by construction, so the claim that the GPU fetches less rests on the experiments. The experiment design changed to test that link: a τ sweep per scene, comparisons within each scene, a test ladder that removes one model assumption per step, working-set size over L2 size as the scene axis, and a week 3 estimate of the predicted gain.
7. T2, T6b, and T7 become cited remarks so Diego has time for the proofs that carry the argument: T1, T1b, T3, T4', T5, T6, and T8.

## Roles

Eugene (RTX 2070 Super) owns the GPU side: the tree and ray file reader, the 2-wide and 4-wide traversal kernels (closest-hit, plus an all-hit mode that visits every node whose box the ray crosses, for the model test), per-ray counters (boxes visited, triangles tested), the node-access trace dump, and profiling on the 2070 Super. Reviews T5.

Harsha (RTX 5070) owns the CPU builder: scene loading, the binary SAH builder, the SAH collapse (Ylitie DP), the memory-aware collapse with leaf packing (the MSAH-cost tree is the same code with τ set high), and a cost evaluator that prints SAH, MSAH, and E_mem for every tree. The DP reads P(n) per node, so it runs with surface-area P or measured P. Also profiles on the 5070. Co-owns T6, since the DP proof and the DP code have to match, and builds the scene generator for T8. Reviews T1.

Diego (no GPU needed) leads the proof, written as a LaTeX appendix: full proofs of T1, T1b, T3, T4', T5, T6, and T8, and cited remarks for T2, T6b, and T7. Also owns the tree validators (each triangle appears once, every box contains its children, CPU and GPU return the same triangle IDs), the LRU trace simulator, the model-fidelity analysis, and assembling the report. Reviews the cost evaluator against the T6 formula.

In week 1 we fix two interfaces that everyone codes against: the binary tree/ray file format (with a P value per node) and the node-access trace format.

## Schedule

| Week | Eugene | Harsha | Diego |
|---|---|---|---|
| 1 (Oct 27) | CUDA and Nsight sanity check on the 2070S; file format spec with node byte sizes, nodes padded to 128 B | Same check on the 5070, including `l2CacheSize` and the L2 fetch granularity; OBJ loader (Dragon) | Write the formal cache model (independent-ray model); update the proposal's related work for Haydel et al. and for treelets and layouts (item 8) |
| 2 (Nov 3) | Brute-force GPU tracer, 2-wide traversal | CPU reference tracer, binary SAH builder | Validators; draft T1, T3, T4' |
| 3 (Nov 10) | 4-wide traversal, counters, all-hit mode | SAH collapse (Ylitie DP); log SA(c1) + SA(c2) vs SA(p) per node for T5; CPU prototype of the memory-aware DP that prints the predicted E_mem gap per scene | T1b and T5; trace format and LRU simulator. Checkpoint: 2-wide vs 4-wide result and predicted E_mem gap |
| 4 (Nov 17) | Trace dump; Sponza and Bistro loading; scaled scene copies as distinct geometry | Memory-aware DP in the builder (and MSAH-cost as τ high), leaf packing, cost evaluator, measured P from a low-resolution trace | T6 and T8 written; T6b and T7 remarks; confirm simulated LRU misses stay under the T7 ceiling. Cross-review: each person checks one theorem |
| 5 (Nov 24) | Benchmark matrix and τ sweep on the 2070S | Benchmark matrix and τ sweep on the 5070 | Simulator runs, within-scene fidelity analysis, charts |
| 6 (Dec 1) | Report: method and GPU results | Report: builder and results | Final proof appendix, report integration, slides |

The week 3 checkpoint matters for two reasons. The 2-wide vs 4-wide comparison is already a result if the memory-aware work runs late. And the cache term only changes the tree near the τ boundary, so its predicted gain on real scenes could be within measurement noise. If the prototype shows that, we learn it in week 3 and shift weight to the 2-wide vs 4-wide result and T5.

Stretch goal, only if the week 5 matrix finishes early: add spatial splits to the binary builder, with split leaves pointing at a shared primitive block so no triangle is duplicated, then rerun all collapses on the new tree. Haydel et al. list this as future work. It needs one new lemma, because T1's byte counting assumes each triangle sits in exactly one leaf.

## The proof

Nothing about real GPU caches can be proven without a formal model of the cache. So the proof has three layers. We prove theorems inside a standard, explicit model. We show that the proposal's two heuristics (surface area predicts visits, nodes near the top stay cached) follow from that model. Then we test by experiment how well the model predicts the hardware.

The main theorem (T6) says our DP exactly minimizes the model's cost. So E_mem(ours) ≤ E_mem(other trees) holds by construction, and it can't show by itself that a GPU fetches less. That claim depends on E_mem predicting DRAM traffic, which only the experiments can test.

### Formal cache model

Diego writes these definitions in week 1.

```
Items:      32 B sectors holding BVH nodes and triangles, s = 1..M
Capacity:   C sectors = cudaDeviceProp.l2CacheSize / 32 on each GPU
            (L1 per SM handled separately)
Visits:     P(n) = probability that a ray visits node n. T6 holds for any P.
            Default P(n) = SA(n) / SA(root) (T2); also P measured from a trace.
            P(s) = probability that a ray visits some node stored in sector s
Rays:       Independent-ray model. Each ray draws its set V of visited
            sectors independently from the same distribution and touches
            each sector at most once
Policy:     A0 (keep the C sectors with the largest P(s)) for the theorems;
            LRU for T7 and the simulator
Cost:       expected DRAM sectors fetched per ray
```

Assumptions we state up front: rays are independent of each other; a ray visits every node whose box it crosses (the all-hit kernel), which gives an upper bound for closest-hit traversal; the cache holds C sectors. The default surface-area P also assumes rays are isotropic uniform random lines (the SAH assumption).

The memory-aware collapse minimizes

```
E_mem(T, τ) = Σ_n s(n) · min(P(n), τ)
            = Σ_{P(n) < τ} P(n) · s(n)  +  τ · Σ_{P(n) ≥ τ} s(n)
```

over the 4-wide collapses T of one binary tree, where s(n) is the number of sectors of node n. The first sum is the expected number of sectors fetched from DRAM per ray. The second is τ times the cache space the cached nodes use. This is the Lagrangian relaxation of "minimize expected misses subject to Σ cached s(n) ≤ C", with τ as the multiplier: for a fixed tree, the inner choice of which nodes to cache picks exactly the nodes with P(n) > τ. With τ above every P(n), E_mem is MSAH counted in sectors.

If the A0 predictions turn out too optimistic compared with the simulator, we use the Che approximation (Che, Tung, Wang 2002) for closed-form LRU hit rates under IRM.

### Theorems

| # | Statement | Type | Basis |
|---|---|---|---|
| T1 | A 4-wide tree over n leaves has at least ⌈(n−1)/3⌉ internal nodes, with equality only when every internal node has 4 children, since n − 1 = Σ (k_i − 1). Bytes per triangle, written in terms of the histogram of child counts, including leaf packing and 128 B padding | Counting, no model needed | Tree combinatorics |
| T1b | The memory-aware 4-wide tree is never larger than the SAH 4-wide tree at equal E_mem: leaf-packing bytes bound plus a DP tie-break toward fewer sectors. The lexicographic cost (E_mem, sectors) still decomposes over nodes | Lemma | Counting |
| T2 | P(line hits B given it hits A) = SA(B)/SA(A) for convex B ⊆ A and isotropic uniform lines from outside A. The Crofton normalization constant cancels in the ratio. This justifies the default P for the random-lines test workload only: bounce rays start inside the scene and camera rays start at one point | Cited remark | Cauchy–Crofton formula (Santaló); MacDonald and Booth 1990 |
| T3 | A ray visits a child only after visiting its parent, so P(child) ≤ P(parent) for any visit probabilities, measured ones included | Lemma | Traversal order |
| T4' | Under the independent-ray model, no demand-fetch cache policy gets more expected hits per ray than A0, which keeps the C sectors with the largest P(s). Proof: the cache contents S when a ray starts depend only on earlier rays, so S is independent of the ray's visit set V. A sector loaded during the ray is not reused by that ray, and evicting during the ray only removes hits. So E[hits] ≤ E\|V ∩ S\| = Σ_{s∈S} P(s), which is at most the sum of the C largest P(s), and A0 reaches it. By T3 the top-C set is closed under taking parents (up to ties), so it is a subtree containing the root. This proves "nodes near the top stay cached" | Theorem (our proof) | Independence and linearity of expectation. Aho, Denning, Ullman 1971 is the IRM version |
| T5 | With a 2-sector binary node and a 4-sector 4-wide node, collapsing a parent with both internal children lowers expected sectors fetched if and only if SA(c1) + SA(c2) > SA(p). The general form for other node sizes is s4 · P(p) < s2 · (P(p) + P(c1) + P(c2)). On SAH trees we expect the condition to hold at most nodes (halving a cube gives children whose areas sum to 4/3 of the parent's), so the week 3 log looks for the nodes where it fails | Lemma | T2, node byte sizes from the file format |
| T6 | Main theorem. For any visit probabilities P and any threshold τ, the bottom-up DP over the binary tree returns the 4-wide collapse that exactly minimizes E_mem(T, τ) = Σ s(n) · min(P(n), τ) over all 4-wide collapses of that binary tree. Corollary: E_mem(memory-aware) ≤ E_mem(SAH collapse) and ≤ E_mem(MSAH-cost collapse) on the same binary tree at the same τ, because both are candidates. The corollary holds by construction; whether E_mem predicts DRAM traffic is tested by experiment. With τ above every P(n), E_mem equals Haydel's MSAH counted in sectors | Theorem (optimal substructure) | DP from Ylitie et al. 2017, as also used by Haydel et al. 2026 |
| T6b | A fixed cache size C is not the same as a fixed τ. A tree that minimizes E_mem(T, τ), and whose cached nodes use C(τ) sectors, is optimal for capacity C(τ) (Everett's theorem). Capacities between those the τ sweep reaches are reported from the sweep's Pareto curve, with no bound claimed | Cited remark | Everett 1963 |
| T7 | For any access trace, with no model assumption: F_LRU ≤ k/(k−h+1) · F_MIN + h, where LRU has k sectors and Belady's MIN has h. MIN is optimal on every trace, so F_MIN ≤ F_A0 on the same trace, where F_A0 counts A0's misses replayed on that trace (not the model's prediction). With k = 2h, LRU misses on the memory-aware tree are below 2 × F_A0 at C/2, plus C/2 cold misses. Assumes a fully associative cache, so it applies to the simulator, not to the GPU's set-associative L2 | Cited remark | Sleator and Tarjan 1985, Theorem 6; Belady 1966 |
| T8 | A constructed family of scenes where E_mem(SAH collapse) / E_mem(memory-aware) is at least a constant above 1, so the T6 inequality is strict | Construction | T2, T6 |

T7 bounds the memory-aware tree's misses under LRU from above. It can't show that the memory-aware tree beats the SAH tree under LRU, because the SAH tree's LRU misses have no general lower bound. That comparison stays empirical.

### Limits we state in the report

- The T6 corollary compares against the SAH and MSAH-cost collapses of the same binary tree, not against every possible tree, and it holds by construction.
- The theorems compare upper bounds with no early ray termination (the all-hit kernel). Closest-hit cost is measured, not proven.
- Surface-area P fits isotropic lines from outside the scene. Bounce rays start inside the scene and camera rays start at one point, so for them we also run the DP with measured P. Rays in the same warp that visit the same node share one fetch, which the per-ray model ignores; this matters most for coherent camera rays.
- The model has one cache level. The GPU has L1 and L2 with 32 B sectors, so unit costs count sectors and the simulator checks L1 and L2 separately. GPU L2 is set-associative with an undocumented replacement policy, so T7 applies to the simulator only.
- Fewer bytes per ray need not mean more rays per second. Software traversal is often limited by load latency rather than bandwidth, so we check Nsight stall reasons before linking the two. We trace in CUDA software and don't use the RT cores.
- Aila, Karras, and Laine (HPG 2013) showed that SAH only partly predicts real performance. Haydel et al. showed that MSAH tracks performance in a simulator. Our hardware test extends that check to real GPUs.

A0 is optimal in expectation under the independent-ray model (T4'). Belady's offline MIN is optimal on every trace, so MIN ≤ A0 on any trace, which is the direction T7 uses.

### Testing the model against hardware

Each step below drops one model assumption, so each loss of fidelity has a single cause:

1. Isotropic random lines with the all-hit kernel. This workload matches the model, so predicted, simulated, and measured bytes should agree closely.
2. The same rays replayed through the LRU trace simulator at the L1 and L2 sizes of both GPUs. This measures the error from assuming A0 instead of LRU.
3. Bounce rays with closest-hit traversal and early termination.
4. Camera rays, which are coherent and share fetches within a warp.

Measurements come from Nsight Compute (`dram__bytes` per ray) with `--cache-control none`, so caches aren't flushed before each profiled kernel, plus locked clocks and repeated runs reported with confidence intervals. In week 1 we check the effective fetch granularity on each GPU (`dram__sectors` against bytes requested, and `cudaLimitMaxL2FetchGranularity`), because the 32 B unit cost is an assumption until measured.

Pooled across scenes, scene size would dominate any correlation, and 4 trees per scene are too few points. So we sweep τ per scene, plot predicted against measured bytes per ray, and report the rank correlation of the differences between trees within each scene. T6 holds either way. The correlation shows how much of it carries over to the GPU.

## Benchmark matrix

- Scenes: Stanford Dragon (debugging), Sponza, Bistro, plus scaled copies made of distinct geometry, not instances. Results are plotted against working-set size divided by L2 size. The 2070 Super has 4 MB of L2 and the 5070 about 48 MB (confirmed in week 1), so a scene that stresses one GPU's L2 may fit entirely in the other's
- Rays: isotropic random lines (model test), camera rays, and bounce rays
- Trees: 2-wide SAH, 4-wide SAH collapse (Ylitie DP), 4-wide MSAH-cost collapse (τ high), 4-wide memory-aware over a sweep of τ values, each with surface-area P and with measured P
- GPUs: RTX 2070 Super, RTX 5070
- Measurements: rays per second (CUDA events), DRAM bytes per ray, cache hit rate, warp efficiency and stall reasons (Nsight Compute), boxes visited and triangles tested (counters), tree bytes per triangle and the histogram of node child counts (builder), predicted SAH, MSAH, and E_mem (cost evaluator)

## How the hypotheses map to the plan

| Slide 8 hypothesis | Covered by |
|---|---|
| 1. A box tree beats brute force on large scenes | Week 2 brute-force vs 2-wide timing |
| 2. 4-wide cuts visits more than it cuts data fetched | T1, T5 condition; week 3 per-node SA log and counters |
| 3. Memory-aware fetches less, mostly for bounce rays on large scenes | T6, T8; week 3 predicted gap; week 5 matrix and τ sweep |
| 4. Memory-aware may visit more boxes yet fetch less | Week 5 counters vs DRAM bytes |
| New: the cache term helps beyond MSAH | Memory-aware vs MSAH-cost tree in the week 5 matrix |

## References

Checked against the papers or their publisher pages on Oct 26, 2026.

1. Aho, Denning, Ullman. Principles of Optimal Page Replacement. JACM 18(1):80–93, 1971. doi:10.1145/321623.321632
2. Sleator, Tarjan. Amortized Efficiency of List Update and Paging Rules. CACM 28(2):202–208, 1985. Theorem 6 is the LRU vs MIN bound.
3. Belady. A Study of Replacement Algorithms for Virtual Storage Computers. IBM Systems Journal 5:78–101, 1966.
4. Everett. Generalized Lagrange Multiplier Method for Solving Problems of Optimum Allocation of Resources. Operations Research 11(3):399–417, 1963. doi:10.1287/opre.11.3.399
5. Che, Tung, Wang. Hierarchical Web Caching Systems: Modeling, Design and Experimental Results. IEEE JSAC 20(7):1305–1314, 2002.
6. Santaló. Integral Geometry and Geometric Probability. Cambridge University Press (2nd ed. 2004).
7. MacDonald, Booth. Heuristics for Ray Tracing Using Space Subdivision. The Visual Computer 6(3):153–166, 1990. doi:10.1007/BF01911006
8. Ylitie, Karras, Laine. Efficient Incoherent Ray Traversal on GPUs Through Compressed Wide BVHs. HPG 2017. doi:10.1145/3105762.3105773
9. Haydel, Kensler, Brunvand, Yuksel. Memory-Efficient Bounding Volume Hierarchies with Merged Nodes for Hardware Ray Tracing. Proc. ACM CGIT 9(4), Article 48, HPG 2026. doi:10.1145/3820018
10. Aila, Karras, Laine. On Quality Metrics of Bounding Volume Hierarchies. HPG 2013. doi:10.1145/2492045.2492056
11. Yoon, Manocha. Cache-Efficient Layouts of Bounding Volume Hierarchies. Computer Graphics Forum 25(3):507–516, 2006.
12. Vaidyanathan, Woop, Benthin. Wide BVH Traversal with a Short Stack. HPG 2019. doi:10.2312/hpg.20191190
13. Barbier, Paulin. Fused Collapsing for Wide BVH Construction. Computer Graphics Forum, 2025. doi:10.1111/cgf.70213
14. Chou, Nowicki, Aamodt. Treelet Prefetching for Ray Tracing. MICRO 2023, 742–755.
15. Chou, Aamodt. Treelet Accelerated Ray Tracing on GPUs. ASPLOS 2025, 1334–1347.
16. Aila, Karras. Architecture Considerations for Tracing Incoherent Rays. HPG 2010, 113–122.

### To check before citing

Suggested in the plan review and not yet checked against the papers. Diego verifies these in week 1 along with the related-work update.

- Wodniok, Schulz, Widmer, Goesele. Analysis of Cache Behavior and Performance of Different BVH Memory Layouts for Tracing Incoherent Rays. EGPGV 2013.
- Liktor, Vaidyanathan. Bandwidth-Efficient BVH Layout for Incremental Hardware Traversal. HPG 2016.
- Bittner, Havran. RDH: Ray Distribution Heuristics for Construction of Spatial Data Structures. SCCG 2009. The idea behind measured P.
- Fabianowski, Fowler, Dingliana. A Cost Metric for Scene-Interior Ray Origins. Eurographics 2009 short paper.
