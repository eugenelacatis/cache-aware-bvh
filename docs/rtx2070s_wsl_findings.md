# RTX 2070 Super (WSL2) BVH4 evaluation

## Environment

- GPU: NVIDIA GeForce RTX 2070 SUPER (`sm_75`), 4 MiB L2 cache, 64 B max L2 fetch granularity
- OS: WSL2 Ubuntu 24.04.3 LTS on Windows host driver 610.88
- Toolchain: CUDA 13.3.73 (`-DCMAKE_CUDA_ARCHITECTURES=75`), GCC 13.3.0, CMake 3.28.3
- Base commit: `16fce0db` (`origin/5-Project-Setup-RTX5070`)
- Runner: `scripts/run_2070s_method.sh rtx2070s_wsl` (1,000,000 bounce rays, closest-hit, 5 warmup / 20 timed iterations, Nsight Compute with `--clock-control base`)
- Scope note: `--persist-leaf-kib` and `--persist-node-kib` require `sm_80+` (`cudaAccessPolicyWindow`) and are excluded on Turing (`persistingL2CacheMaxSize == 0`).

## Verification

All 12 scene and arm combinations passed `--verify` on 32,768 rays with 0 mismatches against CPU reference traversal. Mesh triangle counts match the RTX 5070 runs in `results/rtx5070/tree_metrics.csv` (`dragon.obj`: 871,414 triangles; `sponza.obj`: 262,267 triangles).

## 1M-ray portable BVH4 comparison

| Scene | Arm | BVH (MiB) | DRAM (B/ray) | DRAM vs stock | Time (ms) | Time vs stock | L2 hit (%) | Long-scoreboard stall (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dragon` | `stock_msah4` | 58.3 | 1272.9 | +0.00% | 18.588 | +0.00% | 88.9 | 63.9 |
| `dragon` | `compact_grouped` | 41.8 | 751.6 | -40.95% | 15.724 | -15.41% | 91.0 | 46.0 |
| `dragon` | `harsha_sibling_direct` | 31.3 | 645.2 | -49.31% | 19.825 | +6.65% | 86.8 | 20.4 |
| `dragon` | `mem4_sibling_direct` | 31.3 | 640.5 | -49.68% | 19.913 | +7.13% | 87.0 | 20.3 |
| `sponza` | `stock_msah4` | 17.0 | 891.0 | +0.00% | 17.525 | +0.00% | 91.1 | 59.4 |
| `sponza` | `compact_grouped` | 12.4 | 553.1 | -37.93% | 16.966 | -3.19% | 92.4 | 45.1 |
| `sponza` | `harsha_sibling_direct` | 9.6 | 420.5 | -52.80% | 19.183 | +9.46% | 87.1 | 23.0 |
| `sponza` | `mem4_sibling_direct` | 9.6 | 419.4 | -52.93% | 20.367 | +16.22% | 87.3 | 22.9 |
| `sponza_2x2x1` | `stock_msah4` | 68.0 | 1234.3 | +0.00% | 19.214 | +0.00% | 89.2 | 62.9 |
| `sponza_2x2x1` | `compact_grouped` | 49.6 | 788.0 | -36.16% | 17.841 | -7.15% | 91.2 | 48.2 |
| `sponza_2x2x1` | `harsha_sibling_direct` | 38.6 | 657.0 | -46.78% | 22.330 | +16.22% | 85.5 | 24.0 |
| `sponza_2x2x1` | `mem4_sibling_direct` | 38.6 | 656.8 | -46.79% | 21.493 | +11.87% | 84.7 | 24.0 |

## Observations

1. `compact_grouped` (`--compact-nodes --grouped-dense-triangles --lazy-stack` with BFS reordering) is the fastest configuration on all three scenes on Turing. It reduces DRAM reads by 36.2% to 41.0% and kernel time by 3.2% to 15.4% relative to `stock_msah4`, while raising L2 sector hit rate to 91.0% to 92.4%.
2. Adding Harsha's sibling vertex-reuse and direct child order (`harsha_sibling_direct`) cuts DRAM reads by another 14.2% to 24.2% (46.8% to 52.9% total reduction vs `stock_msah4`), and drops long-scoreboard memory stalls from roughly 60% to 64% down to 20% to 24%. Even with half the DRAM traffic, kernel time increases by 6.7% to 16.2% over `stock_msah4` on `sm_75`, indicating that the extra decode and vertex-table indirection shifts the kernel from memory-bound to compute- or register-bound on Turing.
3. `mem4_sibling_direct` matches or slightly improves DRAM bytes per ray over `harsha_sibling_direct` (up to 0.7% lower on `dragon`) with identical hit counts and nearly identical BVH memory footprint.

## Turing flag ablation (`dragon` and `sponza`, 1M rays)

To isolate the slowdown in `harsha_sibling_direct`, each representation and traversal flag was enabled incrementally on `tuned_msah4_bfs.bvh` (`results/rtx2070s_wsl/turing_ablation.csv`):

| Scene | Arm | BVH (MiB) | DRAM (B/ray) | Time (ms) | L2 hit (%) | Long-scoreboard stall (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dragon` | `compact_grouped` | 41.8 | 752.0 | 15.302 +/- 0.815 | 89.8 | 46.0 |
| `dragon` | `vertex_reuse` | 32.6 | 674.1 | 16.073 +/- 1.479 | 91.4 | 44.6 |
| `dragon` | `sibling_basic` | 31.3 | 670.9 | 16.175 +/- 1.436 | 91.7 | 45.1 |
| `dragon` | `sibling_prepared` | 31.3 | 672.8 | 15.612 +/- 1.442 | 91.7 | 45.0 |
| `dragon` | `sibling_direct` | 31.3 | 654.4 | 19.352 +/- 1.425 | 83.5 | 20.4 |
| `sponza` | `compact_grouped` | 12.4 | 551.8 | 16.180 +/- 1.038 | 91.2 | 45.1 |
| `sponza` | `vertex_reuse` | 9.9 | 467.5 | 16.897 +/- 1.644 | 92.9 | 43.4 |
| `sponza` | `sibling_basic` | 9.6 | 467.9 | 16.466 +/- 1.175 | 93.2 | 43.7 |
| `sponza` | `sibling_prepared` | 9.6 | 466.8 | 16.249 +/- 1.378 | 93.2 | 43.6 |
| `sponza` | `sibling_direct` | 9.6 | 420.6 | 20.060 +/- 1.873 | 87.1 | 23.0 |

`--sibling-direct-child-order` accounts for the entire Turing regression (+24.0% slower on `dragon`, +23.5% slower on `sponza` relative to `sibling_prepared`), while dropping L2 hit rate by 6.1 to 8.2 percentage points and cutting long-scoreboard stalls in half. Without that single flag, `sibling_prepared` (`--compact-nodes --grouped-dense-triangles --lazy-stack --sibling-vertex-reuse --sibling-max-leaves 4 --sibling-fill-tails --sibling-prepared-decode`) cuts DRAM reads by 10.5% to 15.4% vs `compact_grouped` (~47% vs `stock_msah4`), reaches the highest L2 hit rate (91.7% to 93.2%), and matches `compact_grouped` on kernel time (within 0.4% to 2.0%, faster than `stock_msah4`).

## 7-scene baseline sweep: RTX 2070 Super (4 MiB L2) vs RTX 5070 (48 MiB L2)

`./scripts/run_benchmarks.sh rtx2070s_wsl` completed all 7 scenes and 336 workloads with 0 Nsight failures and 0 CPU/GPU mismatches (`bruteforce_vs_bvh.txt`: 34.486 ms brute force vs 0.071 ms BVH). The table below compares `msah4` on 1M bounce rays (closest-hit) against the RTX 5070 baseline in `results/rtx5070/`:

| Scene | BVH (MiB) | 2070S DRAM (B/ray) | 2070S L2 (%) | 2070S (ms) | 5070 DRAM (B/ray) | 5070 L2 (%) | 5070 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t8_small` | 0.4 | 84.6 | 96.2 | 4.70 | 34.8 | 97.2 | 1.28 |
| `t8_large` | 6.6 | 297.8 | 91.6 | 6.60 | 48.5 | 97.7 | 1.80 |
| `sponza` | 17.0 | 888.2 | 91.1 | 20.30 | 60.2 | 98.8 | 5.90 |
| `dragon` | 58.3 | 1270.7 | 88.3 | 19.89 | 272.8 | 94.4 | 6.21 |
| `sponza_2x2x1` | 68.0 | 1231.7 | 89.8 | 22.48 | 292.5 | 95.5 | 6.88 |
| `sponza_large` | 305.8 | 1578.1 | 88.7 | 23.44 | 645.3 | 91.2 | 7.81 |
| `dragon_2x2x2` | 466.6 | 2025.8 | 85.9 | 24.02 | 937.5 | 87.2 | 8.01 |

### Collapse-only (`sah4` -> `msah4` / `mem4`) vs representation gains on 2070S

| Scene | `sah4` DRAM (B/ray) | `msah4` vs `sah4` (DRAM / ms) | Best `mem4` tag | Best `mem4` vs `sah4` (DRAM / ms) |
| --- | ---: | ---: | --- | ---: |
| `t8_small` | 93.4 | -9.4% / -5.1% | `mem4_sa_0.0003` | -13.9% / -1.8% |
| `t8_large` | 307.5 | -3.2% / -2.3% | `mem4_sa_0.01` | -5.9% / -2.0% |
| `sponza` | 907.1 | -2.1% / -1.1% | `mem4_sa_0.1` | -2.5% / -1.3% |
| `dragon` | 1295.1 | -1.9% / -2.1% | `mem4_sa_0.03` | -1.7% / -0.9% |
| `sponza_2x2x1` | 1249.4 | -1.4% / -0.8% | `mem4_sa_0.03` | -0.8% / -6.5% |
| `sponza_large` | 1596.0 | -1.1% / -5.1% | `mem4_sa_0.003` | -0.4% / +4.6% |
| `dragon_2x2x2` | 2049.2 | -1.1% / +1.1% | `mem4_sa_0.03` | -1.1% / +2.8% |

1. L2 capacity drives the cross-GPU gap: `sponza` (17.0 MiB) fits in the RTX 5070's 48 MiB L2 (98.8% hit, 60.2 B/ray) but spills the RTX 2070 Super's 4 MiB L2 (91.1% hit, 888.2 B/ray, 14.8x more DRAM traffic per ray).
2. Tree collapse alone (`msah4` and `mem4` on stock 128 B nodes) yields modest DRAM savings on scenes that overflow the 4 MiB L2 (-0.4% to -2.5% vs `sah4`), and larger relative gains only on small scenes (`t8_small` -13.9%, `t8_large` -5.9%).
3. Compact node and triangle representation (`compact_grouped` and `sibling_prepared`) accounts for nearly all of the large-scene win on Turing: 36% to 48% less DRAM traffic and 3% to 16% faster kernel time vs `stock_msah4`.

## Presentation charts

Generated by `python3 tools/plot_deck.py` into `docs/plots/`:

1. `docs/plots/plot1_l2_regime_2070s_vs_5070.png`: Cross-GPU L2 regime across all 7 scenes (`msah4`, 1M bounce rays). `sponza` (17 MiB) fits in the RTX 5070's 48 MiB L2 (98.8% hit, 60 B/ray) and spills the RTX 2070 Super's 4 MiB L2 (91.1% hit, 888 B/ray, 14.8x more DRAM/ray).
2. `docs/plots/plot2_track2_dram_and_time_2070s.png`: Track 2 representation and traversal arms on RTX 2070 Super (`dragon`, `sponza`, `sponza_2x2x1`). `compact_grouped` cuts DRAM 36% to 41% and speeds up runtime 3% to 15%, while `harsha_sibling_direct` cuts DRAM ~50% but slows Turing by 7% to 16%.
3. `docs/plots/plot3_turing_ablation.png`: Incremental flag ablation on `dragon` and `sponza`. Dropping `--sibling-direct-child-order` removes the entire +24% Turing regression, leaving `sibling_prepared` at ~47% less DRAM than `stock_msah4`, 91.7% to 93.2% L2 hit rate, and matching `compact_grouped` speed.
4. `docs/plots/plot4_collapse_vs_representation.png`: Summary comparison on `dragon` and `sponza`. Tree collapse alone (`msah4` / `mem4`) cuts DRAM 1.7% to 2.5% on large scenes, whereas compact nodes and shared-vertex layout (`sibling_prepared`) cut DRAM 47% and runtime 7% to 16%.



