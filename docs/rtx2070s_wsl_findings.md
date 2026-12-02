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

