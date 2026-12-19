# cache-aware-bvh

CMPE214 project by Eugene Lacatis, Harsha Krishnaswamy, and Diego Mateos. We test whether building a 4-wide BVH to minimize memory fetches, with a term for nodes that are likely already cached, reduces the data a GPU fetches per ray compared with the standard SAH collapse. Every tree runs through the same CUDA traversal kernel and is profiled with Nsight. We prove that our collapse is optimal inside a stated cache model, then measure how closely real GPUs follow that model.

The final paper is [`docs/report_ieee.pdf`](docs/report_ieee.pdf), and its proofs and cache-model tables are in [`docs/supplement_ieee.pdf`](docs/supplement_ieee.pdf).

The proposal is in `docs/`, and the roles, schedule, and proof outline are in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

![Sponza heatmaps of tree bytes requested per pixel: stock MSAH4 averages 2,983 bytes and Compact + Sibling Prepared averages 1,554](docs/plots/plot7_memory_per_pixel.png)

Tree bytes each pixel's ray requests in Sponza, with stock MSAH4 on the left and Compact + Sibling Prepared on the right. Both trees render the same pixels.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/bvh/](src/bvh/) | Binary SAH builder, 4-wide Ylitie collapse DPs (`sah4`, `msah4`, `mem4`), cost evaluator, file I/O, and short-stack CPU/GPU traversal |
| [src/cuda/](src/cuda/) | Host/device annotations and CUDA error checking |
| [src/mesh/](src/mesh/) | Loads OBJ meshes (with polygon fan triangulation), tiles geometry grids, and builds the synthetic T8 scene |
| [src/rays/](src/rays/) | Generates isotropic random lines, tiled camera rays, and diffuse bounce rays |
| [src/trace/](src/trace/) | Runs traversal on the CPU and records node accesses |
| [src/tools/](src/tools/) | Entry points for `pathtracer` (GPU sanity check), `bruteforce` (GPU reference tracer), `bvhtrace` (GPU traversal benchmark and counter runner), `bvhview` (desktop BVH viewer), `bvhrender` (scene previews and traversal heatmaps), `bvhbuild`, `objinfo`, `raygen`, and `tracedump` |
| [src/viewer/](src/viewer/) | Orbit camera, OpenGL viewport, and ray traversal inspection for `bvhview` |
| `scripts/run_benchmarks.sh` | Runs the full tree build, ray generation, `bvhtrace`, and Nsight Compute sweep into `results/<gpu>/` |
| `tools/cabvh.py` | Python reader that loads tree, ray, and trace files into numpy arrays and decodes leaf references and trace sectors back to node indices |
| `tools/summarize_benchmarks.py` | Compares BVH metrics in the terminal using one GPU's benchmark CSVs |
| `tests/test_bvh.cpp` | CPU tests for traversal, short stack, counters, trace dumps, file round trips, validation, ray generation, OBJ import, SAH building, 4-wide collapses, and T8 |
| `tests/test_cabvh.py` | Checks `cabvh.py` against files written by `bvh_tests` and `tracedump` |
| `CMakeLists.txt` | Builds `pathtracer`, `bruteforce`, and `bvhtrace` for sm_75 and sm_120 in Release with `-lineinfo`, plus `bvhbuild`, `objinfo`, `raygen`, `tracedump`, `bvhrender`, and `bvh_tests` |
| `docs/FORMATS.md` | Byte layouts of the tree, ray, and node-access trace files |
| `docs/PROJECT_PLAN.md` | Roles, schedule, cache model, theorems, and benchmark matrix |
| `docs/LEARNING.md` | Notes from the earlier path tracer idea, not part of the current plan |

## Build and run

Needs CMake 3.24 or newer and the CUDA toolkit listed below.

```sh
cmake -S . -B build
cmake --build build -j
./build/pathtracer out.ppm
```

Run `./scripts/run_tests.sh` to see the CTest and pytest results together in the terminal. The Python reader tests need NumPy and the binaries from the CMake build. Set `BUILD_DIR` to use a different build directory.

The raw benchmark meshes `dragon.obj`, `sponza.obj` and `bistro_exterior.obj` are tracked in `meshes/` with [Git LFS](https://git-lfs.com/). Install Git LFS, then run these commands from the repository root to fetch and verify all three inputs.

```sh
git lfs install --local
git lfs pull --include="meshes/*.obj"
sha256sum --check meshes/SHA256SUMS
```

The benchmarks use geometry only. The original asset licenses apply. The [original inputs from PR #38](https://github.com/eugenelacatis/cache-aware-bvh/tree/cf10a53dff430cb7a3d807f19c9cf7f14e98031e/data/meshes) are also available as XZ archives for use without Git LFS.

Build a 2-wide SAH tree from the OBJ, generate rays, and compare CPU traversal with brute force on the GPU:

```sh
./build/bvhbuild meshes/dragon.obj build/dragon_sah2.bvh --kind sah2
./build/bvhbuild build/dragon_sah2.bvh build/dragon_mem4.bvh --kind mem4 --tau 0.01
./build/raygen build/dragon_sah2.bvh build/dragon_bounce.rays 100000 1 --kind bounce
./build/bvhtrace build/dragon_mem4.bvh build/dragon_bounce.rays --stats --verify
```

The build defaults to Release, because only Release numbers count as benchmarks. To build for one GPU only, pass `-DCMAKE_CUDA_ARCHITECTURES=75` (2070 Super) or `-DCMAKE_CUDA_ARCHITECTURES=120` (5070) to the first command.

## Reproducing the paper

Start with the mesh and build steps above. The table lists the command behind each result in the [paper](docs/report_ieee.pdf) and the archive under `docs/data/` to check it against. The plot commands read the archives, so they run without a GPU. The runners need Nsight Compute counter access, and each new run needs its own output tag. The analysis scripts use Python 3.11 or later with NumPy and Matplotlib. The [profiling section](#profiling) lists the Nsight Compute settings.

| Paper result | Command | Archived data |
| --- | --- | --- |
| Track 1 baseline table and tree-construction savings | `./scripts/run_benchmarks.sh trees1`, then `python3 tools/plot_deck.py --track1` | [`rtx2070s_v2/`](docs/data/rtx2070s_v2/), [`rtx5070_v2/`](docs/data/rtx5070_v2/) |
| Track 2 layout tables and figures | `./scripts/run_2070s_method.sh turing1` or `./scripts/run_5070_method.sh blackwell1`, then `python3 tools/plot_deck.py --track2` | [`rtx2070s_v2/`](docs/data/rtx2070s_v2/) with its `rep2/` to `rep5/` repeats, [`rtx5070/`](docs/data/rtx5070/), [`rtx5070-bistro/`](docs/data/rtx5070-bistro/) |
| Turing ablation figure | `python3 tools/plot_deck.py --ieee-ablation` | [`turing_ablation.csv`](docs/data/rtx2070s_wsl/turing_ablation.csv) |
| RTX 5070 size sweep | `./scripts/run_5070_study.sh`, then `python3 tools/analyze_5070_study.py` | [`rtx5070-study/`](docs/data/rtx5070-study/) |
| Rendered image comparison | `./scripts/render_visual_comparison.sh build` | |
| CPU/GPU triangle-ID check | `python3 scripts/study_compression.py --build build --repeats 1 --output results/ieee-id-check` | [`compression16/`](docs/data/compression16/) |
| Cache model check | `./build/tracedump <tree>.bvh <rays>.rays out.trace closest`, then `python3 tools/lru_sim.py <tree>.bvh out.trace` | [`model_checks/`](docs/data/model_checks/) |

For the Track 1 baseline table, select bounce rays, closest hits and MSAH4 in the timing and counter files. Both GPUs ran Track 1 at revision `fa24b76`, before a later fix for rays parallel to a box face. To match that table exactly, build `fa24b76` in a separate checkout with the same meshes. Its runner expects Bistro Exterior at `meshes/bistro.obj`.

Run the triangle-ID check with an RTX 5070 Release build (architecture 120). It traces 172,800 camera rays and 32,768 bounce rays per scene with `--verify-ids`. Compare the `ties`, `near_ties` and `mismatches` columns in each scene's `timings.csv` with the archive. For the cache model, use a Track 1 tree and its bounce rays. `lru_sim.py` defaults to the 4 and 48 MiB capacities of the two GPUs.

Track 1 uses seeds 1, 2 and 3 for random, camera and bounce rays, with surface-area caps of 0.1, 0.03, 0.01, 0.003, 0.001 and 0.0003. The sampled Mem4 variants use caps of 0.01, 0.003 and 0.001 with 32,768 bounce rays from seed 99. Track 2 uses seed 104789 for timing and seed 104790 for 32,768 verification rays. Its CPU check accepts a distance error of up to 1e-4 times the larger of one and the CPU distance. The Track 2 runner tunes the compact tree with a box-test cost of 0.25 and at most eight triangles per leaf.

## Explore a BVH in 3D

`bvhview` opens a Linux desktop window and displays the geometry and bounding boxes in a saved BVH2 or BVH4. CMake adds the target when the X11 and OpenGL development libraries are available (`libx11-dev` and `libgl-dev` on Ubuntu). Launch it from an X11 or XWayland desktop session.

```sh
cmake -S . -B build
cmake --build build --target bvhview -j
./build/bvhview build/dragon_mem4.bvh
```

- Drag to orbit, Shift+drag or middle-drag to pan, scroll to zoom, and press **F** to frame the scene.
- Use the **−** and **+** buttons to show boxes at a particular depth. Depth 0 is the root. **X-ray overlay** lets you see boxes and rays through the mesh.
- Right-click a point in the viewport to cast a ray, then orbit to see the ray from the side. **Prev**, **Next**, and **Play** follow the actual closest-hit visit order. The active box is amber. Green child boxes passed the bounds test at that step, and gray ones failed it.

Pass `--rays build/dragon_bounce.rays` after the tree path to inspect the saved benchmark rays. The sidebar lets you move between those rays and step through each one's visits.

### Compare one ray across trees

Pass multiple paths to open them in one window. Each pane shows its builder, cost model, filename, and tree width. The panes share a camera, a world-space ray, and the playback controls.

```sh
./build/bvhview build/dragon_sah2.bvh build/dragon_mem4.bvh --rays build/dragon_bounce.rays
```

Right-click any pane to cast the ray into every tree, or select a saved ray from the sidebar. Each pane reports its own hit, node and leaf visits, and triangle tests. Playback advances one visit per tree and holds the last visit in panes that finish early. Use trees built from the same mesh to compare the traversal of identical geometry.

## Render and compare BVHs

`bvhrender` uses the shared closest-hit traversal to render a saved BVH2 or BVH4 to a PPM image on the CPU. Use the Dragon trees built above to compare SAH4 and Mem4 from the same camera on the same color scale.

```sh
./build/bvhbuild build/dragon_sah2.bvh build/dragon_sah4.bvh --kind sah4
./build/bvhrender build/dragon_mem4.bvh build/dragon.ppm
./build/bvhrender build/dragon_sah4.bvh build/dragon_sah4_sectors.ppm --mode sectors --scale-max 160
./build/bvhrender build/dragon_mem4.bvh build/dragon_mem4_sectors.ppm --mode sectors --scale-max 160
```

| `--mode` | What each pixel shows | Default scale maximum |
| --- | --- | --- |
| `shaded` (default) | Nearest triangle with surface-normal shading | — |
| `nodes` | Internal nodes visited by the ray | 64 |
| `sectors` | 32-byte sectors requested from nodes and triangle blocks | 256 |
| `cache-misses` | Requested sectors absent from the simulated LRU cache | 128 |

The heatmaps run from dark navy at zero to pale yellow at `--scale-max`. Higher values share the top color. The terminal summary reports the actual mean and maximum across all pixels. The cache mode models the serialized tree layout in a fully associative cache that starts empty and retains resident sectors as pixels are traced from left to right, top to bottom. It defaults to `--cache-kib 256`. Use Nsight for GPU cache and DRAM measurements.

The camera fits the scene bounds at the requested `--width` and `--height`. Set `--orbit AZIMUTH ELEVATION` in degrees to change the exterior view, with zero azimuth looking from +Z. Use `--interior` for scenes such as Sponza.

### Verify stock and compact renders

The [three-scene comparison](docs/plots/plot5_visual_quality_comparison.png) shows zero RGB mismatches across 6,220,800 pixels. Each 1920 × 1080 pair had zero maximum channel error, zero mean absolute error and infinite PSNR. The [web manifest](web/public/comparisons/manifest.json) records infinite PSNR as JSON `null`.

![Stock and compact renders of Dragon, Sponza and Bistro with black 10x difference images](docs/plots/plot5_visual_quality_comparison.png)

| Scene and camera | Rays hitting geometry per view | Stock MiB | Prepared MiB | BVH size reduction |
|---|---:|---:|---:|---:|
| Stanford Dragon, default orbit | 322,801 | 58.34 | 31.33 | 46.3% |
| Crytek Sponza, interior | 2,029,025 | 16.99 | 9.72 | 42.8% |
| Lumberyard Bistro Exterior, 270° azimuth and 32° elevation | 360,134 | 181.37 | 102.10 | 43.7% |

Each pair uses the same MSAH4 tree, camera rays and closest-hit shading on the CPU. The `prepared` layout uses conservative compact nodes and the benchmark's prepared sibling decoder. It requires a shared sibling dictionary. The storage comparison counts the stock tree file and the compact node and packed leaf buffers. DRAM traffic and traversal time require separate profiling. Exact pixel equality applies to these views and does not establish hit identity for every possible ray.

After the build above, install NumPy and Matplotlib and place `dragon.obj`, `sponza.obj` and `bistro_exterior.obj` in `meshes/`. The script also accepts `bistro.obj` if the exterior filename is absent. Run the following command from the repository root.

```sh
./scripts/render_visual_comparison.sh build
```

The script rebuilds the trees, renders both layouts and checks for matching nonzero geometry hit counts and exact RGB equality before writing the report figures and [web assets](web/public/comparisons/). It also renders `--mode sectors` heatmaps of both layouts for the website's Memory view and [`plot7_memory_per_pixel.png`](docs/plots/plot7_memory_per_pixel.png). Black pixels in the 10× difference images mean all channels matched. Intermediate trees, PPMs and JSON statistics stay in `build/render_compare/`. Set `MESH_DIR` for another input directory or pass a different build directory as the first argument.

For the CUDA check, build `bvhtrace` as well and run `GPU_CHECK=1 ./scripts/render_visual_comparison.sh build`. This exports the same pixel-center rays, runs Stock, Sibling Prepared and Sibling Direct on the GPU and shades the returned triangle IDs on the CPU. The script stops if any resulting PPM differs from CPU Stock. All nine images matched on the RTX 5070.

### Compression and traversal study

The [matched experiment](docs/plots/compression_study.md) compares SAH4, MSAH4 and Mem4 on the same input geometry and rays. On the RTX 5070, Sibling Direct saved 42.8–46.3% of MSAH4 storage and 14.4–15.9% of kernel time versus stock. A tighter register cap slowed all nine paired trials. Matched Nsight captures showed 19.2–61.2% fewer DRAM bytes per ray for Direct versus stock. The earlier RTX 2070 Super measurements favored conventional child ordering.

Run `python3 scripts/analyze_compression.py` to regenerate the [layout chart](docs/plots/compression_tradeoffs.png), [collapse chart](docs/plots/compression_collapse.png) and [paired results](docs/plots/compression_summary.csv) from archived data.

## RTX 5070 benchmark refresh

For comparisons with the RTX 2070 Super on the same code revision (`fa24b76`), use the [matched Track 1 profiles](docs/data/rtx5070_v2/) and [Bistro Track 2 measurements](docs/data/rtx5070-bistro/).

The [published RTX 5070 refresh](docs/plots/refresh5070/README.md) uses the [original Track 1 profiles from PR #38](docs/data/rtx5070_pr38/) for all 384 timings and Nsight captures, including 48 Bistro cases. The [earlier timing archive](results/rtx5070-refresh/) supplies the remaining suites. Run `python3 scripts/report_5070_refresh.py` and `python3 tools/plot_deck.py --track1` with NumPy and Matplotlib to reproduce the [DRAM heatmap](docs/plots/refresh5070/track1_dram.png) and [cross-GPU figure](docs/plots/plot1_l2_regime_2070s_vs_5070.png) without GPU access. The `results/` directory is tracked. Use a separate run tag and stage the portable outputs explicitly.

For a new run, use a unique tag such as `sweep1`. These commands assume a Release build in `build-rtx5070` with CUDA architecture 120. The default runner uses CUDA events and omits Nsight. Set `RUN_NCU=1` on a counter-enabled machine to collect the separate profiles with a new tag.

```sh
sha256sum --check meshes/SHA256SUMS
cmake --build build-rtx5070 -j 6
BUILD_DIR=build-rtx5070 ./scripts/run_tests.sh
./scripts/run_5070_refresh.sh sweep1 core
```

The core run covers Track 1, the heavy method comparison, the size sweep, sibling repeats and the compression study. The experiments phase adds the full-resolution image checks, matched BVH4, CUDA leaf repartitioning and all four triangle-grouping experiments. The latter experiments require local calibration artifacts. The grouping runner verifies the archived ray and tree hashes in `rtx5070-bvh4-grouped-tau-confirm-105269` and `rtx5070-bvh4-treelet-regroup-calibration`. Repartitioning also requires `rtx5070-bvh4-leaf-sector-4096`, its original toolchain under `build/bvh4-spill-refine`, and jq. The runners look for those archive directories under `results/` first and then `build-rtx5070/calibration/`. Keep their original work trees available. The core suites use the raw files in `meshes/` and require no calibration archives.

```sh
./scripts/run_5070_refresh.sh sweep1 experiments
python3 scripts/report_5070_refresh.py --archive results/sweep1 --data results/sweep1/public --out results/sweep1/plots
```

For the complete profiled rerun on this workstation, run `./scripts/profile_5070.sh` in a terminal. It checks the required inputs and counter access, builds the binaries, runs both test suites and collects fresh timings and Nsight captures in `results/rtx5070-profiled-<UTC timestamp>/`. When the driver restricts counters, the script requests sudo for Nsight and its profiling targets only. Keep the terminal open for authentication prompts. The three extra sibling passes intentionally measure time only.

The launcher prints live progress, including the current scene, workload and pass when available. Track 1 reports completed timings and Nsight captures separately. During long operations the launcher reports how long the displayed step has been unchanged. The full output still goes to the per-suite logs.

To follow a run from another terminal, run `./scripts/benchmark_progress.py` from the repository root. It follows the latest timestamped profile and switches logs automatically as suites start. Use `--once` for a snapshot or pass a run directory to select a specific sweep. Ctrl+C in the separate viewer leaves the benchmark running.

If a timestamped profile stops during Track 1 after tree construction, use `./scripts/profile_5070.sh --resume RUN_TAG` with the tag printed by the viewer. This backs up Track 1, checks the saved rows and input sizes, reuses completed timings and captures, then runs the remaining suites. Keep the original build and inputs in place. Resume requires a consistent checkpoint and does not cover later suites. Append `--track1-only` to the resume command to finish through Bistro and stop before Track 2. The CSVs stay under `results/RUN_TAG/track1/`.

The `status` file and per-suite logs record progress. On success, the `public/` folder contains portable measurements and `plots/README.md` links to Matplotlib figures. Review and stage those two folders and `comparison.png` separately from working files. Keep the new tag distinct from the existing timing-only data.

## Profiling

Run the full matrix (`sah2`, `sah4`, `msah4`, and `mem4` tau sweep across scenes and ray types) with `./scripts/run_benchmarks.sh`. To profile one tree directly with Nsight Compute and a warm L2 cache (skipping the warm-up launch):

```sh
ncu --cache-control none -k regex:bvhTraceKernel --launch-skip 1 --launch-count 1 --metrics dram__bytes_read.sum -o report ./build/bvhtrace build/dragon_mem4.bvh build/dragon_bounce.rays --warmup 1 --iters 1
```

Nsight Compute locks clocks to base by default (`--clock-control base`); keep that setting for every benchmark run. Reports (`*.ncu-rep`, `*.nsys-rep`) and output images (`*.ppm`) are git-ignored.

If Nsight Compute reports `ERR_NVGPUCTRPERM`, run the sweep with authorized GPU counter access. On a local Linux machine with administrator access, use `sudo env "PATH=$PATH" ./scripts/run_benchmarks.sh rtx5070-profiled`. For CUDA timing without Nsight, use `RUN_NCU=0 ./scripts/run_benchmarks.sh rtx5070-timing`. These tags write to separate results directories.

### Track 2 on Turing and Blackwell

The [Track 2 analysis](docs/plots/track2_analysis.md) compares [five RTX 5070 layouts](docs/plots/plot2_track2_dram_and_time_5070.png), [direct child ordering across GPUs](docs/plots/plot2_cross_gpu_comparison.png) and [DRAM savings versus time savings](docs/plots/plot2_memory_vs_runtime.png). On Dragon and Sponza, Direct read fewer bytes than Prepared on both GPUs. Kernel time fell on the RTX 5070 and rose on the RTX 2070 Super.

![RTX 2070 Super Track 2 DRAM bytes per ray and kernel time for each layout](docs/plots/plot2_track2_dram_and_time_2070s.png)

Run `python3 tools/plot_deck.py --track2` to rebuild all four files. The command reads the [published Turing tables](docs/rtx2070s_wsl_findings.md) and the method CSVs in `results/rtx5070/`. If neither local CSV exists, it uses the [archived RTX 5070 measurements](docs/data/rtx5070/) and adds the [separate Bistro run](docs/data/rtx5070-bistro/).

### RTX 5070 matched-pressure benchmark

The [comparison table](docs/plots/plot6_matched_pressure_2070s_vs_5070.md) and [figure](docs/plots/plot6_matched_pressure_2070s_vs_5070.png) use the original heavy run and the separate Bistro run. Stock Dragon 3×3×2 on the RTX 5070 read 1,206.0 bytes per ray, close to 1,266.0 for Dragon on the RTX 2070 Super. The scenes use different tile counts, so similar DRAM traffic alone cannot isolate the effect of GPU architecture.

![Matched-pressure DRAM bytes per ray on the RTX 2070 Super and RTX 5070](docs/plots/plot6_matched_pressure_2070s_vs_5070.png)

With Dragon and Sponza staged, run the heavy tier and generate the report table and figure from the repository root.

```sh
./scripts/run_5070_method.sh
python3 tools/plot_deck.py --matched-pressure
```

The RTX 5070 launcher prefers `build-rtx5070/` when it contains `bvhtrace`, falls back to `build/`, and accepts a `BUILD_DIR` override. On Linux systems that restrict GPU counters to administrators, run `NCU_SUDO=1 ./scripts/run_5070_method.sh`. Only Nsight Compute and its profiling targets run through `sudo`.

The heavy tier runs all five layouts on Dragon 2×2×2 and Sponza 4×4×2. Dragon 3×3×2 uses stock and compact grouped because sibling offsets address at most 256 MiB. The runner also covers the three smaller scenes and includes Bistro when `meshes/bistro_exterior.obj` or `meshes/bistro.obj` exists. Both tracks prefer the exterior filename. Each layout gets a separate 32,768-ray CPU check before the 1M-ray timing and profiling passes.

The runner writes `method_{timing,ncu}.csv` in `results/rtx5070/`. The plot command writes a Markdown table and PNG to `docs/plots/`. When the RTX 2070 Super method CSVs are absent, it uses the [published portable BVH4 measurements](docs/rtx2070s_wsl_findings.md#1m-ray-portable-bvh4-comparison). For a timing preview, set `RUN_NCU=0` and add `--timing-only` to the plot command.

### RTX 5070 size sweep and repeatability

The [full Nsight study](docs/plots/study_5070.md) compares Stock MSAH4 and Compact + Grouped on seven Dragon and five Sponza sizes. Compact + Grouped was faster at all 12 sizes, including Sponza below the 48 MiB L2 boundary. Across five passes with alternating layout order on each heavy scene, median paired savings ranged from 44.1% to 46.3% for DRAM reads and from 12.3% to 25.5% for kernel time. The [timing-only sweep](docs/plots/study_5070_timing.md) covers a separate set of runs.

```sh
./scripts/run_5070_study.sh
python3 tools/analyze_5070_study.py
```

The profiled run writes to `results/rtx5070-study/profiled/` and produces `docs/plots/study_5070.md` and its PNG. Use `NCU_SUDO=1` on the runner if the driver requires administrator access. For timing only, run `RUN_NCU=0 ./scripts/run_5070_study.sh` and `python3 tools/analyze_5070_study.py --timing-only`. The latter reads `results/rtx5070-study/timing/`. Add `--original-counters` to the analysis to include the six matching profiles from `results/rtx5070/` and leave the other counters blank.

The [sibling comparison](docs/plots/sibling_packing_5070.md) uses the five-layout profiles from the matched-pressure benchmark. To add three independent timing passes on Dragon 2×2×2 and Sponza 4×4×2, run both commands below. The first writes to `results/rtx5070-study/siblings/`. The second can also run with the original profiles alone.

```sh
./scripts/run_5070_study.sh --siblings
python3 tools/analyze_sibling_packing.py
```

## Compare benchmark results in the terminal

```sh
python3 tools/summarize_benchmarks.py --results-dir results/rtx5070 --scene sponza_large --ray-kind bounce
```

The benchmark runner prints the same summary automatically after a successful sweep. Compare DRAM traffic, throughput, tree size relative to L2, intersection counts, and cache counters using the saved CSVs. Optional metrics display as `--` when data is unavailable.

## Benchmark platform

The RTX 5070 numbers come from a native Ubuntu 26.04.1 LTS install. The RTX 2070 Super numbers come from Ubuntu 24.04.3 LTS under WSL2 on a Windows host (driver 610.88, CUDA 13.3). Differences between the two GPUs can therefore include OS and driver effects.

| Owner  | Hardware                     | Architecture               | Compute capability |
| ------ | ---------------------------- | -------------------------- | ------------------ |
| Eugene | RTX 2070 Super               | Turing (RT cores gen 1)    | sm_75              |
| Harsha | RTX 5070                     | Blackwell (RT cores gen 4) | sm_120             |

Traversal runs as CUDA code on the shader cores. The RT cores are not used; their generation is listed only to identify the architecture.

Requirements on both machines:
- CUDA Toolkit 13.3 (`cuda-toolkit-13-3`; under WSL2, install it from NVIDIA's `wsl-ubuntu` repo)
- NVIDIA driver 610.88 or newer; the RTX 5070 requires the open kernel modules (`-open` driver packages)
