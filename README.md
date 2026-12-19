# Cache-aware BVH

This project compares ways to build, store, and traverse four-wide bounding volume hierarchies (BVHs) for ray tracing. We test whether a cache-aware collapse, compact nodes, and shared triangle vertices can reduce DRAM reads and traversal time. The benchmarks use software CUDA traversal on an RTX 2070 Super and an RTX 5070.

[IEEE report](docs/report_ieee.pdf) · [Interactive showcase](https://cache-aware-bvh.vercel.app/) · [Experiment plan and proof outline](docs/PROJECT_PLAN.md)

CMPE214 project by Eugene Lacatis, Harsha Krishnaswamy, and Diego Mateos.

![Sponza heatmaps comparing stock MSAH4 with Compact + Sibling Prepared](docs/plots/plot7_memory_per_pixel.png)

Both layouts render the same Sponza view. Stock MSAH4 (left) requests an average of 2,983 bytes of BVH data per pixel. Compact + Sibling Prepared (right) requests 1,554. These counts measure traversal requests.

## Build and run

Use CMake 3.24 or later and a CUDA toolkit that supports your target GPU. The build defaults to Release and targets both GPUs. To build for one GPU, add `-DCMAKE_CUDA_ARCHITECTURES=75` (RTX 2070 Super) or `-DCMAKE_CUDA_ARCHITECTURES=120` (RTX 5070) to the configure command.

```sh
cmake -S . -B build
cmake --build build -j
./build/pathtracer out.ppm
```

Run `./scripts/run_tests.sh` for CTest and pytest. The Python tests use NumPy and the compiled binaries. Set `BUILD_DIR` when using a different build directory.

### Fetch the benchmark meshes

Install [Git LFS](https://git-lfs.com/) and run these commands from the repository root.

```sh
git lfs install --local
git lfs pull --include="meshes/*.obj"
sha256sum --check meshes/SHA256SUMS
```

The benchmarks use the geometry from `dragon.obj`, `sponza.obj`, and `bistro_exterior.obj`. The original asset licenses apply. The [PR #38 checkout](https://github.com/eugenelacatis/cache-aware-bvh/tree/cf10a53dff430cb7a3d807f19c9cf7f14e98031e/data/meshes) also has XZ archives for use without Git LFS.

### Build and trace a BVH

Build a binary SAH tree, collapse it to Mem4, and verify GPU traversal against CPU traversal on the same bounce rays.

```sh
./build/bvhbuild meshes/dragon.obj build/dragon_sah2.bvh --kind sah2
./build/bvhbuild build/dragon_sah2.bvh build/dragon_mem4.bvh --kind mem4 --tau 0.01
./build/raygen build/dragon_sah2.bvh build/dragon_bounce.rays 100000 1 --kind bounce
./build/bvhtrace build/dragon_mem4.bvh build/dragon_bounce.rays --stats --verify
```

## Reproducing the paper

Analysis uses Python 3.11 or later with NumPy and Matplotlib. To reuse published measurements, start with the archives listed below. Fresh measurements need the built binaries, benchmark meshes, and [GPU counter access](#profiling).

| Result | Analysis or check | Reference data |
| --- | --- | --- |
| Track 1 baseline and collapse figures | `python3 tools/plot_deck.py --track1` | [RTX 2070 Super](docs/data/rtx2070s_v2/), [matched RTX 5070](docs/data/rtx5070_v2/) |
| RTX 2070 Super Track 2 table | `python3 tools/track2_medians.py` | [Profiled run and four timing repeats](docs/data/rtx2070s_v2/) |
| Track 2 layout figures | `python3 tools/plot_deck.py --track2` | [Turing tables](docs/rtx2070s_wsl_findings.md), [RTX 5070](docs/data/rtx5070/), [Bistro](docs/data/rtx5070-bistro/) |
| Turing ablation figure | `python3 tools/plot_deck.py --ieee-ablation` | [Ablation counters](docs/data/rtx2070s_wsl/turing_ablation.csv) |
| RTX 5070 size sweep | `./scripts/run_5070_study.sh`, then `python3 tools/analyze_5070_study.py` | [Archived passes](docs/data/rtx5070-study/), [size sweep report](docs/plots/study_5070.md) |
| Pixel comparison | `./scripts/render_visual_comparison.sh build` | [Rendered comparisons](web/public/comparisons/) |
| CPU/GPU triangle-ID check | `python3 scripts/study_compression.py --build build --repeats 1 --output results/ieee-id-check` | [Per-scene comparisons](docs/data/compression16/) |
| Cache model check | `./build/tracedump <tree>.bvh <rays>.rays out.trace closest`, then `python3 tools/lru_sim.py <tree>.bvh out.trace` | [Model checks](docs/data/model_checks/) |

For the Track 1 baseline table, select MSAH4 closest-hit bounce rows from both archives. The matched runs used revision `fa24b76` before the fix for rays parallel to a box face. To rerun that exact revision, build it in a separate checkout and stage Bistro Exterior as `meshes/bistro.obj`.

For fresh Track 1 measurements, run `./scripts/run_benchmarks.sh trees1`. For Track 2, run `./scripts/run_2070s_method.sh turing1` or `./scripts/run_5070_method.sh blackwell1`. These tags create separate directories under `results/`. The Track 2 plot command uses the RTX 5070 archive plus Bistro by default. To plot a fresh RTX 5070 run, use the runner's default tag `rtx5070` so both method CSVs are written where the plot command looks for them.

- **Track 1 settings.** Seeds 1, 2, and 3 generate isotropic, camera, and bounce rays. Surface-area caps are 0.1, 0.03, 0.01, 0.003, 0.001, and 0.0003. Sampled Mem4 uses caps of 0.01, 0.003, and 0.001 and 32,768 bounce rays from seed 99.
- **Track 2 settings.** Timing uses seed 104789, and verification uses 32,768 rays from seed 104790. The CPU distance tolerance is `1e-4 × max(1, CPU distance)`. The compact tree uses a box-test cost of 0.25 and a leaf cap of eight triangles.
- **Validation.** Run the triangle-ID check with an RTX 5070 Release build. Compare the `ties`, `near_ties`, and `mismatches` columns for 172,800 camera rays and 32,768 bounce rays per scene. For the cache check, use a Track 1 tree and its bounce rays. The simulator defaults to 4 and 48 MiB.

## Explore a BVH in 3D

On Linux, CMake builds `bvhview` when X11 and OpenGL development libraries are available (`libx11-dev` and `libgl-dev` on Ubuntu). Run it from an X11 or XWayland session with the Dragon trees and rays built above.

```sh
cmake -S . -B build
cmake --build build --target bvhview -j
./build/bvhview build/dragon_sah2.bvh build/dragon_mem4.bvh --rays build/dragon_bounce.rays
```

Drag to orbit, Shift+drag or middle-drag to pan, scroll to zoom, and press **F** to frame the scene. Use **−** and **+** to choose the box depth and **X-ray overlay** to see through the mesh. Right-click to cast a ray or select a saved ray in the sidebar. **Prev**, **Next**, and **Play** step through closest-hit traversal. Multiple trees share the camera and ray, and each pane reports its own visits and triangle tests.

## Render and compare BVHs

`bvhrender` renders a saved BVH2 or BVH4 to a PPM on the CPU. Use the same camera and scale when comparing heatmaps.

```sh
./build/bvhbuild build/dragon_sah2.bvh build/dragon_sah4.bvh --kind sah4
./build/bvhrender build/dragon_mem4.bvh build/dragon.ppm
./build/bvhrender build/dragon_sah4.bvh build/dragon_sah4_sectors.ppm --mode sectors --scale-max 160
./build/bvhrender build/dragon_mem4.bvh build/dragon_mem4_sectors.ppm --mode sectors --scale-max 160
```

| Mode | Pixel value | Default scale maximum |
| --- | --- | --- |
| `shaded` | Closest hit shaded by surface normal | — |
| `nodes` | Internal nodes visited | 64 |
| `sectors` | 32-byte BVH and triangle sectors requested | 256 |
| `cache-misses` | Requested sectors missing from the simulated LRU cache | 128 |

Use `--width` and `--height` for the image size, `--orbit AZIMUTH ELEVATION` for the exterior camera in degrees, or `--interior` for scenes such as Sponza. The LRU simulation starts empty, retains sectors between pixels in raster order, and defaults to `--cache-kib 256`.

### Verify stock and compact renders

Stock MSAH4 and Compact + Sibling Prepared produced identical RGB values across 6,220,800 pixels in the [Dragon, Sponza, and Bistro comparison](docs/plots/plot5_visual_quality_comparison.png). Prepared reduced BVH storage by 42.8–46.3% across those scenes.

```sh
./scripts/render_visual_comparison.sh build
```

The script uses the benchmark meshes, NumPy, and Matplotlib, then writes the report figures and [web assets](web/public/comparisons/). Working files go under `build/render_compare/`. Use `MESH_DIR` to point to another mesh directory. With `bvhtrace` built, set `GPU_CHECK=1` to also compare GPU Stock, Sibling Prepared, and Sibling Direct against the CPU Stock render.

## Profiling

`./scripts/run_benchmarks.sh` sweeps SAH2, SAH4, MSAH4, and Mem4 across scenes and ray types. Use `RUN_NCU=0` for timing only. If the driver restricts GPU counters, use authorized counter access. The Track 2 and size-sweep runners support `NCU_SUDO=1` for the profiling launches.

To profile one tree, retain the cache across launches and skip the warmup. The example uses the Turing DRAM counter. On Blackwell, use `dram__bytes_op_read.sum`. The benchmark runners select the counter through [`scripts/ncu_metrics.py`](scripts/ncu_metrics.py).

```sh
ncu --cache-control none --clock-control base -k regex:bvhTraceKernel \
  --launch-skip 1 --launch-count 1 --metrics dram__bytes_read.sum -o report \
  ./build/bvhtrace build/dragon_mem4.bvh build/dragon_bounce.rays --warmup 1 --iters 1
```

| GPU | Architecture | L2 | Benchmark environment |
| --- | --- | ---: | --- |
| RTX 2070 Super | Turing (`sm_75`) | 4 MiB | Ubuntu 24.04.3 under WSL2, driver 610.88, CUDA 13.3 |
| RTX 5070 | Blackwell (`sm_120`) | 48 MiB | Native Ubuntu 26.04.1, driver 620.73.04, CUDA 13.4 |

The RTX 5070 setup used NVIDIA's open kernel modules. The measurements include differences in the operating system and driver as well as the GPU.

### Additional studies

- [Compression and traversal](docs/plots/compression_study.md). Run `python3 scripts/analyze_compression.py` to regenerate the charts and paired results.
- [Track 2 layout analysis](docs/plots/track2_analysis.md). On Dragon and Sponza, Direct reduced DRAM reads versus Prepared on both GPUs. It ran faster on the RTX 5070 and slower on the RTX 2070 Super.
- [Matched-pressure comparison](docs/plots/plot6_matched_pressure_2070s_vs_5070.md). Run `./scripts/run_5070_method.sh` and `python3 tools/plot_deck.py --matched-pressure`. For a timing preview, set `RUN_NCU=0` on the runner and add `--timing-only` to the plot command.
- [Size sweep](docs/plots/study_5070.md) and [timing-only sweep](docs/plots/study_5070_timing.md). For timing only, run `RUN_NCU=0 ./scripts/run_5070_study.sh`, then `python3 tools/analyze_5070_study.py --timing-only`. Add `--original-counters` to the analysis to overlay the six matching profiles from `results/rtx5070/`.
- [Sibling packing](docs/plots/sibling_packing_5070.md). Run `./scripts/run_5070_study.sh --siblings` and `python3 tools/analyze_sibling_packing.py` to include three timing passes on Dragon 2×2×2 and Sponza 4×4×2.

### RTX 5070 benchmark refresh

The [published refresh](docs/plots/refresh5070/README.md) uses the [PR #38 Track 1 profiles](docs/data/rtx5070_pr38/) and the [timing archive](results/rtx5070-refresh/). Regenerate its report with `python3 scripts/report_5070_refresh.py`.

For a fresh core sweep, use a unique tag and an RTX 5070 Release build.

```sh
cmake -S . -B build-rtx5070 -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-rtx5070 -j
BUILD_DIR=build-rtx5070 ./scripts/run_tests.sh
./scripts/run_5070_refresh.sh sweep1 core
```

The core sweep runs Track 1, the heavy layout comparison, the size sweep, sibling repeats, and the compression study. It defaults to CUDA event timing. Use `RUN_NCU=1` with a new tag for profiling. The `experiments` phase also needs jq, the local calibration archives named in [the runner](scripts/run_5070_refresh.sh), and the original leaf repartition toolchain.

```sh
./scripts/run_5070_refresh.sh sweep1 experiments
python3 scripts/report_5070_refresh.py --archive results/sweep1 --data results/sweep1/public --out results/sweep1/plots
```

For a complete profiled rerun with those inputs in place, use `./scripts/profile_5070.sh`. Follow it with `./scripts/benchmark_progress.py` in another terminal. To resume an interrupted Track 1 run after tree construction, keep the original build and inputs and run `./scripts/profile_5070.sh --resume RUN_TAG`. Append `--track1-only` to stop after Track 1. New runs write under `results/`; the published refresh uses portable CSVs and figures.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/bvh/`](src/bvh/) | SAH builder, four-wide collapse, formats, and shared traversal |
| [`src/tools/`](src/tools/) | Build, trace, render, and viewer command-line entry points |
| [`scripts/`](scripts/) and [`tools/`](tools/) | Experiment runners, analysis, and validation |
| [`tests/`](tests/) | C++ and Python test suites |
| [`docs/FORMATS.md`](docs/FORMATS.md) | Binary tree, ray, and trace formats |
| [`docs/data/`](docs/data/) and [`docs/plots/`](docs/plots/) | Archived measurements and analysis |
| [`web/`](web/) | Web showcase and assets |

Use `python3 tools/summarize_benchmarks.py --results-dir results/rtx5070 --scene sponza_large --ray-kind bounce` to compare saved benchmark rows in the terminal.
