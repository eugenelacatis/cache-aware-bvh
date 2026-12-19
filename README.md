# Cache-aware BVH

We test ways to make ray tracing faster and read less data from GPU memory. We compare how we build and store four-wide bounding volume hierarchies (BVHs), including compact nodes and shared triangle vertices. The benchmarks run in CUDA on an RTX 2070 Super and an RTX 5070.

[IEEE report](docs/report_ieee.pdf)

[Interactive showcase](https://cache-aware-bvh.vercel.app/)

CMPE214 project by Eugene Lacatis, Harsha Krishnaswamy, and Diego Mateos.

![Sponza heatmaps comparing stock MSAH4 with Compact + Sibling Prepared](docs/plots/plot7_memory_per_pixel.png)

Both layouts render the same Sponza view. Stock MSAH4 (left) requests 2,983 bytes of BVH data per pixel on average. Compact + Sibling Prepared (right) requests 1,554 bytes.

## Build and run

Use CMake 3.24 or later and a CUDA toolkit that supports your target GPU. The build defaults to Release and targets both GPUs. To build for one GPU, add `-DCMAKE_CUDA_ARCHITECTURES=75` (RTX 2070 Super) or `-DCMAKE_CUDA_ARCHITECTURES=120` (RTX 5070) to the `cmake -S . -B build` command.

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

The benchmarks use the geometry from `dragon.obj`, `sponza.obj`, and `bistro_exterior.obj`. The original asset licenses apply.

### Build and trace a BVH

Build a binary SAH tree and convert it to a four-wide Mem4 tree. Trace the same bounce rays on the CPU and GPU to check that their hits agree.

```sh
./build/bvhbuild meshes/dragon.obj build/dragon_sah2.bvh --kind sah2
./build/bvhbuild build/dragon_sah2.bvh build/dragon_mem4.bvh --kind mem4 --tau 0.01
./build/raygen build/dragon_sah2.bvh build/dragon_bounce.rays 100000 1 --kind bounce
./build/bvhtrace build/dragon_mem4.bvh build/dragon_bounce.rays --stats --verify
```

## Reproducing the paper

Use Python 3.11 or later with NumPy and Matplotlib. The table links to the data used in the paper. To collect new data, build the tools and fetch the meshes first. Profiling also needs [GPU counter access](#profiling).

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

For the Track 1 baseline table, use the MSAH4 closest-hit bounce rows from both archives. Both GPUs ran the same traversal code. The current code includes a fix for rays parallel to a box face, so new runs can differ from the archived results.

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

Drag to orbit, Shift+drag or middle-drag to pan, and scroll to zoom. Press **F** to frame the scene. Use **−** and **+** to change box depth and **X-ray overlay** to see through the mesh.

Right-click to cast a ray or pick a saved ray in the sidebar. Use **Prev**, **Next**, and **Play** to follow it through the tree. The panes share the camera and ray. Each pane shows its own visits and triangle tests.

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

Use `--width` and `--height` for the image size, `--orbit AZIMUTH ELEVATION` for the exterior camera in degrees, or `--interior` for scenes such as Sponza. The LRU cache simulation starts empty and keeps cached sectors as it renders pixels row by row. The default cache size is `--cache-kib 256`.

### Verify stock and compact renders

All 6,220,800 pixels matched between Stock MSAH4 and Compact + Sibling Prepared in the [Dragon, Sponza, and Bistro comparison](docs/plots/plot5_visual_quality_comparison.png). Prepared used 42.8–46.3% less BVH storage.

```sh
./scripts/render_visual_comparison.sh build
```

The script uses the benchmark meshes, NumPy, and Matplotlib, then writes the report figures and [web assets](web/public/comparisons/). Working files go under `build/render_compare/`. Use `MESH_DIR` to point to another mesh directory. With `bvhtrace` built, set `GPU_CHECK=1` to also compare GPU Stock, Sibling Prepared, and Sibling Direct against the CPU Stock render.

## Profiling

`./scripts/run_benchmarks.sh` sweeps SAH2, SAH4, MSAH4, and Mem4 across scenes and ray types. Use `RUN_NCU=0` for timing only. If the driver restricts GPU counters, use authorized counter access. The Track 2 and size-sweep runners support `NCU_SUDO=1` for the profiling launches.

The example profiles one tree. It keeps the cache warm and skips recording the warmup launch. The example uses the Turing DRAM counter. On Blackwell, use `dram__bytes_op_read.sum`. The benchmark runners select the counter through [`scripts/ncu_metrics.py`](scripts/ncu_metrics.py).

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
