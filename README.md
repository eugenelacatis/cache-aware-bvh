# cache-aware-bvh

CMPE214 project by Eugene Lacatis, Harsha Krishnaswamy, and Diego Mateos. We test whether building a 4-wide BVH to minimize memory fetches, with a term for nodes that are likely already cached, reduces the data a GPU fetches per ray compared with the standard SAH collapse. Every tree runs through the same CUDA traversal kernel and is profiled with Nsight. We prove that our collapse is optimal inside a stated cache model, then measure how closely real GPUs follow that model.

The proposal is in `docs/`, and the roles, schedule, and proof outline are in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [src/bvh/](src/bvh/) | Binary SAH builder, 4-wide Ylitie collapse DPs (`sah4`, `msah4`, `mem4`), cost evaluator, file I/O, and short-stack CPU/GPU traversal |
| [src/cuda/](src/cuda/) | Host/device annotations and CUDA error checking |
| [src/mesh/](src/mesh/) | Loads OBJ meshes (with polygon fan triangulation), tiles geometry grids, and builds the synthetic T8 scene |
| [src/rays/](src/rays/) | Generates isotropic random lines, tiled camera rays, and diffuse bounce rays |
| [src/trace/](src/trace/) | Runs traversal on the CPU and records node accesses |
| [src/tools/](src/tools/) | Entry points for `pathtracer` (GPU sanity check), `bruteforce` (GPU reference tracer), `bvhtrace` (GPU traversal benchmark and counter runner), `bvhbuild`, `objinfo`, `raygen`, and `tracedump` |
| `scripts/run_benchmarks.sh` | Runs the full tree build, ray generation, `bvhtrace`, and Nsight Compute sweep into `results/<gpu>/` |
| `tools/cabvh.py` | Python reader that loads tree, ray, and trace files into numpy arrays and decodes leaf references and trace sectors back to node indices |
| `tools/summarize_benchmarks.py` | Compares BVH metrics in the terminal using one GPU's benchmark CSVs |
| `tests/test_bvh.cpp` | CPU tests for traversal, short stack, counters, trace dumps, file round trips, validation, ray generation, OBJ import, SAH building, 4-wide collapses, and T8 |
| `tests/test_cabvh.py` | Checks `cabvh.py` against files written by `bvh_tests` and `tracedump` |
| `CMakeLists.txt` | Builds `pathtracer`, `bruteforce`, and `bvhtrace` for sm_75 and sm_120 in Release with `-lineinfo`, plus `bvhbuild`, `objinfo`, `raygen`, `tracedump`, and `bvh_tests` |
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

Keep local mesh inputs in the Git-ignored `meshes/` directory. For the Stanford Dragon, convert `dragon_vrip.ply` from the reconstruction archive to a triangulated `meshes/dragon.obj`. [Stanford Dragon reconstruction](https://graphics.stanford.edu/pub/3Dscanrep/dragon/)

Build a 2-wide SAH tree from the OBJ, generate rays, and compare CPU traversal with brute force on the GPU:

```sh
./build/bvhbuild meshes/dragon.obj build/dragon_sah2.bvh --kind sah2
./build/bvhbuild build/dragon_sah2.bvh build/dragon_mem4.bvh --kind mem4 --tau 0.01
./build/raygen build/dragon_sah2.bvh build/dragon_bounce.rays 100000 1 --kind bounce
./build/bvhtrace build/dragon_mem4.bvh build/dragon_bounce.rays --stats --verify
```

The build defaults to Release, because only Release numbers count as benchmarks. To build for one GPU only, pass `-DCMAKE_CUDA_ARCHITECTURES=75` (2070 Super) or `-DCMAKE_CUDA_ARCHITECTURES=120` (5070) to the first command.

## Profiling

Run the full matrix (`sah2`, `sah4`, `msah4`, and `mem4` tau sweep across scenes and ray types) with `./scripts/run_benchmarks.sh`. To profile one tree directly with Nsight Compute and a warm L2 cache (skipping the warm-up launch):

```sh
ncu --cache-control none -k regex:bvhTraceKernel --launch-skip 1 --launch-count 1 --metrics dram__bytes_read.sum -o report ./build/bvhtrace build/dragon_mem4.bvh build/dragon_bounce.rays --warmup 1 --iters 1
```

Nsight Compute locks clocks to base by default (`--clock-control base`); keep that setting for every benchmark run. Reports (`*.ncu-rep`, `*.nsys-rep`) and output images (`*.ppm`) are git-ignored.

If Nsight Compute reports `ERR_NVGPUCTRPERM`, run the sweep with authorized GPU counter access. On a local Linux machine with administrator access, use `sudo env "PATH=$PATH" ./scripts/run_benchmarks.sh rtx5070-profiled`. For CUDA timing without Nsight, use `RUN_NCU=0 ./scripts/run_benchmarks.sh rtx5070-timing`. These tags write to separate results directories.

## Compare benchmark results in the terminal

```sh
python3 tools/summarize_benchmarks.py --results-dir results/rtx5070 --scene sponza_large --ray-kind bounce
```

The benchmark runner prints the same summary automatically after a successful sweep. Compare DRAM traffic, throughput, tree size relative to L2, intersection counts, and cache counters using the saved CSVs. Optional metrics display as `--` when data is unavailable.

## Benchmark platform

All official benchmark numbers are collected on a native (non-WSL) **Ubuntu 26.04.1 LTS** install, so differences come from the GPU and not the OS.

| Owner  | Hardware                     | Architecture               | Compute capability |
| ------ | ---------------------------- | -------------------------- | ------------------ |
| Diego  | CPU - Intel Core Ultra 7 355 | N/A                        | N/A                |
| Eugene | RTX 2070 Super               | Turing (RT cores gen 1)    | sm_75              |
| Harsha | RTX 5070                     | Blackwell (RT cores gen 4) | sm_120             |

Traversal runs as CUDA code on the shader cores. The RT cores are not used; their generation is listed only to identify the architecture.

Requirements on both machines:
- CUDA Toolkit 13.4 (`cuda-toolkit-13-4` from NVIDIA's `ubuntu2604` repo)
- NVIDIA driver R615 or newer; the RTX 5070 requires the open kernel modules (`-open` driver packages)
