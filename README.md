# cache-aware-bvh

CMPE214 project by Eugene Lacatis, Harsha Krishnaswamy, and Diego Mateos. We test whether building a 4-wide BVH to minimize memory fetches, with a term for nodes that are likely already cached, reduces the data a GPU fetches per ray compared with the standard SAH collapse. Every tree runs through the same CUDA traversal kernel and is profiled with Nsight. We prove that our collapse is optimal inside a stated cache model, then measure how closely real GPUs follow that model.

The proposal is in `docs/`, and the roles, schedule, and proof outline are in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [src/bvh/](src/bvh/) | Binary SAH builder, file formats and I/O, tree validation, and CPU/GPU traversal for 2-wide and 4-wide trees |
| [src/cuda/](src/cuda/) | Host/device annotations and CUDA error checking |
| [src/mesh/](src/mesh/) | Loads triangulated OBJ meshes into the project's triangle records |
| [src/rays/](src/rays/) | Generates isotropic random lines for a tree |
| [src/trace/](src/trace/) | Runs traversal on the CPU and records node accesses |
| [src/tools/](src/tools/) | Entry points for `pathtracer` (GPU sanity check), `bruteforce` (GPU reference tracer), `bvhbuild`, `objinfo`, `raygen`, and `tracedump` |
| `tools/cabvh.py` | Python reader that loads tree, ray, and trace files into numpy arrays and decodes leaf references and trace sectors back to node indices |
| `tests/test_bvh.cpp` | CPU tests for traversal, counters, trace dumps, file round trips, validation, ray generation, OBJ import, and SAH building |
| `tests/test_cabvh.py` | Checks `cabvh.py` against files written by `bvh_tests` and `tracedump` |
| `CMakeLists.txt` | Builds `pathtracer` for sm_75 and sm_120 in Release with `-lineinfo`, plus `bruteforce`, `bvhbuild`, `objinfo`, `raygen`, `tracedump`, and `bvh_tests` |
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

Run the CPU tests with `ctest --test-dir build`. Then run `pytest tests/test_cabvh.py` to check the Python reader against the files the C++ tests wrote. It needs numpy and looks for the binaries in `build/`, or in the directory named by `CABVH_BIN`.

Keep local mesh inputs in the Git-ignored `meshes/` directory. For the Stanford Dragon, convert `dragon_vrip.ply` from the reconstruction archive to a triangulated `meshes/dragon.obj`. [Stanford Dragon reconstruction](https://graphics.stanford.edu/pub/3Dscanrep/dragon/)

Build a 2-wide SAH tree from the OBJ, generate rays, and compare CPU traversal with brute force on the GPU:

```sh
./build/bvhbuild meshes/dragon.obj build/dragon.bvh
./build/raygen build/dragon.bvh build/dragon.rays 1024
./build/bruteforce build/dragon.bvh build/dragon.rays
```

The build defaults to Release, because only Release numbers count as benchmarks. To build for one GPU only, pass `-DCMAKE_CUDA_ARCHITECTURES=75` (2070 Super) or `-DCMAKE_CUDA_ARCHITECTURES=120` (5070) to the first command.

## Profiling

Collect DRAM traffic with Nsight Compute and turn off its default cache flush, so the numbers reflect a warm cache:

```sh
ncu --cache-control none --metrics dram__bytes_read.sum -o report ./build/pathtracer
```

Nsight Compute locks clocks to base by default (`--clock-control base`); keep that setting for every benchmark run. Reports (`*.ncu-rep`, `*.nsys-rep`) and output images (`*.ppm`) are git-ignored.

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
