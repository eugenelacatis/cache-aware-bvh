// bvhtrace: GPU BVH traversal benchmark, counter collector, and CPU verifier.
// By default the .bvh file is copied unchanged to the device (docs/FORMATS.md).
// The 2-wide and 4-wide kernels use a shared-memory short stack and report
// CUDA event timing, per-ray counters, and optional CSV metrics.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda_profiler_api.h>

#include "bvh_io.h"
#include "compact_node.h"
#include "cuda_check.h"
#include "ordered_children.cuh"
#include "packed_triangles.h"
#include "terminal_output.h"
#include "traverse.h"
#include "verify_hit.h"

namespace {

constexpr int kTraceBlock = 128;
#ifdef CABVH_TRACE_SHORT_STACK_SLOTS
constexpr int kTraceShortStack = CABVH_TRACE_SHORT_STACK_SLOTS;
#else
constexpr int kTraceShortStack = kShortStack;
#endif
static_assert(kTraceShortStack > 0 && kTraceShortStack < kMaxStack);

template <int W>
using GpuChildOrder =
#ifdef CABVH_TRACE_REGISTER_CHILD_ORDER
    std::conditional_t<W == 4, RegisterChildOrder4, void>;
#else
    void;
#endif

}  // namespace

template <int W, bool AllHit, class Record, bool LazyStack, int Block, int Slots, class ChildOrder, class Node>
__global__ void bvhTraceKernel(const Node* __restrict__ nodes,
                               const unsigned char* __restrict__ triSection, Box sceneBox,
                               const Ray* __restrict__ rays, uint32_t rayCount, Hit* __restrict__ hits) {
    __shared__ uint32_t sRef[Slots * Block];
    __shared__ float sT[Slots * Block];

    const uint32_t i = blockIdx.x * Block + threadIdx.x;
    if (i >= rayCount) return;

    if constexpr (LazyStack) {
        LazyShortStack<Slots, Block> stack{sRef + threadIdx.x, sT + threadIdx.x};
        NoProbe probe;
        hits[i] = traverseWithStack<W, AllHit, Record, ChildOrder>(nodes, triSection, sceneBox, rays[i], probe, stack);
    } else {
        ShortStack<Slots, Block> stack{sRef + threadIdx.x, sT + threadIdx.x, {}, {}, 0};
        NoProbe probe;
        hits[i] = traverseWithStack<W, AllHit, Record, ChildOrder>(nodes, triSection, sceneBox, rays[i], probe, stack);
    }
}

template <bool AllHit, int Block, int Slots, int Registers = 72>
__global__ __maxnreg__(Registers) void bvhTraceKernelDirect(const CompactNode4* __restrict__ nodes,
                                                    const unsigned char* __restrict__ triSection, Box sceneBox,
                                                    const Ray* __restrict__ rays, uint32_t rayCount,
                                                    Hit* __restrict__ hits) {
    __shared__ uint32_t sRef[Slots * Block];
    __shared__ float sT[Slots * Block];

    const uint32_t i = blockIdx.x * Block + threadIdx.x;
    if (i >= rayCount) return;

    LazyShortStack<Slots, Block> stack{sRef + threadIdx.x, sT + threadIdx.x};
    NoProbe probe;
    hits[i] = traverseWithStack<4, AllHit, PreparedSiblingVertexTriangle, DirectChildOrder4>(
        nodes, triSection, sceneBox, rays[i], probe, stack);
}

template <int W, bool AllHit, class Record, bool LazyStack, int Block, int Slots, class ChildOrder, class Node>
__global__ void bvhCountKernel(const Node* __restrict__ nodes,
                               const unsigned char* __restrict__ triSection, Box sceneBox,
                               const Ray* __restrict__ rays, uint32_t rayCount, RayStats* __restrict__ stats) {
    __shared__ uint32_t sRef[Slots * Block];
    __shared__ float sT[Slots * Block];

    const uint32_t i = blockIdx.x * Block + threadIdx.x;
    if (i >= rayCount) return;

    if constexpr (LazyStack) {
        LazyShortStack<Slots, Block> stack{sRef + threadIdx.x, sT + threadIdx.x};
        CountProbe probe;
        traverseWithStack<W, AllHit, Record, ChildOrder>(nodes, triSection, sceneBox, rays[i], probe, stack);
        stats[i] = probe.stats;
    } else {
        ShortStack<Slots, Block> stack{sRef + threadIdx.x, sT + threadIdx.x, {}, {}, 0};
        CountProbe probe;
        traverseWithStack<W, AllHit, Record, ChildOrder>(nodes, triSection, sceneBox, rays[i], probe, stack);
        stats[i] = probe.stats;
    }
}

namespace {

void printUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s <tree.bvh> <in.rays> [options]\n"
                 "options:\n"
                 "  --mode closest|all    Traversal mode (default: closest)\n"
                 "  --warmup <N>          Warm-up kernel launches before timing (default: 1)\n"
                 "  --iters <N>           Timed kernel launches (default: 5)\n"
                 "  --queue-timing        Queue timed launches before waiting for completion\n"
                 "  --profile-range <N>   Capture N consecutive launches after warm-up in one CUDA profiling range\n"
                 "  --stats               Run a separate pass to measure boxesVisited and trianglesTested\n"
                 "  --verify-ids          Also check triangle IDs and report float ties and adjacent depths\n"
                 "  --camera-ids PATH     Write one closest triangle ID per camera ray for bvhrender\n"
                 "  --verify              Compare GPU hits against CPU traversal\n"
                 "  --compact-nodes       Upload quantized 64-byte 4-wide nodes (experimental)\n"
                 "  --packed-triangles    Upload 40-byte triangles for a 4-wide tree (experimental)\n"
                 "  --dense-triangles     Allow adjacent 40-byte leaf records to share sectors (experimental)\n"
                 "  --grouped-dense-triangles  Group 40-byte leaves in sector-aligned windows (experimental)\n"
                 "  --vertex-reuse        Reuse exact vertices within grouped leaves (experimental)\n"
                 "  --sibling-vertex-reuse  Store a shared vertex table for individually culled sibling leaves\n"
                 "  --sibling-min-saving <N>  Minimum bytes saved per new shared block (default: 1)\n"
                 "  --direct-64-registers  Test a 64-register cap with sibling direct ordering\n"
                 "  --sibling-indexed-only  Share tables only between leaves already individually indexed\n"
                 "  --sibling-fast-decode  Fetch the winning triangle ID once per indexed leaf\n"
                 "  --sibling-prepared-decode  Reuse the ray-direction bound in the fast sibling decoder\n"
                 "  --sibling-register-child-order  Sort hits in registers with the prepared decoder\n"
                 "  --sibling-direct-child-order  Visit the nearest child directly with the prepared decoder\n"
                 "  --sibling-block-threads <64|96|128>  Threads per fast sibling block (default: %d)\n"
                 "  --sibling-stack-slots <8|10|12|13>  Shared short-stack slots per fast sibling thread (default: %d)\n"
                 "    Tuned pairs are 64/12, 64/13, 96/12, and 128 with any listed stack size\n"
                 "  --sibling-max-leaves <2..4>  Maximum leaves in each shared table (default: 2)\n"
                 "  --sibling-fill-tails  Use shared-block padding for a nearby leaf\n"
                 "  --persist-leaf-kib <N>  Prefer the first N KiB of grouped leaves in L2 (experimental)\n"
                 "  --persist-node-kib <N>  Prefer the last N KiB of compact nodes in L2 (experimental)\n"
                 "  --lazy-stack          Initialize spill slots only when pushed (experimental)\n"
                 "  --scene <label>       Scene label written to CSV (default: tree filename)\n"
                 "  --csv <path>          Append benchmark row to CSV\n",
                 prog, kTraceBlock, kTraceShortStack);
}

const char* treeKindStr(uint32_t k) {
    switch (static_cast<TreeKind>(k)) {
        case TreeKind::BinarySah: return "sah2";
        case TreeKind::SahCollapse: return "sah4";
        case TreeKind::MsahCostCollapse: return "msah4";
        case TreeKind::MemoryAware: return "mem4";
        default: return "test";
    }
}

const char* rayKindStr(uint32_t k) {
    switch (static_cast<RayKind>(k)) {
        case RayKind::IsotropicLines: return "isotropic";
        case RayKind::Camera: return "camera";
        case RayKind::Bounce: return "bounce";
        default: return "unknown";
    }
}

template <int W, class Node = typename NodeOf<W>::type, class Record = Triangle,
          int Block = kTraceBlock, int Slots = kTraceShortStack, bool LazyOnly = false, class ChildOrder = GpuChildOrder<W>,
          int Registers = 72>
void launchTrace(const unsigned char* dTree, const TreeHeader& h, const Ray* dRays, uint32_t rayCount, Hit* dHits,
                 bool allHit, bool lazyStack, cudaStream_t stream) {
    const uint32_t grid = (rayCount + Block - 1) / Block;
    const auto* dNodes = reinterpret_cast<const Node*>(dTree + h.nodeOffset);
    const unsigned char* dTri = dTree + h.triOffset;
    auto launch = [&](auto mode) {
        constexpr bool AllHit = decltype(mode)::value;
        if constexpr (std::is_same_v<ChildOrder, DirectChildOrder4>) {
            bvhTraceKernelDirect<AllHit, Block, Slots, Registers><<<grid, Block, 0, stream>>>(
                dNodes, dTri, h.sceneBox, dRays, rayCount, dHits);
        } else if (LazyOnly || lazyStack) {
            bvhTraceKernel<W, AllHit, Record, true, Block, Slots, ChildOrder><<<grid, Block, 0, stream>>>(
                dNodes, dTri, h.sceneBox, dRays, rayCount, dHits);
        } else if constexpr (!LazyOnly) {
            bvhTraceKernel<W, AllHit, Record, false, Block, Slots, ChildOrder><<<grid, Block, 0, stream>>>(
                dNodes, dTri, h.sceneBox, dRays, rayCount, dHits);
        }
    };
    if (allHit) launch(std::true_type{});
    else launch(std::false_type{});
}

template <int W, class Node = typename NodeOf<W>::type, class Record = Triangle,
          int Block = kTraceBlock, int Slots = kTraceShortStack, bool LazyOnly = false, class ChildOrder = GpuChildOrder<W>>
void launchCount(const unsigned char* dTree, const TreeHeader& h, const Ray* dRays, uint32_t rayCount,
                 RayStats* dStats, bool allHit, bool lazyStack, cudaStream_t stream) {
    const uint32_t grid = (rayCount + Block - 1) / Block;
    const auto* dNodes = reinterpret_cast<const Node*>(dTree + h.nodeOffset);
    const unsigned char* dTri = dTree + h.triOffset;
    auto launch = [&](auto mode) {
        constexpr bool AllHit = decltype(mode)::value;
        if (LazyOnly || lazyStack) {
            bvhCountKernel<W, AllHit, Record, true, Block, Slots, ChildOrder><<<grid, Block, 0, stream>>>(
                dNodes, dTri, h.sceneBox, dRays, rayCount, dStats);
        } else if constexpr (!LazyOnly) {
            bvhCountKernel<W, AllHit, Record, false, Block, Slots, ChildOrder><<<grid, Block, 0, stream>>>(
                dNodes, dTri, h.sceneBox, dRays, rayCount, dStats);
        }
    };
    if (allHit) launch(std::true_type{});
    else launch(std::false_type{});
}

template <int Block, int Slots, class Launch>
bool trySiblingLaunch(int block, int slots, const Launch& launch) {
    if (block != Block || slots != Slots) return false;
    launch(std::integral_constant<int, Block>{}, std::integral_constant<int, Slots>{});
    return true;
}

template <class Launch>
bool selectSiblingLaunch(int block, int slots, const Launch& launch) {
    return trySiblingLaunch<kTraceBlock, kTraceShortStack>(block, slots, launch) ||
           trySiblingLaunch<64, 12>(block, slots, launch) ||
           trySiblingLaunch<64, 13>(block, slots, launch) ||
           trySiblingLaunch<96, 12>(block, slots, launch) ||
           trySiblingLaunch<128, 8>(block, slots, launch) ||
           trySiblingLaunch<128, 10>(block, slots, launch) ||
           trySiblingLaunch<128, 12>(block, slots, launch) ||
           trySiblingLaunch<128, 13>(block, slots, launch);
}

template <int W>
Hit cpuRef(const TreeFile& tree, const Ray& r, bool allHit) {
    NoProbe probe;
    if (allHit) return traceAll<W>(tree.nodes<W>(), tree.triSection(), tree.header().sceneBox, r, probe);
    return traceClosest<W>(tree.nodes<W>(), tree.triSection(), tree.header().sceneBox, r, probe);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    const std::string treePath = argv[1];
    const std::string rayPath = argv[2];
    bool allHit = false;
    int warmup = 1;
    int iters = 5;
    bool queueTiming = false;
    uint32_t profileLaunches = 0;
    bool collectStats = false;
    bool verifyHits = false;
    bool verifyIds = false;
    bool compactNodes = false;
    bool packedTriangles = false;
    bool denseTriangles = false;
    bool groupedDenseTriangles = false;
    bool vertexReuse = false;
    bool siblingVertexReuse = false;
    bool siblingIndexedOnly = false;
    bool siblingFastDecode = false;
    bool siblingPreparedDecode = false;
    bool siblingRegisterChildOrder = false;
    bool siblingDirectChildOrder = false;
    bool siblingFillTails = false;
    bool siblingLaunchRequested = false;
    uint32_t siblingMaxLeaves = 2;
    uint32_t siblingMinSaving = 1;
    bool direct64 = false;
    int siblingBlock = kTraceBlock;
    int siblingStack = kTraceShortStack;
    uint32_t persistLeafKiB = 0, persistNodeKiB = 0;
    bool lazyStack = false;
    std::string sceneLabel = treePath;
    std::string csvPath, cameraIds;

    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", flag);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };

        if (arg == "--mode") {
            const std::string m = needVal("--mode");
            if (m == "closest") allHit = false;
            else if (m == "all") allHit = true;
            else {
                std::fprintf(stderr, "unknown --mode '%s'\n", m.c_str());
                return EXIT_FAILURE;
            }
        } else if (arg == "--warmup") {
            warmup = std::max(0, std::atoi(needVal("--warmup")));
        } else if (arg == "--iters") {
            iters = std::max(1, std::atoi(needVal("--iters")));
        } else if (arg == "--profile-range") {
            const char* value = needVal("--profile-range");
            const char* end = value + std::strlen(value);
            const auto [last, error] = std::from_chars(value, end, profileLaunches);
            if (error != std::errc{} || last != end || profileLaunches == 0) {
                std::fprintf(stderr, "--profile-range expects a positive launch count\n");
                return EXIT_FAILURE;
            }
        } else if (arg == "--queue-timing") {
            queueTiming = true;
        } else if (arg == "--stats") {
            collectStats = true;
        } else if (arg == "--camera-ids") {
            cameraIds = needVal("--camera-ids");
        } else if (arg == "--verify-ids") {
            verifyIds = verifyHits = true;
        } else if (arg == "--verify") {
            verifyHits = true;
        } else if (arg == "--compact-nodes") {
            compactNodes = true;
        } else if (arg == "--packed-triangles") {
            packedTriangles = true;
        } else if (arg == "--dense-triangles") {
            denseTriangles = true;
        } else if (arg == "--grouped-dense-triangles") {
            groupedDenseTriangles = true;
        } else if (arg == "--vertex-reuse") {
            vertexReuse = true;
        } else if (arg == "--sibling-vertex-reuse") {
            siblingVertexReuse = true;
        } else if (arg == "--sibling-indexed-only") {
            siblingIndexedOnly = true;
        } else if (arg == "--sibling-fast-decode") {
            siblingFastDecode = true;
        } else if (arg == "--sibling-prepared-decode") {
            siblingPreparedDecode = true;
        } else if (arg == "--sibling-register-child-order") {
            siblingRegisterChildOrder = true;
        } else if (arg == "--sibling-direct-child-order") {
            siblingDirectChildOrder = true;
        } else if (arg == "--sibling-block-threads" || arg == "--sibling-stack-slots") {
            const char* value = needVal(arg.c_str());
            const char* end = value + std::strlen(value);
            int& setting = arg == "--sibling-block-threads" ? siblingBlock : siblingStack;
            const auto [last, error] = std::from_chars(value, end, setting);
            if (error != std::errc{} || last != end || setting <= 0) {
                std::fprintf(stderr, "%s expects a positive integer\n", arg.c_str());
                return EXIT_FAILURE;
            }
            siblingLaunchRequested = true;
        } else if (arg == "--direct-64-registers") {
            direct64 = true;
        } else if (arg == "--sibling-min-saving") {
            const char* value = needVal(arg.c_str());
            const char* end = value + std::strlen(value);
            const auto [last, error] = std::from_chars(value, end, siblingMinSaving);
            if (error != std::errc{} || last != end || !siblingMinSaving) {
                std::fprintf(stderr, "--sibling-min-saving expects a positive byte count\n");
                return EXIT_FAILURE;
            }
        } else if (arg == "--sibling-fill-tails") {
            siblingFillTails = true;
        } else if (arg == "--sibling-max-leaves") {
            const char* value = needVal(arg.c_str());
            const char* end = value + std::strlen(value);
            const auto [last, error] = std::from_chars(value, end, siblingMaxLeaves);
            if (error != std::errc{} || last != end || siblingMaxLeaves < 2 || siblingMaxLeaves > 4) {
                std::fprintf(stderr, "--sibling-max-leaves expects an integer from 2 to 4\n");
                return EXIT_FAILURE;
            }
        } else if (arg == "--persist-leaf-kib" || arg == "--persist-node-kib") {
            const char* value = needVal(arg.c_str());
            const char* end = value + std::strlen(value);
            auto& kib = arg == "--persist-leaf-kib" ? persistLeafKiB : persistNodeKiB;
            const auto [last, error] = std::from_chars(value, end, kib);
            if (error != std::errc{} || last != end) {
                std::fprintf(stderr, "%s expects an unsigned KiB count\n", arg.c_str());
                return EXIT_FAILURE;
            }
        } else if (arg == "--lazy-stack") {
            lazyStack = true;
        } else if (arg == "--scene") {
            sceneLabel = needVal("--scene");
        } else if (arg == "--csv") {
            csvPath = needVal("--csv");
        } else {
            std::fprintf(stderr, "unknown option '%s'\n", arg.c_str());
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (int(packedTriangles) + int(denseTriangles) + int(groupedDenseTriangles) > 1) {
        std::fprintf(stderr, "choose only one of --packed-triangles, --dense-triangles, and --grouped-dense-triangles\n");
        return EXIT_FAILURE;
    }
    if (persistLeafKiB && !groupedDenseTriangles) {
        std::fprintf(stderr, "--persist-leaf-kib requires --grouped-dense-triangles\n");
        return EXIT_FAILURE;
    }
    if (persistNodeKiB && !compactNodes) {
        std::fprintf(stderr, "--persist-node-kib requires --compact-nodes\n");
        return EXIT_FAILURE;
    }
    if (vertexReuse && siblingVertexReuse) {
        std::fprintf(stderr, "choose either --vertex-reuse or --sibling-vertex-reuse\n");
        return EXIT_FAILURE;
    }
    if (siblingIndexedOnly && !siblingVertexReuse) {
        std::fprintf(stderr, "--sibling-indexed-only requires --sibling-vertex-reuse\n");
        return EXIT_FAILURE;
    }
    if (siblingFastDecode && !siblingVertexReuse) {
        std::fprintf(stderr, "--sibling-fast-decode requires --sibling-vertex-reuse\n");
        return EXIT_FAILURE;
    }
    if (siblingPreparedDecode && (!siblingVertexReuse || siblingFastDecode)) {
        std::fprintf(stderr, "--sibling-prepared-decode requires --sibling-vertex-reuse and excludes --sibling-fast-decode\n");
        return EXIT_FAILURE;
    }
    if (siblingRegisterChildOrder && !siblingPreparedDecode) {
        std::fprintf(stderr, "--sibling-register-child-order requires --sibling-prepared-decode\n");
        return EXIT_FAILURE;
    }
    if (direct64 && !siblingDirectChildOrder) {
        std::fprintf(stderr, "--direct-64-registers requires --sibling-direct-child-order\n");
        return EXIT_FAILURE;
    }
    if (siblingDirectChildOrder && !siblingPreparedDecode) {
        std::fprintf(stderr, "--sibling-direct-child-order requires --sibling-prepared-decode\n");
        return EXIT_FAILURE;
    }
    if (siblingDirectChildOrder && siblingRegisterChildOrder) {
        std::fprintf(stderr, "choose either --sibling-direct-child-order or --sibling-register-child-order\n");
        return EXIT_FAILURE;
    }
    if (siblingLaunchRequested && !siblingFastDecode) {
        std::fprintf(stderr, "sibling launch tuning requires --sibling-fast-decode\n");
        return EXIT_FAILURE;
    }
    if (!selectSiblingLaunch(siblingBlock, siblingStack, [](auto, auto) {})) {
        std::fprintf(stderr, "unsupported sibling launch pair %d/%d (threads/stack slots)\n", siblingBlock, siblingStack);
        return EXIT_FAILURE;
    }
    if ((siblingFillTails || siblingMaxLeaves > 2 || siblingMinSaving > 1) && !siblingVertexReuse) {
        std::fprintf(stderr, "sibling packing options require --sibling-vertex-reuse\n");
        return EXIT_FAILURE;
    }
    if ((vertexReuse || siblingVertexReuse) && !(compactNodes && groupedDenseTriangles && lazyStack)) {
        std::fprintf(stderr, "vertex reuse requires --compact-nodes, --grouped-dense-triangles, and --lazy-stack\n");
        return EXIT_FAILURE;
    }
    denseTriangles = denseTriangles || groupedDenseTriangles;
    std::string error;
    TreeFile tree;
    if (!readTree(treePath, tree, error)) {
        std::fprintf(stderr, "%s: %s\n", treePath.c_str(), error.c_str());
        return EXIT_FAILURE;
    }
    RayHeader rh{};
    std::vector<Ray> rays;
    if (!readRays(rayPath, rh, rays, error)) {
        std::fprintf(stderr, "%s: %s\n", rayPath.c_str(), error.c_str());
        return EXIT_FAILURE;
    }
    if (!cameraIds.empty() && (allHit || rh.rayKind != uint32_t(RayKind::Camera))) {
        std::fprintf(stderr, "--camera-ids requires closest-hit camera rays\n");
        return EXIT_FAILURE;
    }
    if (rays.empty()) {
        std::fprintf(stderr, "%s: ray file is empty\n", rayPath.c_str());
        return EXIT_FAILURE;
    }

    const TreeHeader& h = tree.header();
    const uint32_t rayCount = static_cast<uint32_t>(rays.size());
    const bool repackLeaves = packedTriangles || denseTriangles;
    if ((compactNodes || repackLeaves) && h.width != 4) {
        const char* option = compactNodes ? "--compact-nodes" :
                             groupedDenseTriangles ? "--grouped-dense-triangles" :
                             denseTriangles ? "--dense-triangles" : "--packed-triangles";
        std::fprintf(stderr, "%s requires a 4-wide tree\n", option);
        return EXIT_FAILURE;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    unsigned char* dTree = nullptr;
    Ray* dRays = nullptr;
    Hit* dHits = nullptr;
    TreeHeader deviceHeader = h;
    std::size_t deviceBytes = tree.bytes.size();
    auto vertexLayout = VertexPackingResult::ExistingLayout;
    if (compactNodes || repackLeaves) {
        const Node4* sourceNodes = tree.nodes<4>();
        const unsigned char* triangleData = tree.triSection();
        std::size_t triangleBytes = tree.bytes.size() - h.triOffset;
        std::vector<Node4> remappedNodes;
        std::vector<unsigned char> packedLeaves;
        if (repackLeaves) {
            remappedNodes.assign(sourceNodes, sourceNodes + h.nodeCount);
            std::size_t siblingPairs = 0;
            std::size_t siblingGroups = 0;
            std::size_t filledTails = 0;
            if (siblingVertexReuse) {
                vertexLayout = packSiblingVertexLeaves(remappedNodes, triangleData, triangleBytes,
                                                       &packedLeaves, &siblingPairs, siblingIndexedOnly,
                                                       siblingMaxLeaves, &siblingGroups,
                                                       siblingFillTails ? &filledTails : nullptr, siblingMinSaving);
            }
            if (vertexLayout == VertexPackingResult::ExistingLayout && (vertexReuse || siblingVertexReuse)) {
                vertexLayout = packVertexDictionaryLeaves(remappedNodes, triangleData, triangleBytes, &packedLeaves);
            }
            if (vertexLayout == VertexPackingResult::Invalid) {
                std::fprintf(stderr, "invalid source triangle leaf for vertex reuse\n");
                return EXIT_FAILURE;
            }
            if (vertexLayout == VertexPackingResult::SiblingOffsetOverflow) {
                std::fprintf(stderr, "sibling triangle buffer exceeds the 256 MiB leaf offset limit\n");
                return EXIT_FAILURE;
            }
            if ((siblingPreparedDecode || siblingLaunchRequested) && vertexLayout != VertexPackingResult::SiblingDictionary) {
                std::fprintf(stderr, "sibling decoder experiments require a shared sibling vertex layout\n");
                return EXIT_FAILURE;
            }
            const bool packed = vertexLayout != VertexPackingResult::ExistingLayout || (denseTriangles
                ? packTriangleLeaves<DenseTriangle>(remappedNodes, triangleData, triangleBytes,
                                                    packedLeaves, groupedDenseTriangles)
                : packTriangleLeaves(remappedNodes, triangleData, triangleBytes, packedLeaves));
            if (!packed) {
                std::fprintf(stderr, "triangle leaf offsets exceed the selected layout's reference range\n");
                return EXIT_FAILURE;
            }
            sourceNodes = remappedNodes.data();
            triangleData = packedLeaves.data();
            triangleBytes = packedLeaves.size();
            if (siblingVertexReuse) {
                const char* layout = vertexLayout == VertexPackingResult::SiblingDictionary ? "sibling" :
                    vertexLayout == VertexPackingResult::Dictionary ? "per-leaf" : "dense";
                std::fprintf(stderr, "vertex_layout=%s sibling_pairs=%zu sibling_groups=%zu filled_tails=%zu triangle_bytes=%zu\n",
                             layout, siblingPairs, siblingGroups, filledTails, triangleBytes);
            }
            if (siblingLaunchRequested) {
                std::fprintf(stderr, "sibling_block_threads=%d sibling_stack_slots=%d\n", siblingBlock, siblingStack);
            }
        }
        const void* nodeData = sourceNodes;
        std::size_t nodeBytes = h.nodeCount * sizeof(Node4);
        std::vector<CompactNode4> encodedNodes;
        if (compactNodes) {
            encodedNodes.resize(h.nodeCount);
            for (uint32_t i = 0; i < h.nodeCount; ++i) {
                if (!encodeNode(sourceNodes[i], encodedNodes[i])) {
                    std::fprintf(stderr, "node %u cannot be encoded on a finite quantization grid\n", i);
                    return EXIT_FAILURE;
                }
            }
            nodeData = encodedNodes.data();
            nodeBytes = encodedNodes.size() * sizeof(CompactNode4);
            deviceHeader.nodeOffset = 0;
            deviceHeader.triOffset = nodeBytes;
        }
        deviceBytes = deviceHeader.triOffset + triangleBytes;
        CUDA_CHECK(cudaMalloc(&dTree, deviceBytes));
        CUDA_CHECK(cudaMemcpy(dTree + deviceHeader.nodeOffset, nodeData, nodeBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dTree + deviceHeader.triOffset, triangleData, triangleBytes, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&dTree, deviceBytes));
        CUDA_CHECK(cudaMemcpy(dTree, tree.bytes.data(), deviceBytes, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&dRays, rays.size() * sizeof(Ray)));
    CUDA_CHECK(cudaMalloc(&dHits, rays.size() * sizeof(Hit)));
    CUDA_CHECK(cudaMemcpy(dRays, rays.data(), rays.size() * sizeof(Ray), cudaMemcpyHostToDevice));

    cudaStream_t traceStream = nullptr;
    if (persistLeafKiB || persistNodeKiB) {
        const auto requestedNodes = std::size_t(persistNodeKiB) * 1024;
        const auto requestedLeaves = std::size_t(persistLeafKiB) * 1024;
        const auto requestedBytes = requestedNodes + requestedLeaves;
        const auto nodeWindow = std::min(requestedNodes, std::size_t(deviceHeader.triOffset - deviceHeader.nodeOffset));
        const auto leafWindow = std::min(requestedLeaves, deviceBytes - deviceHeader.triOffset);
        const auto windowBytes = nodeWindow + leafWindow;
        if (requestedBytes > std::size_t(prop.persistingL2CacheMaxSize) ||
            windowBytes > std::size_t(prop.accessPolicyMaxWindowSize)) {
            std::fprintf(stderr, "requested window exceeds the CUDA device's L2 persistence limits\n");
            return EXIT_FAILURE;
        }
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, requestedBytes));
        std::size_t setAside = 0;
        CUDA_CHECK(cudaDeviceGetLimit(&setAside, cudaLimitPersistingL2CacheSize));
        if (setAside < windowBytes) {
            std::fprintf(stderr, "CUDA set aside %zu bytes for a %zu-byte window\n", setAside, windowBytes);
            return EXIT_FAILURE;
        }
        CUDA_CHECK(cudaStreamCreate(&traceStream));
        cudaStreamAttrValue policy{};
        policy.accessPolicyWindow.base_ptr = dTree + deviceHeader.triOffset - nodeWindow;
        policy.accessPolicyWindow.num_bytes = windowBytes;
        policy.accessPolicyWindow.hitRatio = 1.0f;
        policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        policy.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        CUDA_CHECK(cudaStreamSetAttribute(traceStream, cudaStreamAttributeAccessPolicyWindow, &policy));
        std::fprintf(stderr, "L2 leaf window=%zu bytes node window=%zu bytes set_aside=%zu bytes\n",
                     leafWindow, nodeWindow, setAside);
    }

    auto trace = [&] {
        if (direct64)
            launchTrace<4, CompactNode4, PreparedSiblingVertexTriangle, kTraceBlock, kTraceShortStack, true,
                        DirectChildOrder4, 64>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, true, traceStream);
        else if (siblingDirectChildOrder)
            launchTrace<4, CompactNode4, PreparedSiblingVertexTriangle, kTraceBlock, kTraceShortStack, true,
                        DirectChildOrder4>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, true, traceStream);
        else if (siblingRegisterChildOrder)
            launchTrace<4, CompactNode4, PreparedSiblingVertexTriangle, kTraceBlock, kTraceShortStack, true,
                        RegisterChildOrder4>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, true, traceStream);
        else if (siblingPreparedDecode)
            launchTrace<4, CompactNode4, PreparedSiblingVertexTriangle, kTraceBlock, kTraceShortStack, true, void>(
                dTree, deviceHeader, dRays, rayCount, dHits, allHit, true, traceStream);
        else if (vertexLayout == VertexPackingResult::SiblingDictionary && siblingFastDecode) {
            selectSiblingLaunch(siblingBlock, siblingStack, [&](auto block, auto slots) {
                launchTrace<4, CompactNode4, FastSiblingVertexTriangle, decltype(block)::value, decltype(slots)::value, true>(
                    dTree, deviceHeader, dRays, rayCount, dHits, allHit, true, traceStream);
            });
        } else if (vertexLayout == VertexPackingResult::SiblingDictionary)
            launchTrace<4, CompactNode4, SiblingVertexTriangle>(
                dTree, deviceHeader, dRays, rayCount, dHits, allHit, true, traceStream);
        else if (vertexLayout == VertexPackingResult::Dictionary)
            launchTrace<4, CompactNode4, VertexDictionaryTriangle>(
                dTree, deviceHeader, dRays, rayCount, dHits, allHit, true, traceStream);
        else if (denseTriangles && compactNodes)
            launchTrace<4, CompactNode4, DenseTriangle>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, lazyStack, traceStream);
        else if (denseTriangles)
            launchTrace<4, Node4, DenseTriangle>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, lazyStack, traceStream);
        else if (packedTriangles && compactNodes)
            launchTrace<4, CompactNode4, PackedTriangle>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, lazyStack, traceStream);
        else if (packedTriangles)
            launchTrace<4, Node4, PackedTriangle>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, lazyStack, traceStream);
        else if (compactNodes) launchTrace<4, CompactNode4>(dTree, deviceHeader, dRays, rayCount, dHits, allHit, lazyStack, traceStream);
        else if (h.width == 2) launchTrace<2>(dTree, h, dRays, rayCount, dHits, allHit, lazyStack, traceStream);
        else launchTrace<4>(dTree, h, dRays, rayCount, dHits, allHit, lazyStack, traceStream);
    };

    struct TimingEvents {
        cudaEvent_t start, stop;
    };
    std::vector<TimingEvents> events(queueTiming ? iters : 1);
    for (auto& event : events) {
        CUDA_CHECK(cudaEventCreate(&event.start));
        CUDA_CHECK(cudaEventCreate(&event.stop));
    }

    for (int w = 0; w < warmup; ++w) {
        trace();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (profileLaunches) {
        CUDA_CHECK(cudaProfilerStart());
        for (uint32_t i = 0; i < profileLaunches; ++i) {
            trace();
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaStreamSynchronize(traceStream));
        CUDA_CHECK(cudaProfilerStop());
    }

    std::vector<double> iterMs(static_cast<std::size_t>(iters), 0.0);
    auto readTiming = [&](const TimingEvents& event, int it) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, event.start, event.stop));
        iterMs[static_cast<std::size_t>(it)] = double(ms);
    };
    for (int it = 0; it < iters; ++it) {
        const auto& event = events[queueTiming ? it : 0];
        CUDA_CHECK(cudaEventRecord(event.start, traceStream));
        trace();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(event.stop, traceStream));
        if (!queueTiming) {
            CUDA_CHECK(cudaEventSynchronize(event.stop));
            readTiming(event, it);
        }
    }
    if (queueTiming) {
        CUDA_CHECK(cudaEventSynchronize(events.back().stop));
        for (int it = 0; it < iters; ++it) readTiming(events[it], it);
    }
    for (const auto& event : events) {
        CUDA_CHECK(cudaEventDestroy(event.start));
        CUDA_CHECK(cudaEventDestroy(event.stop));
    }

    const double meanMs = std::accumulate(iterMs.begin(), iterMs.end(), 0.0) / double(iters);
    const double minMs = *std::min_element(iterMs.begin(), iterMs.end());
    double varMs = 0.0;
    for (double x : iterMs) varMs += (x - meanMs) * (x - meanMs);
    const double stdMs = iters > 1 ? std::sqrt(varMs / double(iters - 1)) : 0.0;
    const double mraysPerSec = meanMs > 0.0 ? double(rayCount) / (meanMs * 1e3) : 0.0;

    double meanBoxes = -1.0;
    double meanTris = -1.0;
    if (collectStats) {
        RayStats* dStats = nullptr;
        CUDA_CHECK(cudaMalloc(&dStats, rays.size() * sizeof(RayStats)));
        if (siblingDirectChildOrder)
            launchCount<4, CompactNode4, PreparedSiblingVertexTriangle, kTraceBlock, kTraceShortStack, true,
                        DirectChildOrder4>(dTree, deviceHeader, dRays, rayCount, dStats, allHit, true, traceStream);
        else if (siblingRegisterChildOrder)
            launchCount<4, CompactNode4, PreparedSiblingVertexTriangle, kTraceBlock, kTraceShortStack, true,
                        RegisterChildOrder4>(dTree, deviceHeader, dRays, rayCount, dStats, allHit, true, traceStream);
        else if (siblingPreparedDecode)
            launchCount<4, CompactNode4, PreparedSiblingVertexTriangle, kTraceBlock, kTraceShortStack, true, void>(
                dTree, deviceHeader, dRays, rayCount, dStats, allHit, true, traceStream);
        else if (vertexLayout == VertexPackingResult::SiblingDictionary && siblingFastDecode) {
            selectSiblingLaunch(siblingBlock, siblingStack, [&](auto block, auto slots) {
                launchCount<4, CompactNode4, FastSiblingVertexTriangle, decltype(block)::value, decltype(slots)::value, true>(
                    dTree, deviceHeader, dRays, rayCount, dStats, allHit, true, traceStream);
            });
        } else if (vertexLayout == VertexPackingResult::SiblingDictionary)
            launchCount<4, CompactNode4, SiblingVertexTriangle>(
                dTree, deviceHeader, dRays, rayCount, dStats, allHit, true, traceStream);
        else if (vertexLayout == VertexPackingResult::Dictionary)
            launchCount<4, CompactNode4, VertexDictionaryTriangle>(
                dTree, deviceHeader, dRays, rayCount, dStats, allHit, true, traceStream);
        else if (denseTriangles && compactNodes)
            launchCount<4, CompactNode4, DenseTriangle>(dTree, deviceHeader, dRays, rayCount, dStats, allHit, lazyStack, traceStream);
        else if (denseTriangles)
            launchCount<4, Node4, DenseTriangle>(dTree, deviceHeader, dRays, rayCount, dStats, allHit, lazyStack, traceStream);
        else if (packedTriangles && compactNodes)
            launchCount<4, CompactNode4, PackedTriangle>(dTree, deviceHeader, dRays, rayCount, dStats, allHit, lazyStack, traceStream);
        else if (packedTriangles)
            launchCount<4, Node4, PackedTriangle>(dTree, deviceHeader, dRays, rayCount, dStats, allHit, lazyStack, traceStream);
        else if (compactNodes) launchCount<4, CompactNode4>(dTree, deviceHeader, dRays, rayCount, dStats, allHit, lazyStack, traceStream);
        else if (h.width == 2) launchCount<2>(dTree, h, dRays, rayCount, dStats, allHit, lazyStack, traceStream);
        else launchCount<4>(dTree, h, dRays, rayCount, dStats, allHit, lazyStack, traceStream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<RayStats> hostStats(rays.size());
        CUDA_CHECK(cudaMemcpy(hostStats.data(), dStats, hostStats.size() * sizeof(RayStats), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dStats));

        double sumB = 0.0, sumT = 0.0;
        for (const RayStats& s : hostStats) {
            sumB += s.boxesVisited;
            sumT += s.trianglesTested;
        }
        meanBoxes = sumB / double(rayCount);
        meanTris = sumT / double(rayCount);
    }

    uint32_t mismatches = 0;
    uint32_t hitCount = 0;
    std::vector<Hit> hostHits(rays.size());
    CUDA_CHECK(cudaMemcpy(hostHits.data(), dHits, hostHits.size() * sizeof(Hit), cudaMemcpyDeviceToHost));
    if (traceStream) CUDA_CHECK(cudaStreamDestroy(traceStream));
    for (const Hit& g : hostHits) {
        if (g.triId != UINT32_MAX) ++hitCount;
    }

    if (verifyHits) {
        uint32_t ties = 0, nearTies = 0;
        std::vector<Triangle> originals;
        for (uint32_t i = 0; i < rayCount; ++i) {
            const Hit c = h.width == 2 ? cpuRef<2>(tree, rays[i], allHit) : cpuRef<4>(tree, rays[i], allHit);
            const Hit& g = hostHits[i];
            if (verifyIds && c.triId != g.triId && c.triId != UINT32_MAX && g.triId != UINT32_MAX &&
                originals.empty()) originals = treeTriangles(tree);
            const auto comparison = compareHit(c, g, rays[i], verifyIds ? &originals : nullptr);
            if (comparison == HitComparison::NearTie) ++nearTies;
            if (comparison == HitComparison::Tie) ++ties;
            if (comparison == HitComparison::Mismatch) {
                if (mismatches < 10) {
                    std::fprintf(stderr, "ray %u: GPU t=%.9g tri=%u, CPU t=%.9g tri=%u\n", i, g.t, g.triId, c.t,
                                 c.triId);
                }
                ++mismatches;
            }
        }
        if (verifyIds) std::printf("verified_rays=%u id_ties=%u near_ties=%u mismatches=%u\n", rayCount, ties, nearTies, mismatches);
    }

    if (!cameraIds.empty() && mismatches == 0) {
        std::ofstream out(cameraIds, std::ios::binary);
        for (const Hit& hit : hostHits)
            out.write(reinterpret_cast<const char*>(&hit.triId), sizeof(hit.triId));
        out.close();
        if (!out) {
            std::fprintf(stderr, "cannot write %s\n", cameraIds.c_str());
            return EXIT_FAILURE;
        }
    }
    CUDA_CHECK(cudaFree(dTree));
    CUDA_CHECK(cudaFree(dRays));
    CUDA_CHECK(cudaFree(dHits));

    const bool color = terminal::supportsColor();
    terminal::printHeading("GPU traversal", color);
    std::printf("  Device        %s\n", prop.name);
    std::printf("  Tree          %s\n", treePath.c_str());
    std::printf("  Layout        %s, %u-wide, %s on GPU\n", treeKindStr(h.treeKind), h.width,
                terminal::formatBytes(deviceBytes).c_str());
    std::printf("  Workload      %s %s rays, %s\n", terminal::formatCount(rayCount).c_str(),
                rayKindStr(rh.rayKind), allHit ? "all-hit" : "closest-hit");
    std::printf("  Timing        %.3f ms mean, %.3f ms std dev\n", meanMs, stdMs);
    std::printf("  Throughput    %.2f Mrays/s\n", mraysPerSec);
    std::printf("  Hits          %s\n", terminal::formatCount(hitCount).c_str());
    if (collectStats) {
        std::printf("  Work per ray  %.2f boxes visited, %.2f triangles tested\n", meanBoxes, meanTris);
    }
    if (verifyHits) {
        const char* status = mismatches == 0 ? "PASS" : "FAIL";
        const char* statusColor = mismatches == 0 ? "\033[1;32m" : "\033[1;31m";
        std::printf("  CPU check     %s%s%s (%s %s)\n", color ? statusColor : "", status,
                    color ? terminal::kResetColor : "", terminal::formatCount(mismatches).c_str(),
                    mismatches == 1 ? "mismatch" : "mismatches");
    }

    if (!csvPath.empty()) {
        bool writeHeader = false;
        {
            std::ifstream check(csvPath);
            writeHeader = !check.good() || check.peek() == std::ifstream::traits_type::eof();
        }
        std::ofstream out(csvPath, std::ios::app);
        if (!out) {
            std::fprintf(stderr, "cannot open CSV %s\n", csvPath.c_str());
            return EXIT_FAILURE;
        }
        if (writeHeader) {
            out << "gpu_name,l2_bytes,scene,tree_path,kind,p_source,tau,width,tris,nodes,tree_bytes,"
                   "ray_kind,mode,rays,warmup,iters,mean_ms,min_ms,std_ms,mrays_per_s,"
                   "boxes_per_ray,tris_tested_per_ray,mismatches\n";
        }
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
                      "\"%s\",%d,%s,%s,%s,%s,%.8g,%u,%u,%u,%zu,%s,%s,%u,%d,%d,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%u\n",
                      prop.name, prop.l2CacheSize, sceneLabel.c_str(), treePath.c_str(), treeKindStr(h.treeKind),
                      h.pSource == uint32_t(PSource::Measured) ? "measured" : "sa", double(h.tau), h.width, h.triCount,
                      h.nodeCount, deviceBytes, rayKindStr(rh.rayKind), allHit ? "all" : "closest", rayCount,
                      warmup, iters, meanMs, minMs, stdMs, mraysPerSec, meanBoxes, meanTris, mismatches);
        out << buf;
    }

    return mismatches > 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
