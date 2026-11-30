// bvhtrace: GPU BVH traversal benchmark, counter collector, and CPU verifier.
// Uploads the entire .bvh file with one 256-B aligned cudaMalloc/cudaMemcpy so
// device sectors match file sectors (docs/FORMATS.md), runs 2-wide and 4-wide
// closest-hit or all-hit traversal using the shared-memory short stack, and
// reports CUDA event timing, per-ray counters, and optional CSV metrics.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "bvh_io.h"
#include "cuda_check.h"
#include "traverse.h"

namespace {

constexpr int kTraceBlock = 128;

}  // namespace

template <int W, bool AllHit>
__global__ void bvhTraceKernel(const typename NodeOf<W>::type* __restrict__ nodes,
                               const unsigned char* __restrict__ triSection, Box sceneBox,
                               const Ray* __restrict__ rays, uint32_t rayCount, Hit* __restrict__ hits) {
    __shared__ uint32_t sRef[kShortStack * kTraceBlock];
    __shared__ float sT[kShortStack * kTraceBlock];

    const uint32_t i = blockIdx.x * kTraceBlock + threadIdx.x;
    if (i >= rayCount) return;

    ShortStack<kShortStack, kTraceBlock> stack{sRef + threadIdx.x, sT + threadIdx.x, {}, {}, 0};
    NoProbe probe;
    hits[i] = traverseWithStack<W, AllHit>(nodes, triSection, sceneBox, rays[i], probe, stack);
}

template <int W, bool AllHit>
__global__ void bvhCountKernel(const typename NodeOf<W>::type* __restrict__ nodes,
                               const unsigned char* __restrict__ triSection, Box sceneBox,
                               const Ray* __restrict__ rays, uint32_t rayCount, RayStats* __restrict__ stats) {
    __shared__ uint32_t sRef[kShortStack * kTraceBlock];
    __shared__ float sT[kShortStack * kTraceBlock];

    const uint32_t i = blockIdx.x * kTraceBlock + threadIdx.x;
    if (i >= rayCount) return;

    ShortStack<kShortStack, kTraceBlock> stack{sRef + threadIdx.x, sT + threadIdx.x, {}, {}, 0};
    CountProbe probe;
    traverseWithStack<W, AllHit>(nodes, triSection, sceneBox, rays[i], probe, stack);
    stats[i] = probe.stats;
}

namespace {

void printUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s <tree.bvh> <in.rays> [options]\n"
                 "options:\n"
                 "  --mode closest|all    Traversal mode (default: closest)\n"
                 "  --warmup <N>          Warm-up kernel launches before timing (default: 1)\n"
                 "  --iters <N>           Timed kernel launches (default: 5)\n"
                 "  --stats               Run a separate pass to measure boxesVisited and trianglesTested\n"
                 "  --verify              Compare GPU hits against CPU traversal\n"
                 "  --scene <label>       Scene label written to CSV (default: tree filename)\n"
                 "  --csv <path>          Append benchmark row to CSV\n",
                 prog);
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

template <int W>
void launchTrace(const unsigned char* dTree, const TreeHeader& h, const Ray* dRays, uint32_t rayCount, Hit* dHits,
                 bool allHit) {
    const uint32_t grid = (rayCount + kTraceBlock - 1) / kTraceBlock;
    const auto* dNodes = reinterpret_cast<const typename NodeOf<W>::type*>(dTree + h.nodeOffset);
    const unsigned char* dTri = dTree + h.triOffset;
    if (allHit) {
        bvhTraceKernel<W, true><<<grid, kTraceBlock>>>(dNodes, dTri, h.sceneBox, dRays, rayCount, dHits);
    } else {
        bvhTraceKernel<W, false><<<grid, kTraceBlock>>>(dNodes, dTri, h.sceneBox, dRays, rayCount, dHits);
    }
}

template <int W>
void launchCount(const unsigned char* dTree, const TreeHeader& h, const Ray* dRays, uint32_t rayCount,
                 RayStats* dStats, bool allHit) {
    const uint32_t grid = (rayCount + kTraceBlock - 1) / kTraceBlock;
    const auto* dNodes = reinterpret_cast<const typename NodeOf<W>::type*>(dTree + h.nodeOffset);
    const unsigned char* dTri = dTree + h.triOffset;
    if (allHit) {
        bvhCountKernel<W, true><<<grid, kTraceBlock>>>(dNodes, dTri, h.sceneBox, dRays, rayCount, dStats);
    } else {
        bvhCountKernel<W, false><<<grid, kTraceBlock>>>(dNodes, dTri, h.sceneBox, dRays, rayCount, dStats);
    }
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
    bool collectStats = false;
    bool verifyHits = false;
    std::string sceneLabel = treePath;
    std::string csvPath;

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
        } else if (arg == "--stats") {
            collectStats = true;
        } else if (arg == "--verify") {
            verifyHits = true;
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
    if (rays.empty()) {
        std::fprintf(stderr, "%s: ray file is empty\n", rayPath.c_str());
        return EXIT_FAILURE;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const TreeHeader& h = tree.header();
    const uint32_t rayCount = static_cast<uint32_t>(rays.size());

    unsigned char* dTree = nullptr;
    Ray* dRays = nullptr;
    Hit* dHits = nullptr;
    CUDA_CHECK(cudaMalloc(&dTree, tree.bytes.size()));
    CUDA_CHECK(cudaMalloc(&dRays, rays.size() * sizeof(Ray)));
    CUDA_CHECK(cudaMalloc(&dHits, rays.size() * sizeof(Hit)));
    CUDA_CHECK(cudaMemcpy(dTree, tree.bytes.data(), tree.bytes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dRays, rays.data(), rays.size() * sizeof(Ray), cudaMemcpyHostToDevice));

    for (int w = 0; w < warmup; ++w) {
        if (h.width == 2) launchTrace<2>(dTree, h, dRays, rayCount, dHits, allHit);
        else launchTrace<4>(dTree, h, dRays, rayCount, dHits, allHit);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));

    std::vector<double> iterMs(static_cast<std::size_t>(iters), 0.0);
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaEventRecord(evStart));
        if (h.width == 2) launchTrace<2>(dTree, h, dRays, rayCount, dHits, allHit);
        else launchTrace<4>(dTree, h, dRays, rayCount, dHits, allHit);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
        iterMs[static_cast<std::size_t>(it)] = double(ms);
    }

    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));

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
        if (h.width == 2) launchCount<2>(dTree, h, dRays, rayCount, dStats, allHit);
        else launchCount<4>(dTree, h, dRays, rayCount, dStats, allHit);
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
    for (const Hit& g : hostHits) {
        if (g.triId != UINT32_MAX) ++hitCount;
    }

    if (verifyHits) {
        for (uint32_t i = 0; i < rayCount; ++i) {
            const Hit c = h.width == 2 ? cpuRef<2>(tree, rays[i], allHit) : cpuRef<4>(tree, rays[i], allHit);
            const Hit& g = hostHits[i];
            const bool sameHit = (g.triId == UINT32_MAX) == (c.triId == UINT32_MAX);
            if (!sameHit || std::fabs(g.t - c.t) > 1e-4f * std::fmax(1.0f, std::fabs(c.t))) {
                if (mismatches < 10) {
                    std::fprintf(stderr, "ray %u: GPU t=%.9g tri=%u, CPU t=%.9g tri=%u\n", i, g.t, g.triId, c.t,
                                 c.triId);
                }
                ++mismatches;
            }
        }
    }

    CUDA_CHECK(cudaFree(dTree));
    CUDA_CHECK(cudaFree(dRays));
    CUDA_CHECK(cudaFree(dHits));

    std::printf("%s | %s (%s, width %u, %zu B) | %u %s rays (%s): %.3f ms +/- %.3f ms (%.2f Mrays/s), %u hits\n",
                prop.name, treePath.c_str(), treeKindStr(h.treeKind), h.width, tree.bytes.size(), rayCount,
                rayKindStr(rh.rayKind), allHit ? "all-hit" : "closest-hit", meanMs, stdMs, mraysPerSec, hitCount);
    if (collectStats) {
        std::printf("  Counters per ray: %.2f boxes visited, %.2f triangles tested\n", meanBoxes, meanTris);
    }
    if (verifyHits) {
        std::printf("  CPU verification: %u mismatches\n", mismatches);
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
                      h.nodeCount, tree.bytes.size(), rayKindStr(rh.rayKind), allHit ? "all" : "closest", rayCount,
                      warmup, iters, meanMs, minMs, stdMs, mraysPerSec, meanBoxes, meanTris, mismatches);
        out << buf;
    }

    return mismatches > 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
