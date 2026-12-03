#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "bvh_io.h"
#include "collapse.h"
#include "compact_node.h"
#include "obj_loader.h"
#include "sah_builder.h"
#include "terminal_output.h"

namespace {

void printUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s <mesh.obj | in_sah2.bvh | --t8> <out.bvh> [options]\n"
                 "options:\n"
                 "  --kind sah2|sah4|msah4|mem4   Tree kind to emit (default: sah2)\n"
                 "  --tau <float>                 Cache threshold tau for mem4 (default: 0.01)\n"
                 "  --eval-tau <float>            Tau used when printing/logging E_mem (default: --tau or 0.01)\n"
                 "  --max-leaf <1..15>            Max triangles in a collapsed 4-wide leaf (default: 8)\n"
                 "  --compact-node-cost          Cost 4-wide nodes as 64 bytes for compact GPU traversal\n"
                 "  --packed-triangle-cost       Cost leaves as aligned 40-byte triangles (msah4 or mem4)\n"
                 "  --p-trace <sah2.trace>        Measure P(n) from a 2-wide trace file\n"
                 "  --reuse-trace <sah2.trace>    Measure reuse while retaining the input probabilities\n"
                 "  --reuse-cache-mib <N>         Cost mem4 using LRU replay of the provided trace\n"
                 "  --reuse-ray-group <N>         Cost mem4 with one node fetch per group of N rays\n"
                 "  --reuse-weight <0..1>        Fraction of the measured node-only cache discount (default: 1)\n"
                 "  --triangle-test-cost <N>    Add N sector-equivalents per expected triangle test\n"
                 "  --box-test-cost <N>         Add N sector-equivalents per expected child box test\n"
                 "  --node-reuse-only          Charge full expected leaf traffic under mem4\n"
                 "  --split-overlap-weight <0..1>  Penalize overlapping binary child bounds (default: 0)\n"
                 "  --grid <Nx,Ny,Nz>             Tile input mesh as distinct translated geometry\n"
                 "  --grid-gap <float>            Gap fraction between tiled copies (default: 0.05)\n"
                 "  --t8-gadgets <N>              Gadget count when input is --t8 (default: 16)\n"
                 "  --t8-tris <K>                 Triangles per blob when input is --t8 (default: 20)\n"
                 "  --scene <label>               Scene name written to --stats-csv (default: input arg)\n"
                 "  --stats-csv <path>            Append tree metrics and cost summary to CSV\n",
                 prog);
}

bool endsWith(const std::string& s, const char* suffix) {
    const std::size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool parseGrid(const char* spec, uint32_t& nx, uint32_t& ny, uint32_t& nz) {
    unsigned long a = 0, b = 0, c = 0;
    char tail = '\0';
    if (std::sscanf(spec, "%lu,%lu,%lu%c", &a, &b, &c, &tail) != 3 &&
        std::sscanf(spec, "%lux%lux%lu%c", &a, &b, &c, &tail) != 3) {
        return false;
    }
    if (a == 0 || b == 0 || c == 0) return false;
    nx = static_cast<uint32_t>(a);
    ny = static_cast<uint32_t>(b);
    nz = static_cast<uint32_t>(c);
    return true;
}

const char* kindName(TreeKind kind) {
    switch (kind) {
        case TreeKind::BinarySah: return "sah2";
        case TreeKind::SahCollapse: return "sah4";
        case TreeKind::MsahCostCollapse: return "msah4";
        case TreeKind::MemoryAware: return "mem4";
        default: return "test";
    }
}

bool appendMetricsCsv(const std::string& csvPath, const std::string& sceneLabel, double evalTau,
                      const TreeMetrics& m, std::string& error) {
    bool writeHeader = false;
    {
        std::ifstream check(csvPath);
        writeHeader = !check.good() || check.peek() == std::ifstream::traits_type::eof();
    }
    std::ofstream out(csvPath, std::ios::app);
    if (!out) {
        error = "cannot open CSV " + csvPath;
        return false;
    }
    if (writeHeader) {
        out << "scene,kind,p_source,tau,eval_tau,width,tris,nodes,leaves,tri_sectors,total_sectors,"
               "total_bytes,bytes_per_tri,max_depth,mean_leaf_tris,max_leaf_tris,"
               "hist1,hist2,hist3,hist4,t5_eligible,t5_satisfied,"
               "sah_cost,msah_sectors,emem_sectors,uncached_sectors,cached_sectors\n";
    }
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "%s,%s,%s,%.8g,%.8g,%u,%u,%u,%u,%u,%llu,%llu,%.4f,%u,%.4f,%u,"
                  "%u,%u,%u,%u,%u,%u,%.6f,%.6f,%.6f,%.6f,%llu\n",
                  sceneLabel.c_str(), kindName(m.kind), m.pSource == PSource::Measured ? "measured" : "sa",
                  double(m.tau), evalTau, m.width, m.triCount, m.nodeCount, m.leafCount, m.triSectorCount,
                  (unsigned long long)m.totalSectors, (unsigned long long)m.totalBytes, m.bytesPerTri, m.maxDepth,
                  m.meanLeafTris, m.maxLeafTrisUsed, m.childHist[1], m.childHist[2], m.childHist[3], m.childHist[4],
                  m.t5EligibleNodes, m.t5SatisfiedNodes, m.sahCost, m.msahSectors, m.ememSectors, m.uncachedSectors,
                  (unsigned long long)m.cachedSectors);
    out << buf;
    return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    const std::string inputArg = argv[1];
    const std::string outputPath = argv[2];

    TreeKind targetKind = TreeKind::BinarySah;
    double tau = 0.01;
    bool hasEvalTau = false;
    double evalTau = 0.01;
    uint32_t maxLeaf = 8;
    bool compactNodeCost = false;
    bool packedTriangleCost = false;
    std::string pTracePath;
    std::string reuseTracePath;
    uint32_t reuseSectors = 0;
    uint32_t reuseRayGroup = 0;
    double reuseWeight = 1.0;
    double triangleTestCost = 0.0;
    double boxTestCost = 0.0;
    double splitOverlapWeight = 0.0;
    bool nodeReuseOnly = false;
    bool hasGrid = false;
    uint32_t gx = 1, gy = 1, gz = 1;
    float gridGap = 0.05f;
    uint32_t t8Gadgets = 16;
    uint32_t t8Tris = 20;
    std::string sceneLabel = inputArg;
    std::string statsCsvPath;

    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", flag);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };

        if (arg == "--kind") {
            const std::string k = needVal("--kind");
            if (k == "sah2") targetKind = TreeKind::BinarySah;
            else if (k == "sah4") targetKind = TreeKind::SahCollapse;
            else if (k == "msah4") targetKind = TreeKind::MsahCostCollapse;
            else if (k == "mem4") targetKind = TreeKind::MemoryAware;
            else {
                std::fprintf(stderr, "unknown --kind '%s'\n", k.c_str());
                return EXIT_FAILURE;
            }
        } else if (arg == "--tau") {
            tau = std::strtod(needVal("--tau"), nullptr);
        } else if (arg == "--eval-tau") {
            evalTau = std::strtod(needVal("--eval-tau"), nullptr);
            hasEvalTau = true;
        } else if (arg == "--max-leaf") {
            maxLeaf = static_cast<uint32_t>(std::strtoul(needVal("--max-leaf"), nullptr, 10));
        } else if (arg == "--compact-node-cost") {
            compactNodeCost = true;
        } else if (arg == "--packed-triangle-cost") {
            packedTriangleCost = true;
        } else if (arg == "--p-trace") {
            pTracePath = needVal("--p-trace");
        } else if (arg == "--reuse-trace") {
            reuseTracePath = needVal("--reuse-trace");
        } else if (arg == "--reuse-cache-mib") {
            char* end = nullptr;
            const auto mib = std::strtoul(needVal("--reuse-cache-mib"), &end, 10);
            constexpr uint32_t sectorsPerMiB = (1u << 20) / kSectorBytes;
            if (*end || mib == 0 || mib > UINT32_MAX / sectorsPerMiB) {
                std::fprintf(stderr, "--reuse-cache-mib requires a positive integral capacity\n");
                return EXIT_FAILURE;
            }
            reuseSectors = static_cast<uint32_t>(mib) * sectorsPerMiB;
        } else if (arg == "--reuse-ray-group") {
            char* end = nullptr;
            const char* value = needVal("--reuse-ray-group");
            const auto rays = std::strtoul(value, &end, 10);
            if (*value < '0' || *value > '9' || *end || rays == 0 || rays > UINT32_MAX) {
                std::fprintf(stderr, "--reuse-ray-group requires a positive 32-bit integer\n");
                return EXIT_FAILURE;
            }
            reuseRayGroup = static_cast<uint32_t>(rays);
        } else if (arg == "--reuse-weight") {
            char* end = nullptr;
            const char* value = needVal("--reuse-weight");
            reuseWeight = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(reuseWeight) || reuseWeight < 0.0 || reuseWeight > 1.0) {
                std::fprintf(stderr, "--reuse-weight requires a finite value in [0, 1]\n");
                return EXIT_FAILURE;
            }
        } else if (arg == "--triangle-test-cost" || arg == "--box-test-cost") {
            char* end = nullptr;
            const char* value = needVal(arg.c_str());
            const double cost = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(cost) || cost < 0.0) {
                std::fprintf(stderr, "%s requires a finite non-negative value\n", arg.c_str());
                return EXIT_FAILURE;
            }
            if (arg == "--triangle-test-cost") triangleTestCost = cost;
            else boxTestCost = cost;
        } else if (arg == "--node-reuse-only") {
            nodeReuseOnly = true;
        } else if (arg == "--split-overlap-weight") {
            char* end = nullptr;
            const char* value = needVal("--split-overlap-weight");
            splitOverlapWeight = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(splitOverlapWeight) ||
                splitOverlapWeight < 0.0 || splitOverlapWeight > 1.0) {
                std::fprintf(stderr, "--split-overlap-weight requires a finite value in [0, 1]\n");
                return EXIT_FAILURE;
            }
        } else if (arg == "--grid") {
            if (!parseGrid(needVal("--grid"), gx, gy, gz)) {
                std::fprintf(stderr, "invalid --grid spec (expected Nx,Ny,Nz or NxxNyxNz)\n");
                return EXIT_FAILURE;
            }
            hasGrid = true;
        } else if (arg == "--grid-gap") {
            gridGap = std::strtof(needVal("--grid-gap"), nullptr);
        } else if (arg == "--t8-gadgets") {
            t8Gadgets = static_cast<uint32_t>(std::strtoul(needVal("--t8-gadgets"), nullptr, 10));
        } else if (arg == "--t8-tris") {
            t8Tris = static_cast<uint32_t>(std::strtoul(needVal("--t8-tris"), nullptr, 10));
        } else if (arg == "--scene") {
            sceneLabel = needVal("--scene");
        } else if (arg == "--stats-csv") {
            statsCsvPath = needVal("--stats-csv");
        } else {
            std::fprintf(stderr, "unknown option '%s'\n", arg.c_str());
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }
    if (compactNodeCost && targetKind == TreeKind::BinarySah) {
        std::fprintf(stderr, "--compact-node-cost requires a 4-wide collapse\n");
        return EXIT_FAILURE;
    }
    if (packedTriangleCost && targetKind != TreeKind::MsahCostCollapse && targetKind != TreeKind::MemoryAware) {
        std::fprintf(stderr, "--packed-triangle-cost requires --kind msah4 or mem4\n");
        return EXIT_FAILURE;
    }
    if (!reuseTracePath.empty() && (!pTracePath.empty() || !(reuseSectors || reuseRayGroup))) {
        std::fprintf(stderr, "--reuse-trace requires a reuse model and is exclusive with --p-trace\n");
        return EXIT_FAILURE;
    }
    const std::string& tracePath = reuseTracePath.empty() ? pTracePath : reuseTracePath;
    if (reuseSectors && (targetKind != TreeKind::MemoryAware || tracePath.empty())) {
        std::fprintf(stderr, "--reuse-cache-mib requires --kind mem4 and a binary trace\n");
        return EXIT_FAILURE;
    }
    if (reuseRayGroup && (reuseSectors || reuseTracePath.empty() || !nodeReuseOnly ||
                          targetKind != TreeKind::MemoryAware)) {
        std::fprintf(stderr, "--reuse-ray-group requires --kind mem4, --reuse-trace, and --node-reuse-only "
                             "and is exclusive with --reuse-cache-mib\n");
        return EXIT_FAILURE;
    }
    if ((triangleTestCost > 0.0 || boxTestCost > 0.0) &&
        targetKind != TreeKind::MemoryAware && targetKind != TreeKind::MsahCostCollapse) {
        std::fprintf(stderr, "work costs require --kind msah4 or mem4\n");
        return EXIT_FAILURE;
    }
    if (nodeReuseOnly && targetKind != TreeKind::MemoryAware) {
        std::fprintf(stderr, "--node-reuse-only requires --kind mem4\n");
        return EXIT_FAILURE;
    }
    if (reuseWeight != 1.0 && (!(reuseSectors || reuseRayGroup) || !nodeReuseOnly)) {
        std::fprintf(stderr, "--reuse-weight requires a measured reuse model and --node-reuse-only\n");
        return EXIT_FAILURE;
    }
    if (!hasEvalTau) evalTau = tau;

    std::string error;
    TreeFile binaryTree;

    if (endsWith(inputArg, ".bvh")) {
        if (hasGrid) {
            std::fprintf(stderr, "--grid requires a mesh input, not an existing .bvh\n");
            return EXIT_FAILURE;
        }
        if (splitOverlapWeight > 0.0) {
            std::fprintf(stderr, "--split-overlap-weight requires building a binary tree from triangles\n");
            return EXIT_FAILURE;
        }
        if (!readTree(inputArg, binaryTree, error)) {
            std::fprintf(stderr, "%s: %s\n", inputArg.c_str(), error.c_str());
            return EXIT_FAILURE;
        }
        if (binaryTree.header().width != 2) {
            std::fprintf(stderr, "%s: input .bvh must be a 2-wide binary tree\n", inputArg.c_str());
            return EXIT_FAILURE;
        }
    } else {
        std::vector<Triangle> triangles;
        if (inputArg == "--t8") {
            triangles = makeT8Scene(t8Gadgets, t8Tris, 42);
        } else if (!loadObj(inputArg, triangles, error)) {
            std::fprintf(stderr, "%s: %s\n", inputArg.c_str(), error.c_str());
            return EXIT_FAILURE;
        }
        if (hasGrid) {
            std::vector<Triangle> tiled;
            if (!tileTriangles(triangles, gx, gy, gz, gridGap, tiled, error)) {
                std::fprintf(stderr, "%s: %s\n", inputArg.c_str(), error.c_str());
                return EXIT_FAILURE;
            }
            triangles.swap(tiled);
        }
        if (!buildBinarySah(triangles, binaryTree, error, splitOverlapWeight)) {
            std::fprintf(stderr, "%s: %s\n", inputArg.c_str(), error.c_str());
            return EXIT_FAILURE;
        }
    }

    ReuseProfile reuse;
    if (!tracePath.empty()) {
        TraceHeader th{};
        std::vector<TraceEvent> events;
        if (!readTrace(tracePath, th, events, error) ||
            (reuseSectors && !measureReuse(binaryTree, th, events, reuseSectors, reuse, error)) ||
            (reuseRayGroup && !measureRayGroupReuse(binaryTree, th, events, reuseRayGroup, reuse, error)) ||
            (!pTracePath.empty() && !applyMeasuredP(binaryTree, th, events, error))) {
            std::fprintf(stderr, "%s: %s\n", tracePath.c_str(), error.c_str());
            return EXIT_FAILURE;
        }
    }

    // Evaluate T5 statistics on the 2-wide base tree so collapse runs preserve them too.
    const TreeMetrics baseMetrics = evaluateTree(binaryTree, evalTau);

    TreeFile finalTree;
    if (targetKind == TreeKind::BinarySah) {
        finalTree = std::move(binaryTree);
    } else {
        CollapseOptions opts{};
        opts.kind = targetKind;
        opts.tau = tau;
        opts.maxLeafTris = maxLeaf;
        opts.triangleTestCost = triangleTestCost;
        opts.boxTestCost = boxTestCost;
        opts.cacheLeaves = !nodeReuseOnly;
        opts.packedTriangleCost = packedTriangleCost;
        opts.reuseWeight = reuseWeight;
        if (reuseSectors || reuseRayGroup) opts.reuse = &reuse;
        if (compactNodeCost) opts.nodeSectors = sizeof(CompactNode4) / kSectorBytes;
        if (!collapseToWide4(binaryTree, opts, finalTree, error)) {
            std::fprintf(stderr, "collapse failed: %s\n", error.c_str());
            return EXIT_FAILURE;
        }
    }

    if (!writeTree(outputPath, finalTree, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }

    TreeMetrics m = evaluateTree(finalTree, evalTau);
    m.t5EligibleNodes = baseMetrics.t5EligibleNodes;
    m.t5SatisfiedNodes = baseMetrics.t5SatisfiedNodes;

    terminal::printHeading("BVH build");
    std::printf("  Output        %s\n", outputPath.c_str());
    std::printf("  Layout        %s, %u-wide, depth %u\n", kindName(m.kind), m.width, m.maxDepth);
    std::printf("  Geometry      %s triangles, %s nodes, %s leaves\n",
                terminal::formatCount(m.triCount).c_str(), terminal::formatCount(m.nodeCount).c_str(),
                terminal::formatCount(m.leafCount).c_str());
    std::printf("  Size          %s (%.1f B/triangle)\n",
                terminal::formatBytes(m.totalBytes).c_str(), m.bytesPerTri);
    std::printf("  Leaf size     %.2f triangles on average, %u max\n", m.meanLeafTris, m.maxLeafTrisUsed);
    std::printf("  Child counts  1: %s   2: %s   3: %s   4: %s\n",
                terminal::formatCount(m.childHist[1]).c_str(), terminal::formatCount(m.childHist[2]).c_str(),
                terminal::formatCount(m.childHist[3]).c_str(), terminal::formatCount(m.childHist[4]).c_str());
    if (m.t5EligibleNodes > 0) {
        std::printf("  Binary T5     %s/%s (%.1f%%) meet SA(c1) + SA(c2) > SA(p)\n",
                    terminal::formatCount(m.t5SatisfiedNodes).c_str(), terminal::formatCount(m.t5EligibleNodes).c_str(),
                    100.0 * double(m.t5SatisfiedNodes) / double(m.t5EligibleNodes));
    }
    std::printf("  Cost model    %s probabilities, eval tau %.6g\n",
                m.pSource == PSource::Measured ? "Measured" : "Surface-area", evalTau);
    std::printf("                SAH %.3f, MSAH %.3f sectors, E_mem %.3f sectors\n",
                m.sahCost, m.msahSectors, m.ememSectors);
    std::printf("                %.3f uncached sectors, %s cached sectors (%s)\n",
                m.uncachedSectors, terminal::formatCount(m.cachedSectors).c_str(),
                terminal::formatBytes(m.cachedSectors * kSectorBytes).c_str());

    if (!statsCsvPath.empty()) {
        if (!appendMetricsCsv(statsCsvPath, sceneLabel, evalTau, m, error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
