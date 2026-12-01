#pragma once

// Bottom-up dynamic program (Ylitie et al. 2017) collapsing a 2-wide binary
// BVH into an optimal 4-wide BVH under SAH, MSAH-cost, or our memory-aware
// objective E_mem(T, tau) = sum_n s(n) * min(P(n), tau) (Theorem T6), plus
// lexicographic sector tie-breaking (Theorem T1b) and tree cost evaluation.

#include <cstdint>
#include <string>
#include <vector>

#include "bvh_io.h"

struct ReuseProfile {
    std::vector<float> nodeMissFraction;
    std::vector<float> leafMissFraction;
};

struct CollapseOptions {
    TreeKind kind = TreeKind::MemoryAware;  // SahCollapse, MsahCostCollapse, or MemoryAware
    double tau = 0.01;                      // Used when kind == MemoryAware
    uint32_t maxLeafTris = 8;               // Max triangles in a merged leaf (1..15)
    double sahTraversalCost = 1.0;          // Node visit weight for SahCollapse
    double sahIntersectionCost = 1.0;       // Per-triangle weight for SahCollapse
    uint32_t nodeSectors = sizeof(Node4) / kSectorBytes;  // GPU representation used by the cost model
    double triangleTestCost = 0.0;          // Additional expected work cost in sector-equivalents
    const ReuseProfile* reuse = nullptr;    // Optional binary-trace reuse estimate for MemoryAware
    double boxTestCost = 0.0;               // Additional child-box work cost in sector-equivalents
    bool cacheLeaves = true;               // Set false to apply the cache discount only to internal nodes
    bool packedTriangleCost = false;       // Model aligned or grouped 40-byte triangles in MSAH and mem4
    double reuseWeight = 1.0;              // Fraction of the measured node-only cache discount to apply
};

bool measureReuse(const TreeFile& binaryTree, const TraceHeader& traceHeader,
                  const std::vector<TraceEvent>& events, uint32_t capacitySectors,
                  ReuseProfile& profile, std::string& error);

// Charge the first visit to each entry per contiguous group of submitted rays.
bool measureRayGroupReuse(const TreeFile& binaryTree, const TraceHeader& traceHeader,
                          const std::vector<TraceEvent>& events, uint32_t raysPerGroup,
                          ReuseProfile& profile, std::string& error);

// Rewrites the P values stored in a 2-wide tree from a node-access trace
// recorded on that same 2-wide tree (sets header pSource = Measured).
bool applyMeasuredP(TreeFile& binaryTree, const TraceHeader& traceHeader, const std::vector<TraceEvent>& events,
                    std::string& error);

// Collapses a validated 2-wide tree into a 4-wide tree using exact bottom-up DP.
bool collapseToWide4(const TreeFile& binaryTree, const CollapseOptions& opts, TreeFile& out, std::string& error);

struct TreeMetrics {
    uint32_t width = 0;
    TreeKind kind = TreeKind::BinarySah;
    PSource pSource = PSource::SurfaceArea;
    float tau = 0.0f;

    uint32_t triCount = 0;
    uint32_t nodeCount = 0;
    uint32_t leafCount = 0;
    uint32_t triSectorCount = 0;
    uint64_t totalSectors = 0;  // Node sectors + leaf sectors
    uint64_t totalBytes = 0;    // Full .bvh file size
    double bytesPerTri = 0.0;
    uint32_t maxDepth = 0;
    uint32_t maxLeafTrisUsed = 0;
    double meanLeafTris = 0.0;

    // T1: internal node child-count histogram (indices 1..4).
    uint32_t childHist[5] = {0, 0, 0, 0, 0};

    // T5 (computed on 2-wide trees): internal nodes whose two children are both
    // internal, and how many satisfy P(c1) + P(c2) > P(p).
    uint32_t t5EligibleNodes = 0;
    uint32_t t5SatisfiedNodes = 0;

    // Cost evaluator (using the P values stored in `tree` and `evalTau`).
    double sahCost = 0.0;          // sum_internal P(n) + sum_leaf k * P(leaf)
    double msahSectors = 0.0;      // sum_{nodes, leaves} s(x) * P(x)
    double ememSectors = 0.0;      // sum_{nodes, leaves} s(x) * min(P(x), evalTau)
    double uncachedSectors = 0.0;  // sum_{P(x) < evalTau} s(x) * P(x)
    uint64_t cachedSectors = 0;    // C(evalTau) = sum_{P(x) >= evalTau} s(x)
};

// Evaluates structural statistics (T1, T5) and analytical costs (SAH, MSAH,
// E_mem at `evalTau`) for any 2-wide or 4-wide tree.
TreeMetrics evaluateTree(const TreeFile& tree, double evalTau);
