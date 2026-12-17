#include "collapse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "packed_triangles.h"
#include "sector_cache.h"

namespace {

constexpr int kMaxWide4Depth = (kMaxStack - 1) / 3;  // 21 internal levels

struct BNode {
    Box box{};
    double p = 0.0;
    double missFraction = 1.0;
    int left = -1;
    int right = -1;
    uint32_t firstTri = 0;
    uint32_t triCount = 0;
};

// Flattens a validated 2-wide TreeFile into pre-order BNode records (where
// parent < left and parent < right, so reverse index order is post-order).
void extractBinaryTree(const TreeFile& tree, const ReuseProfile* reuse, std::vector<BNode>& bnodes,
                       std::vector<Triangle>& orderedTris) {
    const TreeHeader& h = tree.header();
    const Node2* nodes = tree.nodes<2>();
    const unsigned char* triSec = tree.triSection();

    bnodes.reserve(std::size_t(h.nodeCount) * 2 + 1);
    orderedTris.reserve(h.triCount);

    auto appendLeaf = [&](const Box& box, double p, uint32_t ref) -> int {
        const int idx = static_cast<int>(bnodes.size());
        BNode b{};
        b.box = box;
        b.p = p;
        if (reuse) b.missFraction = reuse->leafMissFraction[refLeafSector(ref)];
        b.firstTri = static_cast<uint32_t>(orderedTris.size());
        b.triCount = refLeafCount(ref);
        const Triangle* t = reinterpret_cast<const Triangle*>(triSec + uint64_t(refLeafSector(ref)) * kSectorBytes);
        orderedTris.insert(orderedTris.end(), t, t + b.triCount);
        bnodes.push_back(b);
        return idx;
    };

    // Tiny single-leaf scene: root Node2 wraps one leaf in slot 0 and empty slot 1.
    if (refIsEmpty(nodes[0].child[1]) && refIsLeaf(nodes[0].child[0])) {
        appendLeaf(nodes[0].box[0], double(nodes[0].p[0]), nodes[0].child[0]);
        return;
    }

    auto buildRec = [&](auto& self, uint32_t n2Idx, const Box& box, double p) -> int {
        const int idx = static_cast<int>(bnodes.size());
        bnodes.emplace_back();
        const Node2& n2 = nodes[n2Idx];
        const uint32_t firstTri = static_cast<uint32_t>(orderedTris.size());

        int childIdx[2] = {-1, -1};
        int used = 0;
        for (int c = 0; c < 2; ++c) {
            const uint32_t ref = n2.child[c];
            if (refIsEmpty(ref)) break;
            ++used;
            if (refIsLeaf(ref)) {
                childIdx[c] = appendLeaf(n2.box[c], double(n2.p[c]), ref);
            } else {
                childIdx[c] = self(self, refNode(ref), n2.box[c], double(n2.p[c]));
            }
        }

        // Handle degenerate 1-child internal Node2 by collapsing pass-through.
        if (used == 1) {
            BNode single = bnodes[childIdx[0]];
            single.box = box;
            single.p = p;
            if (reuse) single.missFraction = reuse->nodeMissFraction[n2Idx];
            bnodes[idx] = single;
            return idx;
        }

        BNode b{};
        b.box = box;
        b.p = p;
        if (reuse) b.missFraction = reuse->nodeMissFraction[n2Idx];
        b.left = childIdx[0];
        b.right = childIdx[1];
        b.firstTri = firstTri;
        b.triCount = static_cast<uint32_t>(orderedTris.size()) - firstTri;
        bnodes[idx] = b;
        return idx;
    };

    buildRec(buildRec, 0, h.sceneBox, double(h.rootP));
}

struct CostModel {
    const CollapseOptions& opts;

    uint64_t modeledLeafSectors(uint32_t triangleCount) const {
        if (!opts.packedTriangleCost) return leafSectors(triangleCount);
        return (sizeof(PackedTriangle) * triangleCount + kSectorBytes - 1) / kSectorBytes;
    }

    double expectedMissVisits(const BNode& node) const {
        if (!opts.reuse) return std::min(node.p, opts.tau);
        const double miss = node.missFraction;
        return node.p * (miss + (1.0 - opts.reuseWeight) * (1.0 - miss));
    }

    double nodeCost(const BNode& node, int children) const {
        const double work = opts.boxTestCost * children * node.p;
        switch (opts.kind) {
            case TreeKind::SahCollapse:
                return opts.sahTraversalCost * node.p;
            case TreeKind::MsahCostCollapse:
                return opts.nodeSectors * node.p + work;
            case TreeKind::MemoryAware:
            default:
                return opts.nodeSectors * expectedMissVisits(node) + work;
        }
    }

    double leafCost(const BNode& node) const {
        const uint64_t sec = modeledLeafSectors(node.triCount);
        const double tests = node.triCount * node.p;
        const double work = opts.triangleTestCost * tests;
        switch (opts.kind) {
            case TreeKind::SahCollapse:
                return opts.sahIntersectionCost * tests;
            case TreeKind::MsahCostCollapse:
                return double(sec) * node.p + work;
            case TreeKind::MemoryAware:
            default:
                return double(sec) * (opts.cacheLeaves ? expectedMissVisits(node) : node.p) + work;
        }
    }
};

struct DpEntry {
    double cost = std::numeric_limits<double>::infinity();
    uint64_t sectors = UINT64_MAX;
    int height4 = kMaxWide4Depth + 10;
    uint8_t splitLeft = 0;  // For j in 2..4: slots given to left child (1..j-1)
    uint8_t makeNodeK = 0;  // For j == 1: 0 = make leaf, 2..4 = make Node4 with k children

    bool valid() const { return std::isfinite(cost); }
};

bool isBetter(const DpEntry& a, const DpEntry& b) {
    if (!a.valid()) return false;
    if (!b.valid()) return true;
    const double scale = std::max(1.0, std::min(std::fabs(a.cost), std::fabs(b.cost)));
    if (std::fabs(a.cost - b.cost) > 1e-12 * scale) return a.cost < b.cost;
    if (a.sectors != b.sectors) return a.sectors < b.sectors;
    return a.height4 < b.height4;
}

// A collapse exposes one to four slots to its parent. Store just those four
// choices, with the same one-based indexing as the split recurrence.
struct DpRow {
    DpEntry choices[4];
    DpEntry& operator[](int slots) { return choices[slots - 1]; }
    const DpEntry& operator[](int slots) const { return choices[slots - 1]; }
};

// The fast solver keeps a single row per binary node. The bounded fallback
// keeps one row for each possible remaining height, from 0 to 20.
template <std::size_t Levels>
using DpTable = std::vector<std::array<DpRow, Levels>>;

DpEntry bestNode(const BNode& b, const CostModel& model, const DpRow* children, bool root) {
    DpEntry best{};
    if (b.left < 0 || b.triCount <= model.opts.maxLeafTris) {
        best.cost = model.leafCost(b);
        best.sectors = model.modeledLeafSectors(b.triCount);
        best.height4 = 0;
        if (root) {
            // Even a single leaf needs a root Node4 in the file.
            best.cost += model.nodeCost(b, 1);
            best.sectors += model.opts.nodeSectors;
            best.height4 = 1;
            best.makeNodeK = 1;
        }
    }
    if (b.left < 0 || !children) return best;
    for (int k = 2; k <= 4; ++k) {
        const auto& sub = (*children)[k];
        if (!sub.valid()) continue;
        DpEntry internal{};
        internal.cost = model.nodeCost(b, k) + sub.cost;
        internal.sectors = model.opts.nodeSectors + sub.sectors;
        internal.height4 = 1 + sub.height4;
        internal.makeNodeK = static_cast<uint8_t>(k);
        if (isBetter(internal, best)) best = internal;
    }
    return best;
}

template <std::size_t Levels>
DpEntry solveCollapse(const std::vector<BNode>& bnodes, const CostModel& model, DpTable<Levels>& dp) {
    for (int u = static_cast<int>(bnodes.size()) - 1; u >= 0; --u) {
        const BNode& b = bnodes[u];
        for (std::size_t h = 0; h < Levels; ++h) {
            auto& row = dp[u][h];
            if (b.left >= 0) {
                for (int j = 2; j <= 4; ++j) {
                    for (int a = 1; a < j; ++a) {
                        const auto& dl = dp[b.left][h][a];
                        const auto& dr = dp[b.right][h][j - a];
                        if (!dl.valid() || !dr.valid()) continue;
                        DpEntry cand{};
                        cand.cost = dl.cost + dr.cost;
                        cand.sectors = dl.sectors + dr.sectors;
                        cand.height4 = std::max(dl.height4, dr.height4);
                        cand.splitLeft = static_cast<uint8_t>(a);
                        if (isBetter(cand, row[j])) row[j] = cand;
                    }
                }
            }
            if (u == 0) continue;
            // Only making a Node4 consumes a level. At budget zero only a
            // leaf can occupy a single slot, but wider splits are still legal.
            const DpRow* children = &row;
            if constexpr (Levels > 1) children = h == 0 ? nullptr : &dp[u][h - 1];
            row[1] = bestNode(b, model, children, false);
        }
    }
    return bestNode(bnodes[0], model, &dp[0].back(), true);
}

template <std::size_t Levels>
bool emitCollapse(const std::vector<BNode>& bnodes, const std::vector<Triangle>& orderedTris,
                  const DpTable<Levels>& dp, uint8_t rootK, std::vector<Node4>& outNodes,
                  std::vector<unsigned char>& outTriSec) {
    auto emitLeaf = [&](int u) -> uint32_t {
        const BNode& b = bnodes[u];
        const std::size_t offset = outTriSec.size();
        const std::size_t sector = offset / kSectorBytes;
        if (sector > kMaxLeafSector) return kEmptyRef;
        outTriSec.resize(offset + std::size_t(leafSectors(b.triCount)) * kSectorBytes, 0);
        std::memcpy(outTriSec.data() + offset, &orderedTris[b.firstTri], b.triCount * sizeof(Triangle));
        return makeLeafRef(static_cast<uint32_t>(sector), b.triCount);
    };

    auto collectSlots = [&](auto& self, int u, int j, int h, int* slots) -> void {
        if (j == 1) {
            slots[0] = u;
            return;
        }
        const int a = dp[u][h][j].splitLeft;
        self(self, bnodes[u].left, a, h, slots);
        self(self, bnodes[u].right, j - a, h, slots + a);
    };

    auto emitNode = [&](auto& self, int u, int k, int h) -> uint32_t {
        const uint32_t idx = static_cast<uint32_t>(outNodes.size());
        outNodes.emplace_back();
        Node4 node{};
        for (auto& child : node.child) child = kEmptyRef;

        int kids[4];
        collectSlots(collectSlots, u, k, h, kids);
        for (int c = 0; c < k; ++c) {
            const int cu = kids[c];
            node.box[c] = bnodes[cu].box;
            node.p[c] = static_cast<float>(bnodes[cu].p);
            const uint8_t subK = k == 1 ? 0 : dp[cu][h][1].makeNodeK;
            node.child[c] = subK == 0 ? emitLeaf(cu) : self(self, cu, subK, Levels == 1 ? 0 : h - 1);
            if (node.child[c] == kEmptyRef) return kEmptyRef;
        }
        outNodes[idx] = node;
        return idx;
    };

    return emitNode(emitNode, 0, rootK, Levels - 1) != kEmptyRef;
}

// Keep the temporary binary nodes, triangles and DP tables out of the
// serialization step, which allocates another buffer for the final tree.
bool buildWideNodes(const TreeFile& binaryTree, const CollapseOptions& opts, std::vector<Node4>& nodes4,
                    std::vector<unsigned char>& triSec, std::string& error) {
    std::vector<BNode> bnodes;
    std::vector<Triangle> orderedTris;
    extractBinaryTree(binaryTree, opts.reuse, bnodes, orderedTris);
    const CostModel model{opts};
    auto emit = [&](const auto& dp, const DpEntry& root) {
        if (root.valid() && emitCollapse(bnodes, orderedTris, dp, root.makeNodeK, nodes4, triSec)) return true;
        error = "collapsed 4-wide tree exceeded format depth or sector limits";
        return false;
    };

    {
        DpTable<1> dp(bnodes.size());
        const auto root = solveCollapse(bnodes, model, dp);
        if (!root.valid()) {
            error = "failed to find a valid 4-wide collapse";
            return false;
        }
        if (root.height4 <= kMaxWide4Depth) return emit(dp, root);
    }

    DpTable<kMaxWide4Depth> dp(bnodes.size());
    const auto root = solveCollapse(bnodes, model, dp);
    return emit(dp, root);
}

template <int W>
void evaluateTyped(const TreeFile& tree, double evalTau, TreeMetrics& m) {
    const TreeHeader& h = tree.header();
    const auto* nodes = tree.nodes<W>();
    const uint64_t nodeSec = h.nodeBytes / kSectorBytes;

    auto addItem = [&](uint64_t sec, double p, bool isNode, uint32_t leafTris) {
        m.totalSectors += sec;
        if (isNode) {
            m.sahCost += p;
        } else {
            m.sahCost += double(leafTris) * p;
        }
        m.msahSectors += double(sec) * p;
        m.ememSectors += double(sec) * std::min(p, evalTau);
        if (p >= evalTau) {
            m.cachedSectors += sec;
        } else {
            m.uncachedSectors += double(sec) * p;
        }
    };

    struct Frame {
        uint32_t idx;
        double p;
        uint32_t depth;
    };
    std::vector<Frame> stack{{0, double(h.rootP), 1}};
    uint64_t totalLeafTris = 0;

    while (!stack.empty()) {
        const Frame cur = stack.back();
        stack.pop_back();
        m.maxDepth = std::max(m.maxDepth, cur.depth);
        addItem(nodeSec, cur.p, true, 0);

        const auto& node = nodes[cur.idx];
        int used = 0;
        for (int c = 0; c < W; ++c) {
            const uint32_t ref = node.child[c];
            if (refIsEmpty(ref)) break;
            ++used;
            const double cp = double(node.p[c]);
            if (refIsLeaf(ref)) {
                const uint32_t k = refLeafCount(ref);
                ++m.leafCount;
                totalLeafTris += k;
                m.maxLeafTrisUsed = std::max(m.maxLeafTrisUsed, k);
                addItem(leafSectors(k), cp, false, k);
            } else {
                stack.push_back({refNode(ref), cp, cur.depth + 1});
            }
        }
        if (used >= 1 && used <= 4) ++m.childHist[used];

        if constexpr (W == 2) {
            if (used == 2 && !refIsLeaf(node.child[0]) && !refIsLeaf(node.child[1])) {
                ++m.t5EligibleNodes;
                // Check SA(c1) + SA(c2) > SA(parent) directly from stored P values (or box areas).
                if (double(node.p[0]) + double(node.p[1]) > cur.p) ++m.t5SatisfiedNodes;
            }
        }
    }
    m.meanLeafTris = m.leafCount > 0 ? double(totalLeafTris) / double(m.leafCount) : 0.0;
}

struct ReuseTraceSections {
    explicit ReuseTraceSections(const TreeHeader& header)
        : nodeStart(static_cast<uint32_t>(header.nodeOffset / kSectorBytes)),
          triStart(static_cast<uint32_t>(header.triOffset / kSectorBytes)),
          end(triStart + header.triSectorCount), nodeSectors(header.nodeBytes / kSectorBytes) {}

    template <class Counts>
    Counts* countsFor(const TraceEvent& event, std::vector<Counts>& nodes, std::vector<Counts>& leaves) const {
        const uint32_t first = event.firstSector;
        if (event.kind == uint8_t(AccessKind::Node) && first >= nodeStart && first < triStart &&
            (first - nodeStart) % nodeSectors == 0 && event.sectorCount == nodeSectors) {
            const uint32_t node = (first - nodeStart) / nodeSectors;
            if (node < nodes.size()) return &nodes[node];
        } else if (event.kind == uint8_t(AccessKind::TriBlock) && first >= triStart && first < end &&
                   event.sectorCount > 0 && event.sectorCount <= end - first) {
            return &leaves[first - triStart];
        }
        return nullptr;
    }

    const uint32_t nodeStart;
    const uint32_t triStart;
    const uint32_t end;
    const uint32_t nodeSectors;
};

}  // namespace

bool measureReuse(const TreeFile& binaryTree, const TraceHeader& traceHeader,
                  const std::vector<TraceEvent>& events, uint32_t capacitySectors,
                  ReuseProfile& profile, std::string& error) {
    if (!validateTree(binaryTree, error)) return false;
    const TreeHeader& h = binaryTree.header();
    if (h.width != 2 || traceHeader.width != 2 || traceHeader.rayCount == 0) {
        error = "cache reuse requires a nonempty ray set traced on the binary tree";
        return false;
    }

    const ReuseTraceSections sections(h);
    SectorCache cache(sections.end, capacitySectors);
    struct Counts { uint64_t accesses = 0, misses = 0; };
    std::vector<Counts> nodeCounts(h.nodeCount);
    std::vector<Counts> leafCounts(h.triSectorCount);

    for (const TraceEvent& event : events) {
        Counts* counts = sections.countsFor(event, nodeCounts, leafCounts);
        if (!counts || event.ray >= traceHeader.rayCount) {
            error = "cache reuse trace event does not match the binary tree";
            return false;
        }
        const uint32_t first = event.firstSector;
        counts->accesses += event.sectorCount;
        for (uint32_t sector = first; sector < first + event.sectorCount; ++sector) {
            if (!cache.touch(sector)) ++counts->misses;
        }
    }

    auto fractions = [](const std::vector<Counts>& counts) {
        std::vector<float> missFractions;
        missFractions.reserve(counts.size());
        for (const Counts& block : counts) {
            missFractions.push_back(block.accesses ? float(double(block.misses) / double(block.accesses)) : 1.0f);
        }
        return missFractions;
    };
    profile = {fractions(nodeCounts), fractions(leafCounts)};
    error.clear();
    return true;
}

bool measureRayGroupReuse(const TreeFile& binaryTree, const TraceHeader& traceHeader,
                          const std::vector<TraceEvent>& events, uint32_t raysPerGroup,
                          ReuseProfile& profile, std::string& error) {
    if (!validateTree(binaryTree, error)) return false;
    const TreeHeader& h = binaryTree.header();
    if (h.width != 2 || traceHeader.width != 2 || traceHeader.rayCount == 0 ||
        traceHeader.mode != uint32_t(TraceMode::ClosestHit) || raysPerGroup == 0) {
        error = "ray-group reuse requires a positive group size and a nonempty closest-hit binary trace";
        return false;
    }

    const ReuseTraceSections sections(h);
    struct Counts { uint64_t events = 0; uint32_t groups = 0, lastGroup = UINT32_MAX; };
    std::vector<Counts> nodeCounts(h.nodeCount);
    std::vector<Counts> leafCounts(h.triSectorCount);

    // An event must match a leaf's starting sector and sector count. A file
    // can refer to the same starting sector with more than one leaf size.
    static_assert(kMaxLeafTris * sizeof(Triangle) <= 31 * kSectorBytes);
    std::vector<uint32_t> leafSectorCounts(h.triSectorCount);
    const auto* nodes = binaryTree.nodes<2>();
    for (uint32_t i = 0; i < h.nodeCount; ++i) {
        for (uint32_t ref : nodes[i].child) {
            if (refIsLeaf(ref) && !refIsEmpty(ref)) {
                leafSectorCounts[refLeafSector(ref)] |= uint32_t{1} << leafSectors(refLeafCount(ref));
            }
        }
    }

    uint32_t previousRay = 0;
    for (const TraceEvent& event : events) {
        Counts* counts = sections.countsFor(event, nodeCounts, leafCounts);
        if (!counts || event.ray >= traceHeader.rayCount || event.reserved != 0 ||
            (event.kind == uint8_t(AccessKind::TriBlock) &&
             (event.sectorCount >= 32 ||
              !(leafSectorCounts[event.firstSector - sections.triStart] & (uint32_t{1} << event.sectorCount))))) {
            error = "ray-group reuse trace event does not match the binary tree";
            return false;
        }
        if (event.ray < previousRay) {
            error = "ray-group reuse requires nondecreasing trace ray IDs";
            return false;
        }
        previousRay = event.ray;

        const uint32_t group = event.ray / raysPerGroup;
        ++counts->events;
        if (group != counts->lastGroup) {
            ++counts->groups;
            counts->lastGroup = group;
        }
    }

    auto fractions = [](const std::vector<Counts>& counts) {
        std::vector<float> missFractions;
        missFractions.reserve(counts.size());
        for (const Counts& entry : counts) {
            missFractions.push_back(entry.events ? float(double(entry.groups) / double(entry.events)) : 1.0f);
        }
        return missFractions;
    };
    profile = {fractions(nodeCounts), fractions(leafCounts)};
    error.clear();
    return true;
}

bool applyMeasuredP(TreeFile& binaryTree, const TraceHeader& traceHeader, const std::vector<TraceEvent>& events,
                    std::string& error) {
    if (!validateTree(binaryTree, error)) return false;
    TreeHeader h = binaryTree.header();
    if (h.width != 2) {
        error = "applyMeasuredP expects a 2-wide binary tree";
        return false;
    }
    if (traceHeader.width != 2) {
        error = "trace width does not match the 2-wide binary tree";
        return false;
    }
    if (traceHeader.rayCount == 0) {
        error = "cannot measure visit probabilities from an empty ray set";
        return false;
    }

    std::vector<uint32_t> nodeVisits(h.nodeCount, 0);
    std::vector<uint32_t> lastNodeRay(h.nodeCount, UINT32_MAX);
    std::vector<uint32_t> leafVisits(h.triSectorCount, 0);
    std::vector<uint32_t> lastLeafRay(h.triSectorCount, UINT32_MAX);

    const uint32_t triSector0 = static_cast<uint32_t>(h.triOffset / kSectorBytes);
    for (const TraceEvent& ev : events) {
        if (ev.kind == static_cast<uint8_t>(AccessKind::Node)) {
            const uint64_t byteOff = uint64_t(ev.firstSector) * kSectorBytes;
            if (byteOff < h.nodeOffset) continue;
            const uint64_t idx = (byteOff - h.nodeOffset) / h.nodeBytes;
            if (idx < h.nodeCount && lastNodeRay[idx] != ev.ray) {
                lastNodeRay[idx] = ev.ray;
                ++nodeVisits[idx];
            }
        } else if (ev.kind == static_cast<uint8_t>(AccessKind::TriBlock)) {
            if (ev.firstSector < triSector0) continue;
            const uint32_t rel = ev.firstSector - triSector0;
            if (rel < h.triSectorCount && lastLeafRay[rel] != ev.ray) {
                lastLeafRay[rel] = ev.ray;
                ++leafVisits[rel];
            }
        }
    }

    const double invRays = 1.0 / double(traceHeader.rayCount);
    h.rootP = static_cast<float>(double(nodeVisits[0]) * invRays);
    h.pSource = static_cast<uint32_t>(PSource::Measured);
    std::memcpy(binaryTree.bytes.data(), &h, sizeof(h));

    auto* nodes = reinterpret_cast<Node2*>(binaryTree.bytes.data() + h.nodeOffset);
    for (uint32_t i = 0; i < h.nodeCount; ++i) {
        for (int c = 0; c < 2; ++c) {
            const uint32_t ref = nodes[i].child[c];
            if (refIsEmpty(ref)) break;
            if (refIsLeaf(ref)) {
                nodes[i].p[c] = static_cast<float>(double(leafVisits[refLeafSector(ref)]) * invRays);
            } else {
                nodes[i].p[c] = static_cast<float>(double(nodeVisits[refNode(ref)]) * invRays);
            }
        }
    }
    return validateTree(binaryTree, error);
}

bool collapseToWide4(const TreeFile& binaryTree, const CollapseOptions& opts, TreeFile& out, std::string& error) {
    if (!validateTree(binaryTree, error)) return false;
    const TreeHeader& bh = binaryTree.header();
    if (bh.width != 2) {
        error = "collapseToWide4 requires a 2-wide input tree";
        return false;
    }
    if (opts.kind != TreeKind::SahCollapse && opts.kind != TreeKind::MsahCostCollapse &&
        opts.kind != TreeKind::MemoryAware) {
        error = "invalid 4-wide collapse TreeKind";
        return false;
    }
    if (opts.maxLeafTris == 0 || opts.maxLeafTris > kMaxLeafTris) {
        error = "maxLeafTris must be in 1..15";
        return false;
    }
    if (opts.nodeSectors == 0) {
        error = "nodeSectors must be positive";
        return false;
    }
    if (opts.packedTriangleCost && opts.kind == TreeKind::SahCollapse) {
        error = "packed triangle costs require an MSAH or memory-aware collapse";
        return false;
    }
    if (!std::isfinite(opts.triangleTestCost) || opts.triangleTestCost < 0.0) {
        error = "triangleTestCost must be finite and non-negative";
        return false;
    }
    if (!std::isfinite(opts.boxTestCost) || opts.boxTestCost < 0.0) {
        error = "boxTestCost must be finite and non-negative";
        return false;
    }
    if (opts.reuse && (opts.kind != TreeKind::MemoryAware || opts.reuse->nodeMissFraction.size() != bh.nodeCount ||
                       opts.reuse->leafMissFraction.size() != bh.triSectorCount)) {
        error = "cache reuse must describe the binary input of a memory-aware collapse";
        return false;
    }
    if (!std::isfinite(opts.reuseWeight) || opts.reuseWeight < 0.0 || opts.reuseWeight > 1.0 ||
        (opts.reuseWeight != 1.0 && (!opts.reuse || opts.cacheLeaves))) {
        error = "a bounded reuse weight must be in [0, 1] and requires node-only measured reuse";
        return false;
    }
    if (opts.kind == TreeKind::MemoryAware && (!std::isfinite(opts.tau) || opts.tau < 0.0)) {
        error = "MemoryAware collapse requires a finite non-negative tau";
        return false;
    }

    std::vector<Node4> nodes4;
    std::vector<unsigned char> triSec;
    if (!buildWideNodes(binaryTree, opts, nodes4, triSec, error)) return false;

    const float headerTau = opts.kind == TreeKind::MemoryAware ? static_cast<float>(opts.tau)
                                                               : std::numeric_limits<float>::quiet_NaN();
    TreeFile tree = makeTree<4>(nodes4, triSec, bh.triCount, bh.sceneBox, opts.kind,
                                static_cast<PSource>(bh.pSource), headerTau, bh.rootP);
    if (!validateTree(tree, error)) return false;
    out = std::move(tree);
    error.clear();
    return true;
}

TreeMetrics evaluateTree(const TreeFile& tree, double evalTau) {
    const TreeHeader& h = tree.header();
    TreeMetrics m{};
    m.width = h.width;
    m.kind = static_cast<TreeKind>(h.treeKind);
    m.pSource = static_cast<PSource>(h.pSource);
    m.tau = h.tau;
    m.triCount = h.triCount;
    m.nodeCount = h.nodeCount;
    m.triSectorCount = h.triSectorCount;
    m.totalBytes = tree.bytes.size();
    m.bytesPerTri = h.triCount > 0 ? double(m.totalBytes) / double(h.triCount) : 0.0;

    if (!std::isfinite(evalTau)) evalTau = std::numeric_limits<double>::infinity();
    if (h.width == 2) {
        evaluateTyped<2>(tree, evalTau, m);
    } else {
        evaluateTyped<4>(tree, evalTau, m);
    }
    return m;
}
