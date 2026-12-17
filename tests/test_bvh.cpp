// CPU tests for the file formats, reader, traversal, ray generator, and trace dump.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "bvh_io.h"
#include "collapse.h"
#include "compact_node.h"
#include "obj_loader.h"
#include "packed_triangles.h"
#include "raygen.h"
#include "refine.h"
#include "sah_builder.h"
#include "sector_cache.h"
#include "trace_dump.h"
#include "traverse.h"
#include "verify_hit.h"

static int failures = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            ++failures;                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n  ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                             \
            std::fprintf(stderr, "\n");                                    \
        }                                                                  \
    } while (0)

// ---- A small median-split builder, only for producing test trees ----------

static Box emptyBox() { return {{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}}; }

static void grow(Box& b, const float* p) {
    for (int a = 0; a < 3; ++a) {
        b.lo[a] = std::fmin(b.lo[a], p[a]);
        b.hi[a] = std::fmax(b.hi[a], p[a]);
    }
}

static float area(const Box& b) {
    float d[3] = {b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]};
    return 2.0f * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0]);
}

struct BNode {
    Box box;
    int left = -1, right = -1;  // -1: leaf
    uint32_t first = 0, count = 0;
};

struct TestBuilder {
    const std::vector<Triangle>& tris;
    std::vector<uint32_t> order;
    std::vector<BNode> bnodes;

    explicit TestBuilder(const std::vector<Triangle>& t) : tris(t), order(t.size()) {
        for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
        build(0, static_cast<uint32_t>(t.size()));
    }

    int build(uint32_t first, uint32_t count) {
        BNode n;
        n.box = emptyBox();
        for (uint32_t i = first; i < first + count; ++i) {
            grow(n.box, tris[order[i]].v0);
            grow(n.box, tris[order[i]].v1);
            grow(n.box, tris[order[i]].v2);
        }
        n.first = first;
        n.count = count;
        int idx = static_cast<int>(bnodes.size());
        bnodes.push_back(n);
        if (count <= 4) return idx;

        int axis = 0;
        for (int a = 1; a < 3; ++a)
            if (n.box.hi[a] - n.box.lo[a] > n.box.hi[axis] - n.box.lo[axis]) axis = a;
        auto centroid = [&](uint32_t t) { return tris[t].v0[axis] + tris[t].v1[axis] + tris[t].v2[axis]; };
        uint32_t half = count / 2;
        std::nth_element(order.begin() + first, order.begin() + first + half, order.begin() + first + count,
                         [&](uint32_t x, uint32_t y) { return centroid(x) < centroid(y); });
        int l = build(first, half);
        int r = build(first + half, count - half);
        bnodes[idx].left = l;
        bnodes[idx].right = r;
        return idx;
    }

    // Writes one leaf block, starting on a sector, and returns its reference.
    uint32_t emitLeaf(const BNode& b, std::vector<unsigned char>& triSection) {
        triSection.resize((triSection.size() + kSectorBytes - 1) / kSectorBytes * kSectorBytes);
        uint32_t sector = static_cast<uint32_t>(triSection.size() / kSectorBytes);
        for (uint32_t i = b.first; i < b.first + b.count; ++i) {
            const unsigned char* src = reinterpret_cast<const unsigned char*>(&tris[order[i]]);
            triSection.insert(triSection.end(), src, src + sizeof(Triangle));
        }
        return makeLeafRef(sector, b.count);
    }

    // Collapses the binary tree to width W by repeatedly opening the internal
    // child with the largest surface area. Not the Ylitie DP; good enough to
    // exercise the reader and traversal.
    template <int W>
    uint32_t emit(int bi, std::vector<typename NodeOf<W>::type>& nodes, std::vector<unsigned char>& triSection,
                  float rootArea) {
        uint32_t idx = static_cast<uint32_t>(nodes.size());
        nodes.emplace_back();
        std::vector<int> kids;
        if (bnodes[bi].left < 0) {
            kids.push_back(bi);  // tiny scene: the root is one leaf
        } else {
            kids = {bnodes[bi].left, bnodes[bi].right};
        }
        while (int(kids.size()) < W) {
            int best = -1;
            for (int k = 0; k < int(kids.size()); ++k)
                if (bnodes[kids[k]].left >= 0 && (best < 0 || area(bnodes[kids[k]].box) > area(bnodes[kids[best]].box)))
                    best = k;
            if (best < 0) break;
            int open = kids[best];
            kids[best] = bnodes[open].left;
            kids.push_back(bnodes[open].right);
        }
        typename NodeOf<W>::type node{};
        for (int c = 0; c < W; ++c) node.child[c] = kEmptyRef;
        for (int c = 0; c < int(kids.size()); ++c) {
            const BNode& b = bnodes[kids[c]];
            node.box[c] = b.box;
            node.p[c] = area(b.box) / rootArea;
            node.child[c] = b.left < 0 ? emitLeaf(b, triSection) : emit<W>(kids[c], nodes, triSection, rootArea);
        }
        nodes[idx] = node;
        return idx;
    }

    template <int W>
    TreeFile tree() {
        std::vector<typename NodeOf<W>::type> nodes;
        std::vector<unsigned char> triSection;
        emit<W>(0, nodes, triSection, area(bnodes[0].box));
        return makeTree<W>(nodes, triSection, static_cast<uint32_t>(tris.size()), bnodes[0].box, TreeKind::Test,
                           PSource::SurfaceArea, NAN);
    }
};

static std::vector<Triangle> randomTriangles(uint32_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> pos(-10.0f, 10.0f), off(-0.5f, 0.5f);
    std::vector<Triangle> tris(n);
    for (uint32_t i = 0; i < n; ++i) {
        Triangle& t = tris[i];
        std::memset(&t, 0, sizeof(t));
        for (int a = 0; a < 3; ++a) {
            t.v0[a] = pos(rng);
            t.v1[a] = t.v0[a] + off(rng);
            t.v2[a] = t.v0[a] + off(rng);
        }
        t.id = i;
    }
    return tris;
}

static Hit bruteForce(const std::vector<Triangle>& tris, const Ray& ray) {
    Hit hit{ray.tmax, UINT32_MAX};
    for (const Triangle& t : tris) {
        float th;
        if (intersectTriangle(t, ray, ray.tmin, hit.t, th)) {
            hit.t = th;
            hit.triId = t.id;
        }
    }
    return hit;
}

// ---- Tests ---------------------------------------------------------------

template <int W>
static void testTraversalMatchesBruteForce(const std::vector<Triangle>& tris, const std::vector<Ray>& rays) {
    TestBuilder builder(tris);
    TreeFile tree = builder.tree<W>();
    std::string error;
    CHECK(validateTree(tree, error), "W=%d: %s", W, error.c_str());

    int hits = 0, mismatches = 0;
    for (const Ray& r : rays) {
        Hit a = traceClosest<W>(tree.nodes<W>(), tree.triSection(), tree.header().sceneBox, r);
        Hit b = bruteForce(tris, r);
        if (b.triId != UINT32_MAX) ++hits;
        // Ties at equal t may pick different triangles; the distance must match.
        if (a.t != b.t || (a.triId == UINT32_MAX) != (b.triId == UINT32_MAX)) ++mismatches;
    }
    CHECK(mismatches == 0, "W=%d: %d of %zu rays differ from brute force", W, mismatches, rays.size());
    CHECK(hits > int(rays.size()) / 20, "W=%d: only %d hits, test is too weak", W, hits);
    std::printf("  W=%d: %zu rays, %d hits, %u nodes\n", W, rays.size(), hits, tree.header().nodeCount);
}

template <int W>
static int childCount(const typename NodeOf<W>::type& node) {
    int n = 0;
    while (n < W && !refIsEmpty(node.child[n])) ++n;
    return n;
}

// All-hit must fetch exactly the nodes and leaves whose boxes the ray crosses.
// Brute force: test every child box in the tree. This relies on child boxes
// lying inside their parent's box, which the test builder guarantees.
template <int W>
static RayStats bruteForceAllHit(const TreeFile& tree, const Ray& ray) {
    const TreeHeader& h = tree.header();
    const auto* nodes = tree.nodes<W>();
    RayInv ri = makeRayInv(ray);
    RayStats s{0, 0};
    float t;
    if (intersectBox(h.sceneBox, ri, ray.tmin, ray.tmax, t)) s.boxesVisited += childCount<W>(nodes[0]);
    for (uint32_t i = 0; i < h.nodeCount; ++i)
        for (int c = 0; c < childCount<W>(nodes[i]); ++c) {
            if (!intersectBox(nodes[i].box[c], ri, ray.tmin, ray.tmax, t)) continue;
            uint32_t ref = nodes[i].child[c];
            if (refIsLeaf(ref))
                s.trianglesTested += refLeafCount(ref);
            else
                s.boxesVisited += childCount<W>(nodes[refNode(ref)]);
        }
    return s;
}

template <int W>
static void testAllHitAndCounters(const std::vector<Triangle>& tris, const std::vector<Ray>& rays) {
    TestBuilder builder(tris);
    TreeFile tree = builder.tree<W>();
    const TreeHeader& h = tree.header();
    int hitMismatch = 0, countMismatch = 0, closestOver = 0;
    double allBoxes = 0, closestBoxes = 0;
    for (const Ray& r : rays) {
        CountProbe all, closest;
        Hit a = traceAll<W>(tree.nodes<W>(), tree.triSection(), h.sceneBox, r, all);
        Hit c = traceClosest<W>(tree.nodes<W>(), tree.triSection(), h.sceneBox, r, closest);
        Hit b = bruteForce(tris, r);
        RayStats e = bruteForceAllHit<W>(tree, r);
        if (a.t != b.t || a.t != c.t) ++hitMismatch;
        if (all.stats.boxesVisited != e.boxesVisited || all.stats.trianglesTested != e.trianglesTested) ++countMismatch;
        if (closest.stats.boxesVisited > all.stats.boxesVisited ||
            closest.stats.trianglesTested > all.stats.trianglesTested)
            ++closestOver;
        allBoxes += all.stats.boxesVisited;
        closestBoxes += closest.stats.boxesVisited;
    }
    CHECK(hitMismatch == 0, "W=%d: %d rays: all-hit, closest-hit, brute force disagree on t", W, hitMismatch);
    CHECK(countMismatch == 0, "W=%d: %d rays: all-hit counters differ from brute force", W, countMismatch);
    CHECK(closestOver == 0, "W=%d: %d rays: closest-hit did more work than all-hit", W, closestOver);
    CHECK(closestBoxes < allBoxes, "W=%d: closest-hit culled nothing, test is too weak", W);
    std::printf("  W=%d: boxes per ray %.1f all-hit, %.1f closest-hit\n", W, allBoxes / rays.size(),
                closestBoxes / rays.size());
}

template <int W>
static void testTraceDump(const std::vector<Triangle>& tris, const std::vector<Ray>& rays, const std::string& dir) {
    TestBuilder builder(tris);
    TreeFile tree = builder.tree<W>();
    const TreeHeader& h = tree.header();
    for (TraceMode mode : {TraceMode::ClosestHit, TraceMode::AllHit}) {
        const char* name = mode == TraceMode::AllHit ? "all-hit" : "closest-hit";
        std::vector<RayStats> stats;
        std::vector<TraceEvent> events = dumpTrace(tree, rays, mode, &stats);
        CHECK(stats.size() == rays.size(), "W=%d %s: one RayStats per ray", W, name);

        // Sorted by ray, each ray starts at the root, and every event decodes to
        // a node or a leaf block inside its section.
        std::vector<uint32_t> nodeEvents(rays.size(), 0), triEvents(rays.size(), 0);
        int bad = 0;
        uint32_t nodeSector0 = uint32_t(h.nodeOffset / kSectorBytes), triSector0 = uint32_t(h.triOffset / kSectorBytes);
        for (size_t i = 0; i < events.size(); ++i) {
            const TraceEvent& e = events[i];
            bool first = i == 0 || events[i - 1].ray != e.ray;
            if (i > 0 && events[i - 1].ray > e.ray) ++bad;
            if (e.kind == uint8_t(AccessKind::Node)) {
                uint64_t off = uint64_t(e.firstSector) * kSectorBytes - h.nodeOffset;
                if (e.sectorCount != h.nodeBytes / kSectorBytes || off % h.nodeBytes != 0 ||
                    off / h.nodeBytes >= h.nodeCount)
                    ++bad;
                if (first && e.firstSector != nodeSector0) ++bad;
                ++nodeEvents[e.ray];
            } else {
                if (e.kind != uint8_t(AccessKind::TriBlock) || first || e.firstSector < triSector0 ||
                    e.firstSector + e.sectorCount > triSector0 + h.triSectorCount)
                    ++bad;
                ++triEvents[e.ray];
            }
        }
        CHECK(bad == 0, "W=%d %s: %d malformed or out-of-order events", W, name, bad);

        // The counters and the events describe the same fetches.
        int disagree = 0;
        for (size_t r = 0; r < rays.size(); ++r)
            if ((stats[r].boxesVisited == 0) != (nodeEvents[r] == 0) ||
                (stats[r].trianglesTested == 0) != (triEvents[r] == 0) ||
                stats[r].boxesVisited < nodeEvents[r] || stats[r].boxesVisited > nodeEvents[r] * W)
                ++disagree;
        CHECK(disagree == 0, "W=%d %s: %d rays where counters and events disagree", W, name, disagree);

        std::string path = dir + "/test.trace", error;
        CHECK(writeTrace(path, mode, uint32_t(rays.size()), W, events, error), "%s", error.c_str());
        TraceHeader th;
        std::vector<TraceEvent> back;
        CHECK(readTrace(path, th, back, error), "%s", error.c_str());
        CHECK(th.mode == uint32_t(mode) && th.rayCount == rays.size() && th.width == W &&
                  th.eventCount == events.size() &&
                  std::memcmp(back.data(), events.data(), events.size() * sizeof(TraceEvent)) == 0,
              "W=%d %s: trace file round trip", W, name);
        std::printf("  W=%d %s: %zu events\n", W, name, events.size());
    }
}

static void testRoundTrip(const std::vector<Triangle>& tris, const std::string& dir) {
    TestBuilder builder(tris);
    TreeFile tree = builder.tree<4>();
    std::string path = dir + "/test_tree.bvh", error;
    CHECK(writeTree(path, tree, error), "%s", error.c_str());
    TreeFile back;
    CHECK(readTree(path, back, error), "%s", error.c_str());
    CHECK(back.bytes == tree.bytes, "tree bytes changed on round trip");
    const TreeHeader& h = back.header();
    CHECK(h.width == 4 && h.nodeBytes == 128 && h.nodeOffset == 128 && h.triOffset % 128 == 0, "header fields");
    CHECK(h.triCount == tris.size() && h.rootP == 1.0f && std::isnan(h.tau), "header fields");

    // Every triangle appears exactly once across the leaf blocks.
    std::vector<int> seen(tris.size(), 0);
    const Node4* nodes = back.nodes<4>();
    for (uint32_t i = 0; i < h.nodeCount; ++i)
        for (uint32_t ref : nodes[i].child)
            if (!refIsEmpty(ref) && refIsLeaf(ref)) {
                const Triangle* t = leafTriangles(back.triSection(), ref);
                for (uint32_t k = 0; k < refLeafCount(ref); ++k) ++seen[t[k].id];
            }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int s) { return s == 1; }), "triangle missing or duplicated");

    std::vector<Triangle> flat = treeTriangles(back);
    std::vector<int> flatSeen(tris.size(), 0);
    for (const Triangle& t : flat) ++flatSeen[t.id];
    CHECK(flat.size() == tris.size() && flatSeen == seen, "treeTriangles missed or repeated a triangle");

    std::vector<Ray> rays = isotropicLines(h.sceneBox, 1000, 7), raysBack;
    RayHeader rh;
    std::string rpath = dir + "/test.rays";
    CHECK(writeRays(rpath, RayKind::IsotropicLines, 7, rays, error), "%s", error.c_str());
    CHECK(readRays(rpath, rh, raysBack, error), "%s", error.c_str());
    CHECK(rh.rayCount == 1000 && rh.seed == 7 && std::memcmp(rays.data(), raysBack.data(), 1000 * sizeof(Ray)) == 0,
          "ray file round trip");
}

static void testValidatorRejects(const std::vector<Triangle>& tris) {
    TestBuilder builder(tris);
    std::string error;

    TreeFile bad = builder.tree<4>();
    reinterpret_cast<Node4*>(bad.bytes.data() + bad.header().nodeOffset)[0].child[0] = 999999;
    CHECK(!validateTree(bad, error), "accepted an out-of-range child index");

    bad = builder.tree<4>();
    reinterpret_cast<Node4*>(bad.bytes.data() + bad.header().nodeOffset)[0].child[0] = makeLeafRef(kMaxLeafSector, 4);
    CHECK(!validateTree(bad, error), "accepted a leaf block past the triangle section");

    bad = builder.tree<4>();
    bad.bytes[0] = 'X';
    CHECK(!validateTree(bad, error), "accepted a bad magic");
}

// Crofton check: among lines that hit box A, the fraction that also hit a box
// B inside A should be SA(B) / SA(A).
static void testIsotropicLines() {
    Box outer = {{-1, -2, -3}, {3, 2, 1}};
    Box inner = {{0, -1, -1}, {1, 1, 0}};
    std::vector<Ray> rays = isotropicLines(outer, 400000, 42);
    int hitOuter = 0, hitInner = 0, badOrigin = 0;
    float r2 = 4 + 4 + 4;  // half extents (2, 2, 2)
    for (const Ray& r : rays) {
        float dx = r.org[0] - 1, dy = r.org[1], dz = r.org[2] + 1;
        if (std::fabs(dx * dx + dy * dy + dz * dz - r2) > 1e-3f * r2) ++badOrigin;
        RayInv ri = makeRayInv(r);
        float t;
        if (intersectBox(outer, ri, r.tmin, r.tmax, t)) {
            ++hitOuter;
            if (intersectBox(inner, ri, r.tmin, r.tmax, t)) ++hitInner;
        }
    }
    double measured = double(hitInner) / hitOuter;
    double expected = area(inner) / area(outer);
    CHECK(badOrigin == 0, "%d rays start off the bounding sphere", badOrigin);
    CHECK(std::fabs(measured - expected) < 0.005, "P(inner | outer) = %.4f, expected %.4f", measured, expected);
    std::printf("  P(inner | outer) = %.4f, SA ratio = %.4f\n", measured, expected);
}

static void testObjLoader(const std::string& dir) {
    const std::string path = dir + "/test_mesh.obj";
    {
        std::ofstream obj(path);
        obj << "  v +0 0 0\n"
               "v 2 0 0\n"
               "v 0 3 0\n"
               "f 1 2 3 # first triangle\n"
               "v 0 0 -4\n"
               "vn 0 0 1\n"
               "f -1//1 -3//1 -2//1\n";
    }

    std::vector<Triangle> triangles;
    std::string error;
    const bool loaded = loadObj(path, triangles, error);
    CHECK(loaded, "%s", error.c_str());
    if (!loaded) return;

    const Triangle expected[] = {
        {{0, 0, 0}, {2, 0, 0}, {0, 3, 0}, 0, {}},
        {{0, 0, -4}, {2, 0, 0}, {0, 3, 0}, 1, {}},
    };
    CHECK(triangles.size() == 2 && std::memcmp(triangles.data(), expected, sizeof(expected)) == 0,
          "OBJ positions, winding, or triangle IDs differ");

    const std::string invalidPath = dir + "/invalid_mesh.obj";
    {
        std::ofstream obj(invalidPath);
        obj << "v 0 0 0\nv 2 0 0\nv 0 3 0\nf 1 2 3\nf 1 2 4\n";
    }
    CHECK(!loadObj(invalidPath, triangles, error) && error.find("line 5") != std::string::npos,
          "expected an error on the out-of-range index: %s", error.c_str());
    CHECK(triangles.size() == 2 && std::memcmp(triangles.data(), expected, sizeof(expected)) == 0,
          "failed import changed the output triangles");
}

static void testBinarySahBuilder() {
    const Triangle base{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 0, {}};
    // A single outlier should split from a cluster too large for one leaf.
    std::vector<Triangle> triangles(kMaxLeafTris + 2, base);
    for (uint32_t i = 0; i < triangles.size(); ++i) triangles[i].id = i;
    for (float* vertex : {triangles[0].v0, triangles[0].v1, triangles[0].v2}) vertex[0] += 100.0f;

    TreeFile tree;
    std::string error;
    const bool built = buildBinarySah(triangles, tree, error);
    CHECK(built, "%s", error.c_str());
    if (!built) return;

    const Node2& root = tree.nodes<2>()[0];
    CHECK(!refIsLeaf(root.child[0]) && refLeafCount(root.child[1]) == 1,
          "SAH should separate the outlier instead of splitting the scene in half");
    CHECK(std::fabs(root.p[1] - 1.0f / 101.0f) < 1e-7f, "incorrect outlier visit probability: %g", root.p[1]);

    auto packed = treeTriangles(tree);
    std::sort(packed.begin(), packed.end(), [](const Triangle& a, const Triangle& b) { return a.id < b.id; });
    CHECK(packed.size() == triangles.size() &&
              std::memcmp(packed.data(), triangles.data(), triangles.size() * sizeof(Triangle)) == 0,
          "packed leaves must preserve every input triangle and ID exactly once");

    const Ray ray{{100.25f, 0.25f, 1.0f}, 0.0f, {0, 0, -1}, 2.0f};
    const Hit hit = traceClosest<2>(tree.nodes<2>(), tree.triSection(), tree.header().sceneBox, ray);
    CHECK(hit.triId == 0 && hit.t == 1.0f, "expected to hit the outlier, got triangle %u at %g", hit.triId, hit.t);
}

static void testQuadObjAndTiling(const std::string& dir) {
    const std::string path = dir + "/quad_mesh.obj";
    {
        std::ofstream obj(path);
        obj << "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
    }
    std::vector<Triangle> quadTris, tiled;
    std::string error;
    CHECK(loadObj(path, quadTris, error), "%s", error.c_str());
    CHECK(quadTris.size() == 2 && quadTris[0].id == 0 && quadTris[1].id == 1, "quad fan-triangulation count");
    CHECK(tileTriangles(quadTris, 2, 3, 1, 0.05f, tiled, error), "%s", error.c_str());
    CHECK(tiled.size() == 12 && tiled.back().id == 11, "tiled geometry count or IDs");
}

static void testCollapseAndRays(const std::vector<Triangle>& tris) {
    std::string error;
    TreeFile sah2, sah4, msah4, mem4;
    CHECK(buildBinarySah(tris, sah2, error), "%s", error.c_str());

    const double tau = 0.02;
    CHECK(collapseToWide4(sah2, {TreeKind::SahCollapse, tau, 8}, sah4, error), "%s", error.c_str());
    CHECK(collapseToWide4(sah2, {TreeKind::MsahCostCollapse, tau, 8}, msah4, error), "%s", error.c_str());
    CHECK(collapseToWide4(sah2, {TreeKind::MemoryAware, tau, 8}, mem4, error), "%s", error.c_str());

    const TreeMetrics mSah = evaluateTree(sah4, tau);
    const TreeMetrics mMsah = evaluateTree(msah4, tau);
    const TreeMetrics mMem = evaluateTree(mem4, tau);

    // T1 combinatorics: leafCount - 1 == sum_{k=1..4} (k - 1) * childHist[k].
    for (const TreeMetrics* m : {&mSah, &mMsah, &mMem}) {
        uint32_t rhs = m->childHist[2] + 2 * m->childHist[3] + 3 * m->childHist[4];
        CHECK(m->leafCount >= 1 && m->leafCount - 1 == rhs, "T1 degree sum failed: leaves=%u rhs=%u", m->leafCount, rhs);
        CHECK(m->nodeCount >= (m->leafCount + 1) / 3, "T1 node lower bound failed");
    }

    // T6 optimality inequalities on the shared binary tree.
    CHECK(mMem.ememSectors <= mMsah.ememSectors + 1e-9 && mMem.ememSectors <= mSah.ememSectors + 1e-9,
          "T6 violated: E_mem(mem4)=%.6f, msah4=%.6f, sah4=%.6f", mMem.ememSectors, mMsah.ememSectors, mSah.ememSectors);
    CHECK(mMsah.msahSectors <= mSah.msahSectors + 1e-9,
          "MSAH optimality violated: msah4=%.6f, sah4=%.6f", mMsah.msahSectors, mSah.msahSectors);
    CHECK(mSah.sahCost <= mMsah.sahCost + 1e-9,
          "SAH optimality violated: sah4=%.6f, msah4=%.6f", mSah.sahCost, mMsah.sahCost);

    // Camera and bounce ray workloads must agree with brute force across all collapsed trees.
    std::vector<Ray> cam = cameraRays(sah2.header().sceneBox, 3000, 11, 60.0f, false);
    std::vector<Ray> bnc = bounceRays(sah2, 3000, 12, true);
    CHECK(cam.size() == 3000 && bnc.size() == 3000, "camera/bounce ray count");

    for (const auto& raySet : {cam, bnc}) {
        int mismatch = 0;
        for (const Ray& r : raySet) {
            Hit ref = bruteForce(tris, r);
            for (const TreeFile* tf : {&sah4, &msah4, &mem4}) {
                Hit h = traceClosest<4>(tf->nodes<4>(), tf->triSection(), tf->header().sceneBox, r);
                if (std::fabs(h.t - ref.t) > 1e-4f * std::fmax(1.0f, std::fabs(ref.t)) ||
                    (h.triId == UINT32_MAX) != (ref.triId == UINT32_MAX))
                    ++mismatch;
            }
        }
        CHECK(mismatch == 0, "collapsed 4-wide traversal differed from brute force (%d mismatches)", mismatch);
    }

    // Measured-P trace pass: T3 monotonicity P(child) <= P(parent) and valid collapse.
    std::vector<TraceEvent> trEvents = dumpTrace(sah2, cam, TraceMode::ClosestHit);
    TraceHeader th{};
    th.width = 2;
    th.rayCount = static_cast<uint32_t>(cam.size());
    th.eventCount = trEvents.size();
    TreeFile sah2Meas = sah2;
    CHECK(applyMeasuredP(sah2Meas, th, trEvents, error), "%s", error.c_str());

    TreeFile mem4Meas;
    CHECK(collapseToWide4(sah2Meas, {TreeKind::MemoryAware, 0.01, 8}, mem4Meas, error), "%s", error.c_str());
    const Node4* mn = mem4Meas.nodes<4>();
    std::vector<float> nodeP(mem4Meas.header().nodeCount, 0.0f);
    nodeP[0] = mem4Meas.header().rootP;
    int t3Bad = 0;
    for (uint32_t i = 0; i < mem4Meas.header().nodeCount; ++i) {
        for (int c = 0; c < 4; ++c) {
            if (refIsEmpty(mn[i].child[c])) break;
            if (mn[i].p[c] > nodeP[i] + 1e-6f) ++t3Bad;
            if (!refIsLeaf(mn[i].child[c])) nodeP[refNode(mn[i].child[c])] = mn[i].p[c];
        }
    }
    CHECK(t3Bad == 0, "T3 violated on %d child links under measured P", t3Bad);
    std::printf("  sah4 E_mem=%.2f, msah4 E_mem=%.2f, mem4 E_mem=%.2f\n",
                mSah.ememSectors, mMsah.ememSectors, mMem.ememSectors);
}

template <int W>
static void testShortStack(const std::vector<Triangle>& tris, const std::vector<Ray>& rays) {
    TestBuilder builder(tris);
    TreeFile tree = builder.tree<W>();
    const TreeHeader& h = tree.header();
    // Exercise a tiny 2-slot shared stack to force frequent overflow/underflow transitions.
    uint32_t sharedRef[2 * 32] = {};
    float sharedT[2 * 32] = {};
    int diff = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        const int lane = static_cast<int>(i % 32);
        CountProbe pLocal, pShort;
        Hit a = traceClosest<W>(tree.nodes<W>(), tree.triSection(), h.sceneBox, rays[i], pLocal);
        ShortStack<2, 32> sStack{sharedRef + lane, sharedT + lane, {}, {}, 0};
        Hit b = traverseWithStack<W, false>(tree.nodes<W>(), tree.triSection(), h.sceneBox, rays[i], pShort, sStack);
        if (a.t != b.t || a.triId != b.triId || pLocal.stats.boxesVisited != pShort.stats.boxesVisited ||
            pLocal.stats.trianglesTested != pShort.stats.trianglesTested)
            ++diff;
    }
    CHECK(diff == 0, "W=%d: ShortStack differed from LocalStack on %d rays", W, diff);
}

static void testCompactNodes() {
    Node4 node{};
    node.child[0] = 1;
    node.child[1] = makeLeafRef(4, 1);
    node.child[2] = node.child[3] = kEmptyRef;
    node.box[0] = {{-900.0f, 1.0f, 0.0f}, {0.37f, 1.0f, 0.0f}};
    node.box[1] = {{-0.001f, 1.0f, 0.0f}, {821.0f, 1.0f, 0.01f}};
    CompactNode4 compact{};
    CHECK(encodeNode(node, compact), "could not encode compact node");
    for (int child = 0; child < 4; ++child) {
        CHECK(compact.child[child] == node.child[child], "compact child reference changed");
        if (refIsEmpty(node.child[child])) continue;
        const Box decoded = childBox(compact, child);
        for (int axis = 0; axis < 3; ++axis) {
            CHECK(decoded.lo[axis] <= node.box[child].lo[axis] && decoded.hi[axis] >= node.box[child].hi[axis],
                  "compact bounds must contain original bounds");
        }
    }
}

static void testGroupedTrianglePacking() {
    const uint32_t counts[] = {1, 2, 3, 4, 3, 1, 2, 1};
    std::vector<Node4> original(18);
    std::vector<unsigned char> source;
    uint32_t leaf = 0;
    uint32_t id = 0;
    for (auto& node : original) {
        for (auto& ref : node.child) {
            const uint32_t count = counts[leaf++ % 8];
            const auto start = source.size();
            ref = makeLeafRef(static_cast<uint32_t>(start / kSectorBytes), count);
            source.resize(start + leafSectors(count) * kSectorBytes);
            for (uint32_t index = 0; index < count; ++index) {
                Triangle triangle{};
                triangle.v0[0] = static_cast<float>(id);
                triangle.id = id++;
                std::memcpy(source.data() + start + index * sizeof(Triangle), &triangle, sizeof(triangle));
            }
        }
    }
    original.back().child[3] = original.front().child[0];
    auto groupedNodes = original;
    auto alignedNodes = original;
    std::vector<unsigned char> grouped, aligned;
    if (!packTriangleLeaves<DenseTriangle>(groupedNodes, source.data(), source.size(), grouped, true) ||
        !packTriangleLeaves(alignedNodes, source.data(), source.size(), aligned)) {
        CHECK(false, "could not pack triangle fixture");
        return;
    }
    CHECK(grouped.size() < aligned.size(), "grouped leaves should share boundary sectors");
    CHECK(groupedNodes.back().child[3] == groupedNodes.front().child[0], "shared leaf reference was lost");
    for (std::size_t node = 0; node < original.size(); ++node) {
        for (int slot = 0; slot < 4; ++slot) {
            const auto oldRef = original[node].child[slot];
            const auto newRef = groupedNodes[node].child[slot];
            const auto count = refLeafCount(oldRef);
            CHECK(count == refLeafCount(newRef), "packed leaf count changed");
            const auto oldStart = refLeafSector(oldRef) * kSectorBytes;
            const auto start = refLeafSector(newRef) * leafOffsetUnit<DenseTriangle>;
            const auto bytes = count * sizeof(DenseTriangle);
            CHECK((start + bytes + 31) / 32 - start / 32 == (bytes + 31) / 32,
                  "grouped packing added a sector to one leaf");
            if (start + bytes > grouped.size()) {
                CHECK(false, "grouped leaf falls outside the triangle section");
                continue;
            }
            for (uint32_t index = 0; index < count; ++index) {
                CHECK(std::memcmp(grouped.data() + start + index * sizeof(DenseTriangle),
                                  source.data() + oldStart + index * sizeof(Triangle), sizeof(DenseTriangle)) == 0,
                      "grouped packing changed vertex or ID bits");
            }
        }
    }
}

static void testVertexDictionaryTraversal() {
    const Triangle triangles[] = {
        {{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, 11, {}},
        {{0, 0, 0}, {0, 2, 0}, {-2, 0, 0}, 70, {}},
        {{0, 0, 0}, {-2, 0, 0}, {0, -2, 0}, 413, {}},
        {{4, 0, -1}, {6, 0, -1}, {4, 2, -1}, 9001, {}},
    };
    const Box scene{{-2, -2, -1}, {6, 2, 0}};
    Node4 root{};
    root.box[0] = {{-2, -2, 0}, {2, 2, 0}};
    root.box[1] = {{4, 0, -1}, {6, 2, -1}};
    root.child[0] = makeLeafRef(0, 3);
    root.child[1] = makeLeafRef(leafSectors(3), 1);
    root.child[2] = root.child[3] = kEmptyRef;
    std::vector<unsigned char> source((leafSectors(3) + leafSectors(1)) * kSectorBytes);
    std::memcpy(source.data(), triangles, 3 * sizeof(Triangle));
    std::memcpy(source.data() + leafSectors(3) * kSectorBytes, triangles + 3, sizeof(Triangle));

    std::vector<Node4> denseNodes{root}, mixedNodes{root};
    std::vector<unsigned char> dense, mixed;
    if (!packTriangleLeaves<DenseTriangle>(denseNodes, source.data(), source.size(), dense, true) ||
        packVertexDictionaryLeaves(mixedNodes, source.data(), source.size(), &mixed) != VertexPackingResult::Dictionary) {
        CHECK(false, "could not pack vertex reuse fixture");
        return;
    }
    CHECK(mixed.size() < dense.size(), "shared vertices should shrink the triangle section");
    CHECK((refLeafSector(mixedNodes[0].child[0]) & kVertexDictionaryFlag) != 0 &&
          (refLeafSector(mixedNodes[0].child[1]) & kVertexDictionaryFlag) == 0,
          "shared and singleton leaves should use different encodings");

    std::vector<Node4> layoutNodes{root};
    std::vector<PackedLeafBlock> blocks;
    const auto layout = packVertexDictionaryLeaves(layoutNodes, source.data(), source.size(), nullptr, &blocks);
    CHECK(layout == VertexPackingResult::Dictionary && blocks.size() == 2 &&
              std::memcmp(layoutNodes[0].child, mixedNodes[0].child, sizeof(root.child)) == 0,
          "address-only packing must match the uploaded leaf references");
    for (std::size_t i = 0; i < std::min<std::size_t>(blocks.size(), 2); ++i) {
        CHECK(blocks[i].offset == vertexLeafByteOffset(mixedNodes[0].child[i]) &&
                  uint64_t(blocks[i].offset) + blocks[i].bytes <= mixed.size(),
              "packed block metadata must describe the uploaded payload");
    }

    CompactNode4 denseRoot{}, mixedRoot{};
    if (!encodeNode(denseNodes[0], denseRoot) || !encodeNode(mixedNodes[0], mixedRoot)) {
        CHECK(false, "could not encode compact vertex reuse fixture");
        return;
    }
    const float origins[][2] = {{0.5f, 0.5f}, {-0.5f, 0.5f}, {-0.5f, -0.5f}, {4.5f, 0.5f}, {0.5f, -0.5f}};
    const uint32_t expectedIds[] = {11, 70, 413, 9001, UINT32_MAX};
    for (std::size_t i = 0; i < sizeof(expectedIds) / sizeof(expectedIds[0]); ++i) {
        const Ray ray{{origins[i][0], origins[i][1], 3.75f}, 0, {0, 0, -1}, 10};
        NoProbe probe;
        LocalStack denseStack, mixedStack;
        const Hit expected = traverseWithStack<4, false, DenseTriangle>(&denseRoot, dense.data(), scene, ray,
                                                                       probe, denseStack);
        const Hit actual = traverseWithStack<4, false, VertexDictionaryTriangle>(&mixedRoot, mixed.data(), scene, ray,
                                                                                 probe, mixedStack);
        CHECK(expected.triId == expectedIds[i], "ray %zu must exercise the expected dense triangle", i);
        CHECK(actual.triId == expected.triId && std::memcmp(&actual.t, &expected.t, sizeof(float)) == 0,
              "mixed layout changed the hit for ray %zu", i);
    }

    root.box[0] = root.box[1];
    root.child[0] = root.child[1];
    root.child[1] = kEmptyRef;
    std::vector<Node4> singletonNodes{root};
    CHECK(packVertexDictionaryLeaves(singletonNodes, source.data(), source.size(), &mixed) ==
              VertexPackingResult::ExistingLayout && singletonNodes[0].child[0] == root.child[0],
          "a singleton must keep its original reference for dense fallback");

    // The last unique triangle uses dictionary indices 33, 34, and 35.
    std::array<Triangle, kMaxLeafTris> wide{};
    for (uint32_t i = 0; i < 12; ++i) {
        const float x = 3.0f * i;
        wide[i] = {{x, 0, 0}, {x + 1, 0, 0}, {x, 1, 0}, 100 + i, {}};
    }
    for (uint32_t i = 12; i < wide.size(); ++i) wide[i] = wide[0];
    source.resize(leafSectors(kMaxLeafTris) * kSectorBytes);
    std::memcpy(source.data(), wide.data(), wide.size() * sizeof(Triangle));
    singletonNodes[0].child[0] = makeLeafRef(0, kMaxLeafTris);
    if (packVertexDictionaryLeaves(singletonNodes, source.data(), source.size(), &mixed) != VertexPackingResult::Dictionary) {
        CHECK(false, "could not pack a leaf with more than 32 distinct vertices");
        return;
    }
    const Ray wideRay{{33.25f, 0.25f, 1}, 0, {0, 0, -1}, 10};
    Hit wideHit{wideRay.tmax, UINT32_MAX};
    intersectVertexDictionary(mixed.data(), singletonNodes[0].child[0], kMaxLeafTris, wideRay, wideHit);
    CHECK(wideHit.triId == 111 && wideHit.t == 1.0f, "packed indices must retain all six bits");

    const Triangle degenerateFirst[] = {
        {{0, 0, 0}, {0, 0, 0}, {2, 0, 0}, 10, {}}, triangles[0], triangles[1],
    };
    source.resize(leafSectors(3) * kSectorBytes);
    std::memcpy(source.data(), degenerateFirst, sizeof(degenerateFirst));
    singletonNodes[0].child[0] = makeLeafRef(0, 3);
    if (packVertexDictionaryLeaves(singletonNodes, source.data(), source.size(), &mixed) != VertexPackingResult::Dictionary) {
        CHECK(false, "could not pack a degenerate first triangle");
        return;
    }
    const Ray ray{{0.5f, 0.5f, 1}, 0, {0, 0, -1}, 10};
    Hit hit{ray.tmax, UINT32_MAX};
    intersectVertexDictionary(mixed.data(), singletonNodes[0].child[0], 3, ray, hit);
    CHECK(hit.triId == 11 && hit.t == 1.0f, "later indices must account for a repeated first vertex");
}

static void testSiblingVertexTraversal() {
    const Triangle triangles[] = {
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 10, {}},
        {{0, 0, 0}, {1, 0, 0}, {0, -1, 0}, 20, {}},
        {{3, 0, 0}, {4, 0, 0}, {3, 1, 0}, 30, {}},
    };
    const Box scene{{0, -1, 0}, {4, 1, 0}};
    Node4 root{};
    root.box[0] = {{0, 0, 0}, {1, 1, 0}};
    root.box[1] = {{0, -1, 0}, {1, 0, 0}};
    root.box[2] = {{3, 0, 0}, {4, 1, 0}};
    root.child[3] = kEmptyRef;
    const uint32_t stride = leafSectors(1) * kSectorBytes;
    std::vector<unsigned char> source(3 * stride);
    for (uint32_t i = 0; i < 3; ++i) {
        root.child[i] = makeLeafRef(i * leafSectors(1), 1);
        std::memcpy(source.data() + i * stride, &triangles[i], sizeof(Triangle));
    }

    std::vector<Node4> nodes{root};
    std::vector<unsigned char> packed;
    std::size_t pairs = 0;
    const auto layout = packSiblingVertexLeaves(nodes, source.data(), source.size(), &packed, &pairs);
    if (layout != VertexPackingResult::SiblingDictionary || pairs != 1) {
        CHECK(false, "the two edge-sharing leaves should share one dictionary");
        return;
    }
    std::vector<Node4> selective{root};
    std::vector<unsigned char> filtered;
    CHECK(packSiblingVertexLeaves(selective, source.data(), source.size(), &filtered, nullptr,
                                  false, 4, nullptr, nullptr, 32) == VertexPackingResult::ExistingLayout,
          "a 16-byte saving should not meet a 32-byte packing threshold");
    std::vector<Node4> denseNodes{root};
    std::vector<unsigned char> dense;
    CHECK(packTriangleLeaves<DenseTriangle>(denseNodes, source.data(), source.size(), dense, true) &&
              packed.size() < dense.size(), "the shared table should shrink the same tree's triangle section");
    CHECK(std::memcmp(nodes[0].box, root.box, sizeof(root.box)) == 0,
          "packing should preserve the independent bounding boxes");
    CHECK((refLeafSector(nodes[0].child[0]) & kSiblingVertexFlag) != 0 &&
              (refLeafSector(nodes[0].child[1]) & kSiblingVertexFlag) != 0 &&
              (refLeafSector(nodes[0].child[2]) & kSiblingVertexFlag) == 0,
          "the unrelated leaf should remain independently packed");
    std::array<uint32_t, 2> tableOffsets{};
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t ref = nodes[0].child[i];
        const auto offset = siblingLeafByteOffset(ref);
        uint32_t word;
        std::memcpy(&word, packed.data() + offset, sizeof(word));
        tableOffsets[i] = offset + siblingVertexByteDistance(word);
        std::vector<uint32_t> sectors;
        visitPackedLeafSectors(packed.data(), ref, layout, [&](uint32_t sector) { sectors.push_back(sector); });
        CHECK(sectors.size() == 2 && sectors[0] + 1 == sectors[1],
              "a single visited leaf should account for its metadata and referenced vertex sectors once");
    }
    CHECK(tableOffsets[0] == tableOffsets[1], "both sibling leaf references should address the same vertices");

    const float origins[][2] = {{0.25f, 0.25f}, {0.25f, -0.25f}, {3.25f, 0.25f}, {2.0f, 0.5f}};
    const uint32_t ids[] = {10, 20, 30, UINT32_MAX};
    for (std::size_t i = 0; i < std::size(ids); ++i) {
        const Ray ray{{origins[i][0], origins[i][1], 1}, 0, {0, 0, -1}, 2};
        CountProbe expectedProbe, actualProbe, deferredProbe;
        LocalStack expectedStack, actualStack, deferredStack;
        const Hit expected = traverseWithStack<4, false>(&root, source.data(), scene, ray, expectedProbe, expectedStack);
        const Hit actual = traverseWithStack<4, false, SiblingVertexTriangle>(nodes.data(), packed.data(),
                                                                            scene, ray, actualProbe, actualStack);
        const Hit deferred = traverseWithStack<4, false, FastSiblingVertexTriangle>(
            nodes.data(), packed.data(), scene, ray, deferredProbe, deferredStack);
        CountProbe preparedProbe;
        LocalStack preparedStack;
        const Hit prepared = traverseWithStack<4, false, PreparedSiblingVertexTriangle>(
            nodes.data(), packed.data(), scene, ray, preparedProbe, preparedStack);
        CHECK(prepared.triId == expected.triId && prepared.t == expected.t,
              "prepared decoding changed the closest hit for ray %zu", i);
        CHECK(expected.triId == ids[i] && actual.triId == expected.triId && actual.t == expected.t,
              "shared vertex lookup changed the closest hit for ray %zu", i);
        CHECK(actualProbe.stats.trianglesTested == expectedProbe.stats.trianglesTested,
              "each ray should only test triangles in the leaves it enters");
        CHECK(deferred.triId == actual.triId && deferred.t == actual.t &&
                  deferredProbe.stats.trianglesTested == actualProbe.stats.trianglesTested,
              "deferring triangle IDs should preserve hits and traversal work");
    }

    // A shared edge, a small offset on either side, a vertex, and an almost parallel ray.
    CompactNode4 encoded{};
    CHECK(encodeNode(nodes[0], encoded), "encode the remapped root");
    const float delta = std::nextafter(0.25f, 1.0f) - 0.25f;
    const Ray boundary[] = {
        {{0.5f, 0, 1}, 0, {0, 0, -1}, 2},
        {{0.5f, delta, 1}, 0, {0, 0, -1}, 2},
        {{0.5f, -delta, 1}, 0, {0, 0, -1}, 2},
        {{0, 0, 1}, 0, {0, 0, -1}, 2},
        {{-0.75f, 0.25f, 1e-5f}, 0, {1, 0, -1e-5f}, 2},
    };
    const std::vector<Triangle> originals(std::begin(triangles), std::end(triangles));
    for (const auto& ray : boundary) {
        NoProbe probe;
        LocalStack stack;
        const auto ref = traceClosest<4>(&root, source.data(), scene, ray);
        const auto candidate = traverseWithStack<4, false, PreparedSiblingVertexTriangle>(
            &encoded, packed.data(), scene, ray, probe, stack);
        CHECK(ref.triId != UINT32_MAX && compareHit(ref, candidate, ray, &originals) != HitComparison::Mismatch,
              "quantized prepared traversal missed a boundary intersection");
    }

    root.child[1] = root.child[2];
    root.child[2] = kEmptyRef;
    nodes = {root};
    CHECK(packSiblingVertexLeaves(nodes, source.data(), source.size(), &packed, &pairs) ==
              VertexPackingResult::ExistingLayout && pairs == 0 && nodes[0].child[1] == root.child[1],
          "an unprofitable pair should leave the tree available for independent packing");

    Triangle duplicate = triangles[0];
    duplicate.id = 20;
    std::memcpy(source.data() + stride, &duplicate, sizeof(duplicate));
    root.child[1] = makeLeafRef(leafSectors(1), 1);
    root.child[2] = makeLeafRef(2 * leafSectors(1), 1);
    root.box[1] = root.box[0];
    nodes = {root};
    CHECK(packSiblingVertexLeaves(nodes, source.data(), source.size(), &packed, &pairs) ==
              VertexPackingResult::SiblingDictionary && pairs == 1,
          "the duplicate vertices should make a partially filled shared block");
    const auto baseBytes = packed.size();
    std::size_t tails = 0;
    nodes = {root};
    const auto tailLayout = packSiblingVertexLeaves(nodes, source.data(), source.size(), &packed,
                                                   &pairs, false, 2, nullptr, &tails);
    CHECK(tailLayout == VertexPackingResult::SiblingDictionary && tails == 1 &&
              packed.size() + kSectorBytes == baseBytes,
          "the independent leaf should use the shared block's tail and shrink allocation");
    const uint32_t moved = nodes[0].child[2];
    std::size_t sectors = 0;
    visitPackedLeafSectors(packed.data(), moved, tailLayout, [&](uint32_t) { ++sectors; });
    CHECK(sectors == 2, "moving the leaf into a tail must preserve its isolated sector count");
    const Ray movedRay{{3.25f, 0.25f, 1}, 0, {0, 0, -1}, 2};
    CountProbe movedProbe;
    LocalStack movedStack;
    const auto movedHit = traverseWithStack<4, false, FastSiblingVertexTriangle>(
        nodes.data(), packed.data(), scene, movedRay, movedProbe, movedStack);
    CHECK(movedHit.triId == 30 && movedHit.t == 1 && movedProbe.stats.trianglesTested == 1,
          "the relocated leaf should preserve its hit and culling with the fast decoder");
}

static void testMultiSiblingVertexTraversal() {
    const Triangle triangles[] = {
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 10, {}},
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 20, {}},
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 30, {}},
        {{3, 0, 0}, {4, 0, 0}, {3, 1, 0}, 40, {}},
    };
    const Box scene{{-1, -1, 0}, {4, 1, 0}};
    Node4 root{};
    root.box[0] = {{0, 0, 0}, {1, 1, 0}};
    root.box[1] = {{-1, 0, 0}, {1, 1, 0}};
    root.box[2] = {{0, -1, 0}, {1, 1, 0}};
    root.box[3] = {{3, 0, 0}, {4, 1, 0}};
    const auto stride = leafSectors(1) * kSectorBytes;
    std::vector<unsigned char> source(4 * stride);
    for (uint32_t i = 0; i < 4; ++i) {
        root.child[i] = makeLeafRef(i * leafSectors(1), 1);
        std::memcpy(source.data() + i * stride, &triangles[i], sizeof(Triangle));
    }

    std::vector<Node4> pairNodes{root}, groupNodes{root};
    std::vector<unsigned char> pairPayload, groupPayload;
    std::size_t pairs = 0, groups = 0;
    const auto pairLayout = packSiblingVertexLeaves(pairNodes, source.data(), source.size(), &pairPayload, &pairs);
    CHECK(pairLayout == VertexPackingResult::SiblingDictionary && pairs == 1,
          "pair mode should produce the original two-leaf table");
    const auto groupLayout = packSiblingVertexLeaves(groupNodes, source.data(), source.size(), &groupPayload,
                                                     &pairs, false, 4, &groups);
    if (groupLayout != VertexPackingResult::SiblingDictionary || groups != 1 || pairs != 0) {
        CHECK(false, "the three matching leaves should replace the pair and one separate leaf");
        return;
    }
    CHECK(groupPayload.size() < pairPayload.size() && std::memcmp(groupNodes[0].box, root.box, sizeof(root.box)) == 0,
          "the larger table should reduce allocation and retain each bounding box");
    std::array<uint32_t, 3> dictionaryOffsets{};
    for (uint32_t i = 0; i < 3; ++i) {
        const auto ref = groupNodes[0].child[i];
        const auto bytes = siblingLeafByteOffset(ref);
        CHECK((refLeafSector(ref) & kSiblingVertexFlag) != 0, "all three leaves should share the table");
        uint32_t index;
        std::memcpy(&index, groupPayload.data() + bytes, sizeof(index));
        dictionaryOffsets[i] = static_cast<uint32_t>(int64_t(bytes) + siblingVertexByteDistance(index));
        uint32_t sectors = 0;
        visitPackedLeafSectors(groupPayload.data(), ref, groupLayout, [&](uint32_t) { ++sectors; });
        CHECK(sectors <= 2, "no grouped leaf should overshoot its isolated sector budget");
    }
    CHECK(dictionaryOffsets[0] == dictionaryOffsets[1] && dictionaryOffsets[1] == dictionaryOffsets[2],
          "all three independently tested leaves should address the same vertices");
    CHECK((refLeafSector(groupNodes[0].child[3]) & kSiblingVertexFlag) == 0,
          "the unrelated leaf should stay on the independent decoder");

    const float origins[][2] = {{0.25f, 0.25f}, {3.25f, 0.25f}, {-0.25f, 0.25f}, {0.25f, -0.25f}};
    for (const auto& origin : origins) {
        const Ray ray{{origin[0], origin[1], 1}, 0, {0, 0, -1}, 2};
        CountProbe expectedProbe, observedProbe;
        LocalStack expectedStack, observedStack;
        const auto expected = traverseWithStack<4, false>(&root, source.data(), scene, ray, expectedProbe, expectedStack);
        const auto observed = traverseWithStack<4, false, SiblingVertexTriangle>(groupNodes.data(), groupPayload.data(),
                                                                               scene, ray, observedProbe, observedStack);
        CHECK(expected.triId == observed.triId && expected.t == observed.t &&
                  expectedProbe.stats.trianglesTested == observedProbe.stats.trianglesTested,
              "sharing three leaf vertex sets should preserve hits and culling");
    }
}

static void testSectorReplay() {
    SectorCache cache(4, 2);
    CHECK(!cache.touch(0) && !cache.touch(1), "initial sectors must miss");
    CHECK(cache.touch(0), "recent sector must hit");
    CHECK(!cache.touch(2) && cache.touch(0), "insertion must evict the least recent sector");
    CHECK(!cache.touch(1) && !cache.touch(2), "older sectors must miss after eviction");
    SectorCache cold(1, 0);
    CHECK(!cold.touch(0) && !cold.touch(0), "zero capacity must always miss");
    SectorCache single(2, 1);
    CHECK(!single.touch(0) && single.touch(0) && !single.touch(1) && !single.touch(0),
          "single-sector cache must evict its only entry");
}

static void testRayGroupReuse() {
    const auto leafSpan = static_cast<uint16_t>(leafSectors(1));
    const Box box{{-1, -1, -1}, {1, 1, 1}};
    std::vector<Node2> nodes(1);
    nodes[0] = {{box, box}, {makeLeafRef(0, 1), makeLeafRef(leafSpan, 1)}, {1.0f, 1.0f}};
    std::vector<unsigned char> triangles(2 * leafSpan * kSectorBytes, 0);
    const Triangle second{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, 1, {0, 0}};
    std::memcpy(triangles.data() + leafSpan * kSectorBytes, &second, sizeof(second));
    const TreeFile tree = makeTree<2>(nodes, triangles, 2, box, TreeKind::BinarySah, PSource::SurfaceArea, NAN);
    const auto nodeSector = static_cast<uint32_t>(tree.header().nodeOffset / kSectorBytes);
    const auto leafSector = static_cast<uint32_t>(tree.header().triOffset / kSectorBytes);
    const auto node = static_cast<uint8_t>(AccessKind::Node);
    const auto leaf = static_cast<uint8_t>(AccessKind::TriBlock);
    std::vector<TraceEvent> events{{0, nodeSector, 2, node, 0}, {0, leafSector, leafSpan, leaf, 0},
                                   {1, nodeSector, 2, node, 0}, {1, leafSector, leafSpan, leaf, 0},
                                   {3, nodeSector, 2, node, 0}, {4, nodeSector, 2, node, 0}};
    TraceHeader header{};
    header.mode = static_cast<uint32_t>(TraceMode::ClosestHit);
    header.rayCount = 5;
    header.width = 2;
    header.eventCount = events.size();
    ReuseProfile profile;
    std::string error;
    if (!measureRayGroupReuse(tree, header, events, 2, profile, error)) {
        CHECK(false, "%s", error.c_str());
        return;
    }
    CHECK(profile.nodeMissFraction[0] == 0.75f, "four node visits in three groups should count as three fetches");
    CHECK(profile.leafMissFraction[0] == 0.5f, "two leaf visits in one group should count as one fetch");
    CHECK(profile.leafMissFraction[leafSpan] == 1.0f, "an unobserved leaf keeps the full charge");
    CHECK(measureRayGroupReuse(tree, header, events, 1, profile, error) &&
              profile.nodeMissFraction[0] == 1.0f && profile.leafMissFraction[0] == 1.0f,
          "one ray per group should keep the full charge");
    std::swap(events.front(), events.back());
    CHECK(!measureRayGroupReuse(tree, header, events, 2, profile, error), "out-of-order rays must be rejected");
}

static void testHeightBoundedCollapse() {
    // The falling visit probabilities make an extra box at a parent more
    // expensive than a separate binary node. The optimal chain is one level
    // too deep for a 4-wide traversal, so the bounded solver must flatten it.
    constexpr uint32_t limit = (kMaxStack - 1) / 3;
    constexpr uint32_t depth = limit + 1;
    const Box box{{-1, -1, -1}, {1, 1, 1}};
    std::vector<Node2> nodes(depth);
    std::vector<unsigned char> triangles((depth + 1) * leafSectors(1) * kSectorBytes);
    float probability = 1.0f;
    for (uint32_t i = 0; i < depth; ++i) {
        probability *= 0.4f;
        nodes[i].box[0] = nodes[i].box[1] = box;
        nodes[i].p[0] = nodes[i].p[1] = probability;
        nodes[i].child[0] = makeLeafRef(i * leafSectors(1), 1);
        nodes[i].child[1] = i + 1 < depth ? i + 1 : makeLeafRef(depth * leafSectors(1), 1);
    }
    const auto binary = makeTree<2>(nodes, triangles, depth + 1, box, TreeKind::BinarySah, PSource::Measured, 0);
    CollapseOptions options{TreeKind::MsahCostCollapse, 0.01, 1};
    options.boxTestCost = 10.0;
    TreeFile wide;
    std::string error;
    if (!collapseToWide4(binary, options, wide, error)) {
        CHECK(false, "%s", error.c_str());
        return;
    }
    const auto metrics = evaluateTree(wide, options.tau);
    CHECK(metrics.maxDepth == limit && metrics.leafCount == depth + 1,
          "bounded collapse must preserve every leaf at the stack depth limit");
}

static void testReferenceCollapseEnumeration() {
    const Box box{{-1, -1, -1}, {1, 1, 1}};
    const float branchP[2] = {0.6f, 0.35f};
    const float leafP[2][2] = {{0.12f, 0.25f}, {0.02f, 0.16f}};
    std::vector<Node2> nodes(3);
    std::vector<unsigned char> triangles(8 * kSectorBytes, 0);
    for (uint32_t branch = 0; branch < 2; ++branch) {
        nodes[0].box[branch] = box;
        nodes[0].child[branch] = branch + 1;
        nodes[0].p[branch] = branchP[branch];
        for (uint32_t leaf = 0; leaf < 2; ++leaf) {
            const uint32_t id = branch * 2 + leaf;
            nodes[branch + 1].box[leaf] = box;
            nodes[branch + 1].child[leaf] = makeLeafRef(2 * id, 1);
            nodes[branch + 1].p[leaf] = leafP[branch][leaf];
            Triangle triangle{};
            triangle.id = id;
            std::memcpy(triangles.data() + 2 * id * kSectorBytes, &triangle, sizeof(triangle));
        }
    }
    TreeFile binary = makeTree<2>(nodes, triangles, 4, box, TreeKind::BinarySah, PSource::Measured, 0);
    for (const double tau : {0.09, 0.3, 1.0}) {
        auto charge = [tau](double p, uint32_t sectors) { return std::min(p, tau) * sectors; };
        for (const uint32_t cap : {1, 2, 4}) {
            double best = cap >= 4 ? charge(1.0, 4 + leafSectors(4)) : INFINITY;
            for (int left = 0; left < 3; ++left) {
                for (int right = 0; right < 3; ++right) {
                    const int shapes[2] = {left, right};
                    double cost = charge(1.0, 4);
                    for (int branch = 0; branch < 2; ++branch) {
                        const auto leafCosts = charge(leafP[branch][0], 2) + charge(leafP[branch][1], 2);
                        // 0 exposes both leaves, 1 keeps their internal node, 2 packs them.
                        if (shapes[branch] == 2) cost += cap >= 2 ? charge(branchP[branch], 3) : INFINITY;
                        else cost += leafCosts + (shapes[branch] == 1 ? charge(branchP[branch], 4) : 0.0);
                    }
                    best = std::min(best, cost);
                }
            }
            TreeFile wide;
            std::string error;
            CHECK(collapseToWide4(binary, {TreeKind::MemoryAware, tau, cap}, wide, error), "%s", error.c_str());
            if (!wide.bytes.empty()) {
                CHECK(std::abs(evaluateTree(wide, tau).ememSectors - best) < 1e-8,
                      "reference DP differs from exhaustive collapse enumeration");
            }
        }
    }
}

static void testReplayRefinementCoverage() {
    const Box box{{-1, -1, -1}, {1, 1, 1}};
    std::vector<Node4> nodes(2);
    for (auto& node : nodes) {
        std::fill_n(node.child, 4, kEmptyRef);
        for (int i = 0; i < 2; ++i) {
            node.box[i] = box;
            node.p[i] = 1.0f;
        }
    }
    nodes[0].child[0] = 1;
    nodes[0].child[1] = makeLeafRef(0, 1);
    nodes[1].child[0] = makeLeafRef(2, 1);
    nodes[1].child[1] = makeLeafRef(4, 1);
    std::vector<unsigned char> triangles(6 * kSectorBytes, 0);
    for (uint32_t id = 0; id < 3; ++id) {
        const Triangle triangle{{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}, id, {}};
        std::memcpy(triangles.data() + id * 2 * kSectorBytes, &triangle, sizeof(triangle));
    }
    TreeFile tree = makeTree<4>(nodes, triangles, 3, box, TreeKind::MemoryAware, PSource::Measured, 0.01f);
    TreeFile subtree = tree;
    const Ray front{{0, 0, -2}, 0.0f, {0, 0, 1}, 10.0f};
    const Ray back{{0, 0, 2}, 0.0f, {0, 0, -1}, 10.0f};
    std::string error;
    CHECK(refineWide4(tree, {front}, {back}, 0, 1, error), "%s", error.c_str());
    CHECK(tree.header().nodeCount == 1, "replay should inline the redundant internal node");
    auto retained = treeTriangles(tree);
    CHECK(retained.size() == 3, "refinement changed triangle count");
    for (uint32_t id = 0; id < 3; ++id) {
        CHECK(std::count_if(retained.begin(), retained.end(), [id](const Triangle& tri) { return tri.id == id; }) == 1,
              "refinement changed primitive coverage");
    }

    RefineOptions options;
    options.groupedReplay = true;
    options.subtreeMergeLimit = 4;
    RefineStats stats;
    CHECK(refineWide4(subtree, {front}, {back}, 32, 2, error, options, &stats), "%s", error.c_str());
    CHECK(stats.initialMisses == 0 && stats.finalMisses == 0 && stats.finalSectors < stats.initialSectors,
          "subtree merging should reduce the resident footprint at equal misses");
    CHECK(stats.edits == 1 && subtree.header().nodeCount == 1, "expected the internal child to become a leaf");
    CHECK(refLeafCount(subtree.nodes<4>()[0].child[0]) == 2, "subtree group contains the wrong leaf count");
    CHECK(std::memcmp(&subtree.nodes<4>()[0].box[0], &box, sizeof(Box)) == 0, "parent bound changed");
    for (uint32_t id = 0; id < 3; ++id) {
        const auto prims = treeTriangles(subtree);
        CHECK(std::count_if(prims.begin(), prims.end(), [id](const Triangle& tri) { return tri.id == id; }) == 1,
              "subtree merging changed primitive coverage");
    }
}

static void testTreeletRegroup() {
    const std::array<float, 16> centers{0, 2, 4, 6, 14, 22, 32, 100, 200, 300,
                                        5.3f, 6.7f, 7.4f, 31.3f, 32.7f, 33.4f};
    const Box scene{{-1, -1, 0}, {301, 1, 0}};
    const Box incoming{{-0.3f, -1, 0}, {34, 1, 0}};
    std::vector<Node4> nodes(5);
    std::vector<Box> triangleBounds;
    std::vector<unsigned char> triangles(centers.size() * leafSectors(1) * kSectorBytes, 0);
    auto leafRef = [](uint32_t id) { return makeLeafRef(id * leafSectors(1), 1); };
    for (uint32_t id = 0; id < centers.size(); ++id) {
        const float x = centers[id];
        triangleBounds.push_back({{x - 0.2f, -1, 0}, {x + 0.2f, 1, 0}});
        const Triangle triangle{{x - 0.2f, -1, 0}, {x + 0.2f, -1, 0}, {x, 1, 0}, id, {}};
        std::memcpy(triangles.data() + refLeafSector(leafRef(id)) * kSectorBytes, &triangle, sizeof(triangle));
    }
    auto setLeaf = [&](uint32_t node, int slot, uint32_t id) {
        nodes[node].child[slot] = leafRef(id);
        nodes[node].box[slot] = triangleBounds[id];
    };
    nodes[0].child[0] = 1;
    nodes[0].box[0] = incoming;
    for (int slot = 1; slot < 4; ++slot) setLeaf(0, slot, 6 + slot);

    nodes[1].child[0] = 2;
    nodes[1].box[0] = {{5.1f - 1e-6f, -1, 0}, {7.6f + 1e-6f, 1, 0}};
    nodes[1].child[1] = 3;
    nodes[1].box[1] = {{-0.2f, -1, 0}, {33.7f, 1, 0}};
    setLeaf(1, 2, 4);
    setLeaf(1, 3, 5);
    setLeaf(2, 0, 3);
    setLeaf(4, 0, 6);
    for (int slot = 1; slot < 4; ++slot) {
        setLeaf(2, slot, 9 + slot);
        setLeaf(4, slot, 12 + slot);
    }
    for (int slot = 0; slot < 3; ++slot) setLeaf(3, slot, slot);
    nodes[3].child[3] = 4;
    nodes[3].box[3] = {{31.0f, -1, 0}, {33.7f, 1, 0}};

    auto input = makeTree<4>(nodes, triangles, centers.size(), scene, TreeKind::MsahCostCollapse,
                             PSource::SurfaceArea, NAN);
    input.bytes.push_back(0x5a);
    std::vector<Ray> training, selection;
    for (float x : centers) {
        training.push_back({{x, 0, -2}, 0, {0, 0, 1}, 10});
        selection.push_back({{x, 0, 2}, 0, {0, 0, -1}, 10});
    }

    RefineOptions legacy;
    legacy.groupedReplay = true;
    std::string error;
    auto singleEdits = input;
    CHECK(refineWide4(singleEdits, training, selection, 0, 1, error, legacy), "%s", error.c_str());
    CHECK(singleEdits.bytes == input.bytes, "legacy edits cannot swap subtrees between two full nodes");

    RefineOptions regroup;
    regroup.treeletRegroup = true;
    RefineStats stats;
    auto refined = input;
    if (!refineWide4(refined, training, selection, 0, 1, error, regroup, &stats)) {
        CHECK(false, "%s", error.c_str());
        return;
    }
    CHECK(stats.edits == 1 && stats.regroupEdits.size() == 1 && stats.finalMisses < stats.initialMisses,
          "expected one two-level swap and a strict miss reduction, got %u edits and %llu to %llu misses",
          stats.edits, static_cast<unsigned long long>(stats.initialMisses),
          static_cast<unsigned long long>(stats.finalMisses));
    CHECK(stats.finalWork.nodeVisits < stats.initialWork.nodeVisits &&
          stats.finalWork.boxTests < stats.initialWork.boxTests &&
          stats.finalWork.triangleTests == stats.initialWork.triangleTests &&
          stats.finalSpills <= stats.initialSpills && stats.finalWork.peakStack <= stats.initialWork.peakStack,
          "regrouping should avoid unnecessary node visits and preserve the work limits");
    const auto* result = refined.nodes<4>();
    const std::array<uint32_t, 4> expectedParent{2, leafRef(4), leafRef(5), 3};
    const std::array<uint32_t, 4> expectedChild{4, leafRef(0), leafRef(1), leafRef(2)};
    CHECK(std::equal(expectedParent.begin(), expectedParent.end(), result[1].child) &&
          std::equal(expectedChild.begin(), expectedChild.end(), result[2].child),
          "expected stable child order and breadth-first indices after the swap");
    CHECK(std::memcmp(&result[0].box[0], &incoming, sizeof(Box)) == 0, "incoming parent bound changed");
    CHECK(result[1].box[0].lo[0] == triangleBounds[0].lo[0] &&
          result[1].box[0].hi[0] == nodes[1].box[0].hi[0], "regrouped child bound was not refitted");
    CHECK(validateTree(refined, error), "%s", error.c_str());
    CHECK(refined.header().nodeCount == nodes.size() && refined.bytes.size() == input.bytes.size() &&
          std::memcmp(input.triSection(), refined.triSection(), input.bytes.size() - input.header().triOffset) == 0,
          "regrouping changed the triangle section or node count");

    std::vector<uint32_t> coverage;
    const auto containsBox = [](const Box& outer, const Box& inner) {
        for (int axis = 0; axis < 3; ++axis) {
            if (outer.lo[axis] > inner.lo[axis] || outer.hi[axis] < inner.hi[axis]) return false;
        }
        return true;
    };
    for (uint32_t node = 0; node < refined.header().nodeCount; ++node) {
        for (int slot = 0; slot < 4 && !refIsEmpty(result[node].child[slot]); ++slot) {
            const uint32_t ref = result[node].child[slot];
            const Box& box = result[node].box[slot];
            if (refIsLeaf(ref)) {
                const uint32_t id = leafTriangles(refined.triSection(), ref)->id;
                CHECK(id < centers.size() && ref == leafRef(id) && containsBox(box, triangleBounds[id]),
                      "a leaf's original primitive or its conservative bound changed");
                coverage.push_back(id);
            } else {
                for (int child = 0; child < 4; ++child) {
                    if (refIsEmpty(result[ref].child[child])) break;
                    CHECK(containsBox(box, result[ref].box[child]), "internal bound excludes a subtree");
                }
            }
        }
    }
    std::sort(coverage.begin(), coverage.end());
    CHECK(coverage.size() == centers.size(), "regrouped tree lost primitive coverage");
    for (uint32_t id = 0; id < coverage.size(); ++id) CHECK(coverage[id] == id, "repeated or missing primitive");
    for (const Ray& ray : selection) {
        const Hit before = traceClosest<4>(input.nodes<4>(), input.triSection(), scene, ray);
        const Hit after = traceClosest<4>(result, refined.triSection(), scene, ray);
        CHECK(before.triId == after.triId && before.t == after.t, "regrouping changed a closest hit");
    }

    auto repeated = input;
    CHECK(refineWide4(repeated, training, selection, 0, 1, error, regroup), "%s", error.c_str());
    CHECK(repeated.bytes == refined.bytes, "the same rays must generate the same tree bytes");
    auto untouched = input;
    CHECK(refineWide4(untouched, training, selection, 1024, 1, error, regroup, &stats), "%s", error.c_str());
    CHECK(stats.initialMisses == 0 && stats.candidates > 0 && stats.edits == 0 && untouched.bytes == input.bytes,
          "when no candidate can improve the warm cache, return the original bytes");
}

static void testGroupedReplaySharedSectors() {
    const Box scene{{-1, -1, 0}, {13, 1, 0}};
    Node4 root{};
    std::vector<unsigned char> triangles(8 * kSectorBytes, 0);
    std::vector<Ray> rays;
    for (uint32_t id = 0; id < 4; ++id) {
        const float x = 4.0f * id;
        root.box[id] = {{x - 1, -1, 0}, {x + 1, 1, 0}};
        root.child[id] = makeLeafRef(2 * id, 1);
        root.p[id] = 0.25f;
        const Triangle triangle{{x - 1, -1, 0}, {x + 1, -1, 0}, {x, 1, 0}, id, {}};
        std::memcpy(triangles.data() + id * 2 * kSectorBytes, &triangle, sizeof(Triangle));
        rays.push_back({{x, 0, -1}, 0, {0, 0, 1}, 2});
    }
    const auto input = makeTree<4>({root}, triangles, 4, scene, TreeKind::MsahCostCollapse, PSource::SurfaceArea, 0);
    RefineOptions options;
    options.groupedReplay = true;
    for (const uint32_t capacity : {0u, 7u}) {
        auto tree = input;
        std::string error;
        RefineStats stats;
        CHECK(refineWide4(tree, rays, rays, capacity, 1, error, options, &stats), "%s", error.c_str());
        CHECK(tree.bytes == input.bytes, "single-triangle leaves and a full root permit no edits");
        // The root takes two sectors and each ray touches two leaf sectors. All
        // four grouped leaves share five sectors, so seven sectors hold the tree.
        CHECK(stats.initialMisses == (capacity ? 0 : 16), "incorrect grouped sector miss count");
    }
}

static void testSpillAwareRefinement() {
    const Box box{{-1, -1, -1}, {1, 1, 1}};
    std::vector<Node4> nodes(5);
    std::vector<unsigned char> triangles;
    uint32_t id = 0;
    for (uint32_t node = 0; node < nodes.size(); ++node) {
        auto& current = nodes[node];
        std::fill_n(current.child, 4, kEmptyRef);
        const bool last = node + 1 == nodes.size();
        const int children = last ? 2 : 4;
        for (int slot = 0; slot < children; ++slot) {
            current.box[slot] = box;
            current.p[slot] = 1.0f;
            if (!last && slot == 3) {
                // For equal entry distances, the last child is popped first.
                current.child[slot] = node + 1;
                continue;
            }
            const auto offset = triangles.size();
            const Triangle triangle{{0.5f, 0.5f, 0}, {0.9f, 0.5f, 0}, {0.5f, 0.9f, 0}, id++, {}};
            triangles.resize(offset + leafSectors(1) * kSectorBytes);
            std::memcpy(triangles.data() + offset, &triangle, sizeof(triangle));
            current.child[slot] = makeLeafRef(static_cast<uint32_t>(offset / kSectorBytes), 1);
        }
    }
    auto tree = makeTree<4>(nodes, triangles, id, box, TreeKind::MsahCostCollapse, PSource::SurfaceArea, NAN);
    const Ray training{{0, 0, -2}, 0, {0, 0, 1}, 10};
    const Ray selection{{-0.25f, 0, -2}, 0, {0, 0, 1}, 10};
    RefineOptions options;
    options.groupedReplay = true;
    options.subtreeMergeLimit = 4;
    options.spillAware = true;
    RefineStats stats;
    std::string error;
    if (!refineWide4(tree, {training}, {selection}, 128, 2, error, options, &stats)) {
        CHECK(false, "%s", error.c_str());
        return;
    }
    CHECK(stats.trainingSpills == 3 && stats.rankedSpills == 2, "training must attribute two spills to the final node");
    CHECK(stats.initialSpills == 3 && stats.finalSpills == 1, "selection must confirm exactly two fewer spills");
    CHECK(stats.initialMisses == 0 && stats.finalMisses == 0, "warm geometry misses should stay at zero");
    CHECK(stats.edits == 1 && tree.header().nodeCount == 4 && tree.header().triCount == id,
          "spill-aware refinement should merge the final two leaves and preserve primitive count");
}

static void testT8StrictGap() {
    std::vector<Triangle> t8Tris = makeT8Scene(16, 20, 42);
    std::string error;
    TreeFile sah2, sah4, msah4, mem4;
    CHECK(buildBinarySah(t8Tris, sah2, error), "%s", error.c_str());

    // Pick tau inside the [SA(Y)/SA(root), SA(X1)/SA(root)] window of the 16-gadget scene.
    const double tau = 0.0025;
    CHECK(collapseToWide4(sah2, {TreeKind::SahCollapse, tau, 8}, sah4, error), "%s", error.c_str());
    CHECK(collapseToWide4(sah2, {TreeKind::MsahCostCollapse, tau, 8}, msah4, error), "%s", error.c_str());
    CHECK(collapseToWide4(sah2, {TreeKind::MemoryAware, tau, 8}, mem4, error), "%s", error.c_str());

    const TreeMetrics mSah = evaluateTree(sah4, tau);
    const TreeMetrics mMsah = evaluateTree(msah4, tau);
    const TreeMetrics mMem = evaluateTree(mem4, tau);

    CHECK(mMem.ememSectors * 1.05 < mMsah.ememSectors && mMem.ememSectors * 1.05 < mSah.ememSectors,
          "T8 strict gap too small: mem4=%.4f, msah4=%.4f, sah4=%.4f",
          mMem.ememSectors, mMsah.ememSectors, mSah.ememSectors);
    CHECK(mMem.cachedSectors < mMsah.cachedSectors,
          "expected mem4 to use fewer cached sectors on T8 (%llu vs %llu)",
          (unsigned long long)mMem.cachedSectors, (unsigned long long)mMsah.cachedSectors);
    std::printf("  T8 (tau=%.4f): E_mem sah4=%.4f, msah4=%.4f, mem4=%.4f (ratio %.2fx vs MSAH, %.2fx vs SAH)\n",
                tau, mSah.ememSectors, mMsah.ememSectors, mMem.ememSectors,
                mMsah.ememSectors / mMem.ememSectors, mSah.ememSectors / mMem.ememSectors);
}

static void testDistantTriangleEdge() {
    // T8 ray 573059 missed on the CPU but hit on CUDA with float-only arithmetic.
    Triangle tri{};
    const float vertices[3][3] = {
        {-4.4991417f, 658.43036f, 4182.0127f},
        {-4.62686f, 658.99274f, 4182.336f},
        {-4.6639924f, 659.44116f, 4181.407f},
    };
    std::copy_n(vertices[0], 3, tri.v0);
    std::copy_n(vertices[1], 3, tri.v1);
    std::copy_n(vertices[2], 3, tri.v2);
    Ray ray{{2245.0295f, 1797.1877f, 4969.4995f}, 0.0f,
            {-0.85173005f, -0.43079308f, -0.2982837f}, 6854.294f};
    float t = 0.0f;
    CHECK(!intersectTriangle(tri, ray, ray.tmin, ray.tmax, t), "distant ray outside an edge must miss");
    ray.org[1] = std::nextafter(ray.org[1], -INFINITY);
    CHECK(intersectTriangle(tri, ray, ray.tmin, ray.tmax, t), "adjacent ray inside the edge must hit");
    CHECK(std::fabs(t - 2641.31f) < 0.01f, "unexpected hit distance %g", double(t));
}

static void testGrazingTriangleDistance() {
    const Triangle triangle{{-3222.08691f, 746.140991f, -4015.54199f},
                            {-1997.276f, 746.140991f, -2827.60693f},
                            {-1999.83899f, 744.640991f, -2828.00293f}, 327802, {}};
    const Ray ray{{-2331.79932f, 716.513428f, -3132.45557f}, 0.807758987f,
                  {0.773792684f, 0.31290713f, 0.550757766f}, 20193.9746f};
    float distance = 0.0f;
    CHECK(intersectTriangle(triangle, ray, ray.tmin, ray.tmax, distance), "grazing Bistro ray should hit");
    CHECK(std::fabs(distance - 91.7599296f) < 0.001f, "incorrect grazing hit distance %g", double(distance));
}

void testHitIdentity() {
    const Ray ray{{0.5f, 0.5f, 1}, 0, {0, 0, -1}, 2};
    constexpr float z = -FLT_EPSILON;
    const std::vector<Triangle> triangles = {
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 10, {}},
        {{1, 1, 0}, {1, 0, 0}, {0, 1, 0}, 11, {}},
        {{1, 1, z}, {1, 0, z}, {0, 1, z}, 13, {}},
        {{1, 1, -1e-5f}, {1, 0, -1e-5f}, {0, 1, -1e-5f}, 12, {}},
    };
    const Hit cpu{1, 10};
    CHECK(compareHit(cpu, cpu, ray, &triangles) == HitComparison::Match, "same triangle");
    CHECK(compareHit(cpu, {1, 11}, ray, &triangles) == HitComparison::Tie, "shared edge tie");
    CHECK(compareHit(cpu, {1, 13}, ray, &triangles) == HitComparison::NearTie, "adjacent float depths");
    for (Hit bad : {Hit{1, 99}, Hit{1.00001f, 12}, Hit{1, UINT32_MAX}, Hit{NAN, 10}, Hit{1.1f, 10}})
        CHECK(compareHit(cpu, bad, ray, &triangles) == HitComparison::Mismatch, "invalid GPU hit");
}

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : ".";
    std::vector<Triangle> tris = randomTriangles(3000, 1);
    Box scene = emptyBox();
    for (const Triangle& t : tris) grow(scene, t.v0), grow(scene, t.v1), grow(scene, t.v2);
    std::vector<Ray> rays = isotropicLines(scene, 20000, 2);

    std::printf("traversal vs brute force\n");
    testTraversalMatchesBruteForce<2>(tris, rays);
    testTraversalMatchesBruteForce<4>(tris, rays);
    testHitIdentity();
    testDistantTriangleEdge();
    testGrazingTriangleDistance();
    std::printf("tiny scene (root is one leaf)\n");
    std::vector<Triangle> few(3, tris[0]);  // three overlapping copies, shifted
    for (uint32_t k = 1; k < 3; ++k) {
        for (float* v : {few[k].v0, few[k].v1, few[k].v2}) v[0] += 0.1f * k;
        few[k].id = k;
    }
    few[0].id = 0;
    Box fewBox = emptyBox();
    for (const Triangle& t : few) grow(fewBox, t.v0), grow(fewBox, t.v1), grow(fewBox, t.v2);
    testTraversalMatchesBruteForce<4>(few, isotropicLines(fewBox, 20000, 3));
    std::printf("all-hit and counters vs brute force\n");
    testAllHitAndCounters<2>(tris, rays);
    testAllHitAndCounters<4>(tris, rays);
    std::printf("trace dump\n");
    testTraceDump<2>(tris, rays, dir);
    testTraceDump<4>(tris, rays, dir);
    std::printf("file round trip\n");
    testRoundTrip(tris, dir);
    std::printf("OBJ loader\n");
    testObjLoader(dir);
    testQuadObjAndTiling(dir);
    std::printf("binary SAH builder\n");
    testBinarySahBuilder();
    std::printf("4-wide collapse, measured P, camera and bounce rays\n");
    testCollapseAndRays(tris);
    std::printf("short stack traversal\n");
    testShortStack<2>(tris, rays);
    testShortStack<4>(tris, rays);
    testCompactNodes();
    testGroupedTrianglePacking();
    testVertexDictionaryTraversal();
    testSiblingVertexTraversal();
    testMultiSiblingVertexTraversal();
    testSectorReplay();
    testRayGroupReuse();
    testHeightBoundedCollapse();
    testReferenceCollapseEnumeration();
    testReplayRefinementCoverage();
    testTreeletRegroup();
    testGroupedReplaySharedSectors();
    testSpillAwareRefinement();
    std::printf("T8 constructive strict gap\n");
    testT8StrictGap();
    std::printf("validator\n");
    testValidatorRejects(tris);
    std::printf("isotropic lines\n");
    testIsotropicLines();

    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
