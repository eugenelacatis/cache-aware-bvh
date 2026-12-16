#pragma once

// Ray-box, ray-triangle, and closest-hit and all-hit traversal for 2-wide and
// 4-wide trees, with per-ray counters, a shared-memory short stack for GPU
// kernels, and a hook for the node-access trace.
// Plain C++ marked HD, so the same code runs in CUDA kernels and CPU tests.

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "bvh_format.h"
#include "hd.h"
#include "packed_triangles.h"

constexpr int kShortStack = 12;

// Uses the sibling vertex layout with a different intersection loop.
struct FastSiblingVertexTriangle {};
// Shares the ray-direction bound across the deferred-ID loop and dense leaves.
struct PreparedSiblingVertexTriangle {};

struct Hit {
    float t;
    uint32_t triId;  // Triangle::id; UINT32_MAX when nothing was hit
};

struct RayInv {
    float org[3];
    float inv[3];
};

HD inline RayInv makeRayInv(const Ray& r) {
    RayInv ri;
    for (int a = 0; a < 3; ++a) {
        ri.org[a] = r.org[a];
        ri.inv[a] = 1.0f / r.dir[a];
    }
    return ri;
}

// Slab test. Returns true and the entry distance when the ray crosses `b`
// within [tmin, tmax].
HD inline bool intersectBox(const Box& b, const RayInv& ri, float tmin, float tmax, float& tEnter) {
    for (int a = 0; a < 3; ++a) {
        float t0 = (b.lo[a] - ri.org[a]) * ri.inv[a];
        float t1 = (b.hi[a] - ri.org[a]) * ri.inv[a];
        // Parallel rays on a slab face produce 0 * infinity. Clamp each
        // endpoint first so fmin/fmax replace a NaN with the current interval.
        tmin = fminf(fmaxf(tmin, t0), fmaxf(tmin, t1));
        tmax = fmaxf(fminf(tmax, t0), fminf(tmax, t1));
    }
    tEnter = tmin;
    return tmin <= tmax;
}

template <typename Real>
struct TriangleIntersection {
    Real det, u, v, t;
};

template <typename Real, class Record>
HD inline TriangleIntersection<Real> triangleIntersection(const Record& tri, const Ray& r,
                                                         Real (&e1)[3], Real (&e2)[3], Real (&s)[3]) {
    for (int a = 0; a < 3; ++a) {
        e1[a] = Real(tri.v1[a]) - tri.v0[a];
        e2[a] = Real(tri.v2[a]) - tri.v0[a];
        s[a] = Real(r.org[a]) - tri.v0[a];
    }
    Real p[3] = {r.dir[1] * e2[2] - r.dir[2] * e2[1], r.dir[2] * e2[0] - r.dir[0] * e2[2],
                 r.dir[0] * e2[1] - r.dir[1] * e2[0]};
    Real q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2],
                 s[0] * e1[1] - s[1] * e1[0]};
    return {
        e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2],
        s[0] * p[0] + s[1] * p[1] + s[2] * p[2],
        r.dir[0] * q[0] + r.dir[1] * q[1] + r.dir[2] * q[2],
        e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2],
    };
}

HD inline float maxAbsComponent(const float (&v)[3]) {
    return fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
}

// Moller-Trumbore with double-precision rechecking when float cancellation
// can change an edge or distance test. This also keeps CPU and GPU hit
// classification consistent when CUDA contracts multiply-adds.
template <class Record>
HD inline bool intersectTriangleWithDirection(const Record& tri, const Ray& r, float tmin, float tmax,
                                              float direction, float& t) {
    float e1[3], e2[3], s[3];
    const auto hit = triangleIntersection(tri, r, e1, e2, s);
    const float sign = copysignf(1.0f, hit.det);
    const float det = fabsf(hit.det);
    const float u = hit.u * sign;
    const float v = hit.v * sign;
    const float w = (det - u) - v;
    // Each triple product has six terms. Bound rounding using the largest
    // absolute factor of each vector, including both subtractions for w.
    const float edge1 = maxAbsComponent(e1);
    const float edge2 = maxAbsComponent(e2);
    const float origin = maxAbsComponent(s);
    const float scale = 32.0f * FLT_EPSILON;
    const float detError = scale * edge1 * edge2 * direction;
    if (det > 1e-12f + detError) {
        const float edgeError = detError + scale * origin * (edge1 + edge2) * direction;
        const float minEdge = fminf(u, fminf(v, w));
        if (minEdge < -edgeError) return false;
        if (minEdge > edgeError) {
            t = hit.t / hit.det;
            const float tError = (scale * origin * edge1 * edge2 + fabsf(t) * detError)
                / (det - detError) + 2.0f * FLT_EPSILON * fabsf(t);
            if (t < tmin - tError || t > tmax + tError) return false;
            // An in-range hit can still have an inaccurate distance when the
            // triangle is skinny or the ray nearly grazes it. Refine that hit
            // before it becomes the cutoff distance for the rest of the tree.
            const float tolerance = 4.0e-5f * fmaxf(1.0f, fabsf(t));
            if (tError <= tolerance && t > tmin + tError && t < tmax - tError) return true;
        }
    }

    double exactE1[3], exactE2[3], exactS[3];
    const auto precise = triangleIntersection(tri, r, exactE1, exactE2, exactS);
    if (fabs(precise.det) < 1e-12) return false;
    const double exactU = precise.u / precise.det;
    const double exactV = precise.v / precise.det;
    if (exactU < 0.0 || exactV < 0.0 || exactU + exactV > 1.0) return false;
    const double exactT = precise.t / precise.det;
    if (exactT <= tmin || exactT >= tmax) return false;
    t = static_cast<float>(exactT);
    return t > tmin && t < tmax;
}

template <class Record>
HD inline bool intersectTriangle(const Record& tri, const Ray& ray, float tmin, float tmax, float& t) {
    return intersectTriangleWithDirection(tri, ray, tmin, tmax, maxAbsComponent(ray.dir), t);
}

template <class Record = Triangle>
HD inline const Record* leafTriangles(const unsigned char* triSection, uint32_t ref) {
    return reinterpret_cast<const Record*>(triSection + uint64_t(refLeafSector(ref)) * leafOffsetUnit<Record>);
}

HD inline PackedTriangle loadIndexedTriangle(const float* vertices, uint32_t indices) {
    const float* v0 = vertices + 3 * (indices & kVertexIndexMask);
    const float* v1 = vertices + 3 * ((indices >> kVertexIndexBits) & kVertexIndexMask);
    const float* v2 = vertices + 3 * ((indices >> (2 * kVertexIndexBits)) & kVertexIndexMask);
    return {{v0[0], v0[1], v0[2]}, {v1[0], v1[1], v1[2]}, {v2[0], v2[1], v2[2]}, 0};
}

HD inline void intersectIndexedLeaf(const uint32_t* ids, const uint32_t* indexWords, const float* vertices,
                                    uint32_t firstIndices, uint32_t triangleCount, const Ray& ray, Hit& hit) {
    for (uint32_t i = 0; i < triangleCount; ++i) {
        const uint32_t indices = i == 0 ? firstIndices : indexWords[i - 1];
        float t;
        if (intersectTriangle(loadIndexedTriangle(vertices, indices), ray, ray.tmin, hit.t, t)) {
            hit.t = t;
            hit.triId = ids[i];
        }
    }
}

template <bool PreparedDirection = false>
HD inline void intersectIndexedLeafDeferredId(const uint32_t* ids, const uint32_t* indexWords, const float* vertices,
                                             uint32_t firstIndices, uint32_t triangleCount, const Ray& ray, Hit& hit,
                                             float direction = 0.0f) {
    if (triangleCount == 0) return;
    uint32_t winningIndex = triangleCount;
    uint32_t index = 0;
    uint32_t indices = firstIndices;
    while (true) {
        float t;
        const auto triangle = loadIndexedTriangle(vertices, indices);
        const bool intersects = PreparedDirection
            ? intersectTriangleWithDirection(triangle, ray, ray.tmin, hit.t, direction, t)
            : intersectTriangle(triangle, ray, ray.tmin, hit.t, t);
        if (intersects) {
            hit.t = t;
            winningIndex = index;
        }
        if (++index == triangleCount) break;
        indices = indexWords[index - 1];
    }
    // The distance cutoff has already been applied in triangle order.
    if (winningIndex != triangleCount) hit.triId = ids[winningIndex];
}

HD inline void intersectVertexDictionary(const unsigned char* triSection, uint32_t ref, uint32_t triangleCount,
                                         const Ray& ray, Hit& hit) {
    const auto* ids = reinterpret_cast<const uint32_t*>(triSection + vertexLeafByteOffset(ref));
    const uint32_t* indexWords = ids + triangleCount;
    const auto* vertices = reinterpret_cast<const float*>(indexWords + (triangleCount - 1));
    intersectIndexedLeaf(ids, indexWords, vertices, kFirstDictionaryIndices, triangleCount, ray, hit);
}

template <bool DeferId = false, bool PreparedDirection = false>
HD inline void intersectMixedVertexLeaf(const unsigned char* triSection, uint32_t ref, uint32_t triangleCount,
                                        const Ray& ray, Hit& hit, float direction = 0.0f) {
    const uint32_t* ids;
    const uint32_t* remainingIndices;
    const float* vertices;
    uint32_t firstIndices;
    if (refLeafSector(ref) & kSiblingVertexFlag) {
        const auto* leaf = triSection + siblingLeafByteOffset(ref);
        const auto* indexWords = reinterpret_cast<const uint32_t*>(leaf);
        firstIndices = indexWords[0];
        remainingIndices = indexWords + 1;
        ids = indexWords + triangleCount;
        vertices = reinterpret_cast<const float*>(leaf + siblingVertexByteDistance(firstIndices));
    } else {
        ids = reinterpret_cast<const uint32_t*>(triSection + vertexLeafByteOffset(ref));
        remainingIndices = ids + triangleCount;
        vertices = reinterpret_cast<const float*>(remainingIndices + (triangleCount - 1));
        firstIndices = kFirstDictionaryIndices;
    }
    if constexpr (DeferId) {
        intersectIndexedLeafDeferredId<PreparedDirection>(
            ids, remainingIndices, vertices, firstIndices, triangleCount, ray, hit, direction);
    } else {
        intersectIndexedLeaf(ids, remainingIndices, vertices, firstIndices, triangleCount, ray, hit);
    }
}

// Hooks the traversal calls on every fetch. A probe can count work or record
// the node-access trace; NoProbe compiles away.
struct NoProbe {
    HD void node(uint32_t /*index*/, int /*children*/) {}
    HD void leaf(uint32_t /*ref*/) {}
};

// Per-ray counters. boxesVisited counts child boxes tested inside fetched
// nodes (the scene box test is not counted). trianglesTested counts
// ray-triangle tests, which is every triangle of every fetched leaf.
struct RayStats {
    uint32_t boxesVisited;
    uint32_t trianglesTested;
};

struct CountProbe {
    RayStats stats{0, 0};
    HD void node(uint32_t, int children) { stats.boxesVisited += uint32_t(children); }
    HD void leaf(uint32_t ref) { stats.trianglesTested += refLeafCount(ref); }
};

template <class Probe>
HD inline auto visitNode(Probe& probe, uint32_t index, int children, float cutoff, int)
    -> decltype(probe.node(index, children, cutoff)) {
    return probe.node(index, children, cutoff);
}

template <class Probe>
HD inline void visitNode(Probe& probe, uint32_t index, int children, float, long) {
    probe.node(index, children);
}

// Plain array stack used on the CPU.
struct LocalStack {
    uint32_t ref[kMaxStack];
    float t[kMaxStack];
    int sp = 0;

    HD bool empty() const { return sp == 0; }
    HD void push(uint32_t r, float te) {
        ref[sp] = r;
        t[sp++] = te;
    }
    HD void pop(uint32_t& r, float& te) {
        --sp;
        r = ref[sp];
        te = t[sp];
    }
};

// Shared-memory short stack (Vaidyanathan et al. 2019): keeps the bottom
// `ShortSlots` entries in strided `__shared__` SRAM (`slot * Stride + tid`,
// bank-conflict-free when Stride is a multiple of 32) and spills deeper entries
// to per-thread overflow arrays.
template <int ShortSlots = kShortStack, int Stride = 128>
struct ShortStack {
    uint32_t* sharedRef;
    float* sharedT;
    uint32_t overflowRef[kMaxStack - ShortSlots];
    float overflowT[kMaxStack - ShortSlots];
    int sp = 0;

    HD bool empty() const { return sp == 0; }
    HD void push(uint32_t r, float te) {
        if (sp < ShortSlots) {
            sharedRef[sp * Stride] = r;
            sharedT[sp * Stride] = te;
        } else {
            overflowRef[sp - ShortSlots] = r;
            overflowT[sp - ShortSlots] = te;
        }
        ++sp;
    }
    HD void pop(uint32_t& r, float& te) {
        --sp;
        if (sp < ShortSlots) {
            r = sharedRef[sp * Stride];
            te = sharedT[sp * Stride];
        } else {
            r = overflowRef[sp - ShortSlots];
            te = overflowT[sp - ShortSlots];
        }
    }
};

// Every pop follows a push at the same depth. The spill arrays need no
// initialization until that push, and the inherited stack starts empty.
template <int ShortSlots = kShortStack, int Stride = 128>
struct LazyShortStack : ShortStack<ShortSlots, Stride> {
    HD LazyShortStack(uint32_t* refs, float* distances) {
        this->sharedRef = refs;
        this->sharedT = distances;
    }
};

// Shared traversal. Children are pushed far to near so the nearest box is
// popped first. `sceneBox` is the root's box from the file header.
// Closest-hit (AllHit = false) skips boxes beyond the current hit.
// All-hit (AllHit = true) visits every node and leaf whose box the ray crosses
// within [tmin, tmax]; it still returns the closest hit.
template <class Node>
HD inline const Box& childBox(const Node& node, int child) { return node.box[child]; }

struct DirectChildOrder4;

template <int W, bool AllHit, class Record = Triangle, class DeviceChildOrder = void,
          class Probe, class Stack, class Node>
HD inline Hit traverseWithStack(const Node* nodes, const unsigned char* triSection,
                                const Box& sceneBox, const Ray& ray, Probe& probe, Stack& stack) {
    Hit hit{ray.tmax, UINT32_MAX};
    RayInv ri = makeRayInv(ray);
    float tEnter;
    if (!intersectBox(sceneBox, ri, ray.tmin, ray.tmax, tEnter)) return hit;
    constexpr bool preparedDirection = std::is_same_v<Record, PreparedSiblingVertexTriangle>;
    const float direction = preparedDirection ? maxAbsComponent(ray.dir) : 0.0f;

    constexpr bool directOrder = std::is_same_v<DeviceChildOrder, DirectChildOrder4>;
    uint32_t ref = directOrder ? 0 : kEmptyRef;
    float tNode = tEnter;
    if constexpr (!directOrder) stack.push(0, tEnter);

    while (true) {
        if (!directOrder || refIsEmpty(ref)) {
            if (stack.empty()) break;
            stack.pop(ref, tNode);
        }
        if (!AllHit && tNode > hit.t) {
            if constexpr (directOrder) ref = kEmptyRef;
            continue;
        }

        if (refIsLeaf(ref)) {
            const uint32_t leafRef = ref;
            if constexpr (directOrder) ref = kEmptyRef;
            probe.leaf(leafRef);
            const uint32_t n = refLeafCount(leafRef);
            constexpr bool fastSiblingVertices =
                preparedDirection || std::is_same_v<Record, FastSiblingVertexTriangle>;
            constexpr bool siblingVertices = fastSiblingVertices || std::is_same_v<Record, SiblingVertexTriangle>;
            constexpr bool indexedVertices = siblingVertices || std::is_same_v<Record, VertexDictionaryTriangle>;
            if constexpr (siblingVertices) {
                if (refLeafSector(leafRef) & (kSiblingVertexFlag | kVertexDictionaryFlag)) {
                    intersectMixedVertexLeaf<fastSiblingVertices, preparedDirection>(
                        triSection, leafRef, n, ray, hit, direction);
                    continue;
                }
            } else if constexpr (indexedVertices) {
                if (refLeafSector(leafRef) & kVertexDictionaryFlag) {
                    intersectVertexDictionary(triSection, leafRef, n, ray, hit);
                    continue;
                }
            }
            using RawRecord = std::conditional_t<indexedVertices, DenseTriangle, Record>;
            const auto* tris = leafTriangles<RawRecord>(triSection, leafRef);
            for (uint32_t i = 0; i < n; ++i) {
                float t;
                const bool intersects = preparedDirection
                    ? intersectTriangleWithDirection(tris[i], ray, ray.tmin, hit.t, direction, t)
                    : intersectTriangle(tris[i], ray, ray.tmin, hit.t, t);
                if (intersects) {
                    hit.t = t;
                    hit.triId = tris[i].id;
                }
            }
            continue;
        }

        const auto& node = nodes[refNode(ref)];
        const float tFar = AllHit ? ray.tmax : hit.t;
        if constexpr (directOrder) {
            DeviceChildOrder{}(node, refNode(ref), ri, ray.tmin, tFar, probe, stack, ref, tNode);
            continue;
        } else if constexpr (!std::is_void_v<DeviceChildOrder>) {
            DeviceChildOrder{}(node, refNode(ref), ri, ray.tmin, tFar, probe, stack);
            continue;
        }
        uint32_t hitRef[W];
        float hitT[W];
        int count = 0, children = 0;
        for (int c = 0; c < W; ++c) {
            if (refIsEmpty(node.child[c])) break;
            ++children;
            float t;
            if (!intersectBox(childBox(node, c), ri, ray.tmin, tFar, t)) continue;
            // Insertion sort, farthest first.
            int j = count++;
            while (j > 0 && hitT[j - 1] < t) {
                hitT[j] = hitT[j - 1];
                hitRef[j] = hitRef[j - 1];
                --j;
            }
            hitT[j] = t;
            hitRef[j] = node.child[c];
        }
        visitNode(probe, refNode(ref), children, tFar, 0);
        for (int i = 0; i < count; ++i) {  // validateTree guarantees room
            stack.push(hitRef[i], hitT[i]);
        }
    }
    return hit;
}

template <int W, bool AllHit, class Probe>
HD inline Hit traverse(const typename NodeOf<W>::type* nodes, const unsigned char* triSection, const Box& sceneBox,
                       const Ray& ray, Probe& probe) {
    LocalStack stack;
    return traverseWithStack<W, AllHit>(nodes, triSection, sceneBox, ray, probe, stack);
}

template <int W, class Probe>
HD inline Hit traceClosest(const typename NodeOf<W>::type* nodes, const unsigned char* triSection, const Box& sceneBox,
                           const Ray& ray, Probe& probe) {
    return traverse<W, false>(nodes, triSection, sceneBox, ray, probe);
}

template <int W>
HD inline Hit traceClosest(const typename NodeOf<W>::type* nodes, const unsigned char* triSection, const Box& sceneBox,
                           const Ray& ray) {
    NoProbe probe;
    return traverse<W, false>(nodes, triSection, sceneBox, ray, probe);
}

template <int W, class Probe>
HD inline Hit traceAll(const typename NodeOf<W>::type* nodes, const unsigned char* triSection, const Box& sceneBox,
                       const Ray& ray, Probe& probe) {
    return traverse<W, true>(nodes, triSection, sceneBox, ray, probe);
}
