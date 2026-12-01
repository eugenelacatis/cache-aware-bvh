#pragma once

#include <cfloat>

#include "compact_node.h"
#include "traverse.h"

namespace leaf_repartition {

constexpr int kTraceThreads = 128;
constexpr int kRankThreads = 128;
constexpr int kLeafCapacity = 8;
constexpr uint32_t kDenseUnitsPerTriangle = sizeof(DenseTriangle) / leafOffsetUnit<DenseTriangle>;

// Distinct packed leaves are at least one triangle apart.
HD inline uint32_t packedLeafIndex(uint32_t ref) { return refLeafSector(ref) / kDenseUnitsPerTriangle; }

struct SectorRange {
    uint32_t first, end;
};

HD inline SectorRange packedSectorRange(uint32_t ref) {
    const uint64_t start = uint64_t(refLeafSector(ref)) * leafOffsetUnit<DenseTriangle>;
    const uint64_t end = start + refLeafCount(ref) * sizeof(DenseTriangle);
    return {static_cast<uint32_t>(start / kSectorBytes), static_cast<uint32_t>((end + kSectorBytes - 1) / kSectorBytes)};
}

struct BoundaryNeighbors {
    uint32_t previous = UINT32_MAX;
    uint32_t next = UINT32_MAX;
};

struct Pair {
    uint32_t leftNode, rightNode, group;
    uint32_t leftPackedLeaf, rightPackedLeaf;
    uint8_t left, right;
    uint8_t leftBranch, rightBranch;
    uint8_t leftSectors, rightSectors, sharedSectors;
};

struct RayVisits {
    const Ray* rays;
    const uint64_t* offsets;
    const uint64_t* keys;
    const float* cutoffs;
    const uint64_t* leafOffsets;
    const uint64_t* leafGroups;
    const uint8_t* stackDepths;
};

struct VisitProbe {
    const uint8_t* eligible;
    const uint64_t* offsets;
    uint32_t* counts;
    uint64_t* keys;
    float* cutoffs;
    uint32_t ray;
    const uint8_t* observedLeaves;
    uint32_t* leafCounts;
    const uint64_t* leafOffsets;
    uint64_t* leafGroups;
    uint8_t* stackDepths;
    const int* stackTop;

    HD void node(uint32_t index, int, float cutoff) {
#ifdef __CUDA_ARCH__
        if (eligible[index]) {
            const uint32_t slot = atomicAdd(counts + index, 1u);
            if (keys) {
                const uint64_t position = offsets[index] + slot;
                keys[position] = (uint64_t(index) << 32) | ray;
                cutoffs[position] = cutoff;
                if (stackDepths) stackDepths[position] = static_cast<uint8_t>(*stackTop);
            }
        }
#endif
    }

    HD void leaf(uint32_t ref) {
#ifdef __CUDA_ARCH__
        if (observedLeaves) {
            const uint32_t index = packedLeafIndex(ref);
            if (!observedLeaves[index]) return;
            const uint32_t slot = atomicAdd(leafCounts + index, 1u);
            if (leafGroups) leafGroups[leafOffsets[index] + slot] = (uint64_t(index) << 32) | (ray / 32);
        }
#endif
    }
};

template <class Record>
__global__ void recordVisits(const CompactNode4* nodes, const unsigned char* triangles, Box sceneBox,
                             const Ray* rays, uint32_t rayCount, VisitProbe probe) {
    __shared__ uint32_t stackRefs[kShortStack * kTraceThreads];
    __shared__ float stackDistances[kShortStack * kTraceThreads];
    const uint32_t ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rayCount) return;
    probe.ray = ray;
    LazyShortStack<kShortStack, kTraceThreads> stack(stackRefs + threadIdx.x, stackDistances + threadIdx.x);
    probe.stackTop = &stack.sp;
    traverseWithStack<4, false, Record>(nodes, triangles, sceneBox, rays[ray], probe, stack);
}

struct Score {
    uint32_t sectors = 0;
    uint32_t triangleTests = 0;
};

struct Move {
    uint32_t mask;
    uint32_t savedSectors;
    int32_t savedTests;
    uint32_t savedPayloadBytes;
};

struct LeafEdit {
    uint32_t leftCount, rightCount;
    Box leftBounds, rightBounds;
    Triangle triangles[2 * kLeafCapacity];
};

__device__ inline void extend(Box& bounds, const Triangle& triangle) {
    for (int axis = 0; axis < 3; ++axis) {
        bounds.lo[axis] = fminf(bounds.lo[axis], fminf(triangle.v0[axis], fminf(triangle.v1[axis], triangle.v2[axis])));
        bounds.hi[axis] = fmaxf(bounds.hi[axis], fmaxf(triangle.v0[axis], fmaxf(triangle.v1[axis], triangle.v2[axis])));
    }
}

__device__ inline Box fittedBounds(const Triangle* triangles, uint32_t selected) {
    Box bounds{{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
    while (selected) {
        extend(bounds, triangles[__ffs(selected) - 1]);
        selected &= selected - 1;
    }
    return bounds;
}

__device__ inline bool contains(const Box& outer, const Box& inner) {
    for (int axis = 0; axis < 3; ++axis) {
        if (inner.lo[axis] < outer.lo[axis] || inner.hi[axis] > outer.hi[axis]) return false;
    }
    return true;
}

// Fixed leaf counts preserve the packed sector ranges. Round candidate boxes
// outward onto the input node's grid for a traversal-cost estimate.
__device__ inline Box projectBounds(Box bounds, const CompactNode4& grid) {
    for (int axis = 0; axis < 3; ++axis) {
        const float origin = grid.origin[axis];
        const float step = grid.step[axis];
        int lo = 0;
        int hi = 0;
        if (step > 0.0f) {
            lo = static_cast<int>(fmax(0.0, fmin(255.0, floor((double(bounds.lo[axis]) - origin) / step))));
            hi = static_cast<int>(fmax(0.0, fmin(255.0, ceil((double(bounds.hi[axis]) - origin) / step))));
            while (lo > 0 && decodeBound(origin, step, lo) > bounds.lo[axis]) --lo;
            while (hi < 255 && decodeBound(origin, step, hi) < bounds.hi[axis]) ++hi;
        }
        bounds.lo[axis] = fminf(bounds.lo[axis], decodeBound(origin, step, lo));
        bounds.hi[axis] = fmaxf(bounds.hi[axis], decodeBound(origin, step, hi));
    }
    return bounds;
}

__device__ inline bool hitBefore(const Triangle* triangles, uint32_t mask, const Ray& ray, float cutoff) {
    while (mask) {
        float t;
        if (intersectTriangle(triangles[__ffs(mask) - 1], ray, ray.tmin, cutoff, t)) return true;
        mask &= mask - 1;
    }
    return false;
}

__device__ inline uint32_t chargeSectors(uint32_t group, uint32_t reuseGroups, uint32_t& lastGroup,
                                         uint32_t sectors) {
    const bool miss = lastGroup == UINT32_MAX || group - lastGroup > reuseGroups;
    lastGroup = group;
    return miss ? sectors : 0;
}

__device__ inline bool neighborTouched(uint32_t neighbor, uint32_t otherLeaf, uint32_t firstWarp,
                                       uint32_t groupWarps, const RayVisits& sample) {
    if (neighbor == UINT32_MAX || neighbor == otherLeaf) return false;
    uint64_t first = sample.leafOffsets[neighbor];
    const uint64_t end = sample.leafOffsets[neighbor + 1];
    uint64_t last = end;
    const uint64_t key = (uint64_t(neighbor) << 32) | firstWarp;
    while (first < last) {
        const uint64_t mid = first + (last - first) / 2;
        if (sample.leafGroups[mid] < key) first = mid + 1;
        else last = mid;
    }
    return first < end && static_cast<uint32_t>(sample.leafGroups[first]) - firstWarp < groupWarps;
}

template <bool ScoreNeighbors>
__device__ inline uint32_t chargeLeafSectors(uint32_t group, uint32_t reuseGroups, uint32_t& lastGroup,
                                            uint32_t sectors, BoundaryNeighbors boundary, uint32_t otherLeaf,
                                            const RayVisits& sample, uint32_t groupWarps) {
    const uint32_t charge = chargeSectors(group, reuseGroups, lastGroup, sectors);
    if constexpr (ScoreNeighbors) {
        // For a single submitted group, a visit to the adjacent leaf already
        // pays for the boundary sector. The edited leaves are charged jointly below.
        const uint32_t firstWarp = group * groupWarps;
        if (charge) return charge - neighborTouched(boundary.previous, otherLeaf, firstWarp, groupWarps, sample)
                                  - neighborTouched(boundary.next, otherLeaf, firstWarp, groupWarps, sample);
    }
    return charge;
}

template <bool ScoreNeighbors>
__device__ Score scorePair(const Pair& pair, const Triangle* triangles, uint32_t leftMask, uint32_t rightMask,
                           const Box& leftBox, const Box& rightBox, const RayVisits& sample, uint32_t reuseGroups,
                           const BoundaryNeighbors* neighbors, uint32_t groupWarps = 1) {
    const uint32_t leftCount = __popc(leftMask);
    const uint32_t rightCount = __popc(rightMask);
    uint32_t lastLeft = UINT32_MAX, lastRight = UINT32_MAX, lastShared = UINT32_MAX;
    uint64_t leftVisit = sample.offsets[pair.leftNode];
    uint64_t rightVisit = sample.offsets[pair.rightNode];
    const uint64_t leftEnd = sample.offsets[pair.leftNode + 1];
    const uint64_t rightEnd = sample.offsets[pair.rightNode + 1];
    const bool siblings = pair.leftNode == pair.rightNode;
    const BoundaryNeighbors leftBoundary = ScoreNeighbors ? neighbors[pair.leftPackedLeaf] : BoundaryNeighbors{};
    const BoundaryNeighbors rightBoundary = ScoreNeighbors ? neighbors[pair.rightPackedLeaf] : BoundaryNeighbors{};
    Score score;
    while (leftVisit < leftEnd || rightVisit < rightEnd) {
        const uint32_t leftRay = leftVisit < leftEnd ? static_cast<uint32_t>(sample.keys[leftVisit]) : UINT32_MAX;
        const uint32_t rightRay = rightVisit < rightEnd ? static_cast<uint32_t>(sample.keys[rightVisit]) : UINT32_MAX;
        const uint32_t index = min(leftRay, rightRay);
        const Ray ray = sample.rays[index];
        const RayInv inverse = makeRayInv(ray);
        float leftEntry, rightEntry;
        bool left = leftRay == index && intersectBox(leftBox, inverse, ray.tmin, sample.cutoffs[leftVisit], leftEntry);
        bool right = rightRay == index && intersectBox(rightBox, inverse, ray.tmin, sample.cutoffs[rightVisit], rightEntry);
        leftVisit += leftRay == index;
        rightVisit += rightRay == index;
        if (siblings && left && right) {
            // Equal child distances are popped in reverse slot order.
            if (leftEntry < rightEntry) right = !hitBefore(triangles, leftMask, ray, rightEntry);
            else left = !hitBefore(triangles, rightMask, ray, leftEntry);
        }
        // Submitted groups approximate access order. A zero window still
        // coalesces visits from the same group, but charges each new group.
        uint32_t group = index / 32;
        if constexpr (ScoreNeighbors) group /= groupWarps;
        if (left) {
            score.triangleTests += leftCount;
            score.sectors += chargeLeafSectors<ScoreNeighbors>(group, reuseGroups, lastLeft,
                pair.leftSectors - pair.sharedSectors, leftBoundary, pair.rightPackedLeaf, sample, groupWarps);
        }
        if (right) {
            score.triangleTests += rightCount;
            score.sectors += chargeLeafSectors<ScoreNeighbors>(group, reuseGroups, lastRight,
                pair.rightSectors - pair.sharedSectors, rightBoundary, pair.leftPackedLeaf, sample, groupWarps);
        }
        if (pair.sharedSectors && (left || right)) {
            score.sectors += chargeSectors(group, reuseGroups, lastShared, pair.sharedSectors);
        }
    }
    return score;
}

__device__ inline bool enoughVisits(const Pair& pair, const RayVisits& sample, uint32_t minVisits) {
    return sample.offsets[pair.leftNode + 1] - sample.offsets[pair.leftNode] >= minVisits &&
           sample.offsets[pair.rightNode + 1] - sample.offsets[pair.rightNode] >= minVisits;
}

struct VisitRange {
    uint64_t first, end;
};

__device__ uint32_t countCharges(const uint64_t* keys, VisitRange visits, uint32_t reuseGroups, uint32_t groupSize) {
    uint32_t lastGroup = UINT32_MAX;
    uint32_t charges = 0;
    for (auto visit = visits.first; visit < visits.end; ++visit) {
        const uint32_t group = static_cast<uint32_t>(keys[visit]) / groupSize;
        charges += chargeSectors(group, reuseGroups, lastGroup, 1);
    }
    return charges;
}

__device__ uint32_t countUnionCharges(const uint64_t* keys, VisitRange a, VisitRange b, uint32_t reuseGroups) {
    uint32_t lastGroup = UINT32_MAX;
    uint32_t charges = 0;
    while (a.first < a.end || b.first < b.end) {
        const uint32_t left = a.first < a.end ? static_cast<uint32_t>(keys[a.first]) : UINT32_MAX;
        const uint32_t right = b.first < b.end ? static_cast<uint32_t>(keys[b.first]) : UINT32_MAX;
        const uint32_t group = min(left, right);
        charges += chargeSectors(group, reuseGroups, lastGroup, 1);
        a.first += left == group;
        b.first += right == group;
    }
    return charges;
}

__device__ Move scoreMerge(uint32_t index, const CompactNode4& node, const RayVisits& sample,
                           uint32_t reuseGroups, uint32_t boxesPerTriangle) {
    VisitRange leafVisits[4];
    SectorRange sectors[4];
    uint32_t charges[4];
    uint32_t beforeTests = 0, leafSectors = 0, triangles = 0, children = 0;
    for (; children < 4 && !refIsEmpty(node.child[children]); ++children) {
        const uint32_t ref = node.child[children];
        const uint32_t leaf = packedLeafIndex(ref);
        const uint32_t count = refLeafCount(ref);
        const VisitRange visits{sample.leafOffsets[leaf], sample.leafOffsets[leaf + 1]};
        leafVisits[children] = visits;
        sectors[children] = packedSectorRange(ref);
        charges[children] = countCharges(sample.leafGroups, visits, reuseGroups, 1);
        beforeTests += count * static_cast<uint32_t>(visits.end - visits.first);
        triangles += count;
        leafSectors += charges[children] * (sectors[children].end - sectors[children].first);
        // A sector spans at most two packed leaves. Charge their shared
        // boundary once for the union of their observed ray groups.
        for (uint32_t other = 0; other < children; ++other) {
            const uint32_t start = max(sectors[other].first, sectors[children].first);
            const uint32_t end = min(sectors[other].end, sectors[children].end);
            if (end <= start) continue;
            const uint32_t combined = countUnionCharges(sample.leafGroups, visits, leafVisits[other], reuseGroups);
            leafSectors -= (end - start) * (charges[children] + charges[other] - combined);
        }
    }

    const VisitRange nodeVisits{sample.offsets[index], sample.offsets[index + 1]};
    const uint32_t visits = static_cast<uint32_t>(nodeVisits.end - nodeVisits.first);
    // Inlining keeps the incoming box, so every visit to the old node tests
    // the merged leaf. Bound the added triangle tests by the removed box tests.
    const int32_t savedTests = static_cast<int32_t>(beforeTests) - static_cast<int32_t>(visits * triangles);
    if (savedTests < -static_cast<int32_t>(visits * children / boxesPerTriangle)) return {};

    const uint32_t nodeCharges = countCharges(sample.keys, nodeVisits, reuseGroups, 32);
    const uint32_t mergedSectors = (triangles * sizeof(DenseTriangle) + kSectorBytes - 1) / kSectorBytes;
    const uint32_t before = leafSectors + nodeCharges * (sizeof(CompactNode4) / kSectorBytes);
    const uint32_t after = nodeCharges * mergedSectors;
    return after < before ? Move{(1u << triangles) - 1, before - after, savedTests, 0} : Move{};
}

__global__ void rankMerges(const Pair* pairs, uint32_t count, const CompactNode4* nodes,
                           RayVisits training, RayVisits selection, uint32_t reuseGroups, uint32_t minVisits,
                           uint32_t boxesPerTriangle, Move* accepted, unsigned long long* winner) {
    const uint32_t job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= count) return;
    const Pair pair = pairs[job];
    if (!enoughVisits(pair, training, minVisits) || !enoughVisits(pair, selection, minVisits)) return;
    const uint32_t index = pair.leftNode;
    const CompactNode4& node = nodes[index];
    if (!scoreMerge(index, node, training, reuseGroups, boxesPerTriangle).mask) return;
    const Move move = scoreMerge(index, node, selection, reuseGroups, boxesPerTriangle);
    if (!move.mask) return;
    accepted[job] = move;
    // Each merge removes a distinct leaf-only node.
    winner[pair.group] = UINT32_MAX - job;
}

__device__ inline bool better(const Move& a, const Move& b) {
    if (a.savedSectors != b.savedSectors) return a.savedSectors > b.savedSectors;
    if (a.savedPayloadBytes != b.savedPayloadBytes) return a.savedPayloadBytes > b.savedPayloadBytes;
    if (a.savedTests != b.savedTests) return a.savedTests > b.savedTests;
    return a.mask < b.mask;
}

__device__ inline Pair estimateResizedPair(Pair pair, uint32_t originalLeftCount, uint32_t leftCount,
                                          uint32_t rightCount) {
    if (leftCount != originalLeftCount) {
        // The final grouping pass will assign these blocks new addresses.
        // Until then give each leaf its aligned span without shared sectors.
        pair.leftSectors = (leftCount * sizeof(DenseTriangle) + kSectorBytes - 1) / kSectorBytes;
        pair.rightSectors = (rightCount * sizeof(DenseTriangle) + kSectorBytes - 1) / kSectorBytes;
        pair.sharedSectors = 0;
    }
    return pair;
}

__device__ inline const float* vertexAt(const Triangle* triangles, uint32_t position) {
    const Triangle& triangle = triangles[position / 3];
    const uint32_t vertex = position % 3;
    if (vertex == 0) return triangle.v0;
    return vertex == 1 ? triangle.v1 : triangle.v2;
}

__device__ uint64_t vertexSet(const Triangle* triangles, uint32_t index) {
    static_assert(3 * 2 * kLeafCapacity <= 64);
    uint64_t vertices = 0;
    for (uint32_t position = 3 * index; position < 3 * (index + 1); ++position) {
        const float* point = vertexAt(triangles, position);
        uint32_t first = 0;
        for (; first < position; ++first) {
            const float* previous = vertexAt(triangles, first);
            if (__float_as_uint(point[0]) == __float_as_uint(previous[0]) &&
                __float_as_uint(point[1]) == __float_as_uint(previous[1]) &&
                __float_as_uint(point[2]) == __float_as_uint(previous[2])) break;
        }
        vertices |= uint64_t{1} << first;
    }
    return vertices;
}

enum class VertexCost { None, Legacy, Indexed };

__device__ uint32_t packedVertexBytes(uint32_t mask, const uint64_t* triangleVertices, VertexCost cost) {
    const uint32_t count = __popc(mask);
    const uint32_t first = __ffs(mask) - 1;
    uint64_t vertices = 0;
    while (mask) {
        vertices |= triangleVertices[__ffs(mask) - 1];
        mask &= mask - 1;
    }
    const uint32_t unique = __popcll(vertices);
    // Indexed leaves reserve all three positions of the first triangle, even
    // if it repeats a vertex. Retain the original prototype's estimate too.
    const uint32_t dictionaryBytes = cost == VertexCost::Indexed
        ? vertexDictionaryBytes(count, unique + 3 - __popcll(triangleVertices[first]))
        : (4 + 7 * count + 12 * unique + 7) & ~7u;
    return min(dictionaryBytes, count * static_cast<uint32_t>(sizeof(DenseTriangle)));
}

__device__ Pair alignedVertexPair(Pair pair, uint32_t leftBytes, uint32_t rightBytes) {
    // Changing block footprints can move the final shared boundaries. Use
    // aligned sector estimates while evaluating the geometry alternatives.
    pair.leftSectors = (leftBytes + kSectorBytes - 1) / kSectorBytes;
    pair.rightSectors = (rightBytes + kSectorBytes - 1) / kSectorBytes;
    pair.sharedSectors = 0;
    return pair;
}

__device__ bool preservesVertexBlock(uint32_t beforeBytes, uint32_t afterBytes, uint32_t beforeCount, uint32_t afterCount) {
    // Keeping the encoded size and storage kind preserves the slot and
    // prevents removing the only dictionary and falling back to dense packing.
    const bool beforeDense = beforeBytes == beforeCount * sizeof(DenseTriangle);
    const bool afterDense = afterBytes == afterCount * sizeof(DenseTriangle);
    return beforeBytes == afterBytes && beforeDense == afterDense;
}

template <bool ScoreNeighbors>
__global__ void rankPairs(const Pair* pairs, const CompactNode4* nodes, const Node4* diskNodes,
                          const unsigned char* triangles, RayVisits training, RayVisits selection,
                          uint32_t reuseGroups, uint32_t minVisits, bool varyLeafCounts, VertexCost vertexCost,
                          const BoundaryNeighbors* neighbors, uint32_t groupWarps, Move* accepted,
                          unsigned long long* winner) {
    const Pair pair = pairs[blockIdx.x];
    if (!enoughVisits(pair, training, minVisits) || !enoughVisits(pair, selection, minVisits)) return;

    const int lane = threadIdx.x;
    const CompactNode4& leftNode = nodes[pair.leftNode];
    const CompactNode4& rightNode = nodes[pair.rightNode];
    const uint32_t leftRef = diskNodes[pair.leftNode].child[pair.left];
    const uint32_t rightRef = diskNodes[pair.rightNode].child[pair.right];
    const uint32_t leftCount = refLeafCount(leftRef);
    const uint32_t rightCount = refLeafCount(rightRef);
    const uint32_t count = leftCount + rightCount;
    const uint32_t original = (1u << leftCount) - 1;
    const uint32_t all = (1u << count) - 1;
    const Box leftBox = childBox(leftNode, pair.left);
    const Box rightBox = childBox(rightNode, pair.right);

    __shared__ Triangle blockTriangles[2 * kLeafCapacity];
    __shared__ uint64_t triangleVertices[2 * kLeafCapacity];
    __shared__ uint32_t baselineSectors, baselineTests, baselineLeftBytes, baselineRightBytes;
    __shared__ Move moves[kRankThreads];
    if (lane < count) {
        blockTriangles[lane] = lane < leftCount ? leafTriangles(triangles, leftRef)[lane]
                                                 : leafTriangles(triangles, rightRef)[lane - leftCount];
    }
    __syncthreads();
    const bool scoreVertex = vertexCost != VertexCost::None;
    const bool exactVertex = ScoreNeighbors && vertexCost == VertexCost::Indexed;
    if (scoreVertex) {
        if (lane < count) triangleVertices[lane] = vertexSet(blockTriangles, lane);
        __syncthreads();
    }
    if (lane == 0) {
        baselineLeftBytes = scoreVertex ? packedVertexBytes(original, triangleVertices, vertexCost) : 0;
        baselineRightBytes = scoreVertex ? packedVertexBytes(all ^ original, triangleVertices, vertexCost) : 0;
        const Pair before = scoreVertex && !exactVertex ? alignedVertexPair(pair, baselineLeftBytes, baselineRightBytes) : pair;
        const Score baseline = scorePair<ScoreNeighbors>(before, blockTriangles, original, all ^ original,
                                                         leftBox, rightBox, training, reuseGroups, neighbors, groupWarps);
        baselineSectors = baseline.sectors;
        baselineTests = baseline.triangleTests;
    }
    __syncthreads();
    const uint32_t baselinePayload = baselineLeftBytes + baselineRightBytes;

    Move best{};
    const uint32_t swapCount = leftCount * rightCount;
    const uint32_t candidates = count <= 8 ? (1u << count) : swapCount + (varyLeafCounts ? count : 0);
    for (uint32_t i = lane; i < candidates; i += blockDim.x) {
        uint32_t mask = i;
        if (count > 8) {
            mask = i < swapCount ? original ^ (1u << (i / rightCount)) ^ (1u << (leftCount + i % rightCount))
                                 : original ^ (1u << (i - swapCount));
        }
        const uint32_t newLeftCount = __popc(mask);
        const uint32_t newRightCount = count - newLeftCount;
        if (!newLeftCount || !newRightCount || newLeftCount > kLeafCapacity || newRightCount > kLeafCapacity ||
            (!varyLeafCounts && newLeftCount != leftCount) || mask == original || mask == (all ^ original)) continue;
        const Box fittedLeft = fittedBounds(blockTriangles, mask);
        const Box fittedRight = fittedBounds(blockTriangles, all ^ mask);
        if (pair.leftNode != pair.rightNode &&
            (!contains(diskNodes[pair.group].box[pair.leftBranch], fittedLeft) ||
             !contains(diskNodes[pair.group].box[pair.rightBranch], fittedRight))) continue;
        uint32_t payloadBytes = 0;
        Pair alternative = pair;
        if (scoreVertex) {
            const uint32_t leftBytes = packedVertexBytes(mask, triangleVertices, vertexCost);
            const uint32_t rightBytes = packedVertexBytes(all ^ mask, triangleVertices, vertexCost);
            payloadBytes = leftBytes + rightBytes;
            if (payloadBytes > baselinePayload) continue;
            if (exactVertex) {
                if (!preservesVertexBlock(baselineLeftBytes, leftBytes, leftCount, newLeftCount) ||
                    !preservesVertexBlock(baselineRightBytes, rightBytes, rightCount, newRightCount)) continue;
            } else {
                alternative = alignedVertexPair(pair, leftBytes, rightBytes);
            }
        } else {
            alternative = estimateResizedPair(pair, leftCount, newLeftCount, newRightCount);
        }
        const Score score = scorePair<ScoreNeighbors>(alternative, blockTriangles, mask, all ^ mask,
            projectBounds(fittedLeft, leftNode), projectBounds(fittedRight, rightNode),
            training, reuseGroups, neighbors, groupWarps);
        if (score.sectors <= baselineSectors && score.triangleTests <= baselineTests &&
            (score.sectors < baselineSectors || payloadBytes < baselinePayload)) {
            const Move candidate{mask, baselineSectors - score.sectors,
                                 static_cast<int32_t>(baselineTests - score.triangleTests),
                                 baselinePayload - payloadBytes};
            if (better(candidate, best)) best = candidate;
        }
    }

    moves[lane] = best;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            const Move next = moves[lane + stride];
            if (better(next, best)) best = next;
            moves[lane] = best;
        }
        __syncthreads();
    }

    if (lane == 0 && best.mask) {
        uint32_t afterBytes = baselinePayload;
        const Pair beforePair = scoreVertex && !exactVertex
            ? alignedVertexPair(pair, baselineLeftBytes, baselineRightBytes) : pair;
        const Score before = scorePair<ScoreNeighbors>(beforePair, blockTriangles, original, all ^ original,
                                                       leftBox, rightBox, selection, reuseGroups, neighbors, groupWarps);
        const uint32_t newLeftCount = __popc(best.mask);
        Pair alternative = pair;
        if (!scoreVertex) {
            alternative = estimateResizedPair(pair, leftCount, newLeftCount, count - newLeftCount);
        } else if (!exactVertex) {
            const uint32_t leftBytes = packedVertexBytes(best.mask, triangleVertices, vertexCost);
            const uint32_t rightBytes = packedVertexBytes(all ^ best.mask, triangleVertices, vertexCost);
            afterBytes = leftBytes + rightBytes;
            alternative = alignedVertexPair(pair, leftBytes, rightBytes);
        }
        const Score after = scorePair<ScoreNeighbors>(alternative, blockTriangles, best.mask, all ^ best.mask,
            projectBounds(fittedBounds(blockTriangles, best.mask), leftNode),
            projectBounds(fittedBounds(blockTriangles, all ^ best.mask), rightNode),
            selection, reuseGroups, neighbors, groupWarps);
        if (after.sectors <= before.sectors && after.triangleTests <= before.triangleTests && afterBytes <= baselinePayload &&
            (after.sectors < before.sectors || afterBytes < baselinePayload)) {
            accepted[blockIdx.x] = {best.mask, before.sectors - after.sectors,
                                   static_cast<int32_t>(before.triangleTests - after.triangleTests),
                                   baselinePayload - afterBytes};
            const auto priority = (static_cast<unsigned long long>(best.savedSectors) << 32) | (UINT32_MAX - blockIdx.x);
            // Every parent belongs to only one grandparent group, so the
            // winning edits in a cross-parent pass have disjoint endpoints.
            atomicMax(winner + pair.group, priority);
        }
    }
}

__global__ void makeEdits(const Pair* pairs, const Move* accepted, const uint32_t* winners,
                          const Node4* nodes, const unsigned char* triangles, LeafEdit* edits) {
    const uint32_t job = winners[blockIdx.x];
    const Pair pair = pairs[job];
    const uint32_t leftRef = nodes[pair.leftNode].child[pair.left];
    const uint32_t rightRef = nodes[pair.rightNode].child[pair.right];
    const uint32_t leftCount = refLeafCount(leftRef);
    const uint32_t count = leftCount + refLeafCount(rightRef);
    const uint32_t mask = accepted[job].mask;
    const uint32_t rightMask = ((1u << count) - 1) ^ mask;
    const auto* left = leafTriangles(triangles, leftRef);
    const auto* right = leafTriangles(triangles, rightRef);
    __shared__ Triangle original[2 * kLeafCapacity];
    const uint32_t index = threadIdx.x;
    if (index < count) original[index] = index < leftCount ? left[index] : right[index - leftCount];
    __syncthreads();
    LeafEdit& edit = edits[blockIdx.x];
    const uint32_t newLeftCount = __popc(mask);
    if (index == 0) {
        edit.leftCount = newLeftCount;
        edit.rightCount = count - newLeftCount;
        edit.leftBounds = fittedBounds(original, mask);
        edit.rightBounds = fittedBounds(original, rightMask);
    }
    if (index < count) {
        const bool goesLeft = mask & (1u << index);
        const uint32_t preceding = (1u << index) - 1;
        const uint32_t dest = goesLeft ? __popc(preceding & mask) : newLeftCount + __popc(preceding & rightMask);
        edit.triangles[dest] = original[index];
    }
}

__global__ void makeMergedEdits(const Pair* pairs, const uint32_t* winners, const Node4* nodes,
                               const unsigned char* triangles, LeafEdit* edits) {
    const Node4& node = nodes[pairs[winners[blockIdx.x]].leftNode];
    LeafEdit& edit = edits[blockIdx.x];
    const uint32_t index = threadIdx.x;
    uint32_t copied = 0;
    for (uint32_t slot = 0; slot < 4 && !refIsEmpty(node.child[slot]); ++slot) {
        const uint32_t ref = node.child[slot];
        const uint32_t count = refLeafCount(ref);
        if (index < count) edit.triangles[copied + index] = leafTriangles(triangles, ref)[index];
        copied += count;
    }
    if (index == 0) {
        edit.leftCount = copied;
        edit.rightCount = 0;
        edit.leftBounds = {};
        edit.rightBounds = {};
    }
}

}  // namespace leaf_repartition
