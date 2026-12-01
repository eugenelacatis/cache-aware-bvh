#pragma once

#include "leaf_repartition.cuh"

namespace leaf_repartition {

__device__ Score observedSplitSource(const Pair& pair, uint32_t count, const RayVisits& sample, uint32_t reuseGroups) {
    const uint32_t leaf = pair.leftPackedLeaf;
    const VisitRange visits{sample.leafOffsets[leaf], sample.leafOffsets[leaf + 1]};
    return {countCharges(sample.leafGroups, visits, reuseGroups, 1) * pair.leftSectors,
            static_cast<uint32_t>(visits.end - visits.first) * count};
}

__device__ Score scoreSplit(const Pair& pair, const Node4& original, const Triangle* triangles, uint32_t count,
                            uint32_t mask, const RayVisits& sample, uint32_t reuseGroups) {
    const uint32_t rightMask = ((1u << count) - 1) ^ mask;
    const uint32_t leftCount = __popc(mask);
    const uint32_t rightCount = count - leftCount;
    Node4 node = original;
    node.child[pair.left] = makeLeafRef(0, leftCount);
    node.child[pair.right] = makeLeafRef(0, rightCount);
    node.box[pair.left] = fittedBounds(triangles, mask);
    node.box[pair.right] = fittedBounds(triangles, rightMask);
    CompactNode4 encoded;
    if (!encodeNode(node, encoded)) return {UINT32_MAX, UINT32_MAX};
    const Pair alternative = estimateResizedPair(pair, count, leftCount, rightCount);
    // Incoming cutoffs include earlier branches. Other children of this parent can only
    // remove more visits to the new leaves. Each new leaf is charged its own aligned span.
    return scorePair<false>(alternative, triangles, mask, rightMask, childBox(encoded, pair.left),
                            childBox(encoded, pair.right), sample, reuseGroups, nullptr);
}

__device__ Move splitSavings(uint32_t mask, Score before, Score after, uint64_t extraBoxes) {
    if (after.sectors >= before.sectors || after.triangleTests >= before.triangleTests ||
        before.triangleTests - after.triangleTests < extraBoxes) return {};
    return {mask, before.sectors - after.sectors, static_cast<int32_t>(before.triangleTests - after.triangleTests), 0};
}

__global__ void rankSplits(const Pair* pairs, const Node4* nodes, const unsigned char* payload,
                           RayVisits training, RayVisits selection, uint32_t reuseGroups, uint32_t minVisits,
                           Move* accepted, unsigned long long* winners) {
    const uint32_t lane = threadIdx.x;
    const Pair pair = pairs[blockIdx.x];
    const Node4& parent = nodes[pair.leftNode];
    const uint32_t ref = parent.child[pair.left];
    const uint32_t count = refLeafCount(ref);
    const uint32_t leaf = pair.leftPackedLeaf;
    if (training.leafOffsets[leaf + 1] - training.leafOffsets[leaf] < minVisits ||
        selection.leafOffsets[leaf + 1] - selection.leafOffsets[leaf] < minVisits) return;

    __shared__ Triangle triangles[kLeafCapacity];
    __shared__ uint32_t beforeSectors, beforeTests;
    __shared__ Move moves[kRankThreads];
    if (lane < count) triangles[lane] = leafTriangles(payload, ref)[lane];
    if (lane == 0) {
        const Score before = observedSplitSource(pair, count, training, reuseGroups);
        beforeSectors = before.sectors;
        beforeTests = before.triangleTests;
    }
    __syncthreads();

    // At most 128 partitions for an eight-triangle leaf. Keeping triangle zero in
    // its old slot gives a stable ordering for equivalent partitions.
    const uint32_t mask = 1u | (lane << 1);
    Move best{};
    if (mask < (1u << count) - 1) {
        const Score after = scoreSplit(pair, parent, triangles, count, mask, training, reuseGroups);
        const auto extraBoxes = training.offsets[pair.group + 1] - training.offsets[pair.group];
        best = splitSavings(mask, {beforeSectors, beforeTests}, after, extraBoxes);
    }
    moves[lane] = best;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            if (better(moves[lane + stride], best)) best = moves[lane + stride];
            moves[lane] = best;
        }
        __syncthreads();
    }
    if (lane == 0 && best.mask) {
        const Score before = observedSplitSource(pair, count, selection, reuseGroups);
        const Score after = scoreSplit(pair, parent, triangles, count, best.mask, selection, reuseGroups);
        const auto extraBoxes = selection.offsets[pair.group + 1] - selection.offsets[pair.group];
        const Move move = splitSavings(best.mask, before, after, extraBoxes);
        if (move.mask) {
            accepted[blockIdx.x] = move;
            const auto priority = (static_cast<unsigned long long>(best.savedSectors) << 32) | (UINT32_MAX - blockIdx.x);
            atomicMax(winners + pair.group, priority);
        }
    }
}

struct ReplayWork {
    unsigned long long boxes, triangles, spills;
};

struct WorkReplayStack : LazyShortStack<kShortStack, kTraceThreads> {
    using LazyShortStack::LazyShortStack;
    uint32_t spills = 0;

    HD void push(uint32_t ref, float distance) {
        spills += sp >= kShortStack;
        LazyShortStack::push(ref, distance);
    }
};

__global__ void measureReplayWork(const CompactNode4* nodes, const unsigned char* triangles, Box sceneBox,
                                  const Ray* rays, uint32_t count, ReplayWork* work) {
    __shared__ uint32_t stackRefs[kShortStack * kTraceThreads];
    __shared__ float stackDistances[kShortStack * kTraceThreads];
    const uint32_t ray = blockIdx.x * blockDim.x + threadIdx.x;
    WorkReplayStack stack(stackRefs + threadIdx.x, stackDistances + threadIdx.x);
    CountProbe probe;
    if (ray < count) traverseWithStack<4, false, DenseTriangle>(nodes, triangles, sceneBox, rays[ray], probe, stack);
    unsigned long long boxes = probe.stats.boxesVisited, tests = probe.stats.trianglesTested, spills = stack.spills;
    for (int stride = 16; stride > 0; stride /= 2) {
        boxes += __shfl_down_sync(0xffffffff, boxes, stride);
        tests += __shfl_down_sync(0xffffffff, tests, stride);
        spills += __shfl_down_sync(0xffffffff, spills, stride);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&work->boxes, boxes);
        atomicAdd(&work->triangles, tests);
        atomicAdd(&work->spills, spills);
    }
}

}  // namespace leaf_repartition
