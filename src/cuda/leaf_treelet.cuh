#pragma once

#include "leaf_repartition.cuh"

namespace leaf_repartition {

constexpr uint32_t kTreeletFrontier = 7;

struct TreeletJob {
    uint32_t parent, child, slot;
    Box incoming;
};

struct TreeletLeaf {
    Box box;
    uint32_t ref;
    float probability;
};

struct TreeletFrontier {
    TreeletLeaf leaves[kTreeletFrontier];
    uint32_t siblings, size;
};

HD inline TreeletFrontier treeletFrontier(const Node4& parent, uint32_t slot, const Node4& child) {
    TreeletFrontier frontier{};
    for (uint32_t i = 0; i < 4 && !refIsEmpty(parent.child[i]); ++i) {
        if (i != slot) frontier.leaves[frontier.size++] = {parent.box[i], parent.child[i], parent.p[i]};
    }
    frontier.siblings = frontier.size;
    for (uint32_t i = 0; i < 4 && !refIsEmpty(child.child[i]); ++i) {
        frontier.leaves[frontier.size++] = {child.box[i], child.child[i], child.p[i]};
    }
    return frontier;
}

HD inline void setTreeletLeaf(Node4& node, uint32_t slot, const TreeletLeaf& leaf) {
    node.box[slot] = leaf.box;
    node.child[slot] = leaf.ref;
    node.p[slot] = leaf.probability;
}

// A zero mask removes the inner node. Otherwise preserve the outer slot of
// the group relative to surviving parent leaves, then append promoted leaves.
HD inline int buildTreelet(const TreeletFrontier& frontier, uint32_t mask, uint32_t oldSlot, uint32_t childRef,
                           Node4& outer, Node4& inner) {
    outer = {};
    inner = {};
    for (int i = 0; i < 4; ++i) outer.child[i] = inner.child[i] = kEmptyRef;
    uint32_t outerCount = 0, innerCount = 0;
    int groupSlot = -1;
    Box group{};
    for (uint32_t leaf = 0; leaf < frontier.size; ++leaf) {
        if (leaf == oldSlot && mask) groupSlot = outerCount++;
        const TreeletLeaf& entry = frontier.leaves[leaf];
        if (mask & (1u << leaf)) {
            if (innerCount == 0) group = entry.box;
            for (int axis = 0; axis < 3; ++axis) {
                group.lo[axis] = fminf(group.lo[axis], entry.box.lo[axis]);
                group.hi[axis] = fmaxf(group.hi[axis], entry.box.hi[axis]);
            }
            setTreeletLeaf(inner, innerCount++, entry);
        } else {
            setTreeletLeaf(outer, outerCount++, entry);
        }
    }
    if (groupSlot >= 0) setTreeletLeaf(outer, groupSlot, {group, childRef, 0});
    return groupSlot;
}

struct TreeletTraffic {
    uint32_t refs[kTreeletFrontier], privateSectors[kTreeletFrontier], sharedMasks[kTreeletFrontier - 1];
    uint32_t size, shared;
};

__device__ bool mapTreeletTraffic(const TreeletFrontier& frontier, TreeletTraffic& traffic) {
    traffic.size = frontier.size;
    traffic.shared = 0;
    for (uint32_t i = 0; i < frontier.size; ++i) {
        traffic.refs[i] = frontier.leaves[i].ref;
        const SectorRange span = packedSectorRange(traffic.refs[i]);
        traffic.privateSectors[i] = span.end - span.first;
        for (uint32_t j = 0; j < i; ++j) {
            if (traffic.refs[i] == traffic.refs[j]) return false;
            const SectorRange other = packedSectorRange(traffic.refs[j]);
            if (max(span.first, other.first) < min(span.end, other.end)) {
                // A sector can straddle only one boundary between packed leaves.
                --traffic.privateSectors[i];
                --traffic.privateSectors[j];
                traffic.sharedMasks[traffic.shared++] = (1u << i) | (1u << j);
            }
        }
    }
    return true;
}

struct TreeletStack {
    uint32_t refs[kTreeletFrontier];
    float distances[kTreeletFrontier];
    int outside, sp = 0;
    uint32_t spills = 0;
    bool entry = true;

    HD explicit TreeletStack(int pending) : outside(pending) {}
    HD bool empty() const { return sp == 0; }
    HD void push(uint32_t ref, float distance) {
        // The local traversal seeds the parent that has already been popped.
        spills += !entry && outside + sp >= kShortStack;
        entry = false;
        refs[sp] = ref;
        distances[sp++] = distance;
    }
    HD void pop(uint32_t& ref, float& distance) {
        --sp;
        ref = refs[sp];
        distance = distances[sp];
    }
};

struct TreeletProbe {
    const TreeletTraffic* traffic;
    uint32_t leaves = 0, boxes = 0, triangles = 0, innerVisits = 0;

    HD void node(uint32_t index, int children) {
        boxes += children;
        innerVisits += index == 1;
    }
    HD void leaf(uint32_t ref) {
        triangles += refLeafCount(ref);
        for (uint32_t i = 0; i < traffic->size; ++i) {
            if (traffic->refs[i] == ref) leaves |= 1u << i;
        }
    }
};

struct TreeletScore {
    uint64_t sectors, boxes, triangles, spills;
    uint32_t childVisits;
};

__device__ TreeletScore scoreTreelet(const TreeletJob& job, const CompactNode4* nodes, const TreeletTraffic& traffic,
                                   const unsigned char* triangles, const RayVisits& sample, uint32_t reuseGroups) {
    TreeletScore score{};
    uint32_t lastNode = UINT32_MAX;
    uint32_t lastLeaf[kTreeletFrontier], lastShared[kTreeletFrontier - 1];
    for (auto& group : lastLeaf) group = UINT32_MAX;
    for (auto& group : lastShared) group = UINT32_MAX;
    for (auto visit = sample.offsets[job.parent]; visit < sample.offsets[job.parent + 1]; ++visit) {
        const uint32_t index = static_cast<uint32_t>(sample.keys[visit]);
        Ray ray = sample.rays[index];
        ray.tmax = sample.cutoffs[visit];
        TreeletStack stack(sample.stackDepths[visit]);
        TreeletProbe probe{&traffic};
        traverseWithStack<4, false, DenseTriangle>(nodes, triangles, job.incoming, ray, probe, stack);
        score.boxes += probe.boxes;
        score.triangles += probe.triangles;
        score.spills += stack.spills;
        score.childVisits += probe.innerVisits;

        const uint32_t group = index / 32;
        if (probe.innerVisits) score.sectors += chargeSectors(group, reuseGroups, lastNode, sizeof(CompactNode4) / kSectorBytes);
        for (uint32_t mask = probe.leaves; mask; mask &= mask - 1) {
            const uint32_t slot = __ffs(mask) - 1;
            score.sectors += chargeSectors(group, reuseGroups, lastLeaf[slot], traffic.privateSectors[slot]);
        }
        for (uint32_t i = 0; i < traffic.shared; ++i) {
            if (probe.leaves & traffic.sharedMasks[i]) score.sectors += chargeSectors(group, reuseGroups, lastShared[i], 1);
        }
    }
    return score;
}

struct TreeletMove {
    uint64_t sectors, boxes, triangles, spills;
    uint32_t mask, childVisits;
};

__device__ TreeletMove treeletSavings(const TreeletScore& before, const TreeletScore& after, uint32_t mask) {
    if (after.sectors > before.sectors || after.boxes > before.boxes || after.triangles > before.triangles ||
        after.spills > before.spills) return {};
    return {before.sectors - after.sectors, before.boxes - after.boxes, before.triangles - after.triangles,
            before.spills - after.spills, mask, after.childVisits};
}

struct TreeletChoice {
    uint64_t rankSectors, rankSpills;
    TreeletMove move;
};

__device__ bool betterTreelet(const TreeletChoice& a, const TreeletChoice& b) {
    if (a.rankSectors != b.rankSectors) return a.rankSectors > b.rankSectors;
    if (a.rankSpills != b.rankSpills) return a.rankSpills > b.rankSpills;
    if (a.move.sectors != b.move.sectors) return a.move.sectors > b.move.sectors;
    if (a.move.spills != b.move.spills) return a.move.spills > b.move.spills;
    return a.move.mask < b.move.mask;
}

__global__ void rankTreelets(const TreeletJob* jobs, const Node4* packed, const CompactNode4* nodes,
                            const unsigned char* triangles, RayVisits training, RayVisits selection,
                            uint32_t reuseGroups, uint32_t minVisits, TreeletMove* selected) {
    const TreeletJob job = jobs[blockIdx.x];
    if (training.offsets[job.parent + 1] - training.offsets[job.parent] < minVisits ||
        selection.offsets[job.parent + 1] - selection.offsets[job.parent] < minVisits) return;

    __shared__ TreeletFrontier frontier;
    __shared__ TreeletTraffic traffic;
    __shared__ TreeletScore originalTraining, originalSelection;
    __shared__ bool valid;
    const uint32_t lane = threadIdx.x;
    if (lane == 0) {
        frontier = treeletFrontier(packed[job.parent], job.slot, packed[job.child]);
        valid = mapTreeletTraffic(frontier, traffic);
        if (valid) {
            CompactNode4 original[2]{nodes[job.parent], nodes[job.child]};
            original[0].child[job.slot] = 1;
            originalTraining = scoreTreelet(job, original, traffic, triangles, training, reuseGroups);
            originalSelection = scoreTreelet(job, original, traffic, triangles, selection, reuseGroups);
        }
    }
    __syncthreads();
    if (!valid) return;

    TreeletChoice choice{};
    const uint32_t limit = 1u << frontier.size;
    const uint32_t originalMask = limit - (1u << frontier.siblings);
    const uint32_t innerCount = __popc(lane);
    const uint32_t outerCount = frontier.size - innerCount + (innerCount != 0);
    if (lane < limit && lane != originalMask && innerCount != 1 && innerCount <= 4 && outerCount >= 2 && outerCount <= 4) {
        Node4 outer, inner;
        CompactNode4 alternative[2]{};
        buildTreelet(frontier, lane, job.slot, 1, outer, inner);
        if (encodeNode(outer, alternative[0]) && (lane == 0 || encodeNode(inner, alternative[1]))) {
            const TreeletScore rank = scoreTreelet(job, alternative, traffic, triangles, training, reuseGroups);
            const TreeletMove gain = treeletSavings(originalTraining, rank, lane);
            if (gain.sectors || gain.spills) {
                const TreeletScore check = scoreTreelet(job, alternative, traffic, triangles, selection, reuseGroups);
                const TreeletMove move = treeletSavings(originalSelection, check, lane);
                if (move.sectors || move.spills) choice = {gain.sectors, gain.spills, move};
            }
        }
    }

    __shared__ TreeletChoice winners[kRankThreads];
    winners[lane] = choice;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride && betterTreelet(winners[lane + stride], winners[lane])) winners[lane] = winners[lane + stride];
        __syncthreads();
    }
    if (lane == 0) selected[blockIdx.x] = winners[0].move;
}

}  // namespace leaf_repartition
