#pragma once

#include "leaf_repartition.cuh"

namespace leaf_repartition {

constexpr uint32_t kMaxPlacementTileLeaves = 4096;

struct PlacementSlot {
    uint32_t node, packed;
    uint8_t child;
    bool movable;
};

struct PlacementSwap {
    uint32_t a, b;
    int32_t rankingGain, selectionGain;
};

__device__ VisitRange leafVisitRange(const RayVisits& sample, uint32_t leaf) {
    return {sample.leafOffsets[leaf], sample.leafOffsets[leaf + 1]};
}

struct LeafWindow {
    uint64_t rankingRepeats;
    uint64_t selectionRepeats;
    uint32_t bytes;
};

struct WindowSlot {
    uint32_t leaf, firstByte, endByte;

    HD SectorRange sectors() const {
        return {firstByte / kSectorBytes, (endByte + kSectorBytes - 1) / kSectorBytes};
    }
};

__device__ BoundaryNeighbors windowBoundary(const WindowSlot* slots, uint32_t count, uint32_t index) {
    const auto [begin, end] = slots[index].sectors();
    const uint32_t lane = index % kGroupedDenseWindow;
    BoundaryNeighbors boundary;
    if (lane > 0 && slots[index - 1].sectors().end > begin) boundary.previous = slots[index - 1].leaf;
    if (lane + 1 < kGroupedDenseWindow && index + 1 < count && slots[index + 1].sectors().first < end) {
        boundary.next = slots[index + 1].leaf;
    }
    return boundary;
}

__device__ uint64_t repeatedSectors(const WindowSlot& slot, BoundaryNeighbors boundary, RayVisits sample,
                                    uint32_t reuseGroups, const uint32_t* charges) {
    const uint32_t leaf = slot.leaf;
    const auto [first, end] = slot.sectors();
    const bool sharesPrevious = boundary.previous != UINT32_MAX;
    const bool sharesNext = boundary.next != UINT32_MAX;
    const uint32_t ownSectors = end - first - sharesPrevious - sharesNext;
    uint64_t repeats = uint64_t(ownSectors) * (max(charges[leaf], 1u) - 1);
    if (sharesNext) {
        // Each shared sector belongs to the first leaf for counting purposes.
        const uint32_t combined = countUnionCharges(sample.leafGroups, leafVisitRange(sample, leaf),
                                                   leafVisitRange(sample, boundary.next), reuseGroups);
        repeats += max(combined, 1u) - 1;
    }
    return repeats;
}

__global__ void rankLeafWindows(const WindowSlot* slots, uint32_t count,
                                 RayVisits ranking, RayVisits selection, uint32_t reuseGroups,
                                 const uint32_t* rankingCharges, const uint32_t* selectionCharges,
                                 LeafWindow* windows, double* rank) {
    const uint32_t lane = threadIdx.x;
    const uint32_t first = blockIdx.x * kGroupedDenseWindow;
    const uint32_t index = first + lane;
    __shared__ uint64_t rankingRepeats[kGroupedDenseWindow], selectionRepeats[kGroupedDenseWindow];
    rankingRepeats[lane] = selectionRepeats[lane] = 0;
    if (index < count) {
        const WindowSlot slot = slots[index];
        const auto boundary = windowBoundary(slots, count, index);
        rankingRepeats[lane] = repeatedSectors(slot, boundary, ranking, reuseGroups, rankingCharges);
        selectionRepeats[lane] = repeatedSectors(slot, boundary, selection, reuseGroups, selectionCharges);
    }
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            rankingRepeats[lane] += rankingRepeats[lane + stride];
            selectionRepeats[lane] += selectionRepeats[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        const uint32_t last = min(first + uint32_t(kGroupedDenseWindow), count) - 1;
        const uint32_t bytes = (slots[last].sectors().end - slots[first].sectors().first) * kSectorBytes;
        windows[blockIdx.x] = {rankingRepeats[0], selectionRepeats[0], bytes};
        rank[blockIdx.x] = double(rankingRepeats[0]) / bytes;
    }
}

__global__ void countLeafCharges(const PlacementSlot* slots, uint32_t count, RayVisits ranking, RayVisits selection,
                                  uint32_t reuseGroups, uint32_t* rankingCharges, uint32_t* selectionCharges) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const uint32_t leaf = packedLeafIndex(slots[index].packed);
    rankingCharges[leaf] = countCharges(ranking.leafGroups, leafVisitRange(ranking, leaf), reuseGroups, 1);
    selectionCharges[leaf] = countCharges(selection.leafGroups, leafVisitRange(selection, leaf), reuseGroups, 1);
}

__global__ void classifyHotLeaves(const PlacementSlot* slots, uint32_t count, const uint32_t* charges,
                                  uint32_t* sizeKeys, uint32_t* heatKeys) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const PlacementSlot slot = slots[index];
    const uint32_t size = 3 * refLeafCount(slot.packed);
    const uint32_t heat = 2 - min(charges[packedLeafIndex(slot.packed)], 2u);
    sizeKeys[index] = slot.movable ? size : UINT32_MAX;
    heatKeys[index] = slot.movable ? size + heat : UINT32_MAX;
}

__global__ void mapHotSlots(const PlacementSlot* slots, uint32_t count, const uint32_t* destinations,
                            const uint32_t* sources, uint32_t* assignment) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    assignment[packedLeafIndex(slots[destinations[index]].packed)] = packedLeafIndex(slots[sources[index]].packed);
}

__device__ bool observedLeaf(const RayVisits& sample, uint32_t leaf) {
    return sample.leafOffsets[leaf] != sample.leafOffsets[leaf + 1];
}

__global__ void countActiveSectors(const PlacementSlot* slots, uint32_t count, const BoundaryNeighbors* neighbors,
                                   const uint32_t* assignment, RayVisits sample, uint32_t* before, uint32_t* after) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const uint32_t ref = slots[index].packed;
    const uint32_t leaf = packedLeafIndex(ref);
    const uint32_t next = neighbors[leaf].next;
    const SectorRange range = packedSectorRange(ref);
    const uint32_t span = range.end - range.first;
    // Count the union of active 32-byte sectors on the replay sample. Each
    // boundary has two occupants and is corrected from its first slot only.
    before[index] = observedLeaf(sample, leaf) ? span - (next != UINT32_MAX && observedLeaf(sample, next)) : 0;
    after[index] = observedLeaf(sample, assignment[leaf])
                 ? span - (next != UINT32_MAX && observedLeaf(sample, assignment[next])) : 0;
}

__device__ int32_t sharedSectorSavings(uint32_t a, uint32_t b, const RayVisits& sample,
                                       uint32_t reuseGroups, const uint32_t* charges) {
    const uint32_t combined = countUnionCharges(sample.leafGroups, leafVisitRange(sample, a),
                                                leafVisitRange(sample, b), reuseGroups);
    return static_cast<int32_t>(charges[a] + charges[b] - combined);
}

__device__ int32_t boundaryGain(uint32_t a, uint32_t b, uint32_t neighbor, const RayVisits& sample,
                                uint32_t reuseGroups, const uint32_t* charges) {
    // The sector between the two exchanged slots keeps the same occupants.
    if (neighbor == UINT32_MAX || neighbor == b) return 0;
    return sharedSectorSavings(b, neighbor, sample, reuseGroups, charges) -
           sharedSectorSavings(a, neighbor, sample, reuseGroups, charges);
}

__device__ int32_t placementGain(const WindowSlot& first, const WindowSlot& second,
                                 BoundaryNeighbors firstBoundary, BoundaryNeighbors secondBoundary, const RayVisits& sample,
                                 uint32_t reuseGroups, const uint32_t* charges) {
    const uint32_t a = first.leaf, b = second.leaf;
    const SectorRange spanA = first.sectors();
    const SectorRange spanB = second.sectors();
    const int32_t spanDifference = static_cast<int32_t>(spanA.end - spanA.first) -
                                   static_cast<int32_t>(spanB.end - spanB.first);
    const int32_t chargeDifference = static_cast<int32_t>(charges[a]) - static_cast<int32_t>(charges[b]);
    return chargeDifference * spanDifference +
           boundaryGain(a, b, firstBoundary.previous, sample, reuseGroups, charges) +
           boundaryGain(a, b, firstBoundary.next, sample, reuseGroups, charges) +
           boundaryGain(b, a, secondBoundary.previous, sample, reuseGroups, charges) +
           boundaryGain(b, a, secondBoundary.next, sample, reuseGroups, charges);
}

__device__ bool betterPlacement(const PlacementSwap& a, const PlacementSwap& b) {
    if (a.rankingGain != b.rankingGain) return a.rankingGain > b.rankingGain;
    if (a.selectionGain != b.selectionGain) return a.selectionGain > b.selectionGain;
    if (a.a != b.a) return a.a < b.a;
    return a.b < b.b;
}

__global__ void rankPlacement(const PlacementSlot* slots, const WindowSlot* layout, uint32_t count, uint32_t tileLeaves,
                               RayVisits ranking, RayVisits selection, uint32_t reuseGroups,
                               const uint32_t* rankingCharges, const uint32_t* selectionCharges,
                               PlacementSwap* selected) {
    // Every tile contains whole aligned packing windows. Each tile's
    // chosen swap can be applied independently of the other tiles.
    const uint32_t start = blockIdx.x * tileLeaves;
    const uint32_t width = min(tileLeaves, count - start);
    const uint32_t lane = threadIdx.x;
    PlacementSwap best{};
    for (uint32_t index = lane; index < width * width; index += blockDim.x) {
        const uint32_t a = start + index / width;
        const uint32_t b = start + index % width;
        if (a >= b || !slots[a].movable || !slots[b].movable ||
            refLeafCount(slots[a].packed) != refLeafCount(slots[b].packed)) continue;
        const WindowSlot first = layout[a], second = layout[b];
        // Equal encoded sizes preserve the offset and residue of every slot.
        if (first.endByte - first.firstByte != second.endByte - second.firstByte) continue;
        if (!rankingCharges[first.leaf] && !rankingCharges[second.leaf]) continue;
        const auto firstBoundary = windowBoundary(layout, count, a);
        const auto secondBoundary = windowBoundary(layout, count, b);
        const int32_t rankingGain = placementGain(first, second, firstBoundary, secondBoundary,
                                                  ranking, reuseGroups, rankingCharges);
        if (rankingGain <= 0 || rankingGain < best.rankingGain) continue;
        const int32_t selectionGain = placementGain(first, second, firstBoundary, secondBoundary,
                                                    selection, reuseGroups, selectionCharges);
        const PlacementSwap candidate{a, b, rankingGain, selectionGain};
        if (selectionGain > 0 && betterPlacement(candidate, best)) best = candidate;
    }

    __shared__ PlacementSwap winners[kRankThreads];
    winners[lane] = best;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride && betterPlacement(winners[lane + stride], winners[lane])) winners[lane] = winners[lane + stride];
        __syncthreads();
    }
    if (lane == 0) selected[blockIdx.x] = winners[0];
}

}  // namespace leaf_repartition
