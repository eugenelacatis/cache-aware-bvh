#pragma once

#include "leaf_repartition.cuh"

namespace leaf_repartition {

constexpr uint32_t kNodeWindow = 64;

struct NodeCharges {
    uint32_t ranking, selection;
};

__device__ uint32_t nodeCharges(const RayVisits& sample, uint32_t node, uint32_t reuseGroups) {
    const VisitRange visits{sample.offsets[node], sample.offsets[node + 1]};
    return countCharges(sample.keys, visits, reuseGroups, 32);
}

__global__ void rankNodeWindows(uint32_t count, RayVisits ranking, RayVisits selection, uint32_t reuseGroups,
                                 NodeCharges* charges, uint64_t* windowRepeats) {
    __shared__ uint64_t repeats[kNodeWindow];
    const uint32_t lane = threadIdx.x;
    const uint32_t node = blockIdx.x * kNodeWindow + lane;
    repeats[lane] = 0;
    if (node < count) {
        const uint32_t trained = nodeCharges(ranking, node, reuseGroups);
        charges[node] = {trained, nodeCharges(selection, node, reuseGroups)};
        repeats[lane] = max(trained, 1u) - 1;
    }
    __syncthreads();
    for (uint32_t stride = kNodeWindow / 2; stride > 0; stride /= 2) {
        if (lane < stride) repeats[lane] += repeats[lane + stride];
        __syncthreads();
    }
    if (lane == 0) windowRepeats[blockIdx.x] = repeats[0];
}

}  // namespace leaf_repartition
