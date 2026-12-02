#pragma once

// CPU version of the node-access trace dump (docs/FORMATS.md). It runs the same
// traversal as the GPU kernels and records one event per node or leaf fetch.

#include <vector>

#include "bvh_io.h"
#include "traverse.h"

// Absolute 32-byte sector ranges in the serialized tree.
struct SectorSpan {
    uint64_t first;
    uint32_t count;
};

inline SectorSpan nodeSectorSpan(const TreeHeader& h, uint32_t index) {
    return {(h.nodeOffset + uint64_t(index) * h.nodeBytes) / kSectorBytes, h.nodeBytes / kSectorBytes};
}

inline SectorSpan leafSectorSpan(const TreeHeader& h, uint32_t ref) {
    return {h.triOffset / kSectorBytes + refLeafSector(ref), leafSectors(refLeafCount(ref))};
}

// Traces every ray in index order. Events come out sorted by ray and, within a
// ray, in visit order. If `stats` is not null it gets one entry per ray.
std::vector<TraceEvent> dumpTrace(const TreeFile& tree, const std::vector<Ray>& rays, TraceMode mode,
                                  std::vector<RayStats>* stats = nullptr);
