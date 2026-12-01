#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

#include "bvh_format.h"

// Device-only representation. The on-disk Triangle retains its padding.
struct PackedTriangle {
    float v0[3];
    float v1[3];
    float v2[3];
    uint32_t id;
};

// Same payload with byte-addressable leaf placement in 8-byte units.
struct DenseTriangle : PackedTriangle {};

static_assert(sizeof(PackedTriangle) == 40 && sizeof(PackedTriangle) == offsetof(Triangle, pad));
static_assert(offsetof(PackedTriangle, id) == offsetof(Triangle, id));
static_assert(sizeof(DenseTriangle) == sizeof(PackedTriangle) && alignof(DenseTriangle) == alignof(PackedTriangle));

template <class Record>
inline constexpr std::size_t leafOffsetUnit = kSectorBytes;

template <>
inline constexpr std::size_t leafOffsetUnit<DenseTriangle> = 8;

// Repack leaves from a validated tree in their original physical order. Update
// the upload copy of the nodes and retain any references to the same block.
template <class Record = PackedTriangle>
inline bool packTriangleLeaves(std::vector<Node4>& nodes, const unsigned char* source,
                               std::size_t sourceBytes, std::vector<unsigned char>& packed) {
    static_assert(sizeof(Record) == sizeof(PackedTriangle));
    constexpr std::size_t unit = leafOffsetUnit<Record>;
    auto blockSize = [](uint32_t count) {
        return (count * sizeof(Record) + unit - 1) / unit * unit;
    };
    std::vector<uint32_t*> leaves;
    for (auto& node : nodes) {
        for (uint32_t& ref : node.child) {
            if (refIsLeaf(ref) && !refIsEmpty(ref)) leaves.push_back(&ref);
        }
    }
    std::sort(leaves.begin(), leaves.end(), [](const uint32_t* a, const uint32_t* b) {
        if (refLeafSector(*a) != refLeafSector(*b)) return refLeafSector(*a) < refLeafSector(*b);
        return *a < *b;
    });

    // Check every new offset before allocating or changing references. Dense
    // units trade address range for finer placement of small leaves.
    std::size_t bytes = 0;
    uint32_t previous = kEmptyRef;
    for (const uint32_t* ref : leaves) {
        if (*ref == previous) continue;
        const std::size_t sourceStart = std::size_t(refLeafSector(*ref)) * kSectorBytes;
        const uint32_t count = refLeafCount(*ref);
        if (bytes / unit > kMaxLeafSector || sourceStart > sourceBytes ||
            count * sizeof(Triangle) > sourceBytes - sourceStart) return false;
        bytes += blockSize(count);
        previous = *ref;
    }

    packed.assign(bytes, 0);
    previous = kEmptyRef;
    uint32_t replacement = kEmptyRef;
    std::size_t start = 0;
    for (uint32_t* ref : leaves) {
        if (*ref != previous) {
            const uint32_t count = refLeafCount(*ref);
            const auto* input = source + std::size_t(refLeafSector(*ref)) * kSectorBytes;
            for (uint32_t i = 0; i < count; ++i) {
                std::memcpy(packed.data() + start + i * sizeof(Record),
                            input + i * sizeof(Triangle), sizeof(Record));
            }
            previous = *ref;
            replacement = makeLeafRef(static_cast<uint32_t>(start / unit), count);
            start += blockSize(count);
        }
        *ref = replacement;
    }
    return true;
}
