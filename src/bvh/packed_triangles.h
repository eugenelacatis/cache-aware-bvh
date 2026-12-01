#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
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

inline constexpr std::size_t kGroupedDenseWindow = 64;

inline std::vector<std::size_t> groupedDenseOffsets(const std::vector<uint32_t*>& leaves, std::size_t& bytes) {
    constexpr std::size_t windowSize = kGroupedDenseWindow;
    constexpr std::size_t unset = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> offsets(leaves.size(), unset);
    std::array<std::size_t, windowSize> sourceOrder;
    std::array<std::array<std::size_t, windowSize>, 4> residueOrder;
    std::array<std::size_t, 4> size{};
    std::size_t count = 0;
    bytes = 0;

    auto align = [&] { bytes = (bytes + kSectorBytes - 1) / kSectorBytes * kSectorBytes; };
    auto place = [&](std::size_t index) {
        offsets[index] = bytes;
        bytes += refLeafCount(*leaves[index]) * sizeof(DenseTriangle);
    };
    auto finishWindow = [&] {
        align();
        std::array<std::size_t, 4> next{};
        auto left = [&](int residue) { return size[residue] - next[residue]; };
        auto emit = [&](int residue) { place(residueOrder[residue][next[residue]++]); };

        // Each group starts and ends on a sector boundary. Place the larger
        // residue first so each leaf spans at most its aligned sector count.
        while (left(0)) emit(0);
        while (left(2) >= 2) { emit(2); emit(2); }
        while (left(3) && left(1)) { emit(3); emit(1); }
        while (left(2) && left(1) >= 2) { emit(2); emit(1); emit(1); }
        while (left(1) >= 4) { emit(1); emit(1); emit(1); emit(1); }
        for (std::size_t i = 0; i < count; ++i) {
            const auto index = sourceOrder[i];
            if (offsets[index] == unset) {
                align();
                place(index);
            }
        }
        align();
        count = 0;
        size.fill(0);
    };

    uint32_t previous = kEmptyRef;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const uint32_t ref = *leaves[i];
        if (ref == previous) continue;
        previous = ref;
        const int residue = refLeafCount(ref) % 4;
        sourceOrder[count++] = i;
        residueOrder[residue][size[residue]++] = i;
        if (count == windowSize) finishWindow();
    }
    if (count) finishWindow();
    return offsets;
}

// Repack leaves from a validated tree in their original physical order. Update
// the upload copy of the nodes and retain any references to the same block.
// Grouped dense placement reorders only within each physical leaf window.
template <class Record = PackedTriangle>
inline bool packTriangleLeaves(std::vector<Node4>& nodes, const unsigned char* source,
                               std::size_t sourceBytes, std::vector<unsigned char>& packed, bool grouped = false) {
    static_assert(sizeof(Record) == sizeof(PackedTriangle));
    constexpr std::size_t unit = leafOffsetUnit<Record>;
    if (grouped && unit == kSectorBytes) return false;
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
    std::vector<std::size_t> groupedOffsets;
    if (grouped) groupedOffsets = groupedDenseOffsets(leaves, bytes);
    uint32_t previous = kEmptyRef;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const uint32_t* ref = leaves[i];
        if (*ref == previous) continue;
        const std::size_t sourceStart = std::size_t(refLeafSector(*ref)) * kSectorBytes;
        const uint32_t count = refLeafCount(*ref);
        const std::size_t destination = grouped ? groupedOffsets[i] : bytes;
        if (destination / unit > kMaxLeafSector || sourceStart > sourceBytes ||
            count * sizeof(Triangle) > sourceBytes - sourceStart) return false;
        if (!grouped) bytes += blockSize(count);
        previous = *ref;
    }

    packed.assign(bytes, 0);
    previous = kEmptyRef;
    uint32_t replacement = kEmptyRef;
    std::size_t start = 0;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        uint32_t* ref = leaves[i];
        if (*ref != previous) {
            if (grouped) start = groupedOffsets[i];
            const uint32_t count = refLeafCount(*ref);
            const auto* input = source + std::size_t(refLeafSector(*ref)) * kSectorBytes;
            for (uint32_t i = 0; i < count; ++i) {
                std::memcpy(packed.data() + start + i * sizeof(Record),
                            input + i * sizeof(Triangle), sizeof(Record));
            }
            previous = *ref;
            replacement = makeLeafRef(static_cast<uint32_t>(start / unit), count);
            if (!grouped) start += blockSize(count);
        }
        *ref = replacement;
    }
    return true;
}
