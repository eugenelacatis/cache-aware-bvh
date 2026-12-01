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

// Selects the mixed layout. Bit 26 marks dictionary blocks and leaves bits
// 0..25 for the offset in 8-byte units.
struct VertexDictionaryTriangle {};
inline constexpr uint32_t kVertexDictionaryFlag = 1u << 26;
inline constexpr uint32_t kVertexIndexBits = 6;
inline constexpr uint32_t kVertexIndexMask = (1u << kVertexIndexBits) - 1;
static_assert(3 * kMaxLeafTris <= kVertexIndexMask + 1);

static_assert(sizeof(PackedTriangle) == 40 && sizeof(PackedTriangle) == offsetof(Triangle, pad));
static_assert(offsetof(PackedTriangle, id) == offsetof(Triangle, id));
static_assert(sizeof(DenseTriangle) == sizeof(PackedTriangle) && alignof(DenseTriangle) == alignof(PackedTriangle));

template <class Record>
inline constexpr std::size_t leafOffsetUnit = kSectorBytes;

template <>
inline constexpr std::size_t leafOffsetUnit<DenseTriangle> = 8;

template <>
inline constexpr std::size_t leafOffsetUnit<VertexDictionaryTriangle> = leafOffsetUnit<DenseTriangle>;

inline constexpr std::size_t kGroupedDenseWindow = 64;

HD inline uint32_t vertexLeafByteOffset(uint32_t ref) {
    return (refLeafSector(ref) & ~kVertexDictionaryFlag) * leafOffsetUnit<VertexDictionaryTriangle>;
}

HD inline uint32_t vertexDictionaryBytes(uint32_t count, uint32_t vertexSlots) {
    constexpr auto unit = leafOffsetUnit<VertexDictionaryTriangle>;
    const auto bytes = (count - 1) * sizeof(uint32_t) + count * sizeof(Triangle::id) + vertexSlots * sizeof(Triangle::v0);
    return (bytes + unit - 1) / unit * unit;
}

namespace packed_triangle_detail {

inline std::vector<uint32_t*> sortedLeafReferences(std::vector<Node4>& nodes) {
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
    return leaves;
}

}  // namespace packed_triangle_detail

template <bool SharePartialSectors = false, class BlockSize>
inline std::vector<std::size_t> groupedDenseOffsets(const std::vector<uint32_t*>& leaves, std::size_t& bytes,
                                                   BlockSize blockSize) {
    constexpr auto unit = leafOffsetUnit<DenseTriangle>;
    static_assert(kSectorBytes == 4 * unit);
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
        bytes += blockSize(index);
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
        if constexpr (SharePartialSectors) {
            // Combine the remaining compatible residues before padding the
            // window. Their total fits in the same tail sector.
            if (left(2) && left(1)) {
                emit(2);
                emit(1);
                align();
            }
            if (left(1) >= 2) {
                while (left(1)) emit(1);
                align();
            }
        }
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
        const int residue = blockSize(i) / unit % 4;
        sourceOrder[count++] = i;
        residueOrder[residue][size[residue]++] = i;
        if (count == windowSize) finishWindow();
    }
    if (count) finishWindow();
    return offsets;
}

inline std::vector<std::size_t> groupedDenseOffsets(const std::vector<uint32_t*>& leaves, std::size_t& bytes) {
    return groupedDenseOffsets(leaves, bytes, [&](std::size_t i) {
        return refLeafCount(*leaves[i]) * sizeof(DenseTriangle);
    });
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
    const auto leaves = packed_triangle_detail::sortedLeafReferences(nodes);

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

namespace packed_triangle_detail {

struct VertexDictionary {
    static constexpr std::size_t vertexBytes = sizeof(Triangle::v0);
    static_assert(offsetof(Triangle, id) == 3 * vertexBytes);

    uint32_t vertexCount = 3;
    std::array<unsigned char, 3 * kMaxLeafTris * vertexBytes> vertices;
    std::array<uint32_t, kMaxLeafTris - 1> indices;

    VertexDictionary(const unsigned char* input, uint32_t count) {
        // The first triangle always uses slots 0, 1, and 2, including when
        // it repeats a vertex. Only later triangles need stored indices.
        std::memcpy(vertices.data(), input, 3 * vertexBytes);
        for (uint32_t triangle = 1; triangle < count; ++triangle) {
            uint32_t indexWord = 0;
            for (uint32_t vertex = 0; vertex < 3; ++vertex) {
                const auto* position = input + triangle * sizeof(Triangle) + vertex * vertexBytes;
                uint32_t index = 0;
                while (index < vertexCount &&
                       std::memcmp(vertices.data() + index * vertexBytes, position, vertexBytes) != 0) {
                    ++index;
                }
                if (index == vertexCount) {
                    std::memcpy(vertices.data() + index * vertexBytes, position, vertexBytes);
                    ++vertexCount;
                }
                indexWord |= index << (vertex * kVertexIndexBits);
            }
            indices[triangle - 1] = indexWord;
        }
    }

    std::size_t paddedBytes(uint32_t count) const {
        return vertexDictionaryBytes(count, vertexCount);
    }

    // The leaf reference supplies the triangle count, so both the index
    // words and the vertex array are addressable without a header load.
    void write(unsigned char* output, const unsigned char* input, uint32_t count) const {
        for (uint32_t triangle = 0; triangle < count; ++triangle) {
            std::memcpy(output, input + triangle * sizeof(Triangle) + offsetof(Triangle, id), sizeof(Triangle::id));
            output += sizeof(Triangle::id);
        }
        const std::size_t indexBytes = (count - 1) * sizeof(uint32_t);
        std::memcpy(output, indices.data(), indexBytes);
        output += indexBytes;
        std::memcpy(output, vertices.data(), vertexCount * vertexBytes);
    }
};

}  // namespace packed_triangle_detail

enum class VertexPackingResult { Invalid, ExistingLayout, Dictionary };

struct PackedLeafBlock {
    uint32_t offset, bytes;
};

// Keep the original inputs intact on error or when dense packing is required.
// The builder can request the same physical blocks without writing the payload.
inline VertexPackingResult packVertexDictionaryLeaves(std::vector<Node4>& nodes, const unsigned char* source,
                                                      std::size_t sourceBytes, std::vector<unsigned char>* packed,
                                                      std::vector<PackedLeafBlock>* blocks = nullptr) {
    constexpr auto unit = leafOffsetUnit<VertexDictionaryTriangle>;
    const auto leaves = packed_triangle_detail::sortedLeafReferences(nodes);
    std::vector<std::size_t> blockSizes(leaves.size());
    bool anyDictionary = false;
    uint32_t previous = kEmptyRef;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const uint32_t ref = *leaves[i];
        if (ref == previous) continue;
        previous = ref;
        const auto sourceStart = std::size_t(refLeafSector(ref)) * kSectorBytes;
        const auto count = refLeafCount(ref);
        if (count == 0 || sourceStart > sourceBytes || count * sizeof(Triangle) > sourceBytes - sourceStart) {
            return VertexPackingResult::Invalid;
        }
        const packed_triangle_detail::VertexDictionary dictionary(source + sourceStart, count);
        const auto denseBytes = count * sizeof(DenseTriangle);
        blockSizes[i] = std::min(dictionary.paddedBytes(count), denseBytes);
        anyDictionary |= blockSizes[i] < denseBytes;
    }
    if (!anyDictionary) return VertexPackingResult::ExistingLayout;

    std::size_t bytes = 0;
    const auto offsets = groupedDenseOffsets<true>(leaves, bytes, [&](std::size_t i) { return blockSizes[i]; });
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        if (blockSizes[i] && offsets[i] / unit >= kVertexDictionaryFlag) return VertexPackingResult::ExistingLayout;
    }

    if (packed) packed->assign(bytes, 0);
    if (blocks) blocks->clear();
    previous = kEmptyRef;
    uint32_t replacement = kEmptyRef;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        uint32_t& ref = *leaves[i];
        if (ref != previous) {
            previous = ref;
            const auto* input = source + std::size_t(refLeafSector(ref)) * kSectorBytes;
            const auto count = refLeafCount(ref);
            const auto offset = static_cast<uint32_t>(offsets[i] / unit);
            const bool dictionary = blockSizes[i] < count * sizeof(DenseTriangle);
            if (packed) {
                auto* output = packed->data() + offsets[i];
                if (dictionary) {
                    packed_triangle_detail::VertexDictionary(input, count).write(output, input, count);
                } else {
                    for (uint32_t triangle = 0; triangle < count; ++triangle) {
                        std::memcpy(output + triangle * sizeof(DenseTriangle), input + triangle * sizeof(Triangle),
                                    sizeof(DenseTriangle));
                    }
                }
            }
            replacement = makeLeafRef(offset | (dictionary ? kVertexDictionaryFlag : 0u), count);
            if (blocks) blocks->push_back({vertexLeafByteOffset(replacement), static_cast<uint32_t>(blockSizes[i])});
        }
        ref = replacement;
    }
    return VertexPackingResult::Dictionary;
}
