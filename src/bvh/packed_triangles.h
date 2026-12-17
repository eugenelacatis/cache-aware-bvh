#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "bvh_format.h"
#include "sibling_tail_layout.h"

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
struct SiblingVertexTriangle {};
inline constexpr uint32_t kVertexDictionaryFlag = 1u << 26;
inline constexpr uint32_t kSiblingVertexFlag = 1u << 25;
inline constexpr uint32_t kVertexIndexBits = 6;
inline constexpr uint32_t kVertexIndexMask = (1u << kVertexIndexBits) - 1;
inline constexpr uint32_t kFirstDictionaryIndices = (1u << kVertexIndexBits) | (2u << (2 * kVertexIndexBits));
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

HD inline uint32_t siblingLeafByteOffset(uint32_t ref) {
    return (refLeafSector(ref) & ~kSiblingVertexFlag) * leafOffsetUnit<DenseTriangle>;
}

// A sibling leaf stores one index word and one ID per triangle. The first
// index word also points to the shared vertices, relative to the leaf start.
inline constexpr uint32_t kSiblingVertexOffsetShift = 3 * kVertexIndexBits;
inline constexpr int32_t kSiblingVertexOffsetBias = 1 << (31 - kSiblingVertexOffsetShift);

HD inline int32_t siblingVertexByteDistance(uint32_t firstIndexWord) {
    const int32_t words = static_cast<int32_t>(firstIndexWord >> kSiblingVertexOffsetShift) - kSiblingVertexOffsetBias;
    return words * static_cast<int32_t>(sizeof(uint32_t));
}

HD inline uint32_t vertexDictionaryBytes(uint32_t count, uint32_t vertexSlots) {
    constexpr auto unit = leafOffsetUnit<VertexDictionaryTriangle>;
    const auto bytes = (count - 1) * sizeof(uint32_t) + count * sizeof(Triangle::id) + vertexSlots * sizeof(Triangle::v0);
    return (bytes + unit - 1) / unit * unit;
}

namespace packed_triangle_detail {

inline bool leafRefLess(uint32_t a, uint32_t b) {
    if (refLeafSector(a) != refLeafSector(b)) return refLeafSector(a) < refLeafSector(b);
    return a < b;
}

inline std::vector<uint32_t*> sortedLeafReferences(std::vector<Node4>& nodes) {
    std::vector<uint32_t*> leaves;
    for (auto& node : nodes) {
        for (uint32_t& ref : node.child) {
            if (refIsLeaf(ref) && !refIsEmpty(ref)) leaves.push_back(&ref);
        }
    }
    std::sort(leaves.begin(), leaves.end(), [](const uint32_t* a, const uint32_t* b) {
        return leafRefLess(*a, *b);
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
        const auto blockBytes = blockSize(i);
        if (!blockBytes) continue;
        const int residue = blockBytes / unit % 4;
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

enum class VertexPackingResult { Invalid, ExistingLayout, Dictionary, SiblingDictionary, SiblingOffsetOverflow };

struct PackedLeafBlock {
    uint32_t offset, bytes;
};

namespace packed_triangle_detail {

inline uint64_t sectorMask(uint32_t base, uint32_t start, uint32_t bytes) {
    const uint32_t first = start / kSectorBytes - base;
    const uint32_t end = (start + bytes - 1) / kSectorBytes - base;
    uint64_t mask = 0;
    for (uint32_t i = first; i <= end; ++i) mask |= uint64_t(1) << i;
    return mask;
}

inline uint64_t indexedSectors(uint32_t base, uint32_t start, uint32_t metadataBytes, uint32_t vertexStart,
                               const uint32_t* indices, uint32_t count) {
    uint64_t mask = sectorMask(base, start, metadataBytes);
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t vertex = (indices[i] >> (j * kVertexIndexBits)) & kVertexIndexMask;
            constexpr uint32_t bytes = VertexDictionary::vertexBytes;
            mask |= sectorMask(base, vertexStart + vertex * bytes, bytes);
        }
    }
    return mask;
}

inline uint32_t sectorCount(uint64_t bits) {
    uint32_t count = 0;
    for (; bits; bits &= bits - 1) ++count;
    return count;
}

// Inspired by Benthin et al., HPG 2018. Siblings retain separate bounds and
// index arrays while exact vertex positions can occupy a single table.
struct SiblingDictionary {
    static constexpr uint32_t vertexBytes = VertexDictionary::vertexBytes;
    static constexpr uint32_t triangleBytes = 2 * sizeof(uint32_t);
    static constexpr uint32_t maxVertices = kVertexIndexMask + 1;
    static_assert(4 * kMaxLeafTris * triangleBytes + maxVertices * vertexBytes < 63 * kSectorBytes);

    std::array<std::array<unsigned char, vertexBytes>, maxVertices> vertices;
    std::array<std::array<uint32_t, kMaxLeafTris>, 4> indices;
    std::array<uint64_t, 4> used{};
    uint32_t vertexCount = 0;

    bool addLeaf(const unsigned char* input, uint32_t count, uint32_t side) {
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t word = 0;
            for (uint32_t v = 0; v < 3; ++v) {
                const auto* position = input + i * sizeof(Triangle) + v * vertexBytes;
                uint32_t index = 0;
                while (index < vertexCount && std::memcmp(vertices[index].data(), position, vertexBytes) != 0) ++index;
                if (index == vertexCount) {
                    if (index == maxVertices) return false;
                    std::memcpy(vertices[vertexCount++].data(), position, vertexBytes);
                }
                word |= index << (v * kVertexIndexBits);
                used[side] |= uint64_t(1) << index;
            }
            indices[side][i] = word;
        }
        return true;
    }

    uint32_t rightLeafOffset(uint32_t leftCount) const {
        constexpr auto unit = leafOffsetUnit<DenseTriangle>;
        const auto end = leftCount * triangleBytes + vertexCount * vertexBytes;
        return (end + unit - 1) / unit * unit;
    }

    std::size_t blockBytes(uint32_t leftCount, uint32_t rightCount) const {
        const auto bytes = rightLeafOffset(leftCount) + rightCount * triangleBytes;
        return (bytes + kSectorBytes - 1) / kSectorBytes * kSectorBytes;
    }

    // [left metadata][left vertices][shared vertices][right vertices][right metadata]
    // keeps both leaves' accessed vertices near their own index words.
    void orderVertices(uint32_t leftCount, uint32_t rightCount) {
        std::array<uint8_t, maxVertices> order;
        uint32_t next = 0;
        const uint64_t ranges[] = {used[0] & ~used[1], used[0] & used[1], used[1] & ~used[0]};
        for (uint64_t range : ranges) {
            for (uint32_t i = 0; i < vertexCount; ++i) {
                if (!(range & (uint64_t(1) << i))) continue;
                order[next++] = static_cast<uint8_t>(i);
            }
        }
        applyVertexOrder(order, {leftCount, rightCount, 0, 0});
    }

    void applyVertexOrder(const std::array<uint8_t, maxVertices>& order, const std::array<uint32_t, 4>& counts) {
        std::array<uint32_t, maxVertices> remap;
        decltype(vertices) ordered;
        for (uint32_t i = 0; i < vertexCount; ++i) {
            ordered[i] = vertices[order[i]];
            remap[order[i]] = i;
        }
        std::copy_n(ordered.begin(), vertexCount, vertices.begin());
        for (uint32_t side = 0; side < counts.size(); ++side) {
            for (uint32_t i = 0; i < counts[side]; ++i) {
                const uint32_t original = indices[side][i];
                uint32_t word = 0;
                for (uint32_t component = 0; component < 3; ++component) {
                    const auto shift = component * kVertexIndexBits;
                    word |= remap[(original >> shift) & kVertexIndexMask] << shift;
                }
                indices[side][i] = word;
            }
        }
    }

    void writeLeaf(unsigned char* output, const unsigned char* input, uint32_t count,
                   int32_t vertexDistance, uint32_t side) const {
        const uint32_t offset = kSiblingVertexOffsetBias + vertexDistance / static_cast<int32_t>(sizeof(uint32_t));
        const uint32_t first = indices[side][0] | (offset << kSiblingVertexOffsetShift);
        std::memcpy(output, &first, sizeof(first));
        std::memcpy(output + sizeof(first), indices[side].data() + 1, (count - 1) * sizeof(first));
        output += count * sizeof(first);
        for (uint32_t i = 0; i < count; ++i) {
            std::memcpy(output + i * sizeof(first), input + i * sizeof(Triangle) + offsetof(Triangle, id), sizeof(first));
        }
    }
};

inline const unsigned char* sourceLeaf(const unsigned char* source, uint32_t ref) {
    return source + std::size_t(refLeafSector(ref)) * kSectorBytes;
}

inline std::size_t siblingSlots(const Node4& node, const std::vector<uint32_t*>& leaves,
                                std::array<std::size_t, 4>& slots) {
    std::size_t used = 0;
    for (uint32_t ref : node.child) {
        if (refIsEmpty(ref) || !refIsLeaf(ref)) continue;
        const auto first = std::lower_bound(leaves.begin(), leaves.end(), ref,
            [](const uint32_t* left, uint32_t right) { return leafRefLess(*left, right); });
        // A block shared by several nodes keeps its standalone encoding.
        if (first + 1 == leaves.end() || **(first + 1) != ref) slots[used++] = first - leaves.begin();
    }
    return used;
}

inline std::size_t planSiblingPacking(const std::vector<Node4>& nodes, const unsigned char* source,
                                      const std::vector<uint32_t*>& leaves, std::vector<std::size_t>& sizes,
                                      std::vector<std::size_t>& partners, bool indexedOnly,
                                      std::vector<std::size_t>* rawSizes, uint32_t minSaving) {
    const std::size_t noPartner = leaves.size();
    partners.assign(leaves.size(), noPartner);
    if (rawSizes) rawSizes->assign(leaves.size(), 0);
    std::size_t pairs = 0;
    for (const Node4& node : nodes) {
        std::array<std::size_t, 4> slots{};
        const std::size_t used = siblingSlots(node, leaves, slots);
        for (std::size_t group = 0; group < used / 2; ++group) {
            std::size_t bestLeft = noPartner, bestRight = noPartner, bestBytes = 0, bestSaving = 0, bestRawBytes = 0;
            for (std::size_t a = 0; a < used; ++a) {
                for (std::size_t b = a + 1; b < used; ++b) {
                    const auto left = std::min(slots[a], slots[b]);
                    const auto right = std::max(slots[a], slots[b]);
                    if (partners[left] != noPartner || partners[right] != noPartner) continue;
                    const uint32_t leftCount = refLeafCount(*leaves[left]);
                    const uint32_t rightCount = refLeafCount(*leaves[right]);
                    // Keep previously dense leaves on the direct decoder.
                    if (indexedOnly && (sizes[left] == leftCount * sizeof(DenseTriangle) ||
                                        sizes[right] == rightCount * sizeof(DenseTriangle))) continue;
                    SiblingDictionary dictionary;
                    if (!dictionary.addLeaf(sourceLeaf(source, *leaves[left]), leftCount, 0) ||
                        !dictionary.addLeaf(sourceLeaf(source, *leaves[right]), rightCount, 1)) continue;
                    const auto bytes = dictionary.blockBytes(leftCount, rightCount);
                    const auto separate = sizes[left] + sizes[right];
                    if (bytes + bestSaving >= separate || separate - bytes < minSaving) continue;
                    dictionary.orderVertices(leftCount, rightCount);
                    const uint32_t leftBytes = leftCount * SiblingDictionary::triangleBytes;
                    const uint32_t rightBytes = rightCount * SiblingDictionary::triangleBytes;
                    const auto leftMask = indexedSectors(0, 0, leftBytes, leftBytes, dictionary.indices[0].data(), leftCount);
                    const auto rightMask = indexedSectors(0, dictionary.rightLeafOffset(leftCount), rightBytes, leftBytes,
                                                          dictionary.indices[1].data(), rightCount);
                    // A ray that enters only one box should not need more
                    // sectors than for a separately packed leaf.
                    const auto leftSectors = (sizes[left] + kSectorBytes - 1) / kSectorBytes;
                    const auto rightSectors = (sizes[right] + kSectorBytes - 1) / kSectorBytes;
                    if (sectorCount(leftMask) > leftSectors || sectorCount(rightMask) > rightSectors) continue;
                    bestLeft = left;
                    bestRight = right;
                    bestBytes = bytes;
                    bestRawBytes = dictionary.rightLeafOffset(leftCount) + rightBytes;
                    bestSaving = sizes[left] + sizes[right] - bytes;
                }
            }
            if (!bestSaving) break;
            partners[bestLeft] = bestRight;
            partners[bestRight] = bestLeft;
            sizes[bestLeft] = bestBytes;
            sizes[bestRight] = 0;
            if (rawSizes) (*rawSizes)[bestLeft] = bestRawBytes;
            ++pairs;
        }
    }
    return pairs;
}

struct MultiSiblingGroup {
    std::array<std::size_t, 4> leaves{};
    std::array<uint32_t, 4> metadata{};
    std::array<uint8_t, SiblingDictionary::maxVertices> vertexOrder{};
    uint32_t count = 0;
    uint32_t vertexOffset = 0;
};

inline uint32_t alignBytes(uint32_t bytes, uint32_t unit) {
    return (bytes + unit - 1) / unit * unit;
}

inline bool findMultiSiblingLayout(const SiblingDictionary& dictionary, const std::array<uint32_t, 4>& counts,
                                   const std::array<uint32_t, 4>& isolated, MultiSiblingGroup& group) {
    std::array<uint8_t, SiblingDictionary::maxVertices> memberships{};
    for (uint32_t vertex = 0; vertex < dictionary.vertexCount; ++vertex) {
        for (uint32_t leaf = 0; leaf < group.count; ++leaf) {
            if (dictionary.used[leaf] & (uint64_t(1) << vertex)) memberships[vertex] |= 1u << leaf;
        }
    }

    // Place vertex groups near the mean position of their leaves. Try all
    // orders of the small sibling set and place metadata on either end.
    std::array<uint32_t, 4> leafOrder{0, 1, 2, 3};
    const auto orderEnd = leafOrder.begin() + group.count;
    const uint32_t vertexBytes = dictionary.vertexCount * SiblingDictionary::vertexBytes;
    do {
        std::array<uint32_t, 16> priority{};
        for (uint32_t mask = 1; mask < (1u << group.count); ++mask) {
            uint32_t sum = 0;
            for (uint32_t i = 0; i < group.count; ++i) {
                if (mask & (1u << leafOrder[i])) sum += i;
            }
            priority[mask] = 12 * sum / sectorCount(mask);
        }
        for (uint32_t vertex = 0; vertex < dictionary.vertexCount; ++vertex) {
            group.vertexOrder[vertex] = static_cast<uint8_t>(vertex);
        }
        std::sort(group.vertexOrder.begin(), group.vertexOrder.begin() + dictionary.vertexCount,
            [&](uint8_t a, uint8_t b) {
                return priority[memberships[a]] == priority[memberships[b]]
                    ? a < b
                    : priority[memberships[a]] < priority[memberships[b]];
            });
        for (uint32_t split = 1; split < group.count; ++split) {
            uint32_t nextOffset = 0;
            for (uint32_t i = 0; i < group.count; ++i) {
                if (i == split) {
                    group.vertexOffset = nextOffset;
                    nextOffset += alignBytes(vertexBytes, leafOffsetUnit<DenseTriangle>);
                }
                const uint32_t leaf = leafOrder[i];
                group.metadata[leaf] = nextOffset;
                nextOffset += counts[leaf] * SiblingDictionary::triangleBytes;
            }
            std::array<uint64_t, 4> access{};
            for (uint32_t vertex = 0; vertex < dictionary.vertexCount; ++vertex) {
                constexpr uint32_t size = SiblingDictionary::vertexBytes;
                const auto mask = sectorMask(0, group.vertexOffset + vertex * size, size);
                const uint32_t members = memberships[group.vertexOrder[vertex]];
                for (uint32_t leaf = 0; leaf < group.count; ++leaf) {
                    if (members & (1u << leaf)) access[leaf] |= mask;
                }
            }
            for (uint32_t leaf = 0; leaf < group.count; ++leaf) {
                access[leaf] |= sectorMask(0, group.metadata[leaf], counts[leaf] * SiblingDictionary::triangleBytes);
            }
            bool fits = true;
            for (uint32_t leaf = 0; leaf < group.count; ++leaf) {
                if (sectorCount(access[leaf]) > isolated[leaf]) fits = false;
            }
            if (fits) return true;
        }
    } while (std::next_permutation(leafOrder.begin(), orderEnd));
    return false;
}

inline constexpr std::size_t kNoMultiSibling = std::numeric_limits<std::size_t>::max();

inline void planMultiSiblingPacking(const std::vector<Node4>& nodes, const unsigned char* source,
                                    const std::vector<uint32_t*>& leaves, const std::vector<std::size_t>& standaloneSizes,
                                    std::vector<std::size_t>& sizes, const std::vector<std::size_t>& partners,
                                    bool indexedOnly, uint32_t maxSiblings, std::vector<std::size_t>& groupsByLeaf,
                                    std::vector<MultiSiblingGroup>& groups, std::size_t& pairs,
                                    std::vector<std::size_t>* rawSizes, uint32_t minSaving) {
    groupsByLeaf.assign(leaves.size(), kNoMultiSibling);
    for (const Node4& node : nodes) {
        // Missing children sort after all valid slots.
        std::array<std::size_t, 4> slots;
        slots.fill(kNoMultiSibling);
        const auto count = siblingSlots(node, leaves, slots);
        if (count < 3) continue;
        std::sort(slots.begin(), slots.end());
        MultiSiblingGroup best;
        std::size_t bestSaving = 0, bestBytes = 0, bestRawBytes = 0;
        for (uint32_t mask = 0; mask < (1u << count); ++mask) {
            MultiSiblingGroup group;
            group.count = sectorCount(mask);
            if (group.count < 3 || group.count > maxSiblings) continue;
            uint32_t next = 0;
            for (uint32_t i = 0; i < count; ++i) {
                if (mask & (1u << i)) group.leaves[next++] = slots[i];
            }
            const auto memberEnd = group.leaves.begin() + group.count;
            SiblingDictionary dictionary;
            std::array<uint32_t, 4> counts{}, isolated{};
            uint32_t metadataBytes = 0;
            std::size_t previousBytes = 0;
            bool usable = true;
            for (uint32_t leaf = 0; leaf < group.count; ++leaf) {
                const auto id = group.leaves[leaf];
                const auto ref = *leaves[id];
                counts[leaf] = refLeafCount(ref);
                if ((partners[id] != leaves.size() && std::find(group.leaves.begin(), memberEnd, partners[id]) == memberEnd) ||
                    (indexedOnly && standaloneSizes[id] == counts[leaf] * sizeof(DenseTriangle)) ||
                    !dictionary.addLeaf(sourceLeaf(source, ref), counts[leaf], leaf)) {
                    usable = false;
                    break;
                }
                isolated[leaf] = (standaloneSizes[id] + kSectorBytes - 1) / kSectorBytes;
                metadataBytes += counts[leaf] * SiblingDictionary::triangleBytes;
                previousBytes += sizes[id];
            }
            if (!usable) continue;
            const auto table = alignBytes(dictionary.vertexCount * SiblingDictionary::vertexBytes,
                                          leafOffsetUnit<DenseTriangle>);
            const auto bytes = alignBytes(metadataBytes + table, kSectorBytes);
            if (bytes + bestSaving >= previousBytes || previousBytes - bytes < minSaving ||
                !findMultiSiblingLayout(dictionary, counts, isolated, group)) continue;
            best = group;
            bestSaving = previousBytes - bytes;
            bestBytes = bytes;
            bestRawBytes = metadataBytes + table;
        }
        if (bestSaving == 0) continue;
        for (uint32_t i = 0; i < best.count; ++i) {
            const auto id = best.leaves[i];
            if (partners[id] != leaves.size() && partners[id] > id) --pairs;
            sizes[id] = i == 0 ? bestBytes : 0;
            if (rawSizes) (*rawSizes)[id] = i == 0 ? bestRawBytes : 0;
            groupsByLeaf[id] = groups.size();
        }
        groups.push_back(best);
    }
}

inline VertexPackingResult packVertexLeaves(std::vector<Node4>& nodes, const unsigned char* source,
                                            std::size_t sourceBytes, std::vector<unsigned char>* packed,
                                            std::vector<PackedLeafBlock>* blocks, std::size_t* siblingPairs,
                                            bool shareSiblings, bool indexedOnly, uint32_t maxSiblings = 2,
                                            std::size_t* siblingMultiGroups = nullptr,
                                            std::size_t* siblingTailFills = nullptr, uint32_t minSaving = 1) {
    if (maxSiblings < 2 || maxSiblings > 4) return VertexPackingResult::Invalid;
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
    const auto standaloneSizes = maxSiblings > 2 ? blockSizes : std::vector<std::size_t>{};
    std::vector<std::size_t> partners;
    std::vector<std::size_t> rawSizes;
    const std::size_t originalPairs = shareSiblings
        ? planSiblingPacking(nodes, source, leaves, blockSizes, partners, indexedOnly,
                             siblingTailFills ? &rawSizes : nullptr, minSaving)
        : 0;
    auto pairs = originalPairs;
    std::vector<std::size_t> groupsByLeaf;
    std::vector<MultiSiblingGroup> groups;
    std::vector<std::size_t> pairSizes;
    std::vector<std::size_t> pairRawSizes;
    if (maxSiblings > 2) {
        pairSizes = blockSizes;
        if (siblingTailFills) pairRawSizes = rawSizes;
        planMultiSiblingPacking(nodes, source, leaves, standaloneSizes, blockSizes, partners,
                                indexedOnly, maxSiblings, groupsByLeaf, groups, pairs,
                                siblingTailFills ? &rawSizes : nullptr, minSaving);
    }
    if (siblingPairs) *siblingPairs = 0;
    if (siblingMultiGroups) *siblingMultiGroups = 0;
    if (siblingTailFills) *siblingTailFills = 0;
    if (shareSiblings ? (!pairs && groups.empty()) : !anyDictionary) return VertexPackingResult::ExistingLayout;

    std::size_t bytes = 0;
    auto offsets = groupedDenseOffsets<true>(leaves, bytes, [&](std::size_t i) { return blockSizes[i]; });
    if (!groups.empty()) {
        std::size_t pairBytes = 0;
        auto pairOffsets = groupedDenseOffsets<true>(leaves, pairBytes, [&](std::size_t i) { return pairSizes[i]; });
        // The grouped offsets can add padding outside the edited siblings.
        if (bytes >= pairBytes) {
            if (!originalPairs) return VertexPackingResult::ExistingLayout;
            bytes = pairBytes;
            offsets = std::move(pairOffsets);
            blockSizes = std::move(pairSizes);
            if (siblingTailFills) rawSizes = std::move(pairRawSizes);
            pairs = originalPairs;
            groups.clear();
        }
    }
    std::size_t tailFills = 0;
    if (siblingTailFills) {
        auto place = [&](const std::vector<std::size_t>& reserved, std::size_t& packedBytes) {
            return groupedDenseOffsets<true>(leaves, packedBytes, [&](std::size_t i) { return reserved[i]; });
        };
        tailFills = fillSiblingBlockTails(blockSizes, rawSizes, kGroupedDenseWindow, place, offsets, bytes);
    }
    // Bit 25 marks sibling leaves, leaving 25 offset bits in 8-byte units.
    // Check the final payload including placement padding before rewriting any refs.
    if (shareSiblings && bytes > kSiblingVertexFlag * unit) {
        return VertexPackingResult::SiblingOffsetOverflow;
    }
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        if (blockSizes[i] && offsets[i] / unit >= kVertexDictionaryFlag) return VertexPackingResult::ExistingLayout;
    }

    if (packed) packed->assign(bytes, 0);
    if (blocks) blocks->clear();
    previous = kEmptyRef;
    uint32_t replacement = kEmptyRef;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        if (!groups.empty() && groupsByLeaf[i] != kNoMultiSibling) {
            const auto& group = groups[groupsByLeaf[i]];
            if (group.leaves[0] != i) continue;
            std::array<uint32_t, 4> counts{};
            SiblingDictionary dictionary;
            for (uint32_t j = 0; j < group.count; ++j) {
                const auto ref = *leaves[group.leaves[j]];
                counts[j] = refLeafCount(ref);
                if (packed) dictionary.addLeaf(sourceLeaf(source, ref), counts[j], j);
            }
            if (packed) {
                dictionary.applyVertexOrder(group.vertexOrder, counts);
                auto* output = packed->data() + offsets[i];
                for (uint32_t j = 0; j < group.count; ++j) {
                    const auto ref = *leaves[group.leaves[j]];
                    const auto distance = static_cast<int32_t>(group.vertexOffset) - static_cast<int32_t>(group.metadata[j]);
                    dictionary.writeLeaf(output + group.metadata[j], sourceLeaf(source, ref), counts[j], distance, j);
                }
                std::memcpy(output + group.vertexOffset, dictionary.vertices.data(),
                            dictionary.vertexCount * SiblingDictionary::vertexBytes);
            }
            for (uint32_t j = 0; j < group.count; ++j) {
                const auto start = static_cast<uint32_t>((offsets[i] + group.metadata[j]) / unit);
                *leaves[group.leaves[j]] = makeLeafRef(start | kSiblingVertexFlag, counts[j]);
            }
            continue;
        }
        if (shareSiblings && partners[i] != leaves.size()) {
            const auto right = partners[i];
            if (right < i) continue;
            const uint32_t leftCount = refLeafCount(*leaves[i]);
            const uint32_t rightCount = refLeafCount(*leaves[right]);
            const uint32_t leftBytes = leftCount * SiblingDictionary::triangleBytes;
            const auto* leftInput = sourceLeaf(source, *leaves[i]);
            const auto* rightInput = sourceLeaf(source, *leaves[right]);
            SiblingDictionary dictionary;
            dictionary.addLeaf(leftInput, leftCount, 0);
            dictionary.addLeaf(rightInput, rightCount, 1);
            const uint32_t rightOffset = dictionary.rightLeafOffset(leftCount);
            if (packed) {
                dictionary.orderVertices(leftCount, rightCount);
                auto* output = packed->data() + offsets[i];
                dictionary.writeLeaf(output, leftInput, leftCount, static_cast<int32_t>(leftBytes), 0);
                dictionary.writeLeaf(output + rightOffset, rightInput, rightCount,
                                     static_cast<int32_t>(leftBytes) - static_cast<int32_t>(rightOffset), 1);
                std::memcpy(output + leftBytes, dictionary.vertices.data(),
                            dictionary.vertexCount * SiblingDictionary::vertexBytes);
            }
            const auto start = offsets[i] / unit;
            *leaves[i] = makeLeafRef(static_cast<uint32_t>(start) | kSiblingVertexFlag, leftCount);
            *leaves[right] = makeLeafRef(static_cast<uint32_t>(start + rightOffset / unit) | kSiblingVertexFlag, rightCount);
            continue;
        }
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
    if (siblingPairs) *siblingPairs = pairs;
    if (siblingMultiGroups) *siblingMultiGroups = groups.size();
    if (siblingTailFills) *siblingTailFills = tailFills;
    return shareSiblings ? VertexPackingResult::SiblingDictionary : VertexPackingResult::Dictionary;
}

}  // namespace packed_triangle_detail

// Keep the original inputs intact on error or when dense packing is required.
// The builder can request the same physical blocks without writing the payload.
inline VertexPackingResult packVertexDictionaryLeaves(std::vector<Node4>& nodes, const unsigned char* source,
                                                      std::size_t sourceBytes, std::vector<unsigned char>* packed,
                                                      std::vector<PackedLeafBlock>* blocks = nullptr) {
    return packed_triangle_detail::packVertexLeaves(nodes, source, sourceBytes, packed, blocks, nullptr, false, false);
}

inline VertexPackingResult packSiblingVertexLeaves(std::vector<Node4>& nodes, const unsigned char* source,
                                                   std::size_t sourceBytes, std::vector<unsigned char>* packed,
                                                   std::size_t* siblingPairs = nullptr, bool indexedOnly = false,
                                                   uint32_t maxSiblings = 2, std::size_t* siblingMultiGroups = nullptr,
                                                   std::size_t* siblingTailFills = nullptr, uint32_t minSaving = 1) {
    return packed_triangle_detail::packVertexLeaves(nodes, source, sourceBytes, packed, nullptr, siblingPairs,
                                                    true, indexedOnly, maxSiblings, siblingMultiGroups, siblingTailFills, minSaving);
}

// Visit the potential per-leaf sector footprint, including triangle IDs. A
// shared table contributes only the vertices referenced by this leaf.
template <class Visit>
inline void visitPackedLeafSectors(const unsigned char* payload, uint32_t ref, VertexPackingResult layout, Visit visit) {
    using namespace packed_triangle_detail;
    if (refIsEmpty(ref)) return;
    const uint32_t count = refLeafCount(ref);
    constexpr uint32_t wordBytes = sizeof(uint32_t);
    uint32_t start;
    uint32_t firstSector;
    uint64_t mask;
    if (layout == VertexPackingResult::SiblingDictionary && (refLeafSector(ref) & kSiblingVertexFlag)) {
        start = siblingLeafByteOffset(ref);
        std::array<uint32_t, kMaxLeafTris> indices;
        std::memcpy(indices.data(), payload + start, count * wordBytes);
        const auto vertexStart = static_cast<uint32_t>(int64_t(start) + siblingVertexByteDistance(indices[0]));
        firstSector = std::min(start, vertexStart) / kSectorBytes;
        mask = indexedSectors(firstSector, start, count * 2 * wordBytes, vertexStart,
                              indices.data(), count);
    } else if (layout != VertexPackingResult::ExistingLayout && (refLeafSector(ref) & kVertexDictionaryFlag)) {
        start = vertexLeafByteOffset(ref);
        std::array<uint32_t, kMaxLeafTris> indices;
        indices[0] = kFirstDictionaryIndices;
        std::memcpy(indices.data() + 1, payload + start + count * wordBytes, (count - 1) * wordBytes);
        const uint32_t metadata = (2 * count - 1) * wordBytes;
        firstSector = start / kSectorBytes;
        mask = indexedSectors(firstSector, start, metadata, start + metadata, indices.data(), count);
    } else {
        start = refLeafSector(ref) * leafOffsetUnit<DenseTriangle>;
        firstSector = start / kSectorBytes;
        mask = sectorMask(firstSector, start, count * sizeof(DenseTriangle));
    }
    for (uint32_t sector = firstSector; mask; ++sector, mask >>= 1) {
        if (mask & 1u) visit(sector);
    }
}
