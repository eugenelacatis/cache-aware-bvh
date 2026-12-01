#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>

#include "bvh_io.h"
#include "cuda_check.h"
#include "leaf_placement.cuh"
#include "leaf_split.cuh"
#include "leaf_treelet.cuh"
#include "node_placement.cuh"

namespace {

using namespace leaf_repartition;

enum class EditPass { Siblings, Merge, CrossParent, Split };

template <class T> T* deviceData(thrust::device_vector<T>& storage) {
    return thrust::raw_pointer_cast(storage.data());
}

template <class T> const T* deviceData(const thrust::device_vector<T>& storage) {
    return thrust::raw_pointer_cast(storage.data());
}

struct Sample {
    thrust::device_vector<Ray> rays;
    thrust::device_vector<uint64_t> offsets;
    thrust::device_vector<uint64_t> keys;
    thrust::device_vector<float> cutoffs;
    thrust::device_vector<uint64_t> leafOffsets;
    thrust::device_vector<uint64_t> leafGroups;
    thrust::device_vector<uint8_t> stackDepths;

    RayVisits view() const {
        return {deviceData(rays), deviceData(offsets), deviceData(keys), deviceData(cutoffs),
                deviceData(leafOffsets), deviceData(leafGroups), deviceData(stackDepths)};
    }
};

template <class Record>
Sample collect(const std::vector<Ray>& rays, Box sceneBox, const thrust::device_vector<CompactNode4>& nodes,
               const thrust::device_vector<unsigned char>& triangles, const thrust::device_vector<uint8_t>& eligible,
               const thrust::device_vector<uint8_t>& observedLeaves, bool recordDepth = false) {
    Sample sample{thrust::device_vector<Ray>(rays.begin(), rays.end()), thrust::device_vector<uint64_t>(nodes.size() + 1),
                  {}, {}, {}, {}, {}};
    thrust::device_vector<uint32_t> counts(nodes.size() + 1, 0);
    thrust::device_vector<uint32_t> leafCounts(observedLeaves.empty() ? 0 : observedLeaves.size() + 1, 0);
    const auto rayCount = static_cast<uint32_t>(rays.size());
    const uint32_t blocks = (rayCount + kTraceThreads - 1) / kTraceThreads;
    VisitProbe probe{deviceData(eligible), nullptr, deviceData(counts), nullptr, nullptr, 0,
                     deviceData(observedLeaves), deviceData(leafCounts), nullptr, nullptr, nullptr, nullptr};
    recordVisits<Record><<<blocks, kTraceThreads>>>(deviceData(nodes), deviceData(triangles), sceneBox,
                                                   deviceData(sample.rays), rayCount, probe);
    CUDA_CHECK(cudaGetLastError());
    thrust::exclusive_scan(counts.begin(), counts.end(), sample.offsets.begin(), uint64_t{0});
    const uint64_t total = sample.offsets.back();
    if (total == 0 && observedLeaves.empty()) return sample;
    sample.keys.resize(total);
    sample.cutoffs.resize(total);
    if (recordDepth) sample.stackDepths.resize(total);
    thrust::fill(counts.begin(), counts.end(), 0u);
    probe.offsets = deviceData(sample.offsets);
    probe.keys = deviceData(sample.keys);
    probe.cutoffs = deviceData(sample.cutoffs);
    probe.stackDepths = deviceData(sample.stackDepths);
    if (!observedLeaves.empty()) {
        sample.leafOffsets.resize(leafCounts.size());
        thrust::exclusive_scan(leafCounts.begin(), leafCounts.end(), sample.leafOffsets.begin(), uint64_t{0});
        sample.leafGroups.resize(sample.leafOffsets.back());
        thrust::fill(leafCounts.begin(), leafCounts.end(), 0u);
        probe.leafOffsets = deviceData(sample.leafOffsets);
        probe.leafGroups = deviceData(sample.leafGroups);
    }
    recordVisits<Record><<<blocks, kTraceThreads>>>(deviceData(nodes), deviceData(triangles), sceneBox,
                                                   deviceData(sample.rays), rayCount, probe);
    CUDA_CHECK(cudaGetLastError());
    if (recordDepth) {
        auto state = thrust::make_zip_iterator(thrust::make_tuple(sample.cutoffs.begin(), sample.stackDepths.begin()));
        thrust::sort_by_key(sample.keys.begin(), sample.keys.end(), state);
    } else {
        thrust::sort_by_key(sample.keys.begin(), sample.keys.end(), sample.cutoffs.begin());
    }
    if (!sample.leafGroups.empty()) thrust::sort(sample.leafGroups.begin(), sample.leafGroups.end());
    return sample;
}

std::vector<BoundaryNeighbors> collectBoundaryNeighbors(const std::vector<Node4>& nodes, std::size_t triangleBytes) {
    constexpr uint32_t unitsPerSector = kSectorBytes / leafOffsetUnit<DenseTriangle>;
    std::vector<uint32_t> refs(triangleBytes / sizeof(DenseTriangle), kEmptyRef);
    for (const Node4& node : nodes) {
        for (const uint32_t ref : node.child) {
            if (refIsLeaf(ref) && !refIsEmpty(ref)) refs[packedLeafIndex(ref)] = ref;
        }
    }

    std::vector<BoundaryNeighbors> neighbors(refs.size());
    uint32_t previous = UINT32_MAX;
    uint32_t previousEnd = 0;
    for (uint32_t index = 0; index < refs.size(); ++index) {
        if (refIsEmpty(refs[index])) continue;
        const uint32_t offset = refLeafSector(refs[index]);
        if (offset == previousEnd && offset % unitsPerSector != 0) {
            neighbors[index].previous = previous;
            neighbors[previous].next = index;
        }
        previous = index;
        previousEnd = offset + refLeafCount(refs[index]) * kDenseUnitsPerTriangle;
    }
    return neighbors;
}

std::vector<PlacementSlot> collectPlacementSlots(const std::vector<Node4>& nodes) {
    std::vector<PlacementSlot> slots;
    for (uint32_t node = 0; node < nodes.size(); ++node) {
        for (uint8_t child = 0; child < 4; ++child) {
            const uint32_t ref = nodes[node].child[child];
            if (refIsLeaf(ref) && !refIsEmpty(ref)) slots.push_back({node, ref, child, false});
        }
    }
    // Each shared reference occupies one physical slot.
    std::sort(slots.begin(), slots.end(), [](PlacementSlot a, PlacementSlot b) {
        return refLeafSector(a.packed) < refLeafSector(b.packed);
    });
    slots.erase(std::unique(slots.begin(), slots.end(), [](PlacementSlot a, PlacementSlot b) {
        return a.packed == b.packed;
    }), slots.end());
    return slots;
}

std::vector<WindowSlot> persistentWindowLayout(const TreeFile& tree, std::vector<PlacementSlot>& slots,
                                               bool& vertexWindows);

void setPairSectors(Pair& pair, SectorRange a, SectorRange b) {
    const uint32_t firstShared = std::max(a.first, b.first);
    const uint32_t endShared = std::min(a.end, b.end);
    pair.leftSectors = static_cast<uint8_t>(a.end - a.first);
    pair.rightSectors = static_cast<uint8_t>(b.end - b.first);
    pair.sharedSectors = static_cast<uint8_t>(endShared > firstShared ? endShared - firstShared : 0);
}

bool collectIndexedBoundaries(const TreeFile& tree, const std::vector<Node4>& packedNodes, std::size_t leafSlots,
                              std::vector<Pair>& pairs, std::vector<BoundaryNeighbors>& neighbors) {
    auto slots = collectPlacementSlots(packedNodes);
    bool indexed = true;
    const auto layout = persistentWindowLayout(tree, slots, indexed);
    if (!indexed) return false;

    std::vector<SectorRange> ranges(leafSlots);
    neighbors.resize(leafSlots);
    uint32_t previous = UINT32_MAX;
    uint32_t previousEnd = 0;
    for (const WindowSlot& slot : layout) {
        const auto range = slot.sectors();
        ranges[slot.leaf] = range;
        if (range.first < previousEnd) {
            neighbors[slot.leaf].previous = previous;
            neighbors[previous].next = slot.leaf;
        }
        previous = slot.leaf;
        previousEnd = range.end;
    }
    for (Pair& pair : pairs) setPairSectors(pair, ranges[pair.leftPackedLeaf], ranges[pair.rightPackedLeaf]);
    return true;
}

bool overlaps(const Box& a, const Box& b) {
    for (int axis = 0; axis < 3; ++axis) {
        if (a.hi[axis] < b.lo[axis] || b.hi[axis] < a.lo[axis]) return false;
    }
    return true;
}

std::vector<uint8_t> exclusiveLeafStarts(const TreeFile& tree) {
    const auto& h = tree.header();
    const auto* nodes = tree.nodes<4>();
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (uint32_t i = 0; i < h.nodeCount; ++i) {
        for (const uint32_t ref : nodes[i].child) {
            if (!refIsLeaf(ref) || refIsEmpty(ref)) continue;
            const uint32_t start = refLeafSector(ref);
            ranges.emplace_back(start, start + leafSectors(refLeafCount(ref)));
        }
    }
    std::sort(ranges.begin(), ranges.end());
    std::vector<uint8_t> exclusive(h.triSectorCount);
    uint32_t previousEnd = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto [start, end] = ranges[i];
        exclusive[start] = start >= previousEnd && (i + 1 == ranges.size() || end <= ranges[i + 1].first);
        previousEnd = std::max(previousEnd, end);
    }
    return exclusive;
}

std::vector<Pair> collectPairs(const TreeFile& tree, const std::vector<Node4>& packed, std::vector<uint8_t>& eligible,
                               EditPass pass) {
    const auto& h = tree.header();
    const auto* nodes = tree.nodes<4>();
    const auto exclusive = exclusiveLeafStarts(tree);
    auto editable = [&](uint32_t ref) {
        return refIsLeaf(ref) && !refIsEmpty(ref) && refLeafCount(ref) <= kLeafCapacity && exclusive[refLeafSector(ref)];
    };
    std::vector<Pair> pairs;
    auto addPair = [&](uint32_t group, uint32_t leftNode, uint32_t rightNode, uint8_t left, uint8_t right,
                        uint8_t leftBranch, uint8_t rightBranch) {
        const uint32_t a = nodes[leftNode].child[left];
        const uint32_t b = nodes[rightNode].child[right];
        if (!editable(a) || !editable(b) || refLeafCount(a) + refLeafCount(b) == 2) return;
        const uint32_t packedLeft = packed[leftNode].child[left];
        const uint32_t packedRight = packed[rightNode].child[right];
        Pair pair{leftNode, rightNode, group, packedLeafIndex(packedLeft), packedLeafIndex(packedRight),
                  left, right, leftBranch, rightBranch, 0, 0, 0};
        setPairSectors(pair, packedSectorRange(packedLeft), packedSectorRange(packedRight));
        pairs.push_back(pair);
        eligible[leftNode] = eligible[rightNode] = 1;
    };
    for (uint32_t i = 0; i < h.nodeCount; ++i) {
        if (pass == EditPass::Split) {
            uint8_t spare = 0;
            while (spare < 4 && !refIsEmpty(nodes[i].child[spare])) ++spare;
            if (spare == 4) continue;
            for (uint8_t slot = 0; slot < spare; ++slot) {
                const uint32_t ref = nodes[i].child[slot];
                if (!editable(ref) || refLeafCount(ref) < 3) continue;
                const auto packedRef = packed[i].child[slot];
                const auto [first, end] = packedSectorRange(packedRef);
                pairs.push_back({i, i, i, packedLeafIndex(packedRef), UINT32_MAX, slot, spare, 0, 0,
                                 static_cast<uint8_t>(end - first), 0, 0});
                eligible[i] = 1;
            }
            continue;
        }
        if (pass == EditPass::Merge) {
            if (i == 0 || refIsEmpty(nodes[i].child[1])) continue;
            uint32_t triangles = 0;
            bool onlyLeaves = true;
            for (const uint32_t ref : nodes[i].child) {
                if (refIsEmpty(ref)) break;
                if (!editable(ref)) {
                    onlyLeaves = false;
                    break;
                }
                triangles += refLeafCount(ref);
            }
            if (onlyLeaves && triangles <= kLeafCapacity) {
                Pair candidate{};
                candidate.leftNode = candidate.rightNode = candidate.group = i;
                pairs.push_back(candidate);
                eligible[i] = 1;
            }
            continue;
        }
        if (pass == EditPass::CrossParent) {
            for (uint8_t a = 0; a < 4; ++a) {
                const uint32_t leftNode = nodes[i].child[a];
                if (refIsLeaf(leftNode)) continue;
                for (uint8_t b = a + 1; b < 4; ++b) {
                    const uint32_t rightNode = nodes[i].child[b];
                    if (refIsLeaf(rightNode) || !overlaps(nodes[i].box[a], nodes[i].box[b])) continue;
                    for (uint8_t left = 0; left < 4; ++left) {
                        if (!editable(nodes[leftNode].child[left])) continue;
                        const bool canMoveRight = overlaps(nodes[leftNode].box[left], nodes[i].box[b]);
                        for (uint8_t right = 0; right < 4; ++right) {
                            if (!editable(nodes[rightNode].child[right])) continue;
                            if (canMoveRight || overlaps(nodes[rightNode].box[right], nodes[i].box[a])) {
                                addPair(i, leftNode, rightNode, left, right, a, b);
                            }
                        }
                    }
                }
            }
            continue;
        }
        for (uint8_t left = 0; left < 4; ++left) {
            for (uint8_t right = left + 1; right < 4; ++right) {
                addPair(i, i, i, left, right, 0, 0);
            }
        }
    }
    return pairs;
}

void compactNodeIndices(std::vector<Node4>& nodes, const std::vector<uint8_t>& removed) {
    std::vector<uint32_t> remap(nodes.size());
    uint32_t count = 0;
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        remap[i] = count;
        count += !removed[i];
    }
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        if (removed[i]) continue;
        Node4& node = nodes[i];
        for (uint32_t& ref : node.child) {
            if (refIsLeaf(ref)) continue;
            if (removed[ref]) throw std::runtime_error("reference to a removed node");
            ref = remap[ref];
        }
        nodes[remap[i]] = node;
    }
    nodes.resize(count);
}

void inlineLeafNodes(std::vector<Node4>& nodes, const std::vector<uint32_t>& inlined) {
    // Only replace incoming references. Their bounds stay valid for the leaf.
    std::vector<uint8_t> removed(nodes.size(), 0);
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        removed[i] = !refIsEmpty(inlined[i]);
        for (uint32_t& ref : nodes[i].child) {
            if (!refIsLeaf(ref) && !refIsEmpty(inlined[ref])) ref = inlined[ref];
        }
    }
    compactNodeIndices(nodes, removed);
}

double boxArea(const Box& box) {
    const double x = double(box.hi[0]) - box.lo[0];
    const double y = double(box.hi[1]) - box.lo[1];
    const double z = double(box.hi[2]) - box.lo[2];
    return 2.0 * (x * y + y * z + z * x);
}

uint32_t writeEdits(TreeFile& tree, const std::vector<Pair>& pairs, const std::vector<uint32_t>& jobs,
                    const thrust::host_vector<LeafEdit>& edits, EditPass pass, std::size_t firstEdit = 0) {
    const bool merging = pass == EditPass::Merge;
    const bool splitting = pass == EditPass::Split;
    const auto header = tree.header();
    const auto* original = tree.nodes<4>();
    std::vector<Node4> nodes(original, original + header.nodeCount);
    struct Replacement {
        uint32_t reference;
        const Triangle* triangles;
        uint32_t count;
        uint32_t* splitRef = nullptr;
        uint32_t splitCount = 0;
    };
    std::vector<Replacement> replacements;
    replacements.reserve(2 * jobs.size());
    std::vector<uint32_t> inlined(merging ? nodes.size() : 0, kEmptyRef);
    uint32_t resized = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const Pair& pair = pairs[jobs[i]];
        const LeafEdit& edit = edits[firstEdit + i];
        Node4& leftNode = nodes[pair.leftNode];
        Node4& rightNode = nodes[pair.rightNode];
        resized += refLeafCount(leftNode.child[pair.left]) != edit.leftCount;
        replacements.push_back({leftNode.child[pair.left], edit.triangles, edit.leftCount});
        if (merging) {
            inlined[pair.leftNode] = leftNode.child[pair.left];
            continue;
        }
        if (splitting) {
            replacements.back().splitRef = &rightNode.child[pair.right];
            replacements.back().splitCount = edit.rightCount;
            const double area = boxArea(leftNode.box[pair.left]);
            const double probability = leftNode.p[pair.left];
            leftNode.p[pair.left] = area > 0 ? probability * boxArea(edit.leftBounds) / area : probability;
            rightNode.p[pair.right] = area > 0 ? probability * boxArea(edit.rightBounds) / area : probability;
        } else {
            replacements.push_back({rightNode.child[pair.right], edit.triangles + edit.leftCount, edit.rightCount});
        }
        leftNode.box[pair.left] = edit.leftBounds;
        rightNode.box[pair.right] = edit.rightBounds;
    }

    if (resized == 0) {
        std::memcpy(tree.bytes.data() + header.nodeOffset, nodes.data(), nodes.size() * sizeof(Node4));
        for (const auto& item : replacements) {
            const auto offset = header.triOffset + uint64_t(refLeafSector(item.reference)) * kSectorBytes;
            std::memcpy(tree.bytes.data() + offset, item.triangles, item.count * sizeof(Triangle));
        }
        return 0;
    }
    if (merging) inlineLeafNodes(nodes, inlined);

    // File serialization keeps the original order of leaf blocks. Multiple
    // references to the same unedited leaf still point to a single block.
    std::sort(replacements.begin(), replacements.end(), [](const Replacement& a, const Replacement& b) {
        return a.reference < b.reference;
    });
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

    std::vector<unsigned char> triangles;
    triangles.reserve(std::size_t(header.triSectorCount) * kSectorBytes);
    auto appendLeaf = [&](const Triangle* source, uint32_t count) {
        const std::size_t start = triangles.size();
        if (start / kSectorBytes > kMaxLeafSector) throw std::runtime_error("repartitioned leaves exceed offset range");
        triangles.resize(start + std::size_t(leafSectors(count)) * kSectorBytes, 0);
        std::memcpy(triangles.data() + start, source, count * sizeof(Triangle));
        return makeLeafRef(static_cast<uint32_t>(start / kSectorBytes), count);
    };
    uint32_t previous = kEmptyRef, destination = kEmptyRef;
    for (auto* ref : leaves) {
        if (*ref != previous) {
            const auto edit = std::lower_bound(replacements.begin(), replacements.end(), *ref,
                [](const Replacement& item, uint32_t value) { return item.reference < value; });
            const bool changed = edit != replacements.end() && edit->reference == *ref;
            const auto* source = changed ? edit->triangles : leafTriangles(tree.triSection(), *ref);
            const uint32_t count = changed ? edit->count : refLeafCount(*ref);
            destination = appendLeaf(source, count);
            if (changed && edit->splitRef) *edit->splitRef = appendLeaf(source + count, edit->splitCount);
            previous = *ref;
        }
        *ref = destination;
    }
    tree = makeTree<4>(nodes, triangles, header.triCount, header.sceneBox, static_cast<TreeKind>(header.treeKind),
                       static_cast<PSource>(header.pSource), header.tau, header.rootP);
    return resized;
}

ReplayWork replayWork(Box sceneBox, const thrust::device_vector<CompactNode4>& nodes,
                      const thrust::device_vector<unsigned char>& payload, const Sample& sample) {
    const auto count = static_cast<uint32_t>(sample.rays.size());
    thrust::device_vector<ReplayWork> work(1);
    measureReplayWork<<<(count + kTraceThreads - 1) / kTraceThreads, kTraceThreads>>>(
        deviceData(nodes), deviceData(payload), sceneBox, deviceData(sample.rays), count, deviceData(work));
    CUDA_CHECK(cudaGetLastError());
    return work[0];
}

ReplayWork replayWork(const TreeFile& tree, const Sample& sample) {
    const auto& header = tree.header();
    const auto* nodes = tree.nodes<4>();
    std::vector<Node4> packed(nodes, nodes + header.nodeCount);
    std::vector<unsigned char> payload;
    if (!packTriangleLeaves<DenseTriangle>(packed, tree.triSection(), std::size_t(header.triSectorCount) * kSectorBytes,
                                          payload, true)) throw std::runtime_error("cannot map the replay leaf layout");
    std::vector<CompactNode4> compact(packed.size());
    for (std::size_t i = 0; i < packed.size(); ++i) {
        if (!encodeNode(packed[i], compact[i])) throw std::runtime_error("cannot encode replay node bounds");
    }
    return replayWork(header.sceneBox, thrust::device_vector<CompactNode4>(compact.begin(), compact.end()),
                      thrust::device_vector<unsigned char>(payload.begin(), payload.end()), sample);
}
bool repartition(TreeFile& tree, const std::vector<Ray>& ranking, const std::vector<Ray>& validation,
                 uint32_t reuseGroups, uint32_t minVisits, bool varyLeafCounts, EditPass pass,
                 bool scoreNeighbors, VertexCost vertexCost, uint32_t groupWarps = 1, uint32_t boxesPerTriangle = 4) {
    const auto started = std::chrono::steady_clock::now();
    const bool merging = pass == EditPass::Merge;
    const bool splitting = pass == EditPass::Split;
    const bool crossParents = pass == EditPass::CrossParent;
    const bool indexedNeighbors = scoreNeighbors && vertexCost == VertexCost::Indexed;
    const bool packedVisits = scoreNeighbors || merging || splitting;
    const auto& h = tree.header();
    const auto* diskNodes = tree.nodes<4>();
    const auto triangleBytes = std::size_t(h.triSectorCount) * kSectorBytes;
    std::vector<uint8_t> eligible(h.nodeCount);
    std::vector<Pair> pairs;
    std::vector<BoundaryNeighbors> neighbors;
    std::vector<uint8_t> observedLeaves;
    std::vector<unsigned char> packedPayload;
    std::vector<CompactNode4> compactNodes(h.nodeCount);
    {
        std::vector<Node4> packedNodes(diskNodes, diskNodes + h.nodeCount);
        std::vector<unsigned char> packedTriangles;
        if (!packTriangleLeaves<DenseTriangle>(packedNodes, tree.triSection(), triangleBytes, packedTriangles, true)) {
            throw std::runtime_error("cannot map the grouped leaf layout");
        }
        pairs = collectPairs(tree, packedNodes, eligible, pass);
        if (scoreNeighbors) {
            if (indexedNeighbors) {
                if (!collectIndexedBoundaries(tree, packedNodes, packedTriangles.size() / sizeof(DenseTriangle),
                                              pairs, neighbors)) {
                    std::printf("indexed_neighbor_layout=unavailable applied=0\n");
                    return false;
                }
            } else {
                neighbors = collectBoundaryNeighbors(packedNodes, packedTriangles.size());
            }
            observedLeaves.resize(neighbors.size());
            std::transform(neighbors.begin(), neighbors.end(), observedLeaves.begin(), [](BoundaryNeighbors boundary) {
                return boundary.previous != UINT32_MAX || boundary.next != UINT32_MAX;
            });
        } else if (merging || splitting) {
            observedLeaves.resize(packedTriangles.size() / sizeof(DenseTriangle));
            for (const Pair& candidate : pairs) {
                if (splitting) {
                    observedLeaves[candidate.leftPackedLeaf] = 1;
                    continue;
                }
                for (const uint32_t ref : packedNodes[candidate.leftNode].child) {
                    if (!refIsEmpty(ref)) observedLeaves[packedLeafIndex(ref)] = 1;
                }
            }
            if (splitting) {
                const auto boundaries = collectBoundaryNeighbors(packedNodes, packedTriangles.size());
                for (Pair& pair : pairs) {
                    // Assume that both shared boundary sectors would still be read by their neighbors.
                    const auto [previous, next] = boundaries[pair.leftPackedLeaf];
                    pair.leftSectors -= (previous != UINT32_MAX) + (next != UINT32_MAX);
                }
            }
        }
        if (packedVisits) packedPayload = std::move(packedTriangles);
        for (uint32_t i = 0; i < h.nodeCount; ++i) {
            if (!encodeNode(packedVisits ? packedNodes[i] : diskNodes[i], compactNodes[i])) {
                throw std::runtime_error("cannot encode compact node bounds");
            }
        }
    }
    if (pairs.empty()) {
        std::printf("cross_parents=%u merge=%u split=%u pairs=0 applied=0\n", crossParents, merging, splitting);
        return false;
    }
    if (pairs.size() > INT32_MAX) throw std::runtime_error("too many leaf pairs for a CUDA launch");
    thrust::device_vector<Pair> devicePairs(pairs.begin(), pairs.end());
    thrust::device_vector<uint8_t> deviceEligible(eligible.begin(), eligible.end());
    thrust::device_vector<CompactNode4> compact(compactNodes.begin(), compactNodes.end());
    thrust::device_vector<Node4> nodes(diskNodes, diskNodes + h.nodeCount);
    thrust::device_vector<unsigned char> triangles(tree.triSection(), tree.triSection() + triangleBytes);
    const thrust::device_vector<BoundaryNeighbors> deviceNeighbors(neighbors.begin(), neighbors.end());
    const thrust::device_vector<uint8_t> deviceObserved(observedLeaves.begin(), observedLeaves.end());
    const thrust::device_vector<unsigned char> devicePacked(packedPayload.begin(), packedPayload.end());
    auto sample = [&](const std::vector<Ray>& rays) {
        return packedVisits ? collect<DenseTriangle>(rays, h.sceneBox, compact, devicePacked, deviceEligible, deviceObserved)
                            : collect<Triangle>(rays, h.sceneBox, compact, triangles, deviceEligible, deviceObserved);
    };
    const Sample training = sample(ranking);
    const Sample selection = sample(validation);
    thrust::device_vector<Move> accepted(pairs.size());
    thrust::device_vector<unsigned long long> winners(h.nodeCount, 0);
    const auto blocks = static_cast<uint32_t>(pairs.size());
    if (merging) {
        const uint32_t mergeBlocks = (blocks + kRankThreads - 1) / kRankThreads;
        rankMerges<<<mergeBlocks, kRankThreads>>>(deviceData(devicePairs), blocks, deviceData(compact),
            training.view(), selection.view(), reuseGroups, minVisits, boxesPerTriangle,
            deviceData(accepted), deviceData(winners));
    } else if (splitting) {
        rankSplits<<<blocks, kRankThreads>>>(deviceData(devicePairs), deviceData(nodes), deviceData(triangles),
            training.view(), selection.view(), reuseGroups, minVisits, deviceData(accepted), deviceData(winners));
    } else {
        auto rank = scoreNeighbors ? rankPairs<true> : rankPairs<false>;
        rank<<<blocks, kRankThreads>>>(deviceData(devicePairs), deviceData(compact), deviceData(nodes), deviceData(triangles),
            training.view(), selection.view(), reuseGroups, minVisits, varyLeafCounts, vertexCost,
            deviceData(deviceNeighbors), groupWarps, deviceData(accepted), deviceData(winners));
    }
    CUDA_CHECK(cudaGetLastError());
    thrust::host_vector<unsigned long long> choices = winners;
    const thrust::host_vector<Move> selected = accepted;
    std::vector<uint8_t> edited(neighbors.size());
    if (scoreNeighbors || splitting) {
        const auto end = std::partition(choices.begin(), choices.end(), [](auto choice) { return choice != 0; });
        std::sort(choices.begin(), end, std::greater<>{});
        choices.erase(end, choices.end());
    }
    auto conflicts = [&](uint32_t leaf) {
        const auto [previous, next] = neighbors[leaf];
        return (previous != UINT32_MAX && edited[previous]) || (next != UINT32_MAX && edited[next]);
    };
    std::vector<uint32_t> jobs;
    uint32_t conflictsSkipped = 0;
    for (const auto choice : choices) {
        if (!choice) continue;
        const uint32_t job = UINT32_MAX - static_cast<uint32_t>(choice);
        if (scoreNeighbors) {
            // Adjacent edits would change each other's observed sector visits.
            // Prefer the higher-ranked edit and leave its neighbors in place.
            const Pair& pair = pairs[job];
            if (conflicts(pair.leftPackedLeaf) || conflicts(pair.rightPackedLeaf)) {
                ++conflictsSkipped;
                continue;
            }
            edited[pair.leftPackedLeaf] = edited[pair.rightPackedLeaf] = 1;
        }
        jobs.push_back(job);
    }
    uint32_t resized = 0;
    if (!jobs.empty()) {
        const thrust::device_vector<uint32_t> chosenJobs(jobs.begin(), jobs.end());
        thrust::device_vector<LeafEdit> edits(jobs.size());
        const auto editBlocks = static_cast<uint32_t>(jobs.size());
        if (merging) {
            makeMergedEdits<<<editBlocks, 32>>>(deviceData(devicePairs), deviceData(chosenJobs), deviceData(nodes),
                deviceData(triangles), deviceData(edits));
        } else {
            makeEdits<<<editBlocks, 32>>>(deviceData(devicePairs), deviceData(accepted), deviceData(chosenJobs),
                deviceData(nodes), deviceData(triangles), deviceData(edits));
        }
        CUDA_CHECK(cudaGetLastError());
        const thrust::host_vector<LeafEdit> result = edits;
        if (splitting || indexedNeighbors) {
            ReplayWork before = replayWork(h.sceneBox, compact, devicePacked, selection);
            auto tryBatch = [&](const std::vector<uint32_t>& batch, std::size_t first) {
                TreeFile staged = tree;
                const uint32_t stagedResized = writeEdits(staged, pairs, batch, result, pass, first);
                const ReplayWork after = replayWork(staged, selection);
                const bool workGuard = splitting
                    ? after.triangles < before.triangles && after.boxes + after.triangles <= before.boxes + before.triangles
                    : after.triangles <= before.triangles && after.boxes <= before.boxes;
                const bool keep = after.spills <= before.spills && workGuard;
                std::printf("%s_replay=%s jobs=%zu boxes=%llu->%llu triangles=%llu->%llu spills=%llu->%llu\n",
                            splitting ? "split" : "indexed_neighbor", keep ? "accepted" : "rejected",
                            batch.size(), before.boxes, after.boxes,
                            before.triangles, after.triangles, before.spills, after.spills);
                if (keep) {
                    resized += stagedResized;
                    tree = std::move(staged);
                    before = after;
                }
                return keep;
            };
            if (splitting) {
                while (!jobs.empty() && !tryBatch(jobs, 0)) jobs.resize(jobs.size() / 2);
            } else {
                // A single unsafe edit can reject a large batch. Retest its
                // halves in rank order and retain any individually safe batches.
                constexpr uint32_t maxReplayBatches = 32;
                std::vector<std::pair<std::size_t, std::size_t>> pending{{0, jobs.size()}};
                std::vector<uint32_t> kept;
                uint32_t replays = 0;
                while (!pending.empty() && replays < maxReplayBatches) {
                    const auto [first, end] = pending.back();
                    pending.pop_back();
                    const std::vector<uint32_t> batch(jobs.begin() + first, jobs.begin() + end);
                    ++replays;
                    if (tryBatch(batch, first)) {
                        kept.insert(kept.end(), batch.begin(), batch.end());
                    } else if (end - first > 1) {
                        const auto mid = first + (end - first) / 2;
                        pending.emplace_back(mid, end);
                        pending.emplace_back(first, mid);
                    }
                }
                std::printf("indexed_neighbor_replay_batches=%u pending_batches=%zu\n", replays, pending.size());
                jobs = std::move(kept);
            }
        } else {
            resized = writeEdits(tree, pairs, jobs, result, pass);
        }
    }
    uint64_t savedSectors = 0, savedPayloadBytes = 0;
    int64_t savedTriangleTests = 0;
    for (const uint32_t job : jobs) {
        const auto& move = selected[job];
        savedSectors += move.savedSectors;
        savedTriangleTests += move.savedTests;
        savedPayloadBytes += move.savedPayloadBytes;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("cross_parents=%u merge=%u split=%u score_packed_neighbors=%u vertex_payload_cost=%u pairs=%zu "
                "ranking_visits=%zu selection_visits=%zu "
                "ranking_leaf_visits=%zu selection_leaf_visits=%zu applied=%zu conflicts_skipped=%u "
                "resized_pairs=%u removed_nodes=%zu reuse_groups=%u neighbor_group_warps=%u "
                "modeled_sectors_saved=%" PRIu64 " modeled_triangle_tests_saved=%" PRIi64 " "
                "modeled_vertex_payload_bytes_saved=%" PRIu64 " seconds=%.3f\n",
                crossParents, merging, splitting, scoreNeighbors, static_cast<unsigned>(vertexCost), pairs.size(),
                training.keys.size(), selection.keys.size(),
                training.leafGroups.size(), selection.leafGroups.size(), jobs.size(), conflictsSkipped, resized,
                merging ? jobs.size() : 0, reuseGroups, groupWarps,
                savedSectors, savedTriangleTests, savedPayloadBytes, seconds);
    return !jobs.empty();
}

bool refineTreelets(TreeFile& tree, const std::vector<Ray>& ranking, const std::vector<Ray>& validation,
                    uint32_t reuseGroups, uint32_t minVisits) {
    const auto started = std::chrono::steady_clock::now();
    const auto header = tree.header();
    const auto* original = tree.nodes<4>();
    const auto triangleBytes = std::size_t(header.triSectorCount) * kSectorBytes;
    std::vector<Node4> packed(original, original + header.nodeCount);
    std::vector<unsigned char> payload;
    if (!packTriangleLeaves<DenseTriangle>(packed, tree.triSection(), triangleBytes, payload, true)) {
        throw std::runtime_error("cannot map the grouped leaf layout");
    }

    std::vector<CompactNode4> compact(header.nodeCount);
    std::vector<Box> incoming(header.nodeCount);
    std::vector<uint8_t> internalChildren(header.nodeCount, 0), eligible(header.nodeCount, 0);
    incoming[0] = header.sceneBox;
    for (uint32_t i = 0; i < header.nodeCount; ++i) {
        if (!encodeNode(packed[i], compact[i])) throw std::runtime_error("cannot encode compact node bounds");
        for (uint32_t slot = 0; slot < 4; ++slot) {
            const uint32_t ref = packed[i].child[slot];
            if (refIsLeaf(ref)) continue;
            incoming[ref] = childBox(compact[i], slot);
            ++internalChildren[i];
        }
    }

    std::vector<TreeletJob> jobs;
    for (uint32_t i = 0; i < header.nodeCount; ++i) {
        if (internalChildren[i] != 1) continue;
        for (uint32_t slot = 0; slot < 4; ++slot) {
            const uint32_t ref = packed[i].child[slot];
            if (refIsLeaf(ref) || internalChildren[ref] || refIsEmpty(packed[ref].child[1])) continue;
            jobs.push_back({i, ref, slot, incoming[i]});
            eligible[i] = 1;
        }
    }
    if (jobs.empty()) {
        std::printf("treelets=0 applied=0\n");
        return false;
    }

    const thrust::device_vector<TreeletJob> deviceJobs(jobs.begin(), jobs.end());
    const thrust::device_vector<Node4> devicePacked(packed.begin(), packed.end());
    const thrust::device_vector<CompactNode4> nodes(compact.begin(), compact.end());
    const thrust::device_vector<unsigned char> triangles(payload.begin(), payload.end());
    const thrust::device_vector<uint8_t> deviceEligible(eligible.begin(), eligible.end());
    const thrust::device_vector<uint8_t> noLeafVisits;
    const Sample training = collect<DenseTriangle>(ranking, header.sceneBox, nodes, triangles,
                                                    deviceEligible, noLeafVisits, true);
    const Sample selection = collect<DenseTriangle>(validation, header.sceneBox, nodes, triangles,
                                                     deviceEligible, noLeafVisits, true);
    thrust::device_vector<TreeletMove> selected(jobs.size(), TreeletMove{});
    rankTreelets<<<static_cast<uint32_t>(jobs.size()), kRankThreads>>>(deviceData(deviceJobs), deviceData(devicePacked),
        deviceData(nodes), deviceData(triangles), training.view(), selection.view(), reuseGroups, minVisits, deviceData(selected));
    CUDA_CHECK(cudaGetLastError());

    const thrust::host_vector<TreeletMove> moves = selected;
    std::vector<Node4> edited(original, original + header.nodeCount);
    std::vector<uint8_t> removed(header.nodeCount, 0);
    const double sceneArea = boxArea(header.sceneBox);
    uint32_t applied = 0, flattened = 0;
    uint64_t sectors = 0, spills = 0, boxes = 0, triangleTests = 0;
    // Each outer node has only one inner node and only leaves beyond that.
    // Consequently all eligible treelets are isolated in this pass.
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const TreeletMove& move = moves[i];
        if (!move.sectors && !move.spills) continue;
        const TreeletJob& job = jobs[i];
        const auto frontier = treeletFrontier(original[job.parent], job.slot, original[job.child]);
        const int group = buildTreelet(frontier, move.mask, job.slot, job.child, edited[job.parent], edited[job.child]);
        if (group < 0) {
            removed[job.child] = 1;
            ++flattened;
        } else if (header.pSource == uint32_t(PSource::SurfaceArea)) {
            edited[job.parent].p[group] = sceneArea > 0 ? boxArea(edited[job.parent].box[group]) / sceneArea : 1.0;
        } else {
            edited[job.parent].p[group] = float(move.childVisits) / validation.size();
        }
        ++applied;
        sectors += move.sectors;
        spills += move.spills;
        boxes += move.boxes;
        triangleTests += move.triangles;
    }
    if (flattened) {
        compactNodeIndices(edited, removed);
        const std::vector<unsigned char> blocks(tree.triSection(), tree.triSection() + triangleBytes);
        tree = makeTree<4>(edited, blocks, header.triCount, header.sceneBox, static_cast<TreeKind>(header.treeKind),
                           static_cast<PSource>(header.pSource), header.tau, header.rootP);
    } else if (applied) {
        std::memcpy(tree.bytes.data() + header.nodeOffset, edited.data(), edited.size() * sizeof(Node4));
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("treelets=%zu applied=%u removed_nodes=%u reuse_groups=%u ranking_visits=%zu selection_visits=%zu "
                "selection_sectors_saved=%" PRIu64 " selection_spill_pushes_saved=%" PRIu64 " "
                "selection_boxes_saved=%" PRIu64 " selection_triangles_saved=%" PRIu64 " seconds=%.3f\n",
                jobs.size(), applied, flattened, reuseGroups, training.keys.size(), selection.keys.size(),
                sectors, spills, boxes, triangleTests, seconds);
    return applied != 0;
}

bool packNodeWindows(TreeFile& tree, const std::vector<Ray>& ranking, const std::vector<Ray>& validation,
                     uint32_t reuseGroups, uint32_t budgetKiB, uint32_t windowNodes) {
    const auto started = std::chrono::steady_clock::now();
    const auto& header = tree.header();
    const uint32_t count = header.nodeCount;
    const uint32_t windowCount = (count + windowNodes - 1) / windowNodes;
    const uint32_t fullWindows = count / windowNodes;
    const uint32_t rootWindows = kNodeWindow / windowNodes;
    const auto budgetNodes = std::min<std::size_t>(std::size_t(budgetKiB) * 1024 / sizeof(CompactNode4), count);
    const auto capacity = budgetNodes / windowNodes;
    if (fullWindows <= rootWindows || capacity == 0 || budgetNodes == count) return false;

    const auto* original = tree.nodes<4>();
    std::vector<Node4> packed(original, original + count);
    std::vector<unsigned char> payload;
    if (!packTriangleLeaves<DenseTriangle>(packed, tree.triSection(), std::size_t(header.triSectorCount) * kSectorBytes,
                                          payload, true)) throw std::runtime_error("cannot map the grouped leaf layout");
    std::vector<CompactNode4> compact(count);
    for (uint32_t node = 0; node < count; ++node) {
        if (!encodeNode(packed[node], compact[node])) throw std::runtime_error("cannot encode compact node bounds");
    }
    const thrust::device_vector<CompactNode4> deviceNodes(compact.begin(), compact.end());
    const thrust::device_vector<unsigned char> deviceTriangles(payload.begin(), payload.end());
    const thrust::device_vector<uint8_t> eligible(count, 1), noLeaves;
    const Sample training = collect<DenseTriangle>(ranking, header.sceneBox, deviceNodes, deviceTriangles, eligible, noLeaves);
    const Sample selection = collect<DenseTriangle>(validation, header.sceneBox, deviceNodes, deviceTriangles, eligible, noLeaves);
    thrust::device_vector<NodeCharges> deviceCharges(count);
    thrust::device_vector<uint64_t> scores(windowCount);
    const uint32_t blocks = (count + kNodeWindow - 1) / kNodeWindow;
    rankNodeWindows<<<blocks, kNodeWindow>>>(count, windowNodes, training.view(), selection.view(), reuseGroups,
                                           deviceData(deviceCharges), deviceData(scores));
    CUDA_CHECK(cudaGetLastError());

    // Keep the original root block and trailing partial block in place.
    // Complete windows retain their alignment when moved.
    thrust::device_vector<uint32_t> ranked(fullWindows - rootWindows);
    thrust::sequence(ranked.begin(), ranked.end(), rootWindows);
    thrust::stable_sort_by_key(scores.begin() + rootWindows, scores.begin() + fullWindows,
                               ranked.begin(), thrust::greater<uint64_t>{});
    const thrust::host_vector<uint32_t> byScore = ranked;
    const thrust::host_vector<uint64_t> rankedScores = scores;
    const thrust::host_vector<NodeCharges> charges = deviceCharges;
    const auto candidates = std::min(capacity, byScore.size());
    std::vector<uint8_t> resident(windowCount, 0);
    std::size_t promoted = 0;
    while (promoted < candidates && rankedScores[rootWindows + promoted] > 0) {
        resident[byScore[promoted++]] = 1;
    }
    std::vector<uint32_t> order(windowCount);
    std::iota(order.begin(), order.end(), 0u);
    constexpr uint32_t sectorsPerNode = sizeof(CompactNode4) / kSectorBytes;
    auto suffixRepeats = [&] {
        std::pair<uint64_t, uint64_t> totals{};
        std::size_t remaining = budgetNodes;
        for (auto it = order.rbegin(); it != order.rend() && remaining != 0; ++it) {
            const uint32_t first = *it * windowNodes;
            const uint32_t end = std::min(first + windowNodes, count);
            const auto take = std::min<std::size_t>(remaining, end - first);
            for (std::size_t node = end - take; node < end; ++node) {
                totals.first += uint64_t(std::max(charges[node].ranking, 1u) - 1) * sectorsPerNode;
                totals.second += uint64_t(std::max(charges[node].selection, 1u) - 1) * sectorsPerNode;
            }
            remaining -= take;
        }
        return totals;
    };
    const auto before = suffixRepeats();
    std::stable_partition(order.begin() + rootWindows, order.begin() + fullWindows,
                          [&](uint32_t window) { return !resident[window]; });
    const auto after = suffixRepeats();
    const bool keep = after.first > before.first && after.second > before.second;
    const auto selectionCharges = std::accumulate(charges.begin(), charges.end(), uint64_t{0},
        [](uint64_t total, NodeCharges item) { return total + item.selection * uint64_t(sectorsPerNode); });
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("node_windows=%u window_nodes=%u budget_bytes=%zu promoted_windows=%zu selection_node_sector_charges=%" PRIu64
                " ranking_sector_repeats=%" PRIu64 "->%" PRIu64
                " selection_sector_repeats=%" PRIu64 "->%" PRIu64 " applied=%u seconds=%.3f\n",
                windowCount, windowNodes, budgetNodes * sizeof(CompactNode4), promoted, selectionCharges,
                before.first, after.first, before.second, after.second, keep, seconds);
    if (!keep) return false;

    std::vector<uint32_t> remap(count);
    std::vector<Node4> reordered;
    reordered.reserve(count);
    for (const uint32_t window : order) {
        const uint32_t first = window * windowNodes;
        const uint32_t end = std::min(first + windowNodes, count);
        for (uint32_t node = first; node < end; ++node) {
            remap[node] = static_cast<uint32_t>(reordered.size());
            reordered.push_back(original[node]);
        }
    }
    for (auto& node : reordered) {
        for (auto& ref : node.child) {
            if (!refIsLeaf(ref)) ref = remap[refNode(ref)];
        }
    }
    std::memcpy(tree.bytes.data() + header.nodeOffset, reordered.data(), reordered.size() * sizeof(Node4));
    return true;
}

bool packHotLeafBlocks(TreeFile& tree, const std::vector<PlacementSlot>& slots,
                       const thrust::device_vector<PlacementSlot>& deviceSlots,
                       const thrust::device_vector<BoundaryNeighbors>& neighbors,
                       const thrust::device_vector<uint32_t>& rankingCharges, const RayVisits& selection) {
    const auto count = static_cast<uint32_t>(slots.size());
    const uint32_t blocks = (count + kRankThreads - 1) / kRankThreads;
    thrust::device_vector<uint32_t> sizeKeys(count), heatKeys(count), destinations(count), sources(count);
    thrust::sequence(destinations.begin(), destinations.end());
    thrust::sequence(sources.begin(), sources.end());
    classifyHotLeaves<<<blocks, kRankThreads>>>(deviceData(deviceSlots), count, deviceData(rankingCharges),
        deviceData(sizeKeys), deviceData(heatKeys));
    CUDA_CHECK(cudaGetLastError());
    // Stable order keeps the existing spatial layout inside each class.
    // Both permutations share the same leaf sizes in their corresponding slots.
    thrust::stable_sort_by_key(sizeKeys.begin(), sizeKeys.end(), destinations.begin());
    thrust::stable_sort_by_key(heatKeys.begin(), heatKeys.end(), sources.begin());
    thrust::device_vector<uint32_t> assignment(neighbors.size()), before(count), after(count);
    mapHotSlots<<<blocks, kRankThreads>>>(deviceData(deviceSlots), count, deviceData(destinations),
        deviceData(sources), deviceData(assignment));
    CUDA_CHECK(cudaGetLastError());
    countActiveSectors<<<blocks, kRankThreads>>>(deviceData(deviceSlots), count, deviceData(neighbors),
        deviceData(assignment), selection, deviceData(before), deviceData(after));
    CUDA_CHECK(cudaGetLastError());
    const uint64_t originalFootprint = thrust::reduce(before.begin(), before.end(), uint64_t{0});
    const uint64_t packedFootprint = thrust::reduce(after.begin(), after.end(), uint64_t{0});
    std::printf("hot_packing=1 leaves=%u selection_active_sectors_before=%" PRIu64 " selection_active_sectors_after=%" PRIu64,
                count, originalFootprint, packedFootprint);
    if (packedFootprint >= originalFootprint) {
        std::printf(" applied=0\n");
        return false;
    }

    const thrust::host_vector<uint32_t> orderedDestinations = destinations;
    const thrust::host_vector<uint32_t> orderedSources = sources;
    const auto& header = tree.header();
    auto* nodes = reinterpret_cast<Node4*>(tree.bytes.data() + header.nodeOffset);
    auto* triangles = tree.bytes.data() + header.triOffset;
    const std::vector<Node4> original(nodes, nodes + header.nodeCount);
    const std::vector<unsigned char> payload(triangles, triangles + std::size_t(header.triSectorCount) * kSectorBytes);
    uint32_t applied = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (orderedDestinations[i] == orderedSources[i]) continue;
        const PlacementSlot& source = slots[orderedSources[i]];
        const PlacementSlot& destination = slots[orderedDestinations[i]];
        const uint32_t from = original[source.node].child[source.child];
        const uint32_t to = original[destination.node].child[destination.child];
        std::memcpy(triangles + uint64_t(refLeafSector(to)) * kSectorBytes,
                    payload.data() + uint64_t(refLeafSector(from)) * kSectorBytes,
                    leafSectors(refLeafCount(from)) * kSectorBytes);
        nodes[source.node].child[source.child] = to;
        ++applied;
    }
    std::printf(" applied=%u\n", applied);
    return applied != 0;
}

std::vector<WindowSlot> persistentWindowLayout(const TreeFile& tree, std::vector<PlacementSlot>& slots,
                                               bool& vertexWindows) {
    std::vector<WindowSlot> layout;
    layout.reserve(slots.size());
    if (vertexWindows) {
        const auto& header = tree.header();
        const auto* nodes = tree.nodes<4>();
        std::vector<Node4> encoded(nodes, nodes + header.nodeCount);
        std::vector<PackedLeafBlock> blocks;
        const auto result = packVertexDictionaryLeaves(encoded, tree.triSection(),
            std::size_t(header.triSectorCount) * kSectorBytes, nullptr, &blocks);
        if (result == VertexPackingResult::Invalid) throw std::runtime_error("cannot map the vertex leaf layout");
        vertexWindows = result == VertexPackingResult::Dictionary;
        if (vertexWindows) {
            auto offset = [&](const PlacementSlot& slot) {
                return vertexLeafByteOffset(encoded[slot.node].child[slot.child]);
            };
            std::sort(slots.begin(), slots.end(), [&](const PlacementSlot& a, const PlacementSlot& b) {
                return offset(a) < offset(b);
            });
            std::sort(blocks.begin(), blocks.end(), [](PackedLeafBlock a, PackedLeafBlock b) {
                return a.offset < b.offset;
            });
            if (blocks.size() != slots.size()) throw std::runtime_error("vertex leaf count changed during packing");
            for (std::size_t i = 0; i < slots.size(); ++i) {
                const auto block = blocks[i];
                if (block.offset != offset(slots[i])) throw std::runtime_error("could not match the vertex leaf offset");
                layout.push_back({packedLeafIndex(slots[i].packed), block.offset, block.offset + block.bytes});
            }
            return layout;
        }
    }
    for (const PlacementSlot& slot : slots) {
        const auto start = refLeafSector(slot.packed) * uint32_t(leafOffsetUnit<DenseTriangle>);
        const auto end = start + refLeafCount(slot.packed) * uint32_t(sizeof(DenseTriangle));
        layout.push_back({packedLeafIndex(slot.packed), start, end});
    }
    return layout;
}

bool packPersistentWindows(TreeFile& tree, const std::vector<Node4>& packedNodes, const std::vector<PlacementSlot>& slots,
                           const thrust::device_vector<WindowSlot>& deviceLayout,
                           const thrust::device_vector<uint32_t>& rankingCharges,
                           const thrust::device_vector<uint32_t>& selectionCharges, RayVisits ranking, RayVisits selection,
                           uint32_t reuseGroups, std::size_t budget, bool vertexWindows) {
    const auto count = static_cast<uint32_t>(slots.size());
    const uint32_t fullWindows = count / kGroupedDenseWindow;
    const uint32_t windowCount = (count + kGroupedDenseWindow - 1) / kGroupedDenseWindow;
    thrust::device_vector<LeafWindow> deviceWindows(windowCount);
    thrust::device_vector<double> scores(windowCount);
    rankLeafWindows<<<windowCount, kGroupedDenseWindow>>>(deviceData(deviceLayout), count, ranking,
        selection, reuseGroups, deviceData(rankingCharges), deviceData(selectionCharges), deviceData(deviceWindows),
        deviceData(scores));
    CUDA_CHECK(cudaGetLastError());

    thrust::device_vector<uint32_t> ranked(fullWindows);
    thrust::sequence(ranked.begin(), ranked.end());
    thrust::stable_sort_by_key(scores.begin(), scores.begin() + fullWindows, ranked.begin(), thrust::greater<double>{});
    const thrust::host_vector<uint32_t> byScore = ranked;
    const thrust::host_vector<LeafWindow> windows = deviceWindows;
    std::vector<uint8_t> resident(windowCount, 0);
    std::size_t used = 0;
    for (const uint32_t window : byScore) {
        const auto& charge = windows[window];
        if (charge.rankingRepeats == 0) break;
        if (charge.bytes > budget - used) continue;
        resident[window] = 1;
        used += charge.bytes;
    }

    // Move whole packing windows. The partial last window and each window's
    // shared sectors retain their original layout.
    std::vector<uint32_t> order(windowCount);
    std::iota(order.begin(), order.end(), 0u);
    auto repeatCharges = [&] {
        std::size_t bytes = 0;
        std::pair<uint64_t, uint64_t> result{};
        for (const uint32_t window : order) {
            const auto& charge = windows[window];
            if (charge.bytes > budget - bytes) break;
            bytes += charge.bytes;
            result.first += charge.rankingRepeats;
            result.second += charge.selectionRepeats;
        }
        return result;
    };
    const auto before = repeatCharges();
    const auto tail = std::stable_partition(order.begin(), order.end(), [&](uint32_t window) { return resident[window]; });
    const auto after = repeatCharges();
    const bool keep = after.first > before.first && after.second > before.second;
    std::printf("persistent_windows=%u layout=%s budget_bytes=%zu promoted_windows=%td promoted_bytes=%zu "
                "ranking_sector_repeats=%" PRIu64 "->%" PRIu64 " selection_sector_repeats=%" PRIu64 "->%" PRIu64
                " applied=%u\n", windowCount, vertexWindows ? "vertex" : "dense", budget, tail - order.begin(), used,
                before.first, after.first, before.second, after.second, keep);
    if (!keep) return false;

    const auto header = tree.header();
    const auto* original = tree.nodes<4>();
    std::vector<Node4> remapped(original, original + header.nodeCount);
    std::vector<uint32_t> refs(rankingCharges.size(), kEmptyRef);
    std::vector<unsigned char> payload;
    payload.reserve(std::size_t(header.triSectorCount) * kSectorBytes);
    auto rawRef = [&](const PlacementSlot& slot) { return original[slot.node].child[slot.child]; };
    for (const uint32_t window : order) {
        const std::size_t first = window * kGroupedDenseWindow;
        const auto width = std::min(kGroupedDenseWindow, slots.size() - first);
        std::array<const PlacementSlot*, kGroupedDenseWindow> rawOrder;
        for (std::size_t i = 0; i < width; ++i) rawOrder[i] = &slots[first + i];
        std::sort(rawOrder.begin(), rawOrder.begin() + width, [&](const PlacementSlot* a, const PlacementSlot* b) {
            const uint32_t refA = rawRef(*a), refB = rawRef(*b);
            if (refLeafSector(refA) != refLeafSector(refB)) return refLeafSector(refA) < refLeafSector(refB);
            return refA < refB;
        });
        for (std::size_t i = 0; i < width; ++i) {
            const uint32_t raw = rawRef(*rawOrder[i]);
            const uint32_t triangles = refLeafCount(raw);
            const auto* source = tree.triSection() + uint64_t(refLeafSector(raw)) * kSectorBytes;
            const auto offset = payload.size() / kSectorBytes;
            if (offset > kMaxLeafSector) throw std::runtime_error("persistent leaves exceed offset range");
            refs[packedLeafIndex(rawOrder[i]->packed)] = makeLeafRef(static_cast<uint32_t>(offset), triangles);
            payload.insert(payload.end(), source, source + std::size_t(leafSectors(triangles)) * kSectorBytes);
        }
    }
    for (std::size_t node = 0; node < remapped.size(); ++node) {
        for (int slot = 0; slot < 4; ++slot) {
            const uint32_t ref = packedNodes[node].child[slot];
            if (refIsLeaf(ref) && !refIsEmpty(ref)) remapped[node].child[slot] = refs[packedLeafIndex(ref)];
        }
    }
    tree = makeTree<4>(remapped, payload, header.triCount, header.sceneBox, static_cast<TreeKind>(header.treeKind),
                       static_cast<PSource>(header.pSource), header.tau, header.rootP);
    return true;
}

bool placeLeafSectors(TreeFile& tree, const std::vector<Ray>& ranking, const std::vector<Ray>& validation,
                      uint32_t reuseGroups, uint32_t tileLeaves, bool hotPacking = false, uint32_t persistLeafKiB = 0,
                      bool vertexWindows = false) {
    const auto started = std::chrono::steady_clock::now();
    const auto& header = tree.header();
    const auto* original = tree.nodes<4>();
    std::vector<Node4> packedNodes(original, original + header.nodeCount);
    std::vector<unsigned char> packedTriangles;
    if (!packTriangleLeaves<DenseTriangle>(packedNodes, tree.triSection(), std::size_t(header.triSectorCount) * kSectorBytes,
                                           packedTriangles, true)) {
        throw std::runtime_error("cannot map the grouped leaf layout");
    }
    const auto exclusive = exclusiveLeafStarts(tree);
    std::vector<uint8_t> observed(packedTriangles.size() / sizeof(DenseTriangle), 0);
    std::vector<CompactNode4> compact(header.nodeCount);
    for (uint32_t node = 0; node < header.nodeCount; ++node) {
        if (!encodeNode(packedNodes[node], compact[node])) throw std::runtime_error("cannot encode compact node bounds");
    }
    auto slots = collectPlacementSlots(packedNodes);
    for (PlacementSlot& slot : slots) {
        const uint32_t offset = refLeafSector(original[slot.node].child[slot.child]);
        slot.movable = exclusive[offset] != 0;
        observed[packedLeafIndex(slot.packed)] = 1;
    }
    if (slots.size() < 2) return false;

    const auto layout = hotPacking ? std::vector<WindowSlot>{} : persistentWindowLayout(tree, slots, vertexWindows);
    const thrust::device_vector<WindowSlot> deviceLayout(layout.begin(), layout.end());
    const thrust::device_vector<uint8_t> deviceEligible(header.nodeCount, 0);
    const thrust::device_vector<uint8_t> deviceObserved(observed.begin(), observed.end());
    const thrust::device_vector<CompactNode4> deviceNodes(compact.begin(), compact.end());
    const thrust::device_vector<unsigned char> deviceTriangles(packedTriangles.begin(), packedTriangles.end());
    const Sample training = collect<DenseTriangle>(ranking, header.sceneBox, deviceNodes, deviceTriangles,
                                                    deviceEligible, deviceObserved);
    const Sample selection = collect<DenseTriangle>(validation, header.sceneBox, deviceNodes, deviceTriangles,
                                                     deviceEligible, deviceObserved);

    const thrust::device_vector<PlacementSlot> deviceSlots(slots.begin(), slots.end());
    thrust::device_vector<uint32_t> rankingCharges(observed.size()), selectionCharges(observed.size());
    const auto count = static_cast<uint32_t>(slots.size());
    countLeafCharges<<<(count + kRankThreads - 1) / kRankThreads, kRankThreads>>>(deviceData(deviceSlots), count,
        training.view(), selection.view(), reuseGroups, deviceData(rankingCharges), deviceData(selectionCharges));
    CUDA_CHECK(cudaGetLastError());
    if (hotPacking) {
        const auto neighbors = collectBoundaryNeighbors(packedNodes, packedTriangles.size());
        const thrust::device_vector<BoundaryNeighbors> deviceNeighbors(neighbors.begin(), neighbors.end());
        return packHotLeafBlocks(tree, slots, deviceSlots, deviceNeighbors, rankingCharges, selection.view());
    }
    if (persistLeafKiB) {
        return packPersistentWindows(tree, packedNodes, slots, deviceLayout, rankingCharges,
                                     selectionCharges, training.view(), selection.view(), reuseGroups,
                                     std::size_t(persistLeafKiB) * 1024, vertexWindows);
    }
    const uint32_t tiles = (count + tileLeaves - 1) / tileLeaves;
    thrust::device_vector<PlacementSwap> swaps(tiles);
    rankPlacement<<<tiles, kRankThreads>>>(deviceData(deviceSlots), deviceData(deviceLayout), count, tileLeaves,
        training.view(), selection.view(), reuseGroups, deviceData(rankingCharges), deviceData(selectionCharges),
        deviceData(swaps));
    CUDA_CHECK(cudaGetLastError());

    const thrust::host_vector<PlacementSwap> selected = swaps;
    auto* nodes = reinterpret_cast<Node4*>(tree.bytes.data() + header.nodeOffset);
    auto* triangles = tree.bytes.data() + header.triOffset;
    uint64_t rankingSaved = 0, selectionSaved = 0;
    uint32_t applied = 0;
    for (const auto& edit : selected) {
        if (edit.rankingGain <= 0) continue;
        const PlacementSlot& first = slots[edit.a];
        const PlacementSlot& second = slots[edit.b];
        auto& a = nodes[first.node].child[first.child];
        auto& b = nodes[second.node].child[second.child];
        auto* left = triangles + uint64_t(refLeafSector(a)) * kSectorBytes;
        auto* right = triangles + uint64_t(refLeafSector(b)) * kSectorBytes;
        std::swap_ranges(left, left + leafSectors(refLeafCount(a)) * kSectorBytes, right);
        std::swap(a, b);
        rankingSaved += edit.rankingGain;
        selectionSaved += edit.selectionGain;
        ++applied;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("placement=1 layout=%s tiles=%u tile_leaves=%u applied=%u reuse_groups=%u "
                "ranking_leaf_visits=%zu selection_leaf_visits=%zu "
                "ranking_sectors_saved=%" PRIu64 " selection_sectors_saved=%" PRIu64 " seconds=%.3f\n",
                vertexWindows ? "vertex" : "dense", tiles, tileLeaves, applied, reuseGroups,
                training.leafGroups.size(), selection.leafGroups.size(),
                rankingSaved, selectionSaved, seconds);
    return applied != 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s INPUT.bvh RANKING.rays SELECTION.rays OUTPUT.bvh "
                             "[--reuse-groups N] [--min-visits N] [--passes N] [--cross-parent-passes N] "
                             "[--merge-passes N] [--merge-boxes-per-triangle N] [--split-passes N] [--vary-leaf-counts] "
                             "[--score-packed-neighbors] [--neighbor-group-warps N] "
                             "[--vertex-payload-cost|--indexed-vertex-payload-cost] "
                             "[--treelet-passes N] [--pack-hot-leaves] "
                             "[--pack-persistent-kib N|--pack-vertex-windows-kib N] "
                             "[--pack-node-windows-kib N] [--node-window-nodes 2|4|8|16|32|64] "
                             "[--sector-placement-passes N] [--vertex-placement-passes N] "
                             "[--placement-reuse-groups N] [--placement-tile-leaves N]\n", argv[0]);
        return EXIT_FAILURE;
    }
    try {
        uint32_t reuseGroups = 64, minVisits = 8, passes = 1, crossParentPasses = 0, mergePasses = 0, boxesPerTriangle = 4;
        uint32_t placementPasses = 0, vertexPlacementPasses = 0, placementReuse = 4, persistLeafKiB = 0;
        uint32_t persistNodeKiB = 0;
        uint32_t nodeWindowNodes = kNodeWindow;
        uint32_t treeletPasses = 0, splitPasses = 0;
        uint32_t placementTile = kGroupedDenseWindow;
        uint32_t neighborGroupWarps = 1;
        bool varyLeafCounts = false, scoreNeighbors = false, hotPacking = false;
        VertexCost vertexCost = VertexCost::None;
        bool vertexWindows = false;
        for (int i = 5; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--vary-leaf-counts") {
                varyLeafCounts = true;
                continue;
            }
            if (option == "--score-packed-neighbors") {
                scoreNeighbors = true;
                continue;
            }
            if (option == "--vertex-payload-cost" || option == "--indexed-vertex-payload-cost") {
                vertexCost = option == "--vertex-payload-cost" ? VertexCost::Legacy : VertexCost::Indexed;
                continue;
            }
            if (option == "--pack-hot-leaves") {
                hotPacking = true;
                continue;
            }
            if (++i >= argc) throw std::runtime_error("missing option value");
            const std::string_view value(argv[i]);
            uint32_t number = 0;
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), number);
            if (error != std::errc{} || last != value.data() + value.size()) {
                throw std::runtime_error("expected an unsigned option value");
            }
            if (option == "--reuse-groups") reuseGroups = number;
            else if (option == "--min-visits" && number > 0) minVisits = number;
            else if (option == "--passes") passes = number;
            else if (option == "--cross-parent-passes") crossParentPasses = number;
            else if (option == "--merge-passes") mergePasses = number;
            else if (option == "--split-passes") splitPasses = number;
            else if (option == "--neighbor-group-warps" && number > 0) neighborGroupWarps = number;
            else if (option == "--merge-boxes-per-triangle" && number > 0) boxesPerTriangle = number;
            else if (option == "--treelet-passes") treeletPasses = number;
            else if (option == "--pack-persistent-kib" || option == "--pack-vertex-windows-kib") {
                persistLeafKiB = number;
                vertexWindows = option == "--pack-vertex-windows-kib";
            } else if (option == "--pack-node-windows-kib") persistNodeKiB = number;
            else if (option == "--node-window-nodes" && number >= 2 && number <= kNodeWindow &&
                     (number & (number - 1)) == 0) nodeWindowNodes = number;
            else if (option == "--sector-placement-passes") placementPasses = number;
            else if (option == "--vertex-placement-passes") vertexPlacementPasses = number;
            else if (option == "--placement-reuse-groups") placementReuse = number;
            else if (option == "--placement-tile-leaves" && number >= kGroupedDenseWindow &&
                     number <= kMaxPlacementTileLeaves && number % kGroupedDenseWindow == 0) placementTile = number;
            else throw std::runtime_error("unknown option or invalid count");
        }

        if (passes == 0 && crossParentPasses == 0 && mergePasses == 0 && splitPasses == 0 && placementPasses == 0 &&
            vertexPlacementPasses == 0 && treeletPasses == 0 && !hotPacking && !persistLeafKiB && !persistNodeKiB) {
            throw std::runtime_error("at least one CUDA refinement pass is required");
        }
        if (scoreNeighbors && reuseGroups != 0) {
            throw std::runtime_error("packed neighbor scoring requires --reuse-groups 0");
        }
        if (neighborGroupWarps != 1 && !scoreNeighbors) {
            throw std::runtime_error("--neighbor-group-warps requires --score-packed-neighbors");
        }
        if (scoreNeighbors && (vertexCost == VertexCost::Legacy || (varyLeafCounts && vertexCost != VertexCost::Indexed))) {
            throw std::runtime_error("use indexed vertex payload scoring for packed neighbor scoring with vertex costs or leaf resizing");
        }
        TreeFile tree;
        std::string error;
        RayHeader rankHeader, selectionHeader;
        std::vector<Ray> ranking, selection;
        if (!readTree(argv[1], tree, error) || !readRays(argv[2], rankHeader, ranking, error) ||
            !readRays(argv[3], selectionHeader, selection, error)) throw std::runtime_error(error);
        if (tree.header().width != 4) throw std::runtime_error("expected a 4-wide BVH");
        if (ranking.empty() || selection.empty() || rankHeader.seed == selectionHeader.seed ||
            rankHeader.rayKind != selectionHeader.rayKind ||
            std::max(ranking.size(), selection.size()) > UINT32_MAX / (2 * kLeafCapacity * 2)) {
            throw std::runtime_error("expected distinct nonempty samples of the same ray kind within the score range");
        }
        for (uint32_t pass = 0; pass < passes; ++pass) {
            if (!repartition(tree, ranking, selection, reuseGroups, minVisits, varyLeafCounts, EditPass::Siblings,
                             scoreNeighbors, vertexCost, neighborGroupWarps)) break;
        }
        for (uint32_t pass = 0; pass < crossParentPasses; ++pass) {
            if (!repartition(tree, ranking, selection, reuseGroups, minVisits, varyLeafCounts, EditPass::CrossParent,
                             scoreNeighbors, vertexCost, neighborGroupWarps)) break;
        }
        for (uint32_t pass = 0; pass < mergePasses; ++pass) {
            if (!repartition(tree, ranking, selection, reuseGroups, minVisits, false, EditPass::Merge, false, VertexCost::None,
                             1, boxesPerTriangle)) break;
        }
        for (uint32_t pass = 0; pass < splitPasses; ++pass) {
            if (!repartition(tree, ranking, selection, reuseGroups, minVisits, false, EditPass::Split, false,
                             VertexCost::None)) break;
        }
        for (uint32_t pass = 0; pass < treeletPasses; ++pass) {
            if (!refineTreelets(tree, ranking, selection, reuseGroups, minVisits)) break;
        }
        if (hotPacking) placeLeafSectors(tree, ranking, selection, 0, kGroupedDenseWindow, true);
        for (uint32_t pass = 0; pass < placementPasses; ++pass) {
            if (!placeLeafSectors(tree, ranking, selection, placementReuse, placementTile)) break;
        }
        for (uint32_t pass = 0; pass < vertexPlacementPasses; ++pass) {
            if (!placeLeafSectors(tree, ranking, selection, placementReuse, placementTile, false, 0, true)) break;
        }
        if (persistLeafKiB) {
            placeLeafSectors(tree, ranking, selection, placementReuse, kGroupedDenseWindow, false, persistLeafKiB,
                             vertexWindows);
        }
        if (persistNodeKiB) packNodeWindows(tree, ranking, selection, placementReuse, persistNodeKiB, nodeWindowNodes);
        if (!validateTree(tree, error) || !writeTree(argv[4], tree, error)) throw std::runtime_error(error);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
