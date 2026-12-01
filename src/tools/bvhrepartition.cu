#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/host_vector.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include "bvh_io.h"
#include "cuda_check.h"
#include "leaf_repartition.cuh"

namespace {

using namespace leaf_repartition;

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

    RayVisits view() const {
        return {deviceData(rays), deviceData(offsets), deviceData(keys), deviceData(cutoffs),
                deviceData(leafOffsets), deviceData(leafGroups)};
    }
};

template <class Record>
Sample collect(const std::vector<Ray>& rays, Box sceneBox, const thrust::device_vector<CompactNode4>& nodes,
               const thrust::device_vector<unsigned char>& triangles, const thrust::device_vector<uint8_t>& eligible,
               const thrust::device_vector<BoundaryNeighbors>& neighbors) {
    Sample sample{thrust::device_vector<Ray>(rays.begin(), rays.end()), thrust::device_vector<uint64_t>(nodes.size() + 1),
                  {}, {}, {}, {}};
    thrust::device_vector<uint32_t> counts(nodes.size() + 1, 0);
    thrust::device_vector<uint32_t> leafCounts(neighbors.empty() ? 0 : neighbors.size() + 1, 0);
    const auto rayCount = static_cast<uint32_t>(rays.size());
    const uint32_t blocks = (rayCount + kTraceThreads - 1) / kTraceThreads;
    VisitProbe probe{deviceData(eligible), nullptr, deviceData(counts), nullptr, nullptr, 0,
                     deviceData(neighbors), deviceData(leafCounts), nullptr, nullptr};
    recordVisits<Record><<<blocks, kTraceThreads>>>(deviceData(nodes), deviceData(triangles), sceneBox,
                                                   deviceData(sample.rays), rayCount, probe);
    CUDA_CHECK(cudaGetLastError());
    thrust::exclusive_scan(counts.begin(), counts.end(), sample.offsets.begin(), uint64_t{0});
    const uint64_t total = sample.offsets.back();
    if (total == 0) return sample;
    sample.keys.resize(total);
    sample.cutoffs.resize(total);
    thrust::fill(counts.begin(), counts.end(), 0u);
    probe.offsets = deviceData(sample.offsets);
    probe.keys = deviceData(sample.keys);
    probe.cutoffs = deviceData(sample.cutoffs);
    if (!neighbors.empty()) {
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
    thrust::sort_by_key(sample.keys.begin(), sample.keys.end(), sample.cutoffs.begin());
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

bool overlaps(const Box& a, const Box& b) {
    for (int axis = 0; axis < 3; ++axis) {
        if (a.hi[axis] < b.lo[axis] || b.hi[axis] < a.lo[axis]) return false;
    }
    return true;
}

std::vector<Pair> collectPairs(const TreeFile& tree, const std::vector<Node4>& packed, std::vector<uint8_t>& eligible,
                               bool crossParents) {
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

    auto editable = [&](uint32_t ref) {
        return refIsLeaf(ref) && !refIsEmpty(ref) && refLeafCount(ref) <= kLeafCapacity && exclusive[refLeafSector(ref)];
    };
    auto packedRange = [](uint32_t ref) {
        const auto begin = std::size_t(refLeafSector(ref)) * leafOffsetUnit<DenseTriangle>;
        const auto end = begin + refLeafCount(ref) * sizeof(DenseTriangle);
        return std::make_pair(begin / kSectorBytes, (end + kSectorBytes - 1) / kSectorBytes);
    };

    std::vector<Pair> pairs;
    auto addPair = [&](uint32_t group, uint32_t leftNode, uint32_t rightNode, uint8_t left, uint8_t right,
                        uint8_t leftBranch, uint8_t rightBranch) {
        const uint32_t a = nodes[leftNode].child[left];
        const uint32_t b = nodes[rightNode].child[right];
        if (!editable(a) || !editable(b) || refLeafCount(a) + refLeafCount(b) == 2) return;
        const auto [aStart, aEnd] = packedRange(packed[leftNode].child[left]);
        const auto [bStart, bEnd] = packedRange(packed[rightNode].child[right]);
        const auto firstShared = std::max(aStart, bStart);
        const auto pastShared = std::min(aEnd, bEnd);
        const auto shared = pastShared > firstShared ? pastShared - firstShared : 0;
        pairs.push_back({leftNode, rightNode, group, packedLeafIndex(packed[leftNode].child[left]),
                         packedLeafIndex(packed[rightNode].child[right]), left, right, leftBranch, rightBranch,
                         static_cast<uint8_t>(aEnd - aStart), static_cast<uint8_t>(bEnd - bStart),
                         static_cast<uint8_t>(shared)});
        eligible[leftNode] = eligible[rightNode] = 1;
    };
    for (uint32_t i = 0; i < h.nodeCount; ++i) {
        if (crossParents) {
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

uint32_t writeEdits(TreeFile& tree, const std::vector<Pair>& pairs, const std::vector<uint32_t>& jobs,
                    const thrust::host_vector<LeafEdit>& edits) {
    const auto header = tree.header();
    const auto* original = tree.nodes<4>();
    std::vector<Node4> nodes(original, original + header.nodeCount);
    struct Replacement {
        uint32_t reference;
        const Triangle* triangles;
        uint32_t count;
    };
    std::vector<Replacement> replacements;
    replacements.reserve(2 * jobs.size());
    uint32_t resized = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const Pair& pair = pairs[jobs[i]];
        const LeafEdit& edit = edits[i];
        Node4& leftNode = nodes[pair.leftNode];
        Node4& rightNode = nodes[pair.rightNode];
        resized += refLeafCount(leftNode.child[pair.left]) != edit.leftCount;
        replacements.push_back({leftNode.child[pair.left], edit.triangles, edit.leftCount});
        replacements.push_back({rightNode.child[pair.right], edit.triangles + edit.leftCount, edit.rightCount});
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
    uint32_t previous = kEmptyRef, destination = kEmptyRef;
    for (auto* ref : leaves) {
        if (*ref != previous) {
            const auto edit = std::lower_bound(replacements.begin(), replacements.end(), *ref,
                [](const Replacement& item, uint32_t value) { return item.reference < value; });
            const bool changed = edit != replacements.end() && edit->reference == *ref;
            const auto* source = changed ? edit->triangles : leafTriangles(tree.triSection(), *ref);
            const uint32_t count = changed ? edit->count : refLeafCount(*ref);
            const std::size_t start = triangles.size();
            if (start / kSectorBytes > kMaxLeafSector) throw std::runtime_error("repartitioned leaves exceed offset range");
            triangles.resize(start + std::size_t(leafSectors(count)) * kSectorBytes, 0);
            std::memcpy(triangles.data() + start, source, count * sizeof(Triangle));
            destination = makeLeafRef(static_cast<uint32_t>(start / kSectorBytes), count);
            previous = *ref;
        }
        *ref = destination;
    }
    tree = makeTree<4>(nodes, triangles, header.triCount, header.sceneBox, static_cast<TreeKind>(header.treeKind),
                       static_cast<PSource>(header.pSource), header.tau, header.rootP);
    return resized;
}

bool repartition(TreeFile& tree, const std::vector<Ray>& ranking, const std::vector<Ray>& validation,
                 uint32_t reuseGroups, uint32_t minVisits, bool varyLeafCounts, bool crossParents,
                 bool scoreNeighbors, bool vertexCost) {
    const auto started = std::chrono::steady_clock::now();
    const auto& h = tree.header();
    const auto* diskNodes = tree.nodes<4>();
    const auto triangleBytes = std::size_t(h.triSectorCount) * kSectorBytes;
    std::vector<uint8_t> eligible(h.nodeCount);
    std::vector<Pair> pairs;
    std::vector<BoundaryNeighbors> neighbors;
    std::vector<unsigned char> packedPayload;
    std::vector<CompactNode4> compactNodes(h.nodeCount);
    {
        std::vector<Node4> packedNodes(diskNodes, diskNodes + h.nodeCount);
        std::vector<unsigned char> packedTriangles;
        if (!packTriangleLeaves<DenseTriangle>(packedNodes, tree.triSection(), triangleBytes, packedTriangles, true)) {
            throw std::runtime_error("cannot map the grouped leaf layout");
        }
        pairs = collectPairs(tree, packedNodes, eligible, crossParents);
        if (scoreNeighbors) {
            neighbors = collectBoundaryNeighbors(packedNodes, packedTriangles.size());
            packedPayload = std::move(packedTriangles);
        }
        for (uint32_t i = 0; i < h.nodeCount; ++i) {
            if (!encodeNode(scoreNeighbors ? packedNodes[i] : diskNodes[i], compactNodes[i])) {
                throw std::runtime_error("cannot encode compact node bounds");
            }
        }
    }
    if (pairs.empty()) {
        std::printf("cross_parents=%u pairs=0 applied=0\n", crossParents);
        return false;
    }
    if (pairs.size() > INT32_MAX) throw std::runtime_error("too many leaf pairs for a CUDA launch");
    thrust::device_vector<Pair> devicePairs(pairs.begin(), pairs.end());
    thrust::device_vector<uint8_t> deviceEligible(eligible.begin(), eligible.end());
    thrust::device_vector<CompactNode4> compact(compactNodes.begin(), compactNodes.end());
    thrust::device_vector<Node4> nodes(diskNodes, diskNodes + h.nodeCount);
    thrust::device_vector<unsigned char> triangles(tree.triSection(), tree.triSection() + triangleBytes);
    const thrust::device_vector<BoundaryNeighbors> deviceNeighbors(neighbors.begin(), neighbors.end());
    const thrust::device_vector<unsigned char> devicePacked(packedPayload.begin(), packedPayload.end());
    auto sample = [&](const std::vector<Ray>& rays) {
        return scoreNeighbors ? collect<DenseTriangle>(rays, h.sceneBox, compact, devicePacked, deviceEligible, deviceNeighbors)
                              : collect<Triangle>(rays, h.sceneBox, compact, triangles, deviceEligible, deviceNeighbors);
    };
    const Sample training = sample(ranking);
    const Sample selection = sample(validation);
    thrust::device_vector<Move> accepted(pairs.size());
    thrust::device_vector<unsigned long long> winners(h.nodeCount, 0);
    const auto blocks = static_cast<uint32_t>(pairs.size());
    auto rank = scoreNeighbors ? rankPairs<true> : rankPairs<false>;
    rank<<<blocks, kRankThreads>>>(deviceData(devicePairs), deviceData(compact), deviceData(nodes), deviceData(triangles),
        training.view(), selection.view(), reuseGroups, minVisits, varyLeafCounts, vertexCost, deviceData(deviceNeighbors),
        deviceData(accepted), deviceData(winners));
    CUDA_CHECK(cudaGetLastError());
    thrust::host_vector<unsigned long long> choices = winners;
    const thrust::host_vector<Move> selected = accepted;
    std::vector<uint8_t> edited(neighbors.size());
    if (scoreNeighbors) {
        // Adjacent edits would change each other's observed sector visits.
        // Prefer the higher-ranked edit and leave its neighbors in place.
        const auto end = std::partition(choices.begin(), choices.end(), [](auto choice) { return choice != 0; });
        std::sort(choices.begin(), end, std::greater<>{});
        choices.erase(end, choices.end());
    }
    auto conflicts = [&](uint32_t leaf) {
        const auto [previous, next] = neighbors[leaf];
        return (previous != UINT32_MAX && edited[previous]) || (next != UINT32_MAX && edited[next]);
    };
    std::vector<uint32_t> jobs;
    uint64_t savedSectors = 0, savedTriangleTests = 0, savedPayloadBytes = 0;
    uint32_t conflictsSkipped = 0;
    for (const auto choice : choices) {
        if (!choice) continue;
        const uint32_t job = UINT32_MAX - static_cast<uint32_t>(choice);
        if (scoreNeighbors) {
            const Pair& pair = pairs[job];
            if (conflicts(pair.leftPackedLeaf) || conflicts(pair.rightPackedLeaf)) {
                ++conflictsSkipped;
                continue;
            }
            edited[pair.leftPackedLeaf] = edited[pair.rightPackedLeaf] = 1;
        }
        const auto& move = selected[job];
        jobs.push_back(job);
        savedSectors += move.savedSectors;
        savedTriangleTests += move.savedTests;
        savedPayloadBytes += move.savedPayloadBytes;
    }
    uint32_t resized = 0;
    if (!jobs.empty()) {
        const thrust::device_vector<uint32_t> chosenJobs(jobs.begin(), jobs.end());
        thrust::device_vector<LeafEdit> edits(jobs.size());
        makeEdits<<<static_cast<uint32_t>(jobs.size()), 32>>>(deviceData(devicePairs), deviceData(accepted),
            deviceData(chosenJobs), deviceData(nodes), deviceData(triangles), deviceData(edits));
        CUDA_CHECK(cudaGetLastError());
        const thrust::host_vector<LeafEdit> result = edits;
        resized = writeEdits(tree, pairs, jobs, result);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("cross_parents=%u score_packed_neighbors=%u vertex_payload_cost=%u pairs=%zu "
                "ranking_visits=%zu selection_visits=%zu "
                "ranking_boundary_visits=%zu selection_boundary_visits=%zu applied=%zu conflicts_skipped=%u "
                "resized_pairs=%u reuse_groups=%u "
                "modeled_sectors_saved=%" PRIu64 " modeled_triangle_tests_saved=%" PRIu64 " "
                "modeled_vertex_payload_bytes_saved=%" PRIu64 " seconds=%.3f\n",
                crossParents, scoreNeighbors, vertexCost, pairs.size(), training.keys.size(), selection.keys.size(),
                training.leafGroups.size(), selection.leafGroups.size(), jobs.size(), conflictsSkipped, resized, reuseGroups,
                savedSectors, savedTriangleTests, savedPayloadBytes, seconds);
    return !jobs.empty();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s INPUT.bvh RANKING.rays SELECTION.rays OUTPUT.bvh "
                             "[--reuse-groups N] [--min-visits N] [--passes N] [--cross-parent-passes N] "
                             "[--vary-leaf-counts] [--score-packed-neighbors|--vertex-payload-cost]\n", argv[0]);
        return EXIT_FAILURE;
    }
    try {
        uint32_t reuseGroups = 64, minVisits = 8, passes = 1, crossParentPasses = 0;
        bool varyLeafCounts = false, scoreNeighbors = false, vertexCost = false;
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
            if (option == "--vertex-payload-cost") {
                vertexCost = true;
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
            else if (option == "--passes" && number > 0) passes = number;
            else if (option == "--cross-parent-passes") crossParentPasses = number;
            else throw std::runtime_error("unknown option or invalid count");
        }

        if (scoreNeighbors && (reuseGroups != 0 || varyLeafCounts)) {
            throw std::runtime_error("packed neighbor scoring requires fixed leaf counts and --reuse-groups 0");
        }
        if (scoreNeighbors && vertexCost) {
            throw std::runtime_error("choose one of --score-packed-neighbors and --vertex-payload-cost");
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
            if (!repartition(tree, ranking, selection, reuseGroups, minVisits, varyLeafCounts, false,
                             scoreNeighbors, vertexCost)) break;
        }
        for (uint32_t pass = 0; pass < crossParentPasses; ++pass) {
            if (!repartition(tree, ranking, selection, reuseGroups, minVisits, varyLeafCounts, true,
                             scoreNeighbors, vertexCost)) break;
        }
        if (!validateTree(tree, error) || !writeTree(argv[4], tree, error)) throw std::runtime_error(error);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
