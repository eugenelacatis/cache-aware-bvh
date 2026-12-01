#include "refine.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstring>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "compact_node.h"
#include "packed_triangles.h"
#include "sector_cache.h"
#include "traverse.h"

namespace {

// Bound extra triangle tests to 0.25% of the starting replay. The hardware
// timing gate remains the authority on speed.
constexpr uint64_t kSubtreeTriangleBudgetDivisor = 400;

struct GroupedReplayLayout {
    std::vector<uint32_t> nodeOrder;
    std::unordered_map<uint32_t, uint32_t> leafByteOffsets;
    uint32_t triangleSectors = 0;
};

std::vector<uint32_t> breadthFirstNodes(const Node4* nodes, uint32_t count) {
    std::vector<uint32_t> order{0};
    order.reserve(count);
    for (std::size_t i = 0; i < order.size(); ++i) {
        for (uint32_t ref : nodes[order[i]].child) {
            if (!refIsLeaf(ref)) order.push_back(ref);
        }
    }
    return order;
}

std::optional<GroupedReplayLayout> groupedReplayLayout(const TreeFile& tree) {
    const auto& header = tree.header();
    const Node4* original = tree.nodes<4>();
    std::vector<Node4> remapped(original, original + header.nodeCount);
    std::vector<unsigned char> packed;
    if (!packTriangleLeaves<DenseTriangle>(remapped, tree.triSection(), tree.bytes.size() - header.triOffset,
                                           packed, true)) return std::nullopt;

    GroupedReplayLayout layout;
    const std::size_t triangleSectors = (packed.size() + kSectorBytes - 1) / kSectorBytes;
    const uint64_t nodeSectors = uint64_t(header.nodeCount) * (sizeof(CompactNode4) / kSectorBytes);
    if (nodeSectors + triangleSectors > UINT32_MAX) return std::nullopt;
    layout.triangleSectors = static_cast<uint32_t>(triangleSectors);
    for (uint32_t i = 0; i < header.nodeCount; ++i) {
        for (int slot = 0; slot < 4; ++slot) {
            const uint32_t ref = original[i].child[slot];
            if (refIsLeaf(ref) && !refIsEmpty(ref)) {
                const auto offset = refLeafSector(remapped[i].child[slot]) * leafOffsetUnit<DenseTriangle>;
                layout.leafByteOffsets.emplace(ref, static_cast<uint32_t>(offset));
            }
        }
    }
    layout.nodeOrder.resize(header.nodeCount);
    const auto order = breadthFirstNodes(original, header.nodeCount);
    for (uint32_t i = 0; i < header.nodeCount; ++i) layout.nodeOrder[order[i]] = i;
    return layout;
}

struct ReplayProbe {
    std::optional<GroupedReplayLayout> grouped;
    uint32_t nodeStart;
    uint32_t nodeSectors;
    uint32_t triStart;
    uint32_t sectorLimit;
    SectorCache cache;
    std::vector<uint32_t> missCount;
    std::vector<uint32_t> sectorCount;
    std::vector<uint64_t> spillsByParent;
    uint32_t activeParent = 0;
    uint64_t misses = 0;
    uint64_t nodeVisits = 0;
    uint64_t boxes = 0;
    uint64_t triangles = 0;
    uint64_t spills = 0;
    int peakStack = 0;

    ReplayProbe(const TreeFile& tree, uint32_t capacity, bool collectReuse, bool compact, bool groupedReplay,
                bool attributeSpills = false)
        : grouped(groupedReplay ? groupedReplayLayout(tree) : std::nullopt),
          nodeStart(compact ? 0 : uint32_t(tree.header().nodeOffset / kSectorBytes)),
          nodeSectors(compact ? sizeof(CompactNode4) / kSectorBytes : tree.header().nodeBytes / kSectorBytes),
          // Compact GPU uploads start nodes at byte zero and put triangles directly after them.
          triStart(compact ? tree.header().nodeCount * nodeSectors : uint32_t(tree.header().triOffset / kSectorBytes)),
          sectorLimit(groupedReplay && !grouped ? 0 :
                      triStart + (grouped ? grouped->triangleSectors : tree.header().triSectorCount)),
          cache(sectorLimit, capacity),
          missCount(collectReuse ? sectorLimit : 0),
          sectorCount(missCount.size()),
          spillsByParent(attributeSpills ? tree.header().nodeCount : 0) {}

    void block(uint32_t first, uint32_t count) {
        uint32_t missed = 0;
        for (uint32_t i = 0; i < count; ++i) missed += !cache.touch(first + i);
        misses += missed;
        if (!missCount.empty()) {
            missCount[first] += missed;
            sectorCount[first] += count;
        }
    }

    uint32_t firstSector(uint32_t ref) const {
        if (refIsLeaf(ref)) {
            const uint32_t first = grouped ? grouped->leafByteOffsets.at(ref) / kSectorBytes : refLeafSector(ref);
            return triStart + first;
        }
        const uint32_t index = grouped ? grouped->nodeOrder[refNode(ref)] : refNode(ref);
        return nodeStart + index * nodeSectors;
    }

    void node(uint32_t index, int children) {
        block(firstSector(index), nodeSectors);
        if (!spillsByParent.empty()) activeParent = index;
        ++nodeVisits;
        boxes += children;
    }

    void leaf(uint32_t ref) {
        const uint32_t count = refLeafCount(ref);
        if (grouped) {
            const uint32_t offset = grouped->leafByteOffsets.at(ref);
            const uint32_t span = offset % kSectorBytes + count * sizeof(DenseTriangle);
            block(triStart + offset / kSectorBytes, (span + kSectorBytes - 1) / kSectorBytes);
        } else {
            block(firstSector(ref), leafSectors(count));
        }
        triangles += count;
    }

    uint32_t modeledLeafSectors(uint32_t count) const {
        return grouped ? (count * sizeof(DenseTriangle) + kSectorBytes - 1) / kSectorBytes : leafSectors(count);
    }

    double missFraction(uint32_t ref) const {
        const uint32_t sector = firstSector(ref);
        return sectorCount[sector] ? double(missCount[sector]) / sectorCount[sector] : 1.0;
    }

    double visits(uint32_t ref) const {
        const uint32_t span = refIsLeaf(ref) ? modeledLeafSectors(refLeafCount(ref)) : nodeSectors;
        return double(requests(ref)) / span;
    }

    uint32_t requests(uint32_t ref) const { return sectorCount[firstSector(ref)]; }
    uint32_t observedMisses(uint32_t ref) const { return missCount[firstSector(ref)]; }
    RefineWork work() const { return {nodeVisits, boxes, triangles, peakStack}; }
};

struct ReplayStack : LocalStack {
    explicit ReplayStack(ReplayProbe& probe) : probe(probe) {}

    ReplayProbe& probe;
    uint64_t spills = 0;
    int peak = 0;
    void push(uint32_t ref, float entry) {
        if (sp >= kShortStack) {
            ++spills;
            // Traversal calls probe.node() immediately before the child pushes.
            if (!probe.spillsByParent.empty()) ++probe.spillsByParent[probe.activeParent];
        }
        LocalStack::push(ref, entry);
        peak = std::max(peak, sp);
    }
};

template <class Node>
bool replayNodes(const TreeFile& tree, const Node* nodes, const std::vector<Ray>& rays, ReplayProbe& probe,
                 const std::vector<Hit>* expected, bool exactDistance) {
    ReplayStack stack(probe);
    // Replay twice so the reported costs use a warm cache, as the GPU run does.
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i < rays.size(); ++i) {
            const Hit hit = traverseWithStack<4, false>(nodes, tree.triSection(), tree.header().sceneBox, rays[i],
                                                        probe, stack);
            if (pass == 1 && expected) {
                const Hit reference = (*expected)[i];
                // Coincident triangles can have different IDs, as in bvhtrace --verify.
                const bool differentDistance = exactDistance ? hit.t != reference.t
                    : std::fabs(hit.t - reference.t) > 1e-4f * std::max(1.0f, std::fabs(reference.t));
                if ((hit.triId == UINT32_MAX) != (reference.triId == UINT32_MAX) ||
                    differentDistance) return false;
            }
        }
        if (pass == 0) {
            probe.misses = probe.nodeVisits = probe.boxes = probe.triangles = 0;
            std::fill(probe.missCount.begin(), probe.missCount.end(), 0);
            std::fill(probe.sectorCount.begin(), probe.sectorCount.end(), 0);
            std::fill(probe.spillsByParent.begin(), probe.spillsByParent.end(), 0);
            stack.spills = 0;
            stack.peak = 0;
        }
    }
    probe.spills = stack.spills;
    probe.peakStack = stack.peak;
    return true;
}

bool replay(const TreeFile& tree, const std::vector<Ray>& rays, ReplayProbe& probe, bool compact, bool grouped,
            const std::vector<Hit>* expected = nullptr, bool exactDistance = false) {
    if (grouped && !probe.grouped) return false;
    if (!compact) return replayNodes(tree, tree.nodes<4>(), rays, probe, expected, exactDistance);
    std::vector<CompactNode4> encoded(tree.header().nodeCount);
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        if (!encodeNode(tree.nodes<4>()[i], encoded[i])) return false;
    }
    return replayNodes(tree, encoded.data(), rays, probe, expected, exactDistance);
}

struct Child {
    Box box;
    uint32_t ref;
    float p;
};

std::vector<Child> children(const Node4& node) {
    std::vector<Child> result;
    for (int i = 0; i < 4 && !refIsEmpty(node.child[i]); ++i) {
        result.push_back({node.box[i], node.child[i], node.p[i]});
    }
    return result;
}

Node4 makeNode(const std::vector<Child>& entries) {
    Node4 node{};
    for (std::size_t i = 0; i < 4; ++i) node.child[i] = kEmptyRef;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        node.child[i] = entries[i].ref;
        node.box[i] = entries[i].box;
        node.p[i] = entries[i].p;
    }
    return node;
}

Box join(const Box& a, const Box& b) {
    Box result;
    for (int axis = 0; axis < 3; ++axis) {
        result.lo[axis] = std::min(a.lo[axis], b.lo[axis]);
        result.hi[axis] = std::max(a.hi[axis], b.hi[axis]);
    }
    return result;
}

enum class Action { Inline, Promote, Demote, Split, Merge, CollapseSubtree, Regroup };

struct Edit {
    Action action;
    uint32_t parent;
    std::size_t child;
    std::size_t other;
    double score;
    double boxWork = 0.0;
    float regroupedP = 0.0f;
};

struct TreeletFrontier {
    std::array<Child, 7> entries;
    uint32_t siblings = 0;
    uint32_t size = 0;
};

TreeletFrontier treeletFrontier(const Node4& parent, std::size_t slot, const Node4& child) {
    TreeletFrontier result{};
    for (std::size_t i = 0; i < 4 && !refIsEmpty(parent.child[i]); ++i) {
        if (i != slot) result.entries[result.size++] = {parent.box[i], parent.child[i], parent.p[i]};
    }
    result.siblings = result.size;
    for (std::size_t i = 0; i < 4 && !refIsEmpty(child.child[i]); ++i) {
        result.entries[result.size++] = {child.box[i], child.child[i], child.p[i]};
    }
    return result;
}

Box regroupedBound(const TreeletFrontier& frontier, uint32_t mask) {
    Box bound = frontier.entries[static_cast<std::size_t>(__builtin_ctz(mask))].box;
    for (mask &= mask - 1; mask; mask &= mask - 1) {
        bound = join(bound, frontier.entries[static_cast<std::size_t>(__builtin_ctz(mask))].box);
    }
    return bound;
}

double surfaceArea(const Box& box) {
    const double x = double(box.hi[0]) - box.lo[0];
    const double y = double(box.hi[1]) - box.lo[1];
    const double z = double(box.hi[2]) - box.lo[2];
    return 2.0 * (x * y + y * z + z * x);
}

bool contains(const Box& outer, const Box& inner) {
    for (int axis = 0; axis < 3; ++axis) {
        if (!(outer.lo[axis] <= inner.lo[axis] && inner.hi[axis] <= outer.hi[axis])) return false;
    }
    return true;
}

std::vector<std::vector<Edit>> regroupBatches(const TreeFile& tree, const ReplayProbe& observed,
                                             bool cacheAware, std::size_t rayCount) {
    constexpr uint32_t maxDepth = (kMaxStack - 1) / 3;
    constexpr std::size_t maxBatch = 1024;
    const auto& header = tree.header();
    const Node4* nodes = tree.nodes<4>();
    const auto order = breadthFirstNodes(nodes, header.nodeCount);
    struct Subtree {
        const Box* incoming = nullptr;
        uint32_t depth = 1;
        uint32_t height = 1;
    };
    std::vector<Subtree> info(header.nodeCount);
    info[0].incoming = &header.sceneBox;
    for (uint32_t node : order) {
        for (int slot = 0; slot < 4; ++slot) {
            const uint32_t ref = nodes[node].child[slot];
            if (!refIsLeaf(ref)) info[ref] = {&nodes[node].box[slot], info[node].depth + 1, 1};
        }
    }
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        for (uint32_t ref : nodes[*it].child) {
            if (!refIsLeaf(ref)) info[*it].height = std::max(info[*it].height, info[ref].height + 1);
        }
    }

    const bool usesSurfaceArea = header.pSource == uint32_t(PSource::SurfaceArea);
    const double sceneArea = surfaceArea(header.sceneBox);
    auto ranksBefore = [nodes](const Edit& a, const Edit& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.boxWork != b.boxWork) return a.boxWork < b.boxWork;
        return std::tie(a.parent, nodes[a.parent].child[a.child], a.other) <
               std::tie(b.parent, nodes[b.parent].child[b.child], b.other);
    };
    std::vector<Edit> ranked;
    ranked.reserve(header.nodeCount - 1);
    for (uint32_t parent = 0; parent < header.nodeCount; ++parent) {
        const Node4& outer = nodes[parent];
        const Box& incoming = *info[parent].incoming;
        const double parentVisits = observed.visits(parent);
        const double parentArea = surfaceArea(incoming);
        for (std::size_t slot = 0; slot < 4 && !refIsEmpty(outer.child[slot]); ++slot) {
            const uint32_t child = outer.child[slot];
            if (refIsLeaf(child)) continue;
            const auto frontier = treeletFrontier(outer, slot, nodes[child]);
            const uint32_t all = (1u << frontier.size) - 1;
            if (!contains(incoming, regroupedBound(frontier, all))) continue;

            uint32_t canDemote = all;
            for (uint32_t i = 0; i < frontier.size; ++i) {
                const uint32_t ref = frontier.entries[i].ref;
                if (!refIsLeaf(ref) && info[parent].depth + 1 + info[ref].height > maxDepth) {
                    canDemote &= ~(1u << i);
                }
            }
            const uint32_t original = all ^ ((1u << frontier.siblings) - 1);
            const uint32_t oldChildWidth = frontier.size - frontier.siblings;
            const uint32_t oldParentWidth = frontier.siblings + 1;
            const double oldArea = surfaceArea(outer.box[slot]);
            const double oldVisits = observed.visits(child);
            const double missFraction = cacheAware ? observed.missFraction(child) : 1.0;
            std::optional<Edit> best;
            for (uint32_t mask = 1; mask < all; ++mask) {
                const uint32_t childWidth = std::bitset<7>(mask).count();
                const uint32_t parentWidth = frontier.size - childWidth + 1;
                if (mask == original || (mask & ~canDemote) || childWidth < 2 || childWidth > 4 ||
                    parentWidth < 2 || parentWidth > 4) continue;

                const double area = surfaceArea(regroupedBound(frontier, mask));
                // A zero-area parent gives no spatial information for the fallback estimate.
                const double visits = std::min(parentVisits, oldArea > 0 ? oldVisits * area / oldArea :
                                               (parentArea > 0 ? parentVisits * area / parentArea : parentVisits));
                const double savings = (oldVisits - visits) * observed.nodeSectors * missFraction;
                const double boxWork = parentVisits * (double(parentWidth) - oldParentWidth) +
                                       visits * childWidth - oldVisits * oldChildWidth;
                const double probability = usesSurfaceArea ? (sceneArea > 0 ? area / sceneArea : 1.0)
                                                          : visits / double(rayCount);
                Edit proposal{Action::Regroup, parent, slot, mask, savings, boxWork, float(probability)};
                if (!best || ranksBefore(proposal, *best)) best = proposal;
            }
            // Partitions of the same pair conflict, so only its best one can enter a greedy batch.
            if (best) ranked.push_back(*best);
        }
    }
    std::sort(ranked.begin(), ranked.end(), ranksBefore);

    std::vector<bool> touched(header.nodeCount, false);
    std::vector<Edit> greedy;
    for (const auto& edit : ranked) {
        const uint32_t child = nodes[edit.parent].child[edit.child];
        if (touched[edit.parent] || touched[child]) continue;
        touched[edit.parent] = touched[child] = true;
        greedy.push_back(edit);
        if (greedy.size() == maxBatch) break;
    }
    std::vector<std::vector<Edit>> batches;
    std::size_t previousSize = 0;
    for (std::size_t limit : {std::size_t(1), std::size_t(64), std::size_t(256), maxBatch}) {
        const std::size_t size = std::min(limit, greedy.size());
        if (size != previousSize) batches.emplace_back(greedy.begin(), greedy.begin() + size);
        previousSize = size;
    }
    return batches;
}

TreeFile regroupedTree(const TreeFile& tree, const std::vector<Edit>& edits) {
    TreeFile candidate = tree;
    auto* nodes = reinterpret_cast<Node4*>(candidate.bytes.data() + tree.header().nodeOffset);
    for (const auto& edit : edits) {
        const Node4& parent = nodes[edit.parent];
        const uint32_t child = parent.child[edit.child];
        const auto frontier = treeletFrontier(parent, edit.child, nodes[child]);
        const uint32_t mask = static_cast<uint32_t>(edit.other);
        std::vector<Child> outer, inner;
        for (uint32_t i = 0; i < frontier.size; ++i) {
            const auto& edge = frontier.entries[i];
            if (mask & (1u << i)) inner.push_back(edge);
            else outer.push_back(edge);
        }
        // Retain the group edge's position relative to the surviving siblings.
        // Promoted entries follow the original parent entries in their original order.
        const auto before = std::bitset<7>(((1u << edit.child) - 1) & ~mask).count();
        outer.insert(outer.begin() + before, {regroupedBound(frontier, mask), child, edit.regroupedP});
        nodes[child] = makeNode(inner);
        nodes[edit.parent] = makeNode(outer);
    }
    return candidate;
}

void orderRegroupedNodes(TreeFile& tree) {
    const auto count = tree.header().nodeCount;
    const Node4* nodes = tree.nodes<4>();
    const auto order = breadthFirstNodes(nodes, count);
    std::vector<uint32_t> indices(count);
    for (uint32_t i = 0; i < count; ++i) indices[order[i]] = i;
    std::vector<Node4> sorted(count);
    for (uint32_t i = 0; i < count; ++i) {
        sorted[i] = nodes[order[i]];
        for (uint32_t& ref : sorted[i].child) {
            if (!refIsLeaf(ref)) ref = indices[ref];
        }
    }
    std::memcpy(tree.bytes.data() + tree.header().nodeOffset, sorted.data(), sorted.size() * sizeof(Node4));
}

std::vector<Edit> shortlist(const TreeFile& tree, const ReplayProbe& training, uint32_t leafCap,
                            const RefineOptions& options) {
    const Node4* nodes = tree.nodes<4>();
    const uint32_t batchEdits = options.batchEdits;
    const std::size_t limit = batchEdits == 1 ? 8 : 4 * batchEdits;
    std::vector<Edit> edits;
    auto visits = [&](const Child& child) {
        return options.observedRanking ? training.visits(child.ref) : double(child.p);
    };
    auto add = [&](Edit edit) {
        const auto position = std::upper_bound(edits.begin(), edits.end(), edit.score,
                                               [](double score, const Edit& current) { return score > current.score; });
        if (edits.size() == limit && position == edits.end()) return;
        edits.insert(position, edit);
        if (edits.size() > limit) edits.pop_back();
    };
    for (uint32_t parent = 0; parent < tree.header().nodeCount; ++parent) {
        const auto outer = children(nodes[parent]);
        std::optional<Edit> bestForParent;
        auto consider = [&](Edit edit) {
            if (batchEdits == 1) add(edit);
            else if (!bestForParent || edit.score > bestForParent->score) bestForParent = edit;
        };
        for (std::size_t i = 0; i < outer.size(); ++i) {
            const Child& edge = outer[i];
            const double edgeVisits = visits(edge);
            const double missFraction = training.missFraction(edge.ref);
            const double missP = edgeVisits * missFraction;
            if (refIsLeaf(edge.ref)) {
                const uint32_t count = refLeafCount(edge.ref);
                if (count > 1 && outer.size() < 4) {
                    const uint32_t left = count / 2;
                    const double before = training.modeledLeafSectors(count);
                    const double after = 0.5 * (training.modeledLeafSectors(left) + training.modeledLeafSectors(count - left));
                    consider({Action::Split, parent, i, 0, missP * (before - after)});
                }
                for (std::size_t j = i + 1; j < outer.size(); ++j) {
                    const auto& sibling = outer[j];
                    if (!refIsLeaf(sibling.ref)) continue;
                    const uint32_t otherCount = refLeafCount(sibling.ref);
                    if (count + otherCount > leafCap) continue;
                    const double otherMissP = visits(sibling) * training.missFraction(sibling.ref);
                    const double before = missP * training.modeledLeafSectors(count) +
                                          otherMissP * training.modeledLeafSectors(otherCount);
                    const double after = std::max(missP, otherMissP) * training.modeledLeafSectors(count + otherCount);
                    consider({Action::Merge, parent, i, j, before - after});
                }
                continue;
            }
            const auto inner = children(nodes[edge.ref]);
            const double nodeSectors = training.nodeSectors;
            if (outer.size() + inner.size() <= 5) consider({Action::Inline, parent, i, 0, nodeSectors * missP});
            if (outer.size() < 4 && inner.size() > 2) {
                double totalVisits = 0.0;
                for (const Child& child : inner) totalVisits += visits(child);
                for (std::size_t j = 0; j < inner.size(); ++j) {
                    const double drop = std::max(0.0, edgeVisits - (totalVisits - visits(inner[j])));
                    consider({Action::Promote, parent, i, j, nodeSectors * drop * missFraction});
                }
            }
            if (outer.size() >= 3 && inner.size() < 4) {
                for (std::size_t j = 0; j < outer.size(); ++j) {
                    if (j == i) continue;
                    const double growth = std::max(0.0, visits(outer[j]) - edgeVisits);
                    consider({Action::Demote, parent, i, j, -nodeSectors * growth * missFraction});
                }
            }
        }
        if (bestForParent) add(*bestForParent);
    }
    return edits;
}

std::vector<std::vector<Edit>> candidates(const TreeFile& tree, const std::vector<Edit>& ranked, uint32_t batchEdits) {
    std::vector<std::vector<Edit>> result;
    if (batchEdits > 1) {
        // Two windows and two batch sizes each, leaving four single-edit tests
        // as a fallback when the larger groups violate the work limits.
        const Node4* nodes = tree.nodes<4>();
        for (std::size_t start : {std::size_t(0), std::size_t(batchEdits)}) {
            std::unordered_set<uint32_t> touched;
            std::vector<Edit> batch;
            for (std::size_t i = start; i < ranked.size() && batch.size() < batchEdits; ++i) {
                const Edit& edit = ranked[i];
                const uint32_t child = nodes[edit.parent].child[edit.child];
                if (touched.count(edit.parent) || (!refIsLeaf(child) && touched.count(child))) continue;
                touched.insert(edit.parent);
                // Moving an untouched subtree is safe. Editing or removing its root
                // in the same batch would change the other edit's local inputs.
                if (!refIsLeaf(child)) touched.insert(child);
                batch.push_back(edit);
            }
            if (batch.size() >= 2) result.push_back(batch);
            if (batch.size() >= 4) {
                batch.resize(batch.size() / 2);
                result.push_back(std::move(batch));
            }
        }
    }
    const std::size_t singles = std::min(ranked.size(), std::size_t(batchEdits == 1 ? 8 : 4));
    for (std::size_t i = 0; i < singles; ++i) result.push_back({ranked[i]});
    return result;
}

std::vector<std::vector<Edit>> subtreeBatches(const TreeFile& tree, const ReplayProbe& replay,
                                              uint32_t leafCap, uint32_t limit, uint64_t& rankedSpills) {
    struct Totals {
        uint64_t requests = 0;
        uint64_t misses = 0;
        uint64_t tests = 0;
        uint64_t spills = 0;
        uint32_t primitives = 0;
        uint32_t nodes = 0;
    };
    struct Parent { uint32_t node = 0; uint32_t slot = 0; };
    struct Proposal { uint32_t root; uint32_t removedNodes; uint64_t extraTests; double saving; uint64_t spills; };

    const Node4* nodes = tree.nodes<4>();
    const auto count = tree.header().nodeCount;
    std::vector<Parent> parents(count);
    std::vector<uint32_t> order{0};
    order.reserve(count);
    for (std::size_t i = 0; i < order.size(); ++i) {
        const uint32_t node = order[i];
        for (uint32_t slot = 0; slot < 4; ++slot) {
            const uint32_t ref = nodes[node].child[slot];
            if (refIsLeaf(ref)) continue;
            parents[ref] = {node, slot};
            order.push_back(ref);
        }
    }

    std::vector<Totals> totals(count);
    std::vector<Proposal> proposals;
    const bool rankBySpills = !replay.spillsByParent.empty();
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const uint32_t node = *it;
        auto& sum = totals[node];
        const uint32_t rootRequests = replay.requests(node);
        sum = {rootRequests, replay.observedMisses(node), 0, rankBySpills ? replay.spillsByParent[node] : 0, 0, 1};
        for (const uint32_t ref : nodes[node].child) {
            if (refIsEmpty(ref)) break;
            if (refIsLeaf(ref)) {
                const uint32_t n = refLeafCount(ref);
                const uint32_t requests = replay.requests(ref);
                sum.requests += requests;
                sum.misses += replay.observedMisses(ref);
                sum.tests += uint64_t(requests / replay.modeledLeafSectors(n)) * n;
                sum.primitives += n;
            } else {
                const auto& child = totals[ref];
                sum.requests += child.requests;
                sum.misses += child.misses;
                sum.tests += child.tests;
                sum.spills += child.spills;
                sum.primitives += child.primitives;
                sum.nodes += child.nodes;
            }
        }
        if (node == 0 || sum.primitives > leafCap || (rankBySpills && sum.spills == 0)) continue;
        const uint64_t visits = rootRequests / replay.nodeSectors;
        const uint64_t mergedRequests = visits * replay.modeledLeafSectors(sum.primitives);
        if (mergedRequests > sum.requests) continue;
        const uint64_t mergedTests = visits * sum.primitives;
        const uint64_t extra = mergedTests > sum.tests ? mergedTests - sum.tests : 0;
        const double saving = sum.requests ? double(sum.requests - mergedRequests) * sum.misses / sum.requests : 0;
        proposals.push_back({node, sum.nodes, extra, saving, sum.spills});
    }
    std::sort(proposals.begin(), proposals.end(), [rankBySpills](const Proposal& a, const Proposal& b) {
        if (rankBySpills && a.spills != b.spills) return a.spills > b.spills;
        if (a.saving != b.saving) return a.saving > b.saving;
        if (a.removedNodes != b.removedNodes) return a.removedNodes > b.removedNodes;
        if (a.extraTests != b.extraTests) return a.extraTests < b.extraTests;
        return a.root < b.root;
    });

    std::vector<bool> selected(count, false), containsSelected(count, false);
    uint64_t budget = replay.triangles / kSubtreeTriangleBudgetDivisor;
    std::vector<Edit> edits;
    for (const auto& proposal : proposals) {
        const uint32_t root = proposal.root;
        if (containsSelected[root] || proposal.extraTests > budget) continue;
        uint32_t ancestor = parents[root].node;
        while (ancestor && !selected[ancestor]) ancestor = parents[ancestor].node;
        if (ancestor) continue;

        const auto parent = parents[root];
        edits.push_back({Action::CollapseSubtree, parent.node, parent.slot, 0, proposal.saving});
        rankedSpills += proposal.spills;
        budget -= proposal.extraTests;
        selected[root] = true;
        for (uint32_t node = root; node && !containsSelected[node]; node = parents[node].node) {
            containsSelected[node] = true;
        }
        if (edits.size() == limit) break;
    }

    std::vector<std::vector<Edit>> batches;
    for (const std::size_t size : {edits.size(), edits.size() / 2, edits.size() / 4,
                                   std::min(std::size_t(64), edits.size())}) {
        if (size && std::none_of(batches.begin(), batches.end(), [size](const auto& batch) { return batch.size() == size; })) {
            batches.emplace_back(edits.begin(), edits.begin() + size);
        }
    }
    return batches;
}

Child newLeaf(const std::vector<Triangle>& triangles, float p, std::vector<unsigned char>& data) {
    const uint32_t count = static_cast<uint32_t>(triangles.size());
    const std::size_t offset = data.size();
    data.resize(offset + leafSectors(count) * kSectorBytes);
    std::memcpy(data.data() + offset, triangles.data(), count * sizeof(Triangle));
    Box box{};
    std::copy_n(triangles.front().v0, 3, box.lo);
    std::copy_n(triangles.front().v0, 3, box.hi);
    for (const Triangle& tri : triangles) {
        for (const float* point : {tri.v0, tri.v1, tri.v2}) {
            for (int axis = 0; axis < 3; ++axis) {
                box.lo[axis] = std::min(box.lo[axis], point[axis]);
                box.hi[axis] = std::max(box.hi[axis], point[axis]);
            }
        }
    }
    return {box, makeLeafRef(uint32_t(offset / kSectorBytes), count), p};
}

void applyEdit(std::vector<Node4>& nodes, std::vector<unsigned char>& triangles, const Edit& edit) {
    auto outer = children(nodes[edit.parent]);
    const Child edge = outer[edit.child];
    if (edit.action == Action::CollapseSubtree) {
        std::vector<Triangle> merged;
        auto collect = [&](auto& visit, uint32_t ref) -> void {
            if (refIsLeaf(ref)) {
                const Triangle* first = leafTriangles(triangles.data(), ref);
                merged.insert(merged.end(), first, first + refLeafCount(ref));
                return;
            }
            for (uint32_t child : nodes[ref].child) {
                if (!refIsEmpty(child)) visit(visit, child);
            }
        };
        collect(collect, edge.ref);
        outer[edit.child] = newLeaf(merged, edge.p, triangles);
        outer[edit.child].box = edge.box;
    } else if (edit.action == Action::Split) {
        const Triangle* source = leafTriangles(triangles.data(), edge.ref);
        const uint32_t count = refLeafCount(edge.ref);
        const std::vector<Triangle> left(source, source + count / 2);
        const std::vector<Triangle> right(source + count / 2, source + count);
        outer[edit.child] = newLeaf(left, edge.p, triangles);
        outer.insert(outer.begin() + edit.child + 1, newLeaf(right, edge.p, triangles));
    } else if (edit.action == Action::Merge) {
        const Child other = outer[edit.other];
        const Triangle* left = leafTriangles(triangles.data(), edge.ref);
        const Triangle* right = leafTriangles(triangles.data(), other.ref);
        std::vector<Triangle> merged(left, left + refLeafCount(edge.ref));
        merged.insert(merged.end(), right, right + refLeafCount(other.ref));
        outer[edit.child] = newLeaf(merged, std::min(1.0f, edge.p + other.p), triangles);
        outer.erase(outer.begin() + edit.other);
    } else {
        auto inner = children(nodes[edge.ref]);
        if (edit.action == Action::Inline) {
            outer.erase(outer.begin() + edit.child);
            outer.insert(outer.begin() + edit.child, inner.begin(), inner.end());
        } else if (edit.action == Action::Promote) {
            const Child moved = inner[edit.other];
            inner.erase(inner.begin() + edit.other);
            Box box = inner.front().box;
            for (const Child& entry : inner) box = join(box, entry.box);
            outer[edit.child].box = box;
            outer.insert(outer.begin() + edit.child + 1, moved);
            nodes[edge.ref] = makeNode(inner);
        } else {
            const Child moved = outer[edit.other];
            outer[edit.child].box = join(edge.box, moved.box);
            outer[edit.child].p = std::min(1.0f, edge.p + moved.p);
            outer.erase(outer.begin() + edit.other);
            inner.push_back(moved);
            nodes[edge.ref] = makeNode(inner);
        }
    }
    nodes[edit.parent] = makeNode(outer);
}

TreeFile editedTree(const TreeFile& tree, const std::vector<Edit>& edits) {
    const auto& h = tree.header();
    const std::size_t triBytes = std::size_t(h.triSectorCount) * kSectorBytes;
    if (h.triSectorCount > kMaxLeafSector - edits.size() * leafSectors(kMaxLeafTris)) return {};
    std::vector<Node4> nodes(tree.nodes<4>(), tree.nodes<4>() + h.nodeCount);
    std::vector<unsigned char> triangles(tree.triSection(), tree.triSection() + triBytes);
    for (const Edit& edit : edits) applyEdit(nodes, triangles, edit);

    // Preserve the original order of retained node and primitive blocks.
    std::vector<uint32_t> mapping(nodes.size(), UINT32_MAX);
    std::vector<uint32_t> todo{0};
    mapping[0] = 0;
    for (std::size_t i = 0; i < todo.size(); ++i) {
        for (const uint32_t ref : nodes[todo[i]].child) {
            if (!refIsLeaf(ref)) {
                mapping[ref] = 0;
                todo.push_back(ref);
            }
        }
    }
    std::vector<Node4> kept;
    kept.reserve(todo.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (mapping[i] == UINT32_MAX) continue;
        mapping[i] = static_cast<uint32_t>(kept.size());
        kept.push_back(nodes[i]);
    }
    std::vector<uint32_t*> leaves;
    for (auto& node : kept) {
        for (uint32_t& ref : node.child) {
            if (refIsEmpty(ref)) continue;
            if (refIsLeaf(ref)) leaves.push_back(&ref);
            else ref = mapping[ref];
        }
    }
    std::sort(leaves.begin(), leaves.end(), [](const uint32_t* a, const uint32_t* b) {
        return refLeafSector(*a) < refLeafSector(*b);
    });
    std::vector<unsigned char> packed;
    packed.reserve(triBytes);
    for (uint32_t* ref : leaves) {
        const auto* first = triangles.data() + refLeafSector(*ref) * kSectorBytes;
        const uint32_t count = refLeafCount(*ref);
        *ref = makeLeafRef(uint32_t(packed.size() / kSectorBytes), count);
        packed.insert(packed.end(), first, first + leafSectors(count) * kSectorBytes);
    }
    return makeTree<4>(kept, packed, h.triCount, h.sceneBox, static_cast<TreeKind>(h.treeKind),
                       static_cast<PSource>(h.pSource), h.tau, h.rootP);
}

}  // namespace

bool refineWide4(TreeFile& tree, const std::vector<Ray>& training, const std::vector<Ray>& selection,
                 uint32_t capacitySectors, uint32_t leafCap, std::string& error, const RefineOptions& options,
                 RefineStats* stats) {
    if (!validateTree(tree, error)) return false;
    if (tree.header().width != 4 || training.empty() || selection.empty() || leafCap == 0 || leafCap > kMaxLeafTris) {
        error = "topology refinement needs a 4-wide tree, two ray samples, and a leaf cap in 1..15";
        return false;
    }
    if (options.batchEdits == 0 || options.batchEdits > kMaxRefineBatchEdits) {
        error = "refinement batch size must be in 1..64";
        return false;
    }
    if (options.observedRanking && !options.groupedReplay) {
        error = "observed ranking requires grouped replay";
        return false;
    }
    if (options.subtreeMergeLimit > kMaxSubtreeMergeLimit ||
        (options.subtreeMergeLimit && (!options.groupedReplay || options.observedRanking))) {
        error = "bulk subtree merging requires grouped replay and its own ranking";
        return false;
    }
    if (options.spillAware && !options.subtreeMergeLimit) {
        error = "spill-aware ranking requires grouped subtree merging";
        return false;
    }
    if (options.treeletRegroup && (options.compactReplay || options.observedRanking ||
                                  options.batchEdits != 1 || options.subtreeMergeLimit)) {
        error = "treelet regrouping uses grouped replay, observed ranking, and fixed batch sizes";
        return false;
    }
    const bool grouped = options.groupedReplay || options.treeletRegroup;
    const bool compact = options.compactReplay || grouped;
    std::vector<Hit> referenceHits;
    if (compact || options.batchEdits > 1) {
        referenceHits.reserve(selection.size());
        NoProbe probe;
        for (const Ray& ray : selection) {
            referenceHits.push_back(traceClosest<4>(tree.nodes<4>(), tree.triSection(), tree.header().sceneBox, ray,
                                                     probe));
        }
    }
    const auto* expected = referenceHits.empty() ? nullptr : &referenceHits;
    uint64_t bestMisses, maxNodeVisits, maxBoxes, maxTriangles, maxSpills;
    uint32_t bestFootprint;
    int maxStack;
    RefineStats outcome;
    {
        ReplayProbe original(tree, capacitySectors, false, compact, grouped);
        if (!replay(tree, selection, original, compact, grouped, expected, options.treeletRegroup)) {
            error = "replay could not encode the original tree or match its full-precision hits";
            return false;
        }
        bestMisses = original.misses;
        bestFootprint = original.sectorLimit;
        maxNodeVisits = original.nodeVisits;
        maxBoxes = original.boxes;
        maxTriangles = original.triangles;
        if (options.subtreeMergeLimit && !options.spillAware) maxTriangles += maxTriangles / kSubtreeTriangleBudgetDivisor;
        maxSpills = original.spills;
        maxStack = original.peakStack;
        outcome.initialWork = outcome.finalWork = original.work();
    }

    outcome.initialMisses = bestMisses;
    outcome.bestMissesBeforeWorkGuard = bestMisses;
    outcome.initialSectors = bestFootprint;
    outcome.initialSpills = maxSpills;
    outcome.bestSpillsBeforeWorkGuard = maxSpills;
    uint64_t bestSpills = maxSpills;
    for (int round = 0; round < 4; ++round) {
        ReplayProbe observed(tree, capacitySectors, true, compact, grouped, options.spillAware);
        if (!replay(tree, training, observed, compact, grouped)) {
            error = "replay could not encode the selected tree";
            return false;
        }
        TreeFile best;
        const std::vector<Edit>* bestEdits = nullptr;
        uint64_t rankedSpills = 0;
        const auto batches = options.treeletRegroup
            ? regroupBatches(tree, observed, capacitySectors != 0, training.size())
            : options.subtreeMergeLimit
            ? subtreeBatches(tree, observed, leafCap, options.subtreeMergeLimit, rankedSpills)
            : candidates(tree, shortlist(tree, observed, leafCap, options), options.batchEdits);
        if (options.spillAware && round == 0) {
            outcome.trainingSpills = observed.spills;
            outcome.rankedSpills = rankedSpills;
        }
        for (const auto& edits : batches) {
            ++outcome.candidates;
            TreeFile candidate = options.treeletRegroup ? regroupedTree(tree, edits) : editedTree(tree, edits);
            std::string candidateError;
            if (!validateTree(candidate, candidateError)) {
                ++outcome.invalid;
                continue;
            }
            ReplayProbe cost(candidate, capacitySectors, false, compact, grouped);
            if (!replay(candidate, selection, cost, compact, grouped, expected, options.treeletRegroup)) {
                ++outcome.invalid;
                continue;
            }
            outcome.bestMissesBeforeWorkGuard = std::min(outcome.bestMissesBeforeWorkGuard, cost.misses);
            outcome.bestSpillsBeforeWorkGuard = std::min(outcome.bestSpillsBeforeWorkGuard, cost.spills);
            const bool reducesFootprintAtEqualTraffic = options.subtreeMergeLimit &&
                cost.misses == bestMisses && cost.sectorLimit < bestFootprint;
            const bool improves = options.spillAware ? cost.spills < bestSpills
                : cost.misses < bestMisses || reducesFootprintAtEqualTraffic;
            if (!improves) {
                ++outcome.noImprovement;
                continue;
            }
            const bool extraMisses = options.spillAware && cost.misses > outcome.initialMisses;
            const bool extraTriangles = cost.triangles > maxTriangles;
            const bool extraTraversal = cost.boxes > maxBoxes || cost.spills > maxSpills ||
                (grouped && (cost.nodeVisits > maxNodeVisits || cost.peakStack > maxStack));
            if (extraMisses || extraTriangles || extraTraversal) {
                ++outcome.excessiveWork;
                outcome.geometryGuardFailures += extraMisses;
                outcome.triangleGuardFailures += extraTriangles;
                outcome.otherWorkGuardFailures += extraTraversal;
                continue;
            }
            bestMisses = cost.misses;
            bestSpills = cost.spills;
            bestFootprint = cost.sectorLimit;
            outcome.finalWork = cost.work();
            bestEdits = &edits;
            best = std::move(candidate);
        }
        if (!bestEdits) break;
        ++outcome.rounds;
        outcome.edits += static_cast<uint32_t>(bestEdits->size());
        if (options.treeletRegroup && stats) {
            for (const auto& edit : *bestEdits) {
                const uint32_t child = tree.nodes<4>()[edit.parent].child[edit.child];
                TreeletRegroupEdit record{outcome.rounds, edit.parent, child, {}, {}};
                std::copy_n(best.nodes<4>()[edit.parent].child, 4, record.parentChildren.begin());
                std::copy_n(best.nodes<4>()[child].child, 4, record.childChildren.begin());
                outcome.regroupEdits.push_back(record);
            }
        }
        tree = std::move(best);
    }
    if (options.treeletRegroup && outcome.edits) orderRegroupedNodes(tree);
    outcome.finalMisses = bestMisses;
    outcome.finalSpills = bestSpills;
    outcome.finalSectors = bestFootprint;
    if (stats) *stats = std::move(outcome);
    error.clear();
    return true;
}
