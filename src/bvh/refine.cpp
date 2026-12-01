#include "refine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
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
    std::vector<uint32_t> queue{0};
    queue.reserve(header.nodeCount);
    for (std::size_t i = 0; i < queue.size(); ++i) {
        const uint32_t node = queue[i];
        layout.nodeOrder[node] = static_cast<uint32_t>(i);
        for (uint32_t ref : original[node].child) {
            if (!refIsLeaf(ref)) queue.push_back(ref);
        }
    }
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
                 const std::vector<Hit>* expected) {
    ReplayStack stack(probe);
    // Replay twice so the reported costs use a warm cache, as the GPU run does.
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i < rays.size(); ++i) {
            const Hit hit = traverseWithStack<4, false>(nodes, tree.triSection(), tree.header().sceneBox, rays[i],
                                                        probe, stack);
            if (pass == 1 && expected) {
                const Hit reference = (*expected)[i];
                // Coincident triangles can have different IDs, as in bvhtrace --verify.
                if ((hit.triId == UINT32_MAX) != (reference.triId == UINT32_MAX) ||
                    std::fabs(hit.t - reference.t) > 1e-4f * std::max(1.0f, std::fabs(reference.t))) return false;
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
            const std::vector<Hit>* expected = nullptr) {
    if (grouped && !probe.grouped) return false;
    if (!compact) return replayNodes(tree, tree.nodes<4>(), rays, probe, expected);
    std::vector<CompactNode4> encoded(tree.header().nodeCount);
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        if (!encodeNode(tree.nodes<4>()[i], encoded[i])) return false;
    }
    return replayNodes(tree, encoded.data(), rays, probe, expected);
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

enum class Action { Inline, Promote, Demote, Split, Merge, CollapseSubtree };

struct Edit {
    Action action;
    uint32_t parent;
    std::size_t child;
    std::size_t other;
    double score;
};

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
    const bool compact = options.compactReplay || options.groupedReplay;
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
    {
        ReplayProbe original(tree, capacitySectors, false, compact, options.groupedReplay);
        if (!replay(tree, selection, original, compact, options.groupedReplay, expected)) {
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
    }

    RefineStats outcome;
    outcome.initialMisses = bestMisses;
    outcome.bestMissesBeforeWorkGuard = bestMisses;
    outcome.initialSectors = bestFootprint;
    outcome.initialSpills = maxSpills;
    outcome.bestSpillsBeforeWorkGuard = maxSpills;
    uint64_t bestSpills = maxSpills;
    for (int round = 0; round < 4; ++round) {
        ReplayProbe observed(tree, capacitySectors, true, compact, options.groupedReplay, options.spillAware);
        if (!replay(tree, training, observed, compact, options.groupedReplay)) {
            error = "replay could not encode the selected tree";
            return false;
        }
        TreeFile best;
        uint32_t bestEditCount = 0;
        uint64_t rankedSpills = 0;
        const auto batches = options.subtreeMergeLimit
            ? subtreeBatches(tree, observed, leafCap, options.subtreeMergeLimit, rankedSpills)
            : candidates(tree, shortlist(tree, observed, leafCap, options), options.batchEdits);
        if (options.spillAware && round == 0) {
            outcome.trainingSpills = observed.spills;
            outcome.rankedSpills = rankedSpills;
        }
        for (const auto& edits : batches) {
            ++outcome.candidates;
            TreeFile candidate = editedTree(tree, edits);
            std::string candidateError;
            if (!validateTree(candidate, candidateError)) {
                ++outcome.invalid;
                continue;
            }
            ReplayProbe cost(candidate, capacitySectors, false, compact, options.groupedReplay);
            if (!replay(candidate, selection, cost, compact, options.groupedReplay, expected)) {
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
                (options.groupedReplay && (cost.nodeVisits > maxNodeVisits || cost.peakStack > maxStack));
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
            bestEditCount = static_cast<uint32_t>(edits.size());
            best = std::move(candidate);
        }
        if (best.bytes.empty()) break;
        tree = std::move(best);
        ++outcome.rounds;
        outcome.edits += bestEditCount;
    }
    outcome.finalMisses = bestMisses;
    outcome.finalSpills = bestSpills;
    outcome.finalSectors = bestFootprint;
    if (stats) *stats = outcome;
    error.clear();
    return true;
}
