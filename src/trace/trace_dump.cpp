#include "trace_dump.h"

namespace {

// Records fetches as trace events and counts work for RayStats.
struct TraceProbe {
    const TreeHeader& h;
    std::vector<TraceEvent>& out;
    uint32_t ray = 0;
    CountProbe count;

    void node(uint32_t index, int children) {
        const auto span = nodeSectorSpan(h, index);
        out.push_back({ray, uint32_t(span.first), uint16_t(span.count),
                       uint8_t(AccessKind::Node), 0});
        count.node(index, children);
    }
    void leaf(uint32_t ref) {
        const auto span = leafSectorSpan(h, ref);
        out.push_back({ray, uint32_t(span.first), uint16_t(span.count), uint8_t(AccessKind::TriBlock), 0});
        count.leaf(ref);
    }
};

template <int W>
void dumpAll(const TreeFile& tree, const std::vector<Ray>& rays, TraceMode mode, std::vector<RayStats>* stats,
             std::vector<TraceEvent>& out) {
    const TreeHeader& h = tree.header();
    TraceProbe probe{h, out, 0, {}};
    for (uint32_t i = 0; i < rays.size(); ++i) {
        probe.ray = i;
        probe.count = CountProbe{};
        if (mode == TraceMode::AllHit)
            traceAll<W>(tree.nodes<W>(), tree.triSection(), h.sceneBox, rays[i], probe);
        else
            traceClosest<W>(tree.nodes<W>(), tree.triSection(), h.sceneBox, rays[i], probe);
        if (stats) stats->push_back(probe.count.stats);
    }
}

}  // namespace

std::vector<TraceEvent> dumpTrace(const TreeFile& tree, const std::vector<Ray>& rays, TraceMode mode,
                                  std::vector<RayStats>* stats) {
    std::vector<TraceEvent> events;
    if (stats) stats->clear();
    if (tree.header().width == 2)
        dumpAll<2>(tree, rays, mode, stats, events);
    else
        dumpAll<4>(tree, rays, mode, stats, events);
    return events;
}
