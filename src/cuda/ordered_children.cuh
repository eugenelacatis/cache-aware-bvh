#pragma once

#include <limits>

#include "../bvh/traverse.h"

#ifdef __CUDACC__
#define CABVH_CHILD_ORDER_INLINE HD __forceinline__
#else
#define CABVH_CHILD_ORDER_INLINE inline
#endif

struct RegisterChildOrder4 {
    template <class Node, class Probe, class Stack>
    CABVH_CHILD_ORDER_INLINE void operator()(const Node& node, uint32_t index, const RayInv& inverseRay,
                                             float near, float far, Probe& probe, Stack& stack) const {
        // Validated nodes place empty slots after all live children.
        const uint32_t ref0 = node.child[0];
        const uint32_t ref1 = node.child[1];
        const uint32_t ref2 = node.child[2];
        const uint32_t ref3 = node.child[3];
        ChildHit a = hitChild<0>(node, ref0, inverseRay, near, far);
        ChildHit b = hitChild<1>(node, ref1, inverseRay, near, far);
        ChildHit c = hitChild<2>(node, ref2, inverseRay, near, far);
        ChildHit d = hitChild<3>(node, ref3, inverseRay, near, far);
        probe.node(index, !refIsEmpty(ref0) + !refIsEmpty(ref1) + !refIsEmpty(ref2) + !refIsEmpty(ref3));

        // Adjacent exchanges keep earlier slots first on equal distance.
        // Push farthest first so the stack pops nearest first, as before.
        order(a, b);
        order(c, d);
        order(b, c);
        order(a, b);
        order(c, d);
        order(b, c);

        if (!refIsEmpty(a.ref)) stack.push(a.ref, a.distance);
        if (!refIsEmpty(b.ref)) stack.push(b.ref, b.distance);
        if (!refIsEmpty(c.ref)) stack.push(c.ref, c.distance);
        if (!refIsEmpty(d.ref)) stack.push(d.ref, d.distance);
    }

private:
    struct ChildHit {
        uint32_t ref = kEmptyRef;
        float distance = -std::numeric_limits<float>::infinity();
    };

    template <int Child, class Node>
    static CABVH_CHILD_ORDER_INLINE ChildHit hitChild(const Node& node, uint32_t ref, const RayInv& inverseRay,
                                                     float near, float far) {
        float distance;
        if (!refIsEmpty(ref) && intersectBox(childBox(node, Child), inverseRay, near, far, distance)) {
            return {ref, distance};
        }
        return {};
    }

    static CABVH_CHILD_ORDER_INLINE void order(ChildHit& left, ChildHit& right) {
        const bool exchange = left.distance < right.distance;
        const ChildHit originalLeft = left;
        left.ref = exchange ? right.ref : originalLeft.ref;
        left.distance = exchange ? right.distance : originalLeft.distance;
        right.ref = exchange ? originalLeft.ref : right.ref;
        right.distance = exchange ? originalLeft.distance : right.distance;
    }
};

#undef CABVH_CHILD_ORDER_INLINE
