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
        pushChildren<false>(node, index, inverseRay, near, far, probe, stack);
    }

private:
    friend struct DirectChildOrder4;
    static constexpr float kInfinity = std::numeric_limits<float>::infinity();

    struct ChildHit {
        uint32_t ref;
        float distance;
    };

    template <bool Direct, class Node, class Probe, class Stack>
    static CABVH_CHILD_ORDER_INLINE ChildHit pushChildren(const Node& node, uint32_t index, const RayInv& inverseRay,
                                                        float near, float far, Probe& probe, Stack& stack) {
        // Validated nodes place empty slots after all live children.
        const uint32_t ref0 = node.child[0];
        const uint32_t ref1 = node.child[1];
        const uint32_t ref2 = node.child[2];
        const uint32_t ref3 = node.child[3];
        ChildHit a = hitChild<0, Direct>(node, ref0, inverseRay, near, far);
        ChildHit b = hitChild<1, Direct>(node, ref1, inverseRay, near, far);
        ChildHit c = hitChild<2, Direct>(node, ref2, inverseRay, near, far);
        ChildHit d = hitChild<3, Direct>(node, ref3, inverseRay, near, far);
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
        if constexpr (!Direct) {
            if (!refIsEmpty(d.ref)) stack.push(d.ref, d.distance);
        }
        return d;
    }

    template <int Child, bool Direct, class Node>
    static CABVH_CHILD_ORDER_INLINE ChildHit hitChild(const Node& node, uint32_t ref, const RayInv& inverseRay,
                                                     float near, float far) {
        float distance;
        if (!refIsEmpty(ref) && intersectBox(childBox(node, Child), inverseRay, near, far, distance)) {
            return {ref, distance};
        }
        // In direct mode place misses before finite hits so the last slot
        // can be visited immediately as the nearest child.
        return {kEmptyRef, Direct ? kInfinity : -kInfinity};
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

struct DirectChildOrder4 {
    template <class Node, class Probe, class Stack>
    CABVH_CHILD_ORDER_INLINE void operator()(const Node& node, uint32_t index, const RayInv& inverseRay,
                                             float near, float far, Probe& probe, Stack& stack,
                                             uint32_t& pendingRef, float& pendingDistance) const {
        const auto nearest = RegisterChildOrder4::pushChildren<true>(node, index, inverseRay, near, far, probe, stack);
        pendingRef = nearest.ref;
        pendingDistance = nearest.distance;
    }
};

#undef CABVH_CHILD_ORDER_INLINE
