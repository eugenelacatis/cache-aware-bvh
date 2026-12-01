#pragma once

#include <cmath>
#include <limits>

#include "bvh_format.h"

// GPU representation of a full-precision Node4. References and the serialized
// BVH stay intact. Each axis has its own grid shared by the four children.
struct CompactNode4 {
    float origin[3];
    float step[3];
    uint32_t child[4];
    uint8_t lo[4][3];
    uint8_t hi[4][3];
};

static_assert(sizeof(CompactNode4) == 2 * kSectorBytes, "CompactNode4 must occupy two sectors");

HD inline float decodeBound(float origin, float step, int index) {
    return fmaf(static_cast<float>(index), step, origin);
}

HD inline Box childBox(const CompactNode4& node, int child) {
    Box box;
    for (int axis = 0; axis < 3; ++axis) {
        box.lo[axis] = decodeBound(node.origin[axis], node.step[axis], node.lo[child][axis]);
        box.hi[axis] = decodeBound(node.origin[axis], node.step[axis], node.hi[child][axis]);
    }
    return box;
}

inline bool encodeNode(const Node4& source, CompactNode4& encoded) {
    for (int child = 0; child < 4; ++child) encoded.child[child] = source.child[child];
    if (refIsEmpty(source.child[0])) return false;

    for (int axis = 0; axis < 3; ++axis) {
        float origin = source.box[0].lo[axis];
        float end = source.box[0].hi[axis];
        for (int child = 1; child < 4 && !refIsEmpty(source.child[child]); ++child) {
            origin = std::fmin(origin, source.box[child].lo[axis]);
            end = std::fmax(end, source.box[child].hi[axis]);
        }
        if (!std::isfinite(origin) || !std::isfinite(end)) return false;
        const double extent = double(end) - double(origin);
        float step = static_cast<float>(extent / 255.0);
        if (decodeBound(origin, step, 255) < end) {
            step = std::nextafter(step, std::numeric_limits<float>::infinity());
        }
        if (!std::isfinite(decodeBound(origin, step, 255)) || decodeBound(origin, step, 255) < end) return false;
        encoded.origin[axis] = origin;
        encoded.step[axis] = step;

        for (int child = 0; child < 4 && !refIsEmpty(source.child[child]); ++child) {
            const float lo = source.box[child].lo[axis];
            const float hi = source.box[child].hi[axis];
            int lower = 0;
            int upper = 0;
            if (step > 0.0f) {
                lower = static_cast<int>(std::fmin(255.0, std::floor((double(lo) - origin) / step)));
                upper = static_cast<int>(std::fmin(255.0, std::ceil((double(hi) - origin) / step)));
                while (lower > 0 && decodeBound(origin, step, lower) > lo) --lower;
                while (upper < 255 && decodeBound(origin, step, upper) < hi) ++upper;
            }
            encoded.lo[child][axis] = static_cast<uint8_t>(lower);
            encoded.hi[child][axis] = static_cast<uint8_t>(upper);
        }
    }
    return true;
}
