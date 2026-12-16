#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "traverse.h"

enum class HitComparison { Match, Tie, Mismatch };

// Only search the original triangles when IDs disagree. A near miss inside the
// GPU distance tolerance is not a tie unless the CPU reproduces the exact t.
inline HitComparison compareHit(const Hit& cpu, const Hit& gpu, const Ray& ray,
                                const std::vector<Triangle>* triangles = nullptr) {
    if (cpu.triId == UINT32_MAX || gpu.triId == UINT32_MAX) {
        return cpu.triId == gpu.triId ? HitComparison::Match : HitComparison::Mismatch;
    }
    if (!std::isfinite(cpu.t) || !std::isfinite(gpu.t) ||
        std::fabs(gpu.t - cpu.t) > 1e-4f * std::fmax(1.0f, std::fabs(cpu.t))) {
        return HitComparison::Mismatch;
    }
    if (!triangles || cpu.triId == gpu.triId) return HitComparison::Match;
    const auto it = std::find_if(triangles->begin(), triangles->end(),
                                 [&](const Triangle& t) { return t.id == gpu.triId; });
    float t;
    if (it != triangles->end() && intersectTriangle(*it, ray, ray.tmin, ray.tmax, t) && t == cpu.t)
        return HitComparison::Tie;
    return HitComparison::Mismatch;
}
