#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "traverse.h"

enum class HitComparison { Match, Tie, NearTie, Mismatch };

// Re-intersect both reported IDs independently of the float traversal cutoff.
inline bool referenceDistance(const Triangle& triangle, const Ray& ray, double& t) {
    double e1[3], e2[3], s[3];
    const auto hit = triangleIntersection(triangle, ray, e1, e2, s);
    if (std::fabs(hit.det) < 1e-12) return false;
    const double u = hit.u / hit.det, v = hit.v / hit.det;
    t = hit.t / hit.det;
    return u >= 0 && v >= 0 && u + v <= 1 && t > ray.tmin && t < ray.tmax;
}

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
    auto distance = [&](const Hit& hit, double& t) {
        const auto it = std::find_if(triangles->begin(), triangles->end(),
                                     [&](const Triangle& tri) { return tri.id == hit.triId; });
        return it != triangles->end() && referenceDistance(*it, ray, t) &&
               std::fabs(t - hit.t) <= 1e-4 * std::fmax(1.0, std::fabs(t));
    };
    double a, b;
    if (!distance(cpu, a) || !distance(gpu, b)) return HitComparison::Mismatch;
    if (float(a) == float(b)) return HitComparison::Tie;
    // Report almost coincident surfaces separately. They are not exact matches.
    if (std::nextafter(float(a), float(b)) == float(b)) return HitComparison::NearTie;
    return HitComparison::Mismatch;
}
