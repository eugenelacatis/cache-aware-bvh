#include "raygen.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <unordered_map>

#include "traverse.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;

void normalize3(float v[3]) {
    const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len > 0.0f) {
        v[0] /= len;
        v[1] /= len;
        v[2] /= len;
    }
}

void cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

float dot3(const float a[3], const float b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

void makeBasis(const float n[3], float t[3], float b[3]) {
    if (std::fabs(n[0]) < 0.9f) {
        t[0] = 0.0f;
        t[1] = n[2];
        t[2] = -n[1];
    } else {
        t[0] = -n[2];
        t[1] = 0.0f;
        t[2] = n[0];
    }
    normalize3(t);
    cross3(n, t, b);
}

void boxCenterRadius(const Box& box, float center[3], float half[3], float& radius) {
    float r2 = 0.0f;
    for (int a = 0; a < 3; ++a) {
        center[a] = 0.5f * (box.lo[a] + box.hi[a]);
        half[a] = 0.5f * (box.hi[a] - box.lo[a]);
        r2 += half[a] * half[a];
    }
    radius = std::max(1e-4f, std::sqrt(r2));
}

template <int W>
Hit traceTreeClosest(const TreeFile& tree, const Ray& r) {
    return traceClosest<W>(tree.nodes<W>(), tree.triSection(), tree.header().sceneBox, r);
}

}  // namespace

std::vector<Ray> isotropicLines(const Box& box, uint32_t count, uint64_t seed) {
    float center[3];
    float radius2 = 0.0f;
    for (int a = 0; a < 3; ++a) {
        center[a] = 0.5f * (box.lo[a] + box.hi[a]);
        float half = 0.5f * (box.hi[a] - box.lo[a]);
        radius2 += half * half;
    }
    const float radius = std::sqrt(radius2);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<Ray> rays(count);
    for (Ray& r : rays) {
        // Direction uniform on the unit sphere.
        float z = 1.0f - 2.0f * uni(rng);
        float phi = 2.0f * kPi * uni(rng);
        float s = std::sqrt(std::fmax(0.0f, 1.0f - z * z));
        float d[3] = {s * std::cos(phi), s * std::sin(phi), z};

        // Orthonormal basis (u, v) perpendicular to d.
        float u[3];
        makeBasis(d, u, r.dir);
        float v[3];
        cross3(d, u, v);

        // Offset uniform on the disk of radius R perpendicular to d. Lines with
        // uniform direction and uniform offset are uniform in the line measure.
        float rho = radius * std::sqrt(uni(rng));
        float theta = 2.0f * kPi * uni(rng);
        float a = rho * std::cos(theta);
        float b = rho * std::sin(theta);

        // Start where the line enters the sphere.
        float back = std::sqrt(std::fmax(0.0f, radius2 - rho * rho));
        for (int k = 0; k < 3; ++k) {
            r.org[k] = center[k] + a * u[k] + b * v[k] - back * d[k];
            r.dir[k] = d[k];
        }
        r.tmin = 0.0f;
        r.tmax = 2.0f * radius;
    }
    return rays;
}

std::vector<Ray> cameraRays(const Box& box, uint32_t count, uint64_t seed, float fovDeg, bool interior) {
    if (count == 0) return {};

    float center[3], half[3], radius = 1.0f;
    boxCenterRadius(box, center, half, radius);

    float eye[3], target[3];
    if (interior) {
        const int major = half[0] >= half[2] ? 0 : 2;
        for (int a = 0; a < 3; ++a) {
            eye[a] = center[a];
            target[a] = center[a];
        }
        eye[major] = center[major] - 0.35f * half[major];
        eye[1] = center[1] - 0.15f * half[1];
        target[major] = center[major] + 0.45f * half[major];
    } else {
        eye[0] = center[0] - 0.35f * radius;
        eye[1] = center[1] + 0.25f * radius;
        eye[2] = center[2] + 1.35f * radius;
        for (int a = 0; a < 3; ++a) target[a] = center[a];
    }

    float forward[3] = {target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]};
    if (dot3(forward, forward) < 1e-12f) {
        forward[0] = 0.0f;
        forward[1] = 0.0f;
        forward[2] = -1.0f;
    }
    normalize3(forward);

    float worldUp[3] = {0.0f, 1.0f, 0.0f};
    if (std::fabs(dot3(forward, worldUp)) > 0.95f) {
        worldUp[0] = 0.0f;
        worldUp[1] = 0.0f;
        worldUp[2] = 1.0f;
    }
    float right[3], up[3];
    cross3(forward, worldUp, right);
    normalize3(right);
    cross3(right, forward, up);
    normalize3(up);

    const uint32_t width = std::max(1u, static_cast<uint32_t>(std::lround(std::sqrt(double(count) * (16.0 / 9.0)))));
    const uint32_t height = (count + width - 1) / width;
    const float aspect = float(width) / float(height);
    const float halfH = std::tan(0.5f * fovDeg * (kPi / 180.0f));
    const float halfW = aspect * halfH;
    const float tmax = 4.0f * radius;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<Ray> rays;
    rays.reserve(count);

    // Emit in 8x4 tiles so each 32-thread GPU warp traces a coherent 2D screen tile.
    for (uint32_t ty = 0; ty < height && rays.size() < count; ty += 4) {
        for (uint32_t tx = 0; tx < width && rays.size() < count; tx += 8) {
            for (uint32_t dy = 0; dy < 4 && rays.size() < count; ++dy) {
                const uint32_t py = ty + dy;
                if (py >= height) continue;
                for (uint32_t dx = 0; dx < 8 && rays.size() < count; ++dx) {
                    const uint32_t px = tx + dx;
                    if (px >= width) continue;
                    const float ndcX = (2.0f * ((float(px) + uni(rng)) / float(width)) - 1.0f) * halfW;
                    const float ndcY = (1.0f - 2.0f * ((float(py) + uni(rng)) / float(height))) * halfH;

                    Ray r{};
                    for (int a = 0; a < 3; ++a) {
                        r.org[a] = eye[a];
                        r.dir[a] = forward[a] + ndcX * right[a] + ndcY * up[a];
                    }
                    normalize3(r.dir);
                    r.tmin = 0.0f;
                    r.tmax = tmax;
                    rays.push_back(r);
                }
            }
        }
    }
    return rays;
}

std::vector<Ray> bounceRays(const TreeFile& tree, uint32_t count, uint64_t seed, bool shuffle) {
    if (count == 0) return {};

    const TreeHeader& h = tree.header();
    float center[3], half[3], radius = 1.0f;
    boxCenterRadius(h.sceneBox, center, half, radius);
    const float eps = 1e-4f * std::max(1.0f, radius);

    const std::vector<Triangle> flatTris = treeTriangles(tree);
    std::unordered_map<uint32_t, Triangle> triMap;
    triMap.reserve(flatTris.size());
    for (const Triangle& t : flatTris) triMap[t.id] = t;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<Ray> out;
    out.reserve(count);

    const uint32_t batchSize = std::min(std::max(count / 2, 1024u), 16384u);
    uint64_t batchSeed = seed ^ 0x9e3779b97f4a7c15ULL;
    int attempts = 0;

    while (out.size() < count && attempts < 24) {
        ++attempts;
        // Alternate exterior isotropic lines and interior random origins so both
        // closed outer meshes and indoor rooms yield well-distributed surface hits.
        std::vector<Ray> primary;
        if (attempts % 2 == 1) {
            primary = isotropicLines(h.sceneBox, batchSize, batchSeed++);
        } else {
            primary.resize(batchSize);
            for (Ray& pr : primary) {
                for (int a = 0; a < 3; ++a) {
                    pr.org[a] = h.sceneBox.lo[a] + uni(rng) * (h.sceneBox.hi[a] - h.sceneBox.lo[a]);
                }
                const float z = 1.0f - 2.0f * uni(rng);
                const float phi = 2.0f * kPi * uni(rng);
                const float s = std::sqrt(std::fmax(0.0f, 1.0f - z * z));
                pr.dir[0] = s * std::cos(phi);
                pr.dir[1] = s * std::sin(phi);
                pr.dir[2] = z;
                pr.tmin = 0.0f;
                pr.tmax = 2.5f * radius;
            }
        }

        for (const Ray& pr : primary) {
            if (out.size() >= count) break;
            const Hit hit = h.width == 2 ? traceTreeClosest<2>(tree, pr) : traceTreeClosest<4>(tree, pr);
            if (hit.triId == UINT32_MAX) continue;
            const auto it = triMap.find(hit.triId);
            if (it == triMap.end()) continue;
            const Triangle& tri = it->second;

            float e1[3], e2[3], n[3];
            for (int a = 0; a < 3; ++a) {
                e1[a] = tri.v1[a] - tri.v0[a];
                e2[a] = tri.v2[a] - tri.v0[a];
            }
            cross3(e1, e2, n);
            if (dot3(n, n) < 1e-20f) {
                for (int a = 0; a < 3; ++a) n[a] = -pr.dir[a];
            }
            normalize3(n);
            if (dot3(n, pr.dir) > 0.0f) {
                for (int a = 0; a < 3; ++a) n[a] = -n[a];
            }

            float tAxis[3], bAxis[3];
            makeBasis(n, tAxis, bAxis);

            // Cosine-weighted hemisphere sample around n.
            const float u1 = uni(rng);
            const float u2 = uni(rng);
            const float rDisk = std::sqrt(u1);
            const float phi = 2.0f * kPi * u2;
            const float lx = rDisk * std::cos(phi);
            const float ly = rDisk * std::sin(phi);
            const float lz = std::sqrt(std::fmax(0.0f, 1.0f - u1));

            Ray br{};
            for (int a = 0; a < 3; ++a) {
                const float hitPos = pr.org[a] + hit.t * pr.dir[a];
                br.org[a] = hitPos + n[a] * eps;
                br.dir[a] = lx * tAxis[a] + ly * bAxis[a] + lz * n[a];
            }
            normalize3(br.dir);
            br.tmin = eps;
            br.tmax = 2.5f * radius;
            out.push_back(br);
        }
    }

    // Fallback if a pathological scene has microscopic triangles missed by all feeder batches:
    // spawn surface points directly from triangle barycentrics.
    while (out.size() < count && !flatTris.empty()) {
        const Triangle& tri = flatTris[rng() % flatTris.size()];
        float u = uni(rng), v = uni(rng);
        if (u + v > 1.0f) {
            u = 1.0f - u;
            v = 1.0f - v;
        }
        float e1[3], e2[3], n[3];
        for (int a = 0; a < 3; ++a) {
            e1[a] = tri.v1[a] - tri.v0[a];
            e2[a] = tri.v2[a] - tri.v0[a];
        }
        cross3(e1, e2, n);
        if (dot3(n, n) < 1e-20f) {
            n[0] = 0.0f;
            n[1] = 1.0f;
            n[2] = 0.0f;
        }
        normalize3(n);
        if (uni(rng) < 0.5f) {
            for (int a = 0; a < 3; ++a) n[a] = -n[a];
        }
        float tAxis[3], bAxis[3];
        makeBasis(n, tAxis, bAxis);
        const float u1 = uni(rng), u2 = uni(rng);
        const float rDisk = std::sqrt(u1), phi = 2.0f * kPi * u2;
        const float lx = rDisk * std::cos(phi), ly = rDisk * std::sin(phi);
        const float lz = std::sqrt(std::fmax(0.0f, 1.0f - u1));

        Ray br{};
        for (int a = 0; a < 3; ++a) {
            const float p = (1.0f - u - v) * tri.v0[a] + u * tri.v1[a] + v * tri.v2[a];
            br.org[a] = p + n[a] * eps;
            br.dir[a] = lx * tAxis[a] + ly * bAxis[a] + lz * n[a];
        }
        normalize3(br.dir);
        br.tmin = eps;
        br.tmax = 2.5f * radius;
        out.push_back(br);
    }

    if (shuffle) {
        std::shuffle(out.begin(), out.end(), rng);
    }
    return out;
}
