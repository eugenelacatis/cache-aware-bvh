#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "bvh_io.h"
#include "traverse.h"
#include "vec3.h"

namespace bvhview {

using geometry::Vec3;

// Tangent of half the vertical field of view (45 degrees).
inline constexpr double kViewHalfHeight = 0.414213562373095;

struct CameraPose {
    Vec3 eye, forward, right, up;

    Vec3 direction(double screenX, double screenY, double aspect) const;
};

struct OrbitCamera {
    Vec3 pivot{0, 0, 0};
    double azimuth = -0.436332312999;
    double elevation = 0.244346095279;
    double distance = 3.2;

    CameraPose pose() const;
    void frame(double aspect);
    void rotate(int dx, int dy);
    void pan(int dx, int dy, int viewHeight);
    void zoom(int clicks);
};

struct MeshVertex {
    float position[3];
    float normal[3];
};

struct Visit {
    const Box* bounds;
    uint32_t ref;
    float entry;
    float cutoff;
    int count;
};

struct RayTrace {
    Ray ray;
    Hit hit;
    std::vector<Visit> visits;
    std::size_t nodes = 0;
    std::size_t triangles = 0;
};

struct ChildTest {
    const Box* bounds;
    bool passed;
};

// Holds views into an immutable, validated TreeFile that outlives this scene.
class Scene {
public:
    explicit Scene(const TreeFile& tree);
    Scene(const TreeFile& tree, const Box& framingBounds);

    const TreeHeader& header() const { return tree_.header(); }
    std::size_t maxDepth() const { return levels_.size() - 1; }
    const std::vector<const Box*>& boxes(std::size_t depth) const { return levels_[depth]; }
    std::vector<MeshVertex> mesh() const;

    Vec3 local(Vec3 world) const { return (world - center_) * (1.0 / radius_); }
    Vec3 pointOnRay(const Ray& ray, double t) const;
    std::array<Vec3, 2> raySegment(const RayTrace& trace) const;
    Ray cameraRay(const CameraPose& pose, double screenX, double screenY, double aspect) const;
    RayTrace trace(const Ray& ray) const;
    std::vector<ChildTest> childTests(const RayTrace& trace, const Visit& visit) const;

private:
    const TreeFile& tree_;
    Vec3 center_;
    double radius_;
    std::vector<std::vector<const Box*>> levels_;
};

}  // namespace bvhview
