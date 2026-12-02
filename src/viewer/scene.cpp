#include "scene.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace bvhview {
namespace {

using geometry::vec;

bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

bool validBounds(const Box& box) {
    const Vec3 lo = vec(box.lo), hi = vec(box.hi);
    return finite(lo) && finite(hi) && lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z;
}

template <int W>
void indexBoxes(const typename NodeOf<W>::type* nodes, uint32_t ref, const Box& box, std::size_t depth,
                std::vector<std::vector<const Box*>>& levels) {
    if (depth == levels.size()) levels.emplace_back();
    levels[depth].push_back(&box);
    if (refIsLeaf(ref)) return;
    const auto& node = nodes[refNode(ref)];
    for (int slot = 0; slot < W && !refIsEmpty(node.child[slot]); ++slot) {
        indexBoxes<W>(nodes, node.child[slot], node.box[slot], depth + 1, levels);
    }
}

template <int W>
struct Recorder {
    const typename NodeOf<W>::type* nodes;
    const Box& sceneBox;
    RayTrace& result;
    RayInv inverse;
    const Box* activeBox = nullptr;
    float entry = 0.0f;
    const typename NodeOf<W>::type* parent = nullptr;
    float cutoff = 0.0f;
    std::array<bool, W> pushed{};

    void node(uint32_t index, int children, float tFar) {
        result.visits.push_back({activeBox, index, entry, tFar, children});
        ++result.nodes;
        parent = nodes + index;
        cutoff = tFar;
        pushed.fill(false);
    }

    void leaf(uint32_t ref) {
        const int count = int(refLeafCount(ref));
        result.visits.push_back({activeBox, ref, entry, 0.0f, count});
        result.triangles += count;
    }

    const Box* sourceBox(uint32_t ref, float t) {
        if (ref == 0) return &sceneBox;
        // Match the stack entry to its child slot, including repeated leaf references.
        // Equal entries are pushed in slot order by the shared traversal.
        for (int slot = 0; slot < W; ++slot) {
            if (pushed[slot] || parent->child[slot] != ref) continue;
            float childEntry;
            const Box& candidate = parent->box[slot];
            if (intersectBox(candidate, inverse, result.ray.tmin, cutoff, childEntry) && childEntry == t) {
                pushed[slot] = true;
                return &candidate;
            }
        }
        throw std::logic_error("could not match a traversal stack entry to its bounding box");
    }
};

template <int W>
struct RecordingStack : LocalStack {
    explicit RecordingStack(Recorder<W>& recorder) : recorder(recorder) {}

    Recorder<W>& recorder;
    const Box* boxes[kMaxStack];

    void push(uint32_t ref, float entry) {
        boxes[sp] = recorder.sourceBox(ref, entry);
        LocalStack::push(ref, entry);
    }

    void pop(uint32_t& ref, float& entry) {
        LocalStack::pop(ref, entry);
        recorder.activeBox = boxes[sp];
        recorder.entry = entry;
    }
};

template <int W>
Hit recordTrace(const TreeFile& tree, RayTrace& result) {
    const auto* nodes = tree.nodes<W>();
    const Box& box = tree.header().sceneBox;
    Recorder<W> recorder{nodes, box, result, makeRayInv(result.ray)};
    RecordingStack<W> stack(recorder);
    return traverseWithStack<W, false>(nodes, tree.triSection(), box, result.ray, recorder, stack);
}

template <int W>
std::vector<ChildTest> testChildren(const TreeFile& tree, const Ray& ray, const Visit& visit) {
    const auto& node = tree.nodes<W>()[refNode(visit.ref)];
    const RayInv inverse = makeRayInv(ray);
    std::vector<ChildTest> tests;
    for (int slot = 0; slot < visit.count; ++slot) {
        const Box& box = node.box[slot];
        float entry;
        tests.push_back({&box, intersectBox(box, inverse, ray.tmin, visit.cutoff, entry)});
    }
    return tests;
}

}  // namespace

Vec3 CameraPose::direction(double screenX, double screenY, double aspect) const {
    return unit(forward + right * (screenX * aspect * kViewHalfHeight) + up * (screenY * kViewHalfHeight));
}

CameraPose OrbitCamera::pose() const {
    const Vec3 outward{std::sin(azimuth) * std::cos(elevation), std::sin(elevation),
                       std::cos(azimuth) * std::cos(elevation)};
    const Vec3 forward = outward * -1.0;
    const Vec3 right = unit(cross(forward, {0, 1, 0}));
    return {pivot + outward * distance, forward, right, cross(right, forward)};
}

void OrbitCamera::frame(double aspect) {
    pivot = {0, 0, 0};
    const double halfView = kViewHalfHeight * std::min(1.0, aspect);
    distance = 1.12 * std::sqrt(1.0 + 1.0 / (halfView * halfView));
}

void OrbitCamera::rotate(int dx, int dy) {
    constexpr double turn = 6.283185307179586;
    azimuth = std::remainder(azimuth - dx * 0.007, turn);
    elevation = std::clamp(elevation + dy * 0.007, -1.54, 1.54);
}

void OrbitCamera::pan(int dx, int dy, int viewHeight) {
    const CameraPose view = pose();
    const double scale = 2.0 * distance * kViewHalfHeight / viewHeight;
    pivot = pivot + view.right * (-dx * scale) + view.up * (dy * scale);
}

void OrbitCamera::zoom(int clicks) { distance = std::clamp(distance * std::pow(0.87, clicks), 0.18, 64.0); }

Scene::Scene(const TreeFile& tree) : Scene(tree, tree.header().sceneBox) {}

Scene::Scene(const TreeFile& tree, const Box& framingBounds) : tree_(tree) {
    const Box& bounds = header().sceneBox;
    if (!validBounds(bounds) || !validBounds(framingBounds)) {
        throw std::runtime_error("tree has invalid scene bounds");
    }
    const Vec3 lo = vec(framingBounds.lo), hi = vec(framingBounds.hi);
    center_ = (lo + hi) * 0.5;
    radius_ = length(hi - lo) * 0.5;
    if (radius_ == 0.0) radius_ = 1.0;
    if (header().width == 2) indexBoxes<2>(tree_.nodes<2>(), 0, bounds, 0, levels_);
    else indexBoxes<4>(tree_.nodes<4>(), 0, bounds, 0, levels_);
}

std::vector<MeshVertex> Scene::mesh() const {
    const std::vector<Triangle> triangles = treeTriangles(tree_);
    std::vector<MeshVertex> vertices;
    vertices.reserve(triangles.size() * 3);
    for (const Triangle& tri : triangles) {
        const Vec3 a = vec(tri.v0), b = vec(tri.v1), c = vec(tri.v2);
        const Vec3 areaNormal = cross(b - a, c - a);
        const Vec3 n = dot(areaNormal, areaNormal) > 0.0 ? unit(areaNormal) : Vec3{0, 1, 0};
        for (const Vec3 world : {a, b, c}) {
            const Vec3 p = local(world);
            vertices.push_back({{float(p.x), float(p.y), float(p.z)}, {float(n.x), float(n.y), float(n.z)}});
        }
    }
    return vertices;
}

Vec3 Scene::pointOnRay(const Ray& ray, double t) const {
    return local(vec(ray.org)) + vec(ray.dir) * (t / radius_);
}

std::array<Vec3, 2> Scene::raySegment(const RayTrace& trace) const {
    const Ray& ray = trace.ray;
    const Vec3 origin = local(vec(ray.org));
    const Vec3 direction = vec(ray.dir) * (1.0 / radius_);
    const double centerT = -dot(origin, direction) / dot(direction, direction);
    const double halfLength = 1.55 / length(direction);
    const double end = trace.hit.triId != UINT32_MAX ? trace.hit.t
        : std::clamp(centerT + halfLength, double(ray.tmin), double(ray.tmax));
    const double start = std::clamp(centerT - halfLength, double(ray.tmin), end);
    return {pointOnRay(ray, start), pointOnRay(ray, end)};
}

Ray Scene::cameraRay(const CameraPose& pose, double screenX, double screenY, double aspect) const {
    const Vec3 origin = center_ + pose.eye * radius_;
    const float max = std::numeric_limits<float>::max();
    if (std::max({std::abs(origin.x), std::abs(origin.y), std::abs(origin.z)}) > max) {
        throw std::runtime_error("camera position exceeds the range of the tree's ray format");
    }
    const Vec3 d = pose.direction(screenX, screenY, aspect);
    return {{float(origin.x), float(origin.y), float(origin.z)}, 0.0f,
            {float(d.x), float(d.y), float(d.z)}, max};
}

RayTrace Scene::trace(const Ray& ray) const {
    const Vec3 dir = vec(ray.dir);
    if (!finite(vec(ray.org)) || !finite(dir) || dot(dir, dir) == 0.0 || !std::isfinite(ray.tmin) ||
        !(ray.tmin <= ray.tmax)) {
        throw std::runtime_error("ray has invalid coordinates or interval");
    }
    RayTrace result{ray, {ray.tmax, UINT32_MAX}, {}};
    result.hit = header().width == 2 ? recordTrace<2>(tree_, result) : recordTrace<4>(tree_, result);
    return result;
}

std::vector<ChildTest> Scene::childTests(const RayTrace& trace, const Visit& visit) const {
    if (refIsLeaf(visit.ref)) return {};
    return header().width == 2 ? testChildren<2>(tree_, trace.ray, visit) : testChildren<4>(tree_, trace.ray, visit);
}

}  // namespace bvhview
