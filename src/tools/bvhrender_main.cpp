#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "compact_node.h"
#include "packed_triangles.h"
#include "sector_cache.h"
#include "trace_dump.h"
#include "vec3.h"

namespace {

using geometry::Vec3;
using geometry::vec;

enum class Mode { Shaded, Nodes, Sectors, CacheMisses };
enum class Layout { Stock, Compact, Sibling, Prepared };

struct Options {
    uint32_t width = 960;
    uint32_t height = 600;
    Mode mode = Mode::Shaded;
    Layout layout = Layout::Stock;
    std::optional<std::string> statsPath, rayPath, idPath;
    bool interior = false;
    double azimuth = -25.0;
    double elevation = 14.0;
    std::optional<std::array<double, 3>> eye, target;
    uint32_t scaleMax = 0;
    std::optional<uint32_t> cacheKiB;
};

void usage(FILE* stream, const char* prog) {
    std::fprintf(stream,
                 "Usage: %s <tree.bvh> <out.ppm> [options]\n"
                 "  --mode shaded|nodes|sectors|cache-misses  Image to render (default: shaded)\n"
                 "  --layout stock|compact|sibling|prepared   BVH4 representation (default: stock)\n"
                 "  --shade-ids PATH                         Shade bvhtrace camera IDs instead of tracing\n"
                 "  --export-rays PATH                       Save the exact pixel-center rays for GPU checks\n"
                 "  --stats PATH                             Save ray hits and BVH bytes as JSON\n"
                 "  --width N --height N                     Image dimensions (default: 960 by 600)\n"
                 "  --orbit AZIMUTH ELEVATION                Exterior camera angles in degrees\n"
                 "  --interior                               Look along the room from inside the scene\n"
                 "  --eye FX FY FZ --target FX FY FZ         Place the camera; each value is a fraction of\n"
                 "                                           the scene bounds (0 = minimum, 1 = maximum)\n"
                 "  --scale-max N                            Count at the brightest heatmap color\n"
                 "  --cache-kib N                            LRU capacity for cache-misses (default: 256)\n",
                 prog);
}

uint32_t parseInteger(std::string_view value, std::string_view flag, uint32_t min, uint32_t max) {
    uint32_t result = 0;
    const char* end = value.data() + value.size();
    const auto [last, error] = std::from_chars(value.data(), end, result);
    if (error != std::errc{} || last != end || result < min || result > max) {
        throw std::invalid_argument(std::string(flag) + " expects an integer from " + std::to_string(min) +
                                    " to " + std::to_string(max));
    }
    return result;
}

double parseAngle(const char* value) {
    char* end = nullptr;
    const double angle = std::strtod(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(angle)) {
        throw std::invalid_argument("--orbit expects two finite angles in degrees");
    }
    return angle;
}

std::array<double, 3> parsePoint(std::string_view flag, const std::array<const char*, 3>& values) {
    std::array<double, 3> point{};
    for (int a = 0; a < 3; ++a) {
        char* end = nullptr;
        point[a] = std::strtod(values[a], &end);
        if (end == values[a] || *end != '\0' || !std::isfinite(point[a])) {
            throw std::invalid_argument(std::string(flag) + " expects three finite numbers");
        }
    }
    return point;
}

uint32_t defaultScale(Mode mode) {
    switch (mode) {
        case Mode::Nodes: return 64;
        case Mode::Sectors: return 256;
        case Mode::CacheMisses: return 128;
        case Mode::Shaded: return 0;
    }
    return 0;
}

Options parseOptions(int argc, char** argv) {
    Options options;
    bool hasOrbit = false;
    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next = [&]() {
            if (++i == argc) throw std::invalid_argument("missing value for " + std::string(arg));
            return argv[i];
        };
        if (arg == "--mode") {
            const std::string_view mode = next();
            if (mode == "shaded") options.mode = Mode::Shaded;
            else if (mode == "nodes") options.mode = Mode::Nodes;
            else if (mode == "sectors") options.mode = Mode::Sectors;
            else if (mode == "cache-misses") options.mode = Mode::CacheMisses;
            else throw std::invalid_argument("unknown render mode: " + std::string(mode));
        } else if (arg == "--layout") {
            const std::string_view layout = next();
            if (layout == "stock") options.layout = Layout::Stock;
            else if (layout == "compact") options.layout = Layout::Compact;
            else if (layout == "sibling") options.layout = Layout::Sibling;
            else if (layout == "prepared") options.layout = Layout::Prepared;
            else throw std::invalid_argument("unknown layout: " + std::string(layout));
        } else if (arg == "--shade-ids") {
            options.idPath = next();
        } else if (arg == "--export-rays") {
            options.rayPath = next();
        } else if (arg == "--stats") {
            options.statsPath = next();
        } else if (arg == "--width") {
            options.width = parseInteger(next(), arg, 1, 8192);
        } else if (arg == "--height") {
            options.height = parseInteger(next(), arg, 1, 8192);
        } else if (arg == "--orbit") {
            options.azimuth = std::remainder(parseAngle(next()), 360.0);
            options.elevation = parseAngle(next());
            if (std::abs(options.elevation) > 89.0) {
                throw std::invalid_argument("--orbit elevation must be between -89 and 89 degrees");
            }
            hasOrbit = true;
        } else if (arg == "--interior") {
            options.interior = true;
        } else if (arg == "--eye" || arg == "--target") {
            const std::array<const char*, 3> values{next(), next(), next()};
            (arg == "--eye" ? options.eye : options.target) = parsePoint(arg, values);
        } else if (arg == "--scale-max") {
            options.scaleMax = parseInteger(next(), arg, 1, UINT32_MAX);
        } else if (arg == "--cache-kib") {
            options.cacheKiB = parseInteger(next(), arg, 0, UINT32_MAX / (1024 / kSectorBytes));
        } else {
            throw std::invalid_argument("unknown option: " + std::string(arg));
        }
    }
    if (options.idPath && (options.mode != Mode::Shaded || options.layout != Layout::Stock ||
                           options.rayPath || options.statsPath))
        throw std::invalid_argument("--shade-ids requires shaded mode without layout, ray or stats options");
    if (options.interior && hasOrbit) throw std::invalid_argument("choose either --interior or --orbit");
    if (options.eye.has_value() != options.target.has_value()) {
        throw std::invalid_argument("--eye and --target must be given together");
    }
    if (options.eye && (options.interior || hasOrbit)) {
        throw std::invalid_argument("choose one of --eye/--target, --interior or --orbit");
    }
    if (options.eye && *options.eye == *options.target) {
        throw std::invalid_argument("--eye and --target must differ");
    }
    if (options.mode == Mode::Shaded && options.scaleMax) {
        throw std::invalid_argument("--scale-max requires a heatmap mode");
    }
    if (options.cacheKiB && options.mode != Mode::CacheMisses) {
        throw std::invalid_argument("--cache-kib requires --mode cache-misses");
    }
    if (options.layout != Layout::Stock && options.mode == Mode::CacheMisses) {
        throw std::invalid_argument("--layout compact|sibling|prepared supports --mode shaded, nodes or sectors");
    }
    if (options.scaleMax == 0) options.scaleMax = defaultScale(options.mode);
    return options;
}

struct Camera {
    Vec3 eye, forward, right, up;
    double halfWidth, halfHeight;

    Ray pixelRay(uint32_t x, uint32_t y, const Options& options) const {
        const double u = (x + 0.5) / options.width;
        const double v = (y + 0.5) / options.height;
        const Vec3 d = unit(forward + right * ((2.0 * u - 1.0) * halfWidth) +
                           up * ((1.0 - 2.0 * v) * halfHeight));
        return {{float(eye.x), float(eye.y), float(eye.z)}, 0.0f,
                {float(d.x), float(d.y), float(d.z)}, std::numeric_limits<float>::max()};
    }
};

Camera makeCamera(const Box& box, const Options& options) {
    for (int a = 0; a < 3; ++a) {
        if (!std::isfinite(box.lo[a]) || !std::isfinite(box.hi[a]) || box.lo[a] > box.hi[a]) {
            throw std::runtime_error("tree has invalid scene bounds");
        }
    }
    constexpr double pi = 3.14159265358979323846;
    const Vec3 center = (vec(box.lo) + vec(box.hi)) * 0.5;
    const Vec3 half = (vec(box.hi) - vec(box.lo)) * 0.5;
    Camera camera{};
    const bool placed = options.interior || options.eye;
    camera.halfHeight = std::tan((placed ? 30.0 : 22.5) * pi / 180.0);
    camera.halfWidth = camera.halfHeight * double(options.width) / options.height;

    if (options.eye) {
        const Vec3 lo = vec(box.lo);
        const Vec3 size = vec(box.hi) - lo;
        auto scenePoint = [&](const std::array<double, 3>& f) {
            return Vec3{lo.x + size.x * f[0], lo.y + size.y * f[1], lo.z + size.z * f[2]};
        };
        camera.eye = scenePoint(*options.eye);
        const Vec3 look = scenePoint(*options.target) - camera.eye;
        if (!(dot(look, look) > 0.0)) throw std::runtime_error("--eye and --target map to the same scene point");
        camera.forward = unit(look);
    } else if (options.interior) {
        const Vec3 along = half.x >= half.z ? Vec3{half.x, 0, 0} : Vec3{0, 0, half.z};
        const Vec3 rise{0, half.y * 0.15, 0};
        camera.eye = center - along * 0.35 - rise;
        const Vec3 look = along * 0.8 + rise;
        camera.forward = dot(look, look) > 0.0 ? unit(look) : Vec3{0, 0, -1};
    } else {
        const double az = options.azimuth * pi / 180.0;
        const double el = options.elevation * pi / 180.0;
        camera.forward = {-std::sin(az) * std::cos(el), -std::sin(el), -std::cos(az) * std::cos(el)};
    }
    const Vec3 worldUp = std::abs(camera.forward.y) < 0.9999 ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
    camera.right = unit(cross(camera.forward, worldUp));
    camera.up = cross(camera.right, camera.forward);

    if (!placed) {
        // Fit the projected scene box at the selected aspect ratio and angle.
        const double radius = std::sqrt(dot(half, half));
        double distance = radius > 0.0 ? radius * 1.05 : 1.0;
        for (int i = 0; i < 8; ++i) {
            const Vec3 corner{i & 1 ? half.x : -half.x, i & 2 ? half.y : -half.y, i & 4 ? half.z : -half.z};
            const double horizontal = std::abs(dot(corner, camera.right)) / camera.halfWidth;
            const double vertical = std::abs(dot(corner, camera.up)) / camera.halfHeight;
            distance = std::max(distance, 1.12 * std::max(horizontal, vertical) - dot(corner, camera.forward));
        }
        camera.eye = center - camera.forward * distance;
    }
    const double maxCoordinate = std::max({std::abs(camera.eye.x), std::abs(camera.eye.y), std::abs(camera.eye.z)});
    if (maxCoordinate > std::numeric_limits<float>::max()) {
        throw std::runtime_error("camera position exceeds the range of the tree's ray format");
    }
    return camera;
}

using Pixel = std::array<unsigned char, 3>;
static_assert(sizeof(Pixel) == 3, "PPM pixels must be tightly packed");

Pixel blend(const Pixel& a, const Pixel& b, double t) {
    Pixel result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<unsigned char>(std::lround(a[i] + (b[i] - a[i]) * t));
    }
    return result;
}

Pixel heatColor(uint64_t value, uint32_t scaleMax) {
    constexpr Pixel stops[] = {{12, 18, 28}, {56, 43, 111}, {144, 51, 118}, {224, 100, 71}, {255, 230, 139}};
    const double position = std::min(double(value) / scaleMax, 1.0) * 4.0;
    const auto i = std::min(static_cast<std::size_t>(position), std::size_t{3});
    return blend(stops[i], stops[i + 1], position - double(i));
}

Pixel shade(const std::vector<Triangle>& triangles, const Ray& ray, const Hit& hit, Vec3 light) {
    if (hit.triId == UINT32_MAX) return {12, 18, 28};
    const auto it = std::lower_bound(triangles.begin(), triangles.end(), hit.triId,
                                     [](const Triangle& t, uint32_t id) { return t.id < id; });
    const Vec3 towardEye = vec(ray.dir) * -1.0;
    Vec3 normal = towardEye;
    if (it == triangles.end() || it->id != hit.triId) throw std::runtime_error("unknown triangle ID");
    const Vec3 a = vec(it->v0);
    const Vec3 areaNormal = cross(vec(it->v1) - a, vec(it->v2) - a);
    if (dot(areaNormal, areaNormal) > 0.0) normal = unit(areaNormal);
    if (dot(normal, towardEye) < 0.0) normal = normal * -1.0;
    const double diffuse = std::max(0.0, dot(normal, light));
    const double facing = std::clamp(dot(normal, towardEye), 0.0, 1.0);
    return blend({36, 62, 82}, {218, 238, 226}, std::min(1.0, 0.12 + 0.73 * diffuse + 0.18 * facing));
}

struct RenderProbe {
    const TreeHeader& header;
    SectorCache* cache;
    uint64_t nodes = 0;
    uint64_t sectors = 0;
    uint64_t misses = 0;

    void access(SectorSpan span) {
        sectors += span.count;
        if (cache) {
            for (uint32_t i = 0; i < span.count; ++i) misses += !cache->touch(uint32_t(span.first + i));
        }
    }

    void node(uint32_t index, int) {
        ++nodes;
        access(nodeSectorSpan(header, index));
    }
    void leaf(uint32_t ref) { access(leafSectorSpan(header, ref)); }

    uint64_t value(Mode mode) const {
        if (mode == Mode::Nodes) return nodes;
        if (mode == Mode::Sectors) return sectors;
        return misses;
    }
};

// Counts the sectors a compact layout requests: two per 64-byte node, plus each
// packed leaf's footprint, so stock and compact heatmaps share one scale.
struct CompactRenderProbe {
    const unsigned char* payload;
    VertexPackingResult layout;
    uint64_t nodes = 0;
    uint64_t sectors = 0;

    void node(uint32_t, int) {
        ++nodes;
        sectors += sizeof(CompactNode4) / kSectorBytes;
    }
    void leaf(uint32_t ref) {
        visitPackedLeafSectors(payload, ref, layout, [&](uint32_t) { ++sectors; });
    }
    uint64_t value(Mode mode) const { return mode == Mode::Nodes ? nodes : sectors; }
};

struct RenderStats {
    std::size_t treeBytes = 0;
    uint64_t hits = 0;
    uint64_t total = 0;
    uint64_t peak = 0;
};

template <int W>
RenderStats render(const TreeFile& tree, const Camera& camera, const Options& options, std::vector<Pixel>& pixels) {
    const auto& header = tree.header();
    const auto* nodes = tree.nodes<W>();
    const auto* leaves = tree.triSection();
    const bool shaded = options.mode == Mode::Shaded;

    std::vector<Triangle> triangles;
    if (shaded) {
        triangles = treeTriangles(tree);
        std::sort(triangles.begin(), triangles.end(), [](const Triangle& a, const Triangle& b) { return a.id < b.id; });
    }
    const Vec3 light = unit(camera.forward * -0.75 + camera.right * -0.50 + camera.up * 0.65);

    std::optional<SectorCache> cache;
    if (options.mode == Mode::CacheMisses) {
        const uint32_t capacity = options.cacheKiB.value_or(256) * (1024 / kSectorBytes);
        const uint64_t limit = header.triOffset / kSectorBytes + header.triSectorCount;
        if (capacity > 0 && limit > UINT32_MAX) throw std::runtime_error("tree is too large for cache replay");
        cache.emplace(capacity > 0 ? uint32_t(limit) : 0, capacity);
    }

    RenderStats stats;
    stats.treeBytes = tree.bytes.size();
    // Keep a single cold-start cache across rays in top-to-bottom, left-to-right order.
    for (uint32_t y = 0; y < options.height; ++y) {
        for (uint32_t x = 0; x < options.width; ++x) {
            const Ray ray = camera.pixelRay(x, y, options);
            RenderProbe probe{header, cache ? &*cache : nullptr};
            const Hit hit = shaded ? traceClosest<W>(nodes, leaves, header.sceneBox, ray)
                                   : traceClosest<W>(nodes, leaves, header.sceneBox, ray, probe);
            stats.hits += hit.triId != UINT32_MAX;
            Pixel& pixel = pixels[std::size_t(y) * options.width + x];
            if (shaded) {
                pixel = shade(triangles, ray, hit, light);
            } else {
                const uint64_t value = probe.value(options.mode);
                stats.total += value;
                stats.peak = std::max(stats.peak, value);
                pixel = heatColor(value, options.scaleMax);
            }
        }
    }
    return stats;
}

template <class LeafRecord>
RenderStats renderCompactLoop(const std::vector<CompactNode4>& encodedNodes, const std::vector<unsigned char>& packedLeaves,
                              VertexPackingResult vertexLayout, const TreeHeader& header,
                              const std::vector<Triangle>& triangles, const Camera& camera,
                              const Options& options, std::vector<Pixel>& pixels) {
    const bool shaded = options.mode == Mode::Shaded;
    const Vec3 light = unit(camera.forward * -0.75 + camera.right * -0.50 + camera.up * 0.65);
    RenderStats stats;
    stats.treeBytes = encodedNodes.size() * sizeof(CompactNode4) + packedLeaves.size();
    for (uint32_t y = 0; y < options.height; ++y) {
        for (uint32_t x = 0; x < options.width; ++x) {
            const Ray ray = camera.pixelRay(x, y, options);
            CompactRenderProbe probe{packedLeaves.data(), vertexLayout};
            LocalStack stack;
            const Hit hit = shaded
                ? [&] {
                      NoProbe noProbe;
                      return traverseWithStack<4, false, LeafRecord>(
                          encodedNodes.data(), packedLeaves.data(), header.sceneBox, ray, noProbe, stack);
                  }()
                : traverseWithStack<4, false, LeafRecord>(
                      encodedNodes.data(), packedLeaves.data(), header.sceneBox, ray, probe, stack);
            stats.hits += hit.triId != UINT32_MAX;
            Pixel& pixel = pixels[std::size_t(y) * options.width + x];
            if (shaded) {
                pixel = shade(triangles, ray, hit, light);
            } else {
                const uint64_t value = probe.value(options.mode);
                stats.total += value;
                stats.peak = std::max(stats.peak, value);
                pixel = heatColor(value, options.scaleMax);
            }
        }
    }
    return stats;
}

RenderStats renderCompact4(const TreeFile& tree, const Camera& camera, const Options& options,
                           std::vector<Pixel>& pixels) {
    const auto& header = tree.header();
    const auto* sourceNodes = tree.nodes<4>();
    const auto* triangleData = tree.triSection();
    const std::size_t triangleBytes = tree.bytes.size() - header.triOffset;

    std::vector<Node4> remappedNodes(sourceNodes, sourceNodes + header.nodeCount);
    std::vector<unsigned char> packedLeaves;
    VertexPackingResult vertexLayout = VertexPackingResult::ExistingLayout;

    if (options.layout == Layout::Sibling || options.layout == Layout::Prepared) {
        std::size_t siblingPairs = 0;
        std::size_t siblingGroups = 0;
        std::size_t filledTails = 0;
        vertexLayout = packSiblingVertexLeaves(remappedNodes, triangleData, triangleBytes,
                                               &packedLeaves, &siblingPairs, false, 4, &siblingGroups, &filledTails);
        if (vertexLayout == VertexPackingResult::ExistingLayout) {
            vertexLayout = packVertexDictionaryLeaves(remappedNodes, triangleData, triangleBytes, &packedLeaves);
        }
        if (vertexLayout == VertexPackingResult::Invalid) {
            throw std::runtime_error("invalid source triangle leaf for sibling vertex layout");
        }
        if (vertexLayout == VertexPackingResult::SiblingOffsetOverflow) {
            throw std::runtime_error("sibling triangle buffer exceeds the 256 MiB leaf offset limit");
        }
    }
    if (options.layout == Layout::Prepared && vertexLayout != VertexPackingResult::SiblingDictionary) {
        throw std::runtime_error("prepared decoding requires a shared sibling vertex layout");
    }
    if (vertexLayout == VertexPackingResult::ExistingLayout) {
        if (!packTriangleLeaves<DenseTriangle>(remappedNodes, triangleData, triangleBytes, packedLeaves, true)) {
            throw std::runtime_error("triangle leaf offsets exceed the compact dense layout range");
        }
    }

    std::vector<CompactNode4> encodedNodes(header.nodeCount);
    for (uint32_t i = 0; i < header.nodeCount; ++i) {
        if (!encodeNode(remappedNodes[i], encodedNodes[i])) {
            throw std::runtime_error("node " + std::to_string(i) + " cannot be encoded on a finite quantization grid");
        }
    }

    std::vector<Triangle> triangles;
    if (options.mode == Mode::Shaded) {
        triangles = treeTriangles(tree);
        std::sort(triangles.begin(), triangles.end(), [](const Triangle& a, const Triangle& b) { return a.id < b.id; });
    }

    if (vertexLayout == VertexPackingResult::SiblingDictionary) {
        if (options.layout == Layout::Prepared) {
            return renderCompactLoop<PreparedSiblingVertexTriangle>(
                encodedNodes, packedLeaves, vertexLayout, header, triangles, camera, options, pixels);
        }
        return renderCompactLoop<SiblingVertexTriangle>(
            encodedNodes, packedLeaves, vertexLayout, header, triangles, camera, options, pixels);
    }
    if (vertexLayout == VertexPackingResult::Dictionary) {
        return renderCompactLoop<VertexDictionaryTriangle>(
            encodedNodes, packedLeaves, vertexLayout, header, triangles, camera, options, pixels);
    }
    return renderCompactLoop<DenseTriangle>(
        encodedNodes, packedLeaves, vertexLayout, header, triangles, camera, options, pixels);
}

void writePpm(const char* path, const Options& options, const std::vector<Pixel>& pixels) {
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << options.width << ' ' << options.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(pixels.data()), std::streamsize(pixels.size() * sizeof(Pixel)));
    out.close();
    if (!out) throw std::runtime_error(std::string("cannot write ") + path);
}

const char* metricName(Mode mode) {
    switch (mode) {
        case Mode::Nodes: return "Internal nodes visited";
        case Mode::Sectors: return "32-byte sectors requested";
        case Mode::CacheMisses: return "Simulated 32-byte sector misses";
        case Mode::Shaded: return "";
    }
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(stdout, argv[0]);
        return EXIT_SUCCESS;
    }
    if (argc < 3) {
        usage(stderr, argv[0]);
        return EXIT_FAILURE;
    }
    try {
        const Options options = parseOptions(argc, argv);
        std::error_code ec;
        if (std::filesystem::equivalent(argv[1], argv[2], ec)) {
            throw std::invalid_argument("the image output must be different from the input tree");
        }
        TreeFile tree;
        std::string error;
        if (!readTree(argv[1], tree, error)) throw std::runtime_error(std::string(argv[1]) + ": " + error);

        if (options.layout != Layout::Stock && tree.header().width != 4) {
            throw std::invalid_argument("--layout compact|sibling|prepared requires a 4-wide BVH");
        }

        const Camera camera = makeCamera(tree.header().sceneBox, options);
        std::vector<Pixel> pixels(std::size_t(options.width) * options.height);
        if (options.idPath) {
            // The geometric-normal shader needs only the winning primitive and the camera direction.
            std::ifstream in(*options.idPath, std::ios::binary);
            auto triangles = treeTriangles(tree);
            std::sort(triangles.begin(), triangles.end(), [](const Triangle& a, const Triangle& b) { return a.id < b.id; });
            const Vec3 light = unit(camera.forward * -0.75 + camera.right * -0.50 + camera.up * 0.65);
            for (uint32_t y = 0; y < options.height; ++y) {
                for (uint32_t x = 0; x < options.width; ++x) {
                    Hit hit{};
                    if (!in.read(reinterpret_cast<char*>(&hit.triId), sizeof(hit.triId)))
                        throw std::runtime_error("missing or incomplete camera IDs");
                    pixels[std::size_t(y) * options.width + x] =
                        shade(triangles, camera.pixelRay(x, y, options), hit, light);
                }
            }
            if (in.peek() != EOF) throw std::runtime_error("too many camera IDs");
            writePpm(argv[2], options, pixels);
            return EXIT_SUCCESS;
        }
        if (options.rayPath) {
            std::vector<Ray> rays;
            rays.reserve(pixels.size());
            for (uint32_t y = 0; y < options.height; ++y)
                for (uint32_t x = 0; x < options.width; ++x)
                    rays.push_back(camera.pixelRay(x, y, options));
            if (!writeRays(*options.rayPath, RayKind::Camera, 0, rays, error)) throw std::runtime_error(error);
        }
        const RenderStats stats = options.layout != Layout::Stock
            ? renderCompact4(tree, camera, options, pixels)
            : (tree.header().width == 2 ? render<2>(tree, camera, options, pixels)
                                        : render<4>(tree, camera, options, pixels));
        if (options.layout != Layout::Stock) {
            const double change = 100.0 * (double(stats.treeBytes) / double(tree.bytes.size()) - 1.0);
            const char* layout = options.layout == Layout::Prepared ? "prepared" :
                                 options.layout == Layout::Sibling ? "sibling" : "compact";
            std::printf("Compacted BVH4 (%s): %.2f MiB vs %.2f MiB stock (%+.1f%%)\n", layout,
                        double(stats.treeBytes) / 1048576.0, double(tree.bytes.size()) / 1048576.0, change);
        }
        writePpm(argv[2], options, pixels);
        if (options.statsPath) {
            std::ofstream out(*options.statsPath);
            out << "{\"hits\": " << stats.hits << ", \"tree_bytes\": " << stats.treeBytes;
            if (options.mode != Mode::Shaded) {
                out << ", \"total\": " << stats.total << ", \"scale_max\": " << options.scaleMax;
            }
            out << "}\n";
            out.close();
            if (!out) throw std::runtime_error("cannot write " + *options.statsPath);
        }
        std::printf("Wrote %s (%u x %u, %llu of %zu rays hit geometry)\n", argv[2], options.width, options.height,
                    static_cast<unsigned long long>(stats.hits), pixels.size());
        if (options.mode == Mode::CacheMisses) {
            std::printf("Cold-start LRU cache capacity: %u KiB\n", options.cacheKiB.value_or(256));
        }
        if (options.mode != Mode::Shaded) {
            const double mean = double(stats.total) / double(pixels.size());
            std::printf("%s per pixel: mean %.2f, max %llu, color scale 0 to %u\n", metricName(options.mode),
                        mean, static_cast<unsigned long long>(stats.peak), options.scaleMax);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "bvhrender: %s\n", error.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
