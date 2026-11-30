#include "obj_loader.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string_view>

namespace {

constexpr std::string_view kWhitespace = " \t\r\v\f";

std::string_view nextToken(std::string_view& remaining) {
    const auto start = remaining.find_first_not_of(kWhitespace);
    if (start == std::string_view::npos) {
        remaining = {};
        return {};
    }
    remaining.remove_prefix(start);
    const auto token = remaining.substr(0, remaining.find_first_of(kWhitespace));
    remaining.remove_prefix(token.size());
    return token;
}

template <typename Number>
bool parseNumber(std::string_view token, Number& value) {
    if (token.empty()) return false;
    const char* end = token.data() + token.size();
    const auto result = std::from_chars(token.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool parseCoordinate(std::string_view token, float& value) {
    if (!token.empty() && token.front() == '+') {
        token.remove_prefix(1);
        if (!token.empty() && token.front() == '-') return false;
    }
    return parseNumber(token, value) && std::isfinite(value);
}

bool parsePositionIndex(std::string_view token, std::size_t vertexCount, std::size_t& index) {
    // Faces may also carry texture and normal indices after the position.
    token = token.substr(0, token.find('/'));
    if (token.empty()) return false;
    const bool relative = token.front() == '-';
    if (relative || token.front() == '+') token.remove_prefix(1);

    std::size_t ordinal = 0;
    if (!parseNumber(token, ordinal) || ordinal == 0 || ordinal > vertexCount) return false;
    index = relative ? vertexCount - ordinal : ordinal - 1;
    return true;
}

void addBlob(std::vector<Triangle>& out, float cx, float cy, float cz, float radius, uint32_t count,
             std::mt19937_64& rng) {
    std::uniform_real_distribution<float> pos(-radius * 0.65f, radius * 0.65f);
    std::uniform_real_distribution<float> edge(-radius * 0.35f, radius * 0.35f);
    for (uint32_t i = 0; i < count; ++i) {
        Triangle t{};
        const float bx = cx + pos(rng);
        const float by = cy + pos(rng);
        const float bz = cz + pos(rng);
        t.v0[0] = bx;
        t.v0[1] = by;
        t.v0[2] = bz;
        t.v1[0] = bx + edge(rng) + 0.05f * radius;
        t.v1[1] = by + edge(rng);
        t.v1[2] = bz + edge(rng);
        t.v2[0] = bx + edge(rng);
        t.v2[1] = by + edge(rng) + 0.05f * radius;
        t.v2[2] = bz + edge(rng);
        t.id = static_cast<uint32_t>(out.size());
        out.push_back(t);
    }
}

}  // namespace

bool loadObj(const std::string& path, std::vector<Triangle>& out, std::string& error) {
    std::ifstream input(path);
    if (!input) {
        error = "could not open OBJ file";
        return false;
    }

    std::vector<std::array<float, 3>> vertices;
    std::vector<Triangle> triangles;
    std::size_t lineNumber = 0;
    const auto failAtLine = [&](const char* message) {
        error = "line " + std::to_string(lineNumber) + ": " + message;
        return false;
    };

    std::string line;
    while (std::getline(input, line)) {
        ++lineNumber;
        std::string_view fields(line);
        fields = fields.substr(0, fields.find('#'));
        const auto type = nextToken(fields);
        if (type == "v") {
            std::array<float, 3> position;
            for (float& coordinate : position) {
                if (!parseCoordinate(nextToken(fields), coordinate))
                    return failAtLine("expected three finite vertex coordinates");
            }
            if (!nextToken(fields).empty()) {
                // Allow optional homogeneous w=1 coordinate if present, otherwise ignore none;
                // standard OBJ vertices have 3 floats.
            }
            vertices.push_back(position);
        } else if (type == "f") {
            std::size_t idx0 = 0, idxPrev = 0, idxCur = 0;
            const auto ref0 = nextToken(fields);
            const auto ref1 = nextToken(fields);
            const auto ref2 = nextToken(fields);
            if (ref0.empty() || ref1.empty() || ref2.empty())
                return failAtLine("expected a face with at least three vertices");
            if (!parsePositionIndex(ref0, vertices.size(), idx0) ||
                !parsePositionIndex(ref1, vertices.size(), idxPrev) ||
                !parsePositionIndex(ref2, vertices.size(), idxCur))
                return failAtLine("invalid face position index");

            auto emitTri = [&](std::size_t a, std::size_t b, std::size_t c) -> bool {
                if (triangles.size() == std::numeric_limits<uint32_t>::max())
                    return failAtLine("too many triangles for the BVH format");
                Triangle triangle{};
                std::copy(vertices[a].begin(), vertices[a].end(), triangle.v0);
                std::copy(vertices[b].begin(), vertices[b].end(), triangle.v1);
                std::copy(vertices[c].begin(), vertices[c].end(), triangle.v2);
                triangle.id = static_cast<uint32_t>(triangles.size());
                triangles.push_back(triangle);
                return true;
            };

            if (!emitTri(idx0, idxPrev, idxCur)) return false;
            idxPrev = idxCur;
            for (auto refNext = nextToken(fields); !refNext.empty(); refNext = nextToken(fields)) {
                if (!parsePositionIndex(refNext, vertices.size(), idxCur))
                    return failAtLine("invalid face position index");
                if (!emitTri(idx0, idxPrev, idxCur)) return false;
                idxPrev = idxCur;
            }
        }
    }
    if (input.bad() || !input.eof()) {
        error = "could not read OBJ file";
        return false;
    }
    if (triangles.empty()) {
        error = "OBJ file contains no triangular faces";
        return false;
    }

    out.swap(triangles);
    error.clear();
    return true;
}

bool tileTriangles(const std::vector<Triangle>& base, uint32_t nx, uint32_t ny, uint32_t nz, float gapFraction,
                   std::vector<Triangle>& out, std::string& error) {
    if (base.empty()) {
        error = "cannot tile an empty triangle list";
        return false;
    }
    if (nx == 0 || ny == 0 || nz == 0) {
        error = "grid dimensions must be at least 1";
        return false;
    }
    const uint64_t copies = uint64_t(nx) * ny * nz;
    const uint64_t maxTriangleBytes = (uint64_t(kMaxLeafSector) + leafSectors(kMaxLeafTris)) * kSectorBytes;
    if (copies > maxTriangleBytes / sizeof(Triangle) / base.size()) {
        error = "tiled triangle count exceeds the BVH format limit";
        return false;
    }

    float lo[3] = {INFINITY, INFINITY, INFINITY};
    float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (const Triangle& t : base) {
        for (const float* v : {t.v0, t.v1, t.v2}) {
            for (int a = 0; a < 3; ++a) {
                lo[a] = std::min(lo[a], v[a]);
                hi[a] = std::max(hi[a], v[a]);
            }
        }
    }
    float step[3];
    for (int a = 0; a < 3; ++a) {
        step[a] = std::max(hi[a] - lo[a], 1e-3f) * (1.0f + gapFraction);
    }

    std::vector<Triangle> result;
    result.reserve(static_cast<std::size_t>(copies * base.size()));
    for (uint32_t ix = 0; ix < nx; ++ix) {
        for (uint32_t iy = 0; iy < ny; ++iy) {
            for (uint32_t iz = 0; iz < nz; ++iz) {
                const float off[3] = {ix * step[0], iy * step[1], iz * step[2]};
                for (Triangle t : base) {
                    for (int a = 0; a < 3; ++a) {
                        t.v0[a] += off[a];
                        t.v1[a] += off[a];
                        t.v2[a] += off[a];
                    }
                    t.id = static_cast<uint32_t>(result.size());
                    result.push_back(t);
                }
            }
        }
    }
    out.swap(result);
    error.clear();
    return true;
}

std::vector<Triangle> makeT8Scene(uint32_t gadgets, uint32_t trisPerBlob, uint64_t seed) {
    if (gadgets == 0) gadgets = 1;
    if (trisPerBlob < kMaxLeafTris + 2) trisPerBlob = kMaxLeafTris + 5;

    std::mt19937_64 rng(seed);
    std::vector<Triangle> tris;
    tris.reserve(std::size_t(gadgets) * 7 * trisPerBlob);

    const uint32_t side = static_cast<uint32_t>(std::ceil(std::sqrt(double(gadgets))));
    for (uint32_t g = 0; g < gadgets; ++g) {
        const float ox = 0.0f;
        const float oy = float(g % side) * 220.0f;
        const float oz = float(g / side) * 220.0f;

        // Cached sparse branch X: two separated pairs X1=(g1,g2) and X2=(g3,g4)
        // with large dead space between X1 and X2 so SA(X1)+SA(X2) << SA(X).
        addBlob(tris, ox - 2.6f, oy, oz, 3.2f, trisPerBlob, rng);
        addBlob(tris, ox + 2.6f, oy, oz, 3.2f, trisPerBlob, rng);
        addBlob(tris, ox + 60.0f - 2.6f, oy, oz, 3.2f, trisPerBlob, rng);
        addBlob(tris, ox + 60.0f + 2.6f, oy, oz, 3.2f, trisPerBlob, rng);

        // Uncached compact branch Y: three small clusters (h1, h2, h3) whose
        // combined box has SA(Y) << SA(X1), so Y sits below tau while X, X1, X2
        // sit above tau.
        addBlob(tris, ox + 82.0f, oy, oz, 0.8f, trisPerBlob, rng);
        addBlob(tris, ox + 85.0f, oy, oz, 0.8f, trisPerBlob, rng);
        addBlob(tris, ox + 87.2f, oy, oz, 0.8f, trisPerBlob, rng);
    }
    return tris;
}
