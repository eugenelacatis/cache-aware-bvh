// raygen: writes isotropic lines, camera rays, or bounce rays for a tree.
// Usage: raygen <tree.bvh> <out.rays> <count> [seed] [--kind isotropic|camera|bounce] [--interior] [--fov <deg>] [--no-shuffle]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "bvh_io.h"
#include "raygen.h"
#include "terminal_output.h"

namespace {

void printUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s <tree.bvh> <out.rays> <count> [seed] [options]\n"
                 "options:\n"
                 "  --kind isotropic|camera|bounce   Ray workload (default: isotropic)\n"
                 "  --interior                       Place camera inside sceneBox (for Sponza)\n"
                 "  --fov <degrees>                  Vertical field of view for camera rays (default: 60)\n"
                 "  --no-shuffle                     Keep bounce rays in hit order instead of shuffling\n",
                 prog);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }
    const uint32_t count = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));

    uint64_t seed = 1;
    int optStart = 4;
    if (argc > 4 && argv[4][0] != '-') {
        seed = std::strtoull(argv[4], nullptr, 10);
        optStart = 5;
    }

    RayKind kind = RayKind::IsotropicLines;
    bool interior = false;
    float fovDeg = 60.0f;
    bool shuffle = true;

    for (int i = optStart; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--kind") {
            if (i + 1 >= argc) {
                printUsage(argv[0]);
                return EXIT_FAILURE;
            }
            const std::string k = argv[++i];
            if (k == "isotropic") kind = RayKind::IsotropicLines;
            else if (k == "camera") kind = RayKind::Camera;
            else if (k == "bounce") kind = RayKind::Bounce;
            else {
                std::fprintf(stderr, "unknown ray kind '%s'\n", k.c_str());
                return EXIT_FAILURE;
            }
        } else if (arg == "--interior") {
            interior = true;
        } else if (arg == "--fov") {
            if (i + 1 >= argc) {
                printUsage(argv[0]);
                return EXIT_FAILURE;
            }
            fovDeg = std::strtof(argv[++i], nullptr);
        } else if (arg == "--no-shuffle") {
            shuffle = false;
        } else {
            std::fprintf(stderr, "unknown option '%s'\n", arg.c_str());
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    std::string error;
    TreeFile tree;
    if (!readTree(argv[1], tree, error)) {
        std::fprintf(stderr, "%s: %s\n", argv[1], error.c_str());
        return EXIT_FAILURE;
    }

    std::vector<Ray> rays;
    const char* label = "isotropic lines";
    if (kind == RayKind::IsotropicLines) {
        rays = isotropicLines(tree.header().sceneBox, count, seed);
        label = "isotropic lines";
    } else if (kind == RayKind::Camera) {
        rays = cameraRays(tree.header().sceneBox, count, seed, fovDeg, interior);
        label = interior ? "interior camera rays" : "camera rays";
    } else {
        rays = bounceRays(tree, count, seed, shuffle);
        label = "bounce rays";
    }

    if (!writeRays(argv[2], kind, seed, rays, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    terminal::printHeading("Ray generation");
    std::printf("  Output        %s\n", argv[2]);
    std::printf("  Workload      %s %s (seed %s)\n", terminal::formatCount(rays.size()).c_str(), label,
                terminal::formatCount(seed).c_str());
    return 0;
}
