#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#include "refine.h"

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s <tree.bvh> <train.rays> <replay.rays> <out.bvh> <cache MiB> <leaf cap>"
                             " [--compact-replay | --grouped-replay] [--observed-ranking] [--batch-edits <1..64>]"
                             " [--subtree-merge-limit <1..%u>] [--spill-aware]"
                             " [--treelet-regroup | --rebuild-branches]\n",
                     argv[0], kMaxSubtreeMergeLimit);
        return EXIT_FAILURE;
    }

    constexpr uint32_t sectorsPerMiB = (1u << 20) / kSectorBytes;
    char* end = nullptr;
    const auto cacheMiB = std::strtoul(argv[5], &end, 10);
    if (end == argv[5] || *end || cacheMiB > UINT32_MAX / sectorsPerMiB) return EXIT_FAILURE;
    const auto leafCap = std::strtoul(argv[6], &end, 10);
    if (end == argv[6] || *end || leafCap == 0 || leafCap > kMaxLeafTris) return EXIT_FAILURE;
    RefineOptions options{};
    for (int i = 7; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--compact-replay") {
            options.compactReplay = true;
        } else if (flag == "--grouped-replay") {
            options.groupedReplay = true;
        } else if (flag == "--observed-ranking") {
            options.observedRanking = true;
        } else if (flag == "--spill-aware") {
            options.spillAware = true;
        } else if (flag == "--treelet-regroup") {
            options.treeletRegroup = true;
        } else if (flag == "--rebuild-branches") {
            options.rebuildBranches = true;
        } else if (flag == "--subtree-merge-limit" && i + 1 < argc) {
            const char* value = argv[++i];
            const auto limit = std::strtoul(value, &end, 10);
            if (end == value || *end || limit == 0 || limit > kMaxSubtreeMergeLimit) {
                std::fprintf(stderr, "--subtree-merge-limit requires a value in 1..%u\n", kMaxSubtreeMergeLimit);
                return EXIT_FAILURE;
            }
            options.subtreeMergeLimit = static_cast<uint32_t>(limit);
        } else if (flag == "--batch-edits" && i + 1 < argc) {
            const char* value = argv[++i];
            const auto batchEdits = std::strtoul(value, &end, 10);
            if (end == value || *end || batchEdits == 0 || batchEdits > kMaxRefineBatchEdits) {
                std::fprintf(stderr, "--batch-edits requires a value in 1..%u\n", kMaxRefineBatchEdits);
                return EXIT_FAILURE;
            }
            options.batchEdits = static_cast<uint32_t>(batchEdits);
        } else {
            std::fprintf(stderr, "unknown refinement flag or missing value: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }
    if (options.compactReplay && options.groupedReplay) {
        std::fprintf(stderr, "choose one replay layout\n");
        return EXIT_FAILURE;
    }

    TreeFile tree;
    RayHeader trainingHeader{}, replayHeader{};
    std::vector<Ray> training, replay;
    std::string error;
    if (!readTree(argv[1], tree, error) || !readRays(argv[2], trainingHeader, training, error) ||
        !readRays(argv[3], replayHeader, replay, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    if (trainingHeader.seed == replayHeader.seed) {
        std::fprintf(stderr, "refinement requires independent training and replay samples\n");
        return EXIT_FAILURE;
    }
    const uint32_t capacity = static_cast<uint32_t>(cacheMiB) * sectorsPerMiB;
    RefineStats stats;
    if (!refineWide4(tree, training, replay, capacity, static_cast<uint32_t>(leafCap), error, options, &stats) ||
        !writeTree(argv[4], tree, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    if (options.groupedReplay || options.treeletRegroup || options.rebuildBranches) {
        std::printf("grouped replay: rounds=%u edits=%u selection_misses=%" PRIu64 "->%" PRIu64 "\n",
                    stats.rounds, stats.edits, stats.initialMisses, stats.finalMisses);
        std::printf("candidates=%u invalid=%u %s=%u excessive_work=%u"
                    " best_misses_before_work_guard=%" PRIu64 "\n", stats.candidates, stats.invalid,
                    options.spillAware ? "no_spill_improvement" : "no_miss_improvement",
                    stats.noImprovement, stats.excessiveWork, stats.bestMissesBeforeWorkGuard);
        if (options.subtreeMergeLimit) {
            std::printf("gpu_tree_sectors=%u->%u\n", stats.initialSectors, stats.finalSectors);
        }
        if (options.spillAware) {
            std::printf("selection_overflow_pushes=%" PRIu64 "->%" PRIu64
                        " training_overflow_pushes=%" PRIu64 " ranked_overflow_pushes=%" PRIu64
                        " best_overflow_pushes_before_work_guard=%" PRIu64 "\n",
                        stats.initialSpills, stats.finalSpills, stats.trainingSpills, stats.rankedSpills,
                        stats.bestSpillsBeforeWorkGuard);
            std::printf("geometry_guard_failures=%u triangle_guard_failures=%u other_work_guard_failures=%u\n",
                        stats.geometryGuardFailures, stats.triangleGuardFailures, stats.otherWorkGuardFailures);
        }
        if (options.rebuildBranches) {
            std::printf("branch_rebuild: scored=%u proposed=%u\n", stats.rebuiltBranchesScored,
                        stats.rebuiltBranchProposals);
            std::printf("selection_requested_sectors=%" PRIu64 "->%" PRIu64 "\n",
                        stats.initialRequestedSectors, stats.finalRequestedSectors);
            std::printf("node_guard_failures=%u box_guard_failures=%u triangle_guard_failures=%u"
                        " overflow_guard_failures=%u peak_guard_failures=%u\n", stats.rebuildNodeGuardFailures,
                        stats.rebuildBoxGuardFailures, stats.triangleGuardFailures, stats.rebuildSpillGuardFailures,
                        stats.rebuildPeakGuardFailures);
        }
        if (options.treeletRegroup || options.rebuildBranches) {
            const auto& a = stats.initialWork;
            const auto& b = stats.finalWork;
            std::printf("gpu_tree_sectors=%u->%u\n", stats.initialSectors, stats.finalSectors);
            std::printf("selection_node_visits=%" PRIu64 "->%" PRIu64 " selection_box_tests=%" PRIu64 "->%" PRIu64
                        " selection_triangle_tests=%" PRIu64 "->%" PRIu64 " selection_overflow_pushes=%" PRIu64
                        "->%" PRIu64 " selection_peak_stack=%d->%d\n", a.nodeVisits, b.nodeVisits, a.boxTests,
                        b.boxTests, a.triangleTests, b.triangleTests, stats.initialSpills, stats.finalSpills,
                        a.peakStack, b.peakStack);
            for (const auto& edit : stats.regroupEdits) {
                std::printf("edit round=%u parent=%u child=%u parent_children=", edit.round, edit.parent, edit.child);
                for (auto ref : edit.parentChildren) std::printf(" 0x%08" PRIx32, ref);
                std::printf(" child_children=");
                for (auto ref : edit.childChildren) std::printf(" 0x%08" PRIx32, ref);
                std::printf("\n");
            }
        }
    }
}
