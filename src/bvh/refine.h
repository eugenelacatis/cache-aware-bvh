#pragma once

#include "bvh_io.h"

constexpr uint32_t kMaxRefineBatchEdits = 64;
constexpr uint32_t kMaxSubtreeMergeLimit = 131072;

struct RefineOptions {
    // Replay the GPU's two-sector quantized nodes with standard triangle blocks.
    bool compactReplay = false;
    uint32_t batchEdits = 1;
    // Replay compact breadth-first nodes and the GPU's grouped 40-byte triangles.
    bool groupedReplay = false;
    bool observedRanking = false;
    // Whole-subtree replacements per proposed batch. Zero uses local search.
    uint32_t subtreeMergeLimit = 0;
};

struct RefineStats {
    uint64_t initialMisses = 0;
    uint64_t finalMisses = 0;
    uint64_t bestMissesBeforeWorkGuard = 0;
    uint32_t initialSectors = 0;
    uint32_t finalSectors = 0;
    uint32_t rounds = 0;
    uint32_t edits = 0;
    uint32_t candidates = 0;
    uint32_t invalid = 0;
    uint32_t noImprovement = 0;
    uint32_t excessiveWork = 0;
};

// Refines a 4-wide build with a bounded local search. The two ray samples
// independently rank edits and decide which edits to retain.
bool refineWide4(TreeFile& tree, const std::vector<Ray>& training, const std::vector<Ray>& selection,
                 uint32_t capacitySectors, uint32_t leafCap, std::string& error,
                 const RefineOptions& options = {}, RefineStats* stats = nullptr);
