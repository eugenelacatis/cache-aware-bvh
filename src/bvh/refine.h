#pragma once

#include <array>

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
    // Rank subtree merges by overflow pushes removed under grouped replay.
    bool spillAware = false;
    // Repartition adjacent internal nodes under grouped replay without changing leaves.
    bool treeletRegroup = false;
    // Rebuild observed hot branches from their primitive sets.
    bool rebuildBranches = false;
};

struct RefineWork {
    uint64_t nodeVisits = 0;
    uint64_t boxTests = 0;
    uint64_t triangleTests = 0;
    int peakStack = 0;
};

struct TreeletRegroupEdit {
    uint32_t round;
    // Node indices are those of the input tree, before the final breadth-first remap.
    uint32_t parent;
    uint32_t child;
    std::array<uint32_t, 4> parentChildren;
    std::array<uint32_t, 4> childChildren;
};

struct RefineStats {
    uint64_t initialMisses = 0;
    uint64_t finalMisses = 0;
    uint64_t initialRequestedSectors = 0;
    uint64_t finalRequestedSectors = 0;
    uint64_t bestMissesBeforeWorkGuard = 0;
    uint32_t initialSectors = 0;
    uint32_t finalSectors = 0;
    uint32_t rounds = 0;
    uint32_t edits = 0;
    uint32_t candidates = 0;
    uint32_t invalid = 0;
    uint32_t noImprovement = 0;
    uint32_t excessiveWork = 0;
    uint64_t initialSpills = 0;
    uint64_t finalSpills = 0;
    uint64_t bestSpillsBeforeWorkGuard = 0;
    uint32_t geometryGuardFailures = 0;
    uint32_t triangleGuardFailures = 0;
    uint32_t otherWorkGuardFailures = 0;
    uint64_t trainingSpills = 0;
    uint64_t rankedSpills = 0;  // Pushes attributed to the first training batch's disjoint subtrees.
    uint32_t rebuiltBranchesScored = 0;
    uint32_t rebuiltBranchProposals = 0;
    uint32_t rebuildNodeGuardFailures = 0;
    uint32_t rebuildBoxGuardFailures = 0;
    uint32_t rebuildSpillGuardFailures = 0;
    uint32_t rebuildPeakGuardFailures = 0;
    RefineWork initialWork;
    RefineWork finalWork;
    std::vector<TreeletRegroupEdit> regroupEdits;
};

// Refines a 4-wide build with a bounded local search. The two ray samples
// independently rank edits and decide which edits to retain.
bool refineWide4(TreeFile& tree, const std::vector<Ray>& training, const std::vector<Ray>& selection,
                 uint32_t capacitySectors, uint32_t leafCap, std::string& error,
                 const RefineOptions& options = {}, RefineStats* stats = nullptr);
