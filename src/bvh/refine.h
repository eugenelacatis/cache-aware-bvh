#pragma once

#include "bvh_io.h"

constexpr uint32_t kMaxRefineBatchEdits = 64;

struct RefineOptions {
    // Replay the GPU's two-sector quantized nodes with standard triangle blocks.
    bool compactReplay = false;
    uint32_t batchEdits = 1;
};

// Refines a 4-wide build with a bounded local search. The two ray samples
// independently rank edits and decide which edits to retain.
bool refineWide4(TreeFile& tree, const std::vector<Ray>& training, const std::vector<Ray>& selection,
                 uint32_t capacitySectors, uint32_t leafCap, std::string& error,
                 const RefineOptions& options = {});
