#pragma once

#include "bvh_io.h"

// Builds a 2-wide tree with surface-area visit probabilities. An overlap weight
// in [0, 1] penalizes overlapping child bounds during split selection. On failure,
// sets error and leaves out unchanged.
bool buildBinarySah(const std::vector<Triangle>& triangles, TreeFile& out, std::string& error,
                    double splitOverlapWeight = 0.0);
