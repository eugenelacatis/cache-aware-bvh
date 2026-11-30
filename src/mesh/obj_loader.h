#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bvh_format.h"

// Reads positions and polygonal faces (fan-triangulated when >3 vertices) from
// an OBJ. Triangle IDs follow emitted order. On failure, sets error and leaves
// out unchanged.
bool loadObj(const std::string& path, std::vector<Triangle>& out, std::string& error);

// Replicates `base` onto an nx * ny * nz grid of distinct translated geometry
// separated by `gapFraction` of the base bounding-box extent along each axis.
bool tileTriangles(const std::vector<Triangle>& base, uint32_t nx, uint32_t ny, uint32_t nz, float gapFraction,
                   std::vector<Triangle>& out, std::string& error);

// Constructive scene family for Theorem T8: `gadgets` asymmetric cluster pairs
// where cached upper boxes contain dead space (SA(X1)+SA(X2) << SA(X)) paired
// with uncached compact 3-way siblings, producing a strict E_mem gap between
// memory-aware collapse and both SAH and MSAH-cost collapses.
std::vector<Triangle> makeT8Scene(uint32_t gadgets = 16, uint32_t trisPerBlob = 20, uint64_t seed = 42);
