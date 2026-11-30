#pragma once

#include <cstdint>
#include <vector>

#include "bvh_io.h"

// Isotropic uniform random lines that cross the bounding sphere of `box`
// (the measure behind T2 and the SAH). Each ray starts on the sphere, points
// inward, and has tmin = 0, tmax = sphere diameter, so it covers the full chord.
std::vector<Ray> isotropicLines(const Box& box, uint32_t count, uint64_t seed);

// Coherent pinhole camera rays ordered in 8x4 pixel tiles (32 rays = 1 warp).
// When `interior` is true, places the camera inside `box` looking along its
// longest horizontal axis (suited for indoor scenes like Sponza).
std::vector<Ray> cameraRays(const Box& box, uint32_t count, uint64_t seed, float fovDeg = 60.0f,
                            bool interior = false);

// Diffuse secondary bounce rays spawned from surface hits on `tree` with
// cosine-weighted hemisphere directions. Shuffled by default to model
// scattered incoherent secondary rays.
std::vector<Ray> bounceRays(const TreeFile& tree, uint32_t count, uint64_t seed, bool shuffle = true);
